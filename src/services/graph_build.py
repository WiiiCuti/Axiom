"""Independent graph-build workflow over a sealed corpus."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from src.config import get_settings
from src.extraction.assertion_verifier import AssertionVerifier, LLMAssertionVerifier
from src.extraction.scientific_extractor import ScientificExtractor
from src.scientific_graph.repository import ScientificGraphRepository
from src.services.llm import (
    candidate_key_id,
    error_endpoint_label,
    get_graphrag_lease_pool,
    is_retryable_endpoint_error,
    note_error_endpoint,
    record_endpoint_error,
)
from src.services.observability import log_trace
from src.services.pipeline_ledger import PipelineLedger
from src.services.repositories.research_corpus import ResearchContentRepository, canonical_json
from src.services.research_vector_store import ResearchVectorStore
from src.services.structured_output import StructuredOutputError

logger = logging.getLogger(__name__)

_RELATED_WORK_SECTION_MARKERS = (
    "related work",
    "prior work",
    "previous work",
    "literature review",
    "related background",
)


class GraphBuildService:
    def __init__(
        self,
        database_url: str,
        extractor: ScientificExtractor | None = None,
        verifier: AssertionVerifier | None = None,
    ) -> None:
        self.content = ResearchContentRepository(database_url)
        self.graphs = ScientificGraphRepository(database_url)
        self.extractor = extractor or ScientificExtractor()
        self.verifier = verifier or LLMAssertionVerifier()
        self.vector_enabled = get_settings().research_vector_enabled

    def enqueue(
        self,
        *,
        project_id: str,
        corpus_version_id: str,
        actor_id: str,
        idempotency_key: str | None = None,
        require_review: bool = False,
        extraction_schema_version: str = "scientific_core",
        citation_pairs: list[dict[str, str]] | None = None,
        publish_autonomously: bool = False,
    ) -> dict[str, Any]:
        if extraction_schema_version != "scientific_core":
            raise ValueError("Graph builds must use the scientific_core extraction schema")
        return self.content.create_workflow_job(
            project_id=project_id,
            requested_by=actor_id,
            job_type="graph_build",
            dedupe_key=corpus_version_id,
            input_json={
                "corpus_version_id": corpus_version_id,
                "require_review": require_review,
                "extraction_schema_version": extraction_schema_version,
                # G3.1b: deterministic PAPER—CITES→PAPER edges from snowballing.
                "citation_pairs": (citation_pairs or [])[:200],
                "publish_autonomously": publish_autonomously,
            },
            checkpoint_thread_id=f"graph-build:{project_id}:{corpus_version_id}",
            idempotency_key=idempotency_key,
        )

    async def build(
        self,
        *,
        project_id: str,
        corpus_version_id: str,
        actor_id: str,
        require_review: bool = False,
        extraction_schema_version: str = "scientific_core",
        citation_pairs: list[dict[str, str]] | None = None,
        publish_autonomously: bool = False,
    ) -> dict[str, Any]:
        job = self.enqueue(
            project_id=project_id,
            corpus_version_id=corpus_version_id,
            actor_id=actor_id,
            require_review=require_review,
            extraction_schema_version=extraction_schema_version,
            citation_pairs=citation_pairs,
            publish_autonomously=publish_autonomously,
        )
        return await self.run_job(
            job_id=job["job_id"],
            project_id=project_id,
            corpus_version_id=corpus_version_id,
            actor_id=actor_id,
            require_review=require_review,
            extraction_schema_version=extraction_schema_version,
            citation_pairs=citation_pairs,
            publish_autonomously=publish_autonomously,
        )

    async def run_job(
        self,
        *,
        job_id: str,
        project_id: str,
        corpus_version_id: str,
        actor_id: str,
        require_review: bool = False,
        extraction_schema_version: str = "scientific_core",
        citation_pairs: list[dict[str, str]] | None = None,
        publish_autonomously: bool = False,
    ) -> dict[str, Any]:
        started_at = time.monotonic()
        log_trace(
            "graph_build",
            "started",
            job_id=job_id,
            project_id=project_id,
            corpus_version_id=corpus_version_id,
            require_review=require_review,
        )
        self.content.set_workflow_status(job_id=job_id, status="running")
        try:
            chunks = self.content.corpus_chunks(project_id=project_id, corpus_version_id=corpus_version_id)
            vector_enabled = getattr(self, "vector_enabled", False)
            if vector_enabled:
                vector_store = getattr(self, "vector_store", None) or ResearchVectorStore(
                    database_url=self.content.database_url,
                )
                await vector_store.index_corpus_chunks(
                    project_id=project_id,
                    corpus_version_id=corpus_version_id,
                    chunks=chunks,
                )
            graph = self.graphs.create_version(
                project_id=project_id,
                corpus_version_id=corpus_version_id,
                actor_id=actor_id,
                job_id=job_id,
                extraction_schema_version=extraction_schema_version,
            )
            already_extracted = self.graphs.extracted_chunk_ids(project_id=project_id)
            # G3.1b: deterministic PAPER—CITES→PAPER edges from citation-graph
            # snowballing. Provider metadata is the evidence; each edge carries
            # its own provenance and never claims a text quote.
            cites_written = 0
            for pair in (citation_pairs or [])[:200]:
                try:
                    result_edge = self.graphs.add_citation_edge(
                        graph_version_id=graph["graph_version_id"],
                        project_id=project_id,
                        corpus_version_id=corpus_version_id,
                        source_paper_id=str(pair.get("source_paper_id") or ""),
                        target_paper_id=str(pair.get("target_paper_id") or ""),
                        extraction_job_id=job_id,
                    )
                    if result_edge:
                        cites_written += 1
                except Exception as exc:
                    logger.warning(
                        "graph_build cites_edge_failed source=%s target=%s error=%s",
                        pair.get("source_paper_id"),
                        pair.get("target_paper_id"),
                        exc,
                    )
            if cites_written:
                logger.info("graph_build cites_edges=%s job=%s", cites_written, job_id)
            relinked_chunks = 0
            group_ids_by_key: dict[str, str] = {}
            group_task_ids: dict[str, str | None] = {}
            group_ids_to_validate: set[str] = set()
            group_entity_ids: dict[str, set[str]] = {}
            # An autonomous parent publishes without a human gate: the action
            # approval and the critic already played the human role upstream.
            review_required = require_review and not publish_autonomously
            review_threshold = getattr(
                self,
                "review_confidence_threshold",
                get_settings().research_graph_review_confidence_threshold,
            )
            # A graph build is dominated by two LLM stages — one extraction per chunk
            # and one verification per extracted relation. Both are run concurrently
            # while every database write stays on this single sequential path, so
            # entity resolution and experiment-group bookkeeping keep their ordering
            # and cannot interleave.
            pending: list[tuple[int, dict[str, Any], str]] = []
            chunk_attrition: dict[str, int] = {}
            logger.info("graph_build_start job=%s chunks=%s", job_id, len(chunks))
            for chunk_index, chunk in enumerate(chunks):
                if chunk.get("publication_status") == "retracted" or chunk.get("evidence_quality") == "blocked":
                    chunk_attrition["retracted_or_blocked"] = chunk_attrition.get("retracted_or_blocked", 0) + 1
                    continue
                section_name = str(chunk.get("section_name") or "unknown")
                if self._is_references_section(section_name):
                    chunk_attrition["references_section"] = chunk_attrition.get("references_section", 0) + 1
                    continue
                if chunk["chunk_id"] in already_extracted:
                    self.graphs.relink_chunk_edges(
                        graph_version_id=graph["graph_version_id"],
                        project_id=project_id,
                        chunk_id=chunk["chunk_id"],
                        corpus_version_id=corpus_version_id,
                    )
                    relinked_chunks += 1
                    chunk_attrition["already_extracted"] = chunk_attrition.get("already_extracted", 0) + 1
                    continue
                pending.append((chunk_index, chunk, section_name))
            extracted_new = len(pending)
            logger.info("graph_build_progress job=%s pending=%s attrition=%s", job_id, extracted_new, chunk_attrition)

            concurrency = getattr(self, "llm_concurrency", get_settings().research_graph_llm_concurrency)
            llm_pool = getattr(self, "llm_pool", None)
            if (
                llm_pool is None
                and isinstance(self.extractor, ScientificExtractor)
                and isinstance(self.verifier, LLMAssertionVerifier)
            ):
                llm_pool = get_graphrag_lease_pool(limit=concurrency)
            if llm_pool is not None:
                concurrency = min(concurrency, llm_pool.size)
            limiter = asyncio.Semaphore(concurrency)

            async def _run_llm(operation):
                if llm_pool is None:
                    return await operation(None)
                last_error: Exception | None = None
                used_key_ids: set[str] = set()
                for _ in range(llm_pool.size):
                    async with llm_pool.lease(excluded_key_ids=used_key_ids) as candidate:
                        used_key_ids.add(candidate_key_id(candidate))
                        try:
                            return await operation(candidate)
                        except Exception as exc:
                            note_error_endpoint(exc, candidate.endpoint)
                            record_endpoint_error(candidate.endpoint, exc)
                            # A malformed structured response consumed this
                            # key's one permitted HTTP request too. Rotate to
                            # another lease instead of silently retrying it.
                            if not (is_retryable_endpoint_error(exc) or isinstance(exc, StructuredOutputError)):
                                raise
                            last_error = exc
                raise last_error  # type: ignore[misc]

            async def _extract_chunk(chunk_index: int, chunk: dict[str, Any], section_name: str):
                async with limiter:

                    async def _call(candidate):
                        kwargs = {
                            "chunk_id": chunk["chunk_id"],
                            "title": chunk["title"],
                            "chunk_text": chunk["chunk_text"],
                            "section_name": section_name,
                            "previous_context": self._nearby_context(chunks, chunk_index, direction=-1),
                            "next_context": self._nearby_context(chunks, chunk_index, direction=1),
                        }
                        if isinstance(self.extractor, ScientificExtractor):
                            kwargs["job_id"] = job_id
                        if candidate is not None:
                            kwargs["llm_candidate"] = candidate
                        return await self.extractor.extract(**kwargs)

                    return await _run_llm(_call)

            extraction_results = await asyncio.gather(
                *(_extract_chunk(index, chunk, section) for index, chunk, section in pending),
                return_exceptions=True,
            )

            # One chunk's extraction call can fail on its own (a single slow
            # response past the client timeout, an unparseable draft after all
            # retries) without the rest of the batch owing anything to it —
            # gather() without return_exceptions=True treated that one failure
            # as fatal for every other chunk already in flight or about to
            # finish, discarding real, already-computed work. Same "drop the
            # one bad item, keep the lot" rule already applied to references
            # and already-extracted chunks above.
            surviving: list[tuple[int, dict[str, Any], str]] = []
            extractions: list[Any] = []
            for item, result in zip(pending, extraction_results, strict=True):
                if isinstance(result, BaseException):
                    chunk_attrition["extraction_failed"] = chunk_attrition.get("extraction_failed", 0) + 1
                    logger.warning(
                        "graph_build job=%s chunk=%s endpoint=%s extraction failed: %s: %s",
                        job_id,
                        item[1]["chunk_id"],
                        error_endpoint_label(result),
                        type(result).__name__,
                        result,
                    )
                    continue
                surviving.append(item)
                extractions.append(result)
            pending = surviving

            # Resolve entities sequentially: these are database writes, and their
            # order decides which mention wins a canonical name.
            prepared: list[dict[str, Any]] = []
            for (_, chunk, section_name), extraction in zip(pending, extractions, strict=True):
                paper_entity = self.graphs.resolve_paper_entity(paper_id=chunk["paper_id"])
                resolved = {
                    mention.mention_id: self.graphs.resolve_entity(
                        project_id=project_id,
                        entity_type=mention.entity_type,
                        canonical_name=mention.canonical_name_suggestion,
                        properties=mention.properties,
                    )
                    for mention in extraction.mentions
                }
                for relation in extraction.relations:
                    if relation.chunk_id != chunk["chunk_id"]:
                        raise ValueError("Extracted relation references a different chunk")
                prepared.append(
                    {
                        "chunk": chunk,
                        "section_name": section_name,
                        "extraction": extraction,
                        "paper_entity": paper_entity,
                        "resolved": resolved,
                    }
                )

            async def _verify_relation(item: dict[str, Any], relation: Any):
                chunk, resolved = item["chunk"], item["resolved"]
                source = (
                    item["paper_entity"] if relation.source_ref == "CURRENT_PAPER" else resolved[relation.source_ref]
                )
                source_name = chunk["title"] if relation.source_ref == "CURRENT_PAPER" else source["canonical_name"]
                async with limiter:

                    async def _call(candidate):
                        kwargs = {
                            "paper_title": chunk["title"],
                            "section_name": item["section_name"],
                            "source_name": source_name,
                            "target_name": resolved[relation.target_mention_id]["canonical_name"],
                            "relation": relation,
                        }
                        if isinstance(self.verifier, LLMAssertionVerifier):
                            kwargs["job_id"] = job_id
                        if candidate is not None:
                            kwargs["llm_candidate"] = candidate
                        return await self.verifier.verify(**kwargs)

                    return await _run_llm(_call)

            # Key the results explicitly instead of relying on two loops walking the
            # same order; a mis-paired verdict would silently attach the wrong
            # decision to an assertion.
            verify_keys = [
                (chunk_position, relation_position)
                for chunk_position, item in enumerate(prepared)
                for relation_position, _ in enumerate(item["extraction"].relations)
            ]
            verify_results = await asyncio.gather(
                *(
                    _verify_relation(
                        prepared[chunk_position], prepared[chunk_position]["extraction"].relations[relation_position]
                    )
                    for chunk_position, relation_position in verify_keys
                ),
                return_exceptions=True,
            )

            # Same "one bad item doesn't cost the rest" rule as extraction above:
            # a relation whose verification call itself fails (not rejected on
            # the merits — the call never came back) is dropped like a rejected
            # one, not treated as fatal for every other relation in the batch.
            verifications: dict[tuple[int, int], Any] = {}
            for key, outcome in zip(verify_keys, verify_results, strict=True):
                if isinstance(outcome, BaseException):
                    chunk_position, relation_position = key
                    logger.warning(
                        "graph_build job=%s chunk=%s relation=%s endpoint=%s verification failed: %s: %s",
                        job_id,
                        prepared[chunk_position]["chunk"]["chunk_id"],
                        relation_position,
                        error_endpoint_label(outcome),
                        type(outcome).__name__,
                        outcome,
                    )
                    continue
                verifications[key] = outcome

            relation_attrition: dict[str, int] = {}
            relations_proposed = sum(len(item["extraction"].relations) for item in prepared)
            edges_written = 0
            mistyped_task_claims = 0
            for chunk_position, item in enumerate(prepared):
                chunk = item["chunk"]
                section_name = item["section_name"]
                extraction = item["extraction"]
                paper_entity = item["paper_entity"]
                resolved = item["resolved"]
                group_definitions = {
                    definition.experiment_local_id: definition for definition in extraction.experiment_groups
                }
                surviving_local_group_ids: set[str] = set()
                for relation_position, relation in enumerate(extraction.relations):
                    source = paper_entity if relation.source_ref == "CURRENT_PAPER" else resolved[relation.source_ref]
                    target = resolved[relation.target_mention_id]
                    verification = verifications.get((chunk_position, relation_position))
                    if verification is None:
                        relation_attrition["verification_failed"] = relation_attrition.get("verification_failed", 0) + 1
                        continue
                    if verification.decision == "rejected":
                        relation_attrition["verifier_rejected"] = relation_attrition.get("verifier_rejected", 0) + 1
                        continue
                    scope = self._section_scope(section_name, relation.assertion_scope)
                    if verification.decision == "uncertain":
                        scope = "uncertain"
                    start = chunk["chunk_text"].find(relation.quote)
                    if start < 0:
                        raise ValueError("Extracted quote is not present in the source chunk")
                    discovery_eligible = (
                        verification.decision == "approved"
                        and scope in {"author_study", "baseline_evaluation"}
                        and relation.experiment_local_id is not None
                    )
                    if not publish_autonomously and (
                        relation.confidence < review_threshold
                        or section_name.casefold() == "unknown"
                        or (discovery_eligible and chunk.get("content_scope") == "abstract")
                    ):
                        review_required = True
                    edge = self.graphs.add_validated_edge(
                        graph_version_id=graph["graph_version_id"],
                        project_id=project_id,
                        source_entity_id=source["entity_id"],
                        relation_type=relation.relation_type,
                        target_entity_id=target["entity_id"],
                        extraction_job_id=job_id,
                        confidence=relation.confidence,
                        corpus_version_id=corpus_version_id,
                        paper_id=chunk["paper_id"],
                        content_id=chunk["content_id"],
                        chunk_id=chunk["chunk_id"],
                        quote=relation.quote,
                        quote_char_start=start,
                        quote_char_end=start + len(relation.quote),
                        assertion_scope=scope,
                        relation_role=relation.relation_role,
                        dataset_role=relation.dataset_role,
                        polarity=relation.polarity,
                        observed_attributes=relation.observed_attributes.model_dump(
                            exclude_none=True,
                            exclude_defaults=True,
                        ),
                        discovery_eligible=discovery_eligible,
                    )
                    edges_written += 1
                    if relation.experiment_local_id is not None:
                        local_id = relation.experiment_local_id
                        surviving_local_group_ids.add(local_id)
                        definition = group_definitions[local_id]
                        task_entity = (
                            resolved.get(definition.task_mention_id) if definition.task_mention_id is not None else None
                        )
                        # The extractor sometimes points task_mention_id at a mention
                        # it typed as METHOD or DATASET. create_experiment_group
                        # rejects a non-TASK task, and that ValueError aborted the
                        # whole build — one mistyped claim should cost its own task
                        # link and nothing else, like every other attrition here.
                        if task_entity is not None and task_entity.get("entity_type") != "TASK":
                            logger.warning(
                                "graph_build job=%s chunk=%s dropped experiment task claim: %s is %s, not TASK",
                                job_id,
                                chunk["chunk_id"],
                                task_entity.get("canonical_name"),
                                task_entity.get("entity_type"),
                            )
                            mistyped_task_claims += 1
                            task_entity = None
                        task_id = task_entity["entity_id"] if task_entity is not None else None
                        group_key = self._group_key(
                            paper_id=chunk["paper_id"],
                            chunk_id=chunk["chunk_id"],
                            experiment_local_id=local_id,
                            label=definition.label,
                            setup=definition.setup,
                        )
                        group_id = group_ids_by_key.get(group_key)
                        if (
                            group_id is not None
                            and task_id is not None
                            and group_task_ids[group_id] not in {None, task_id}
                        ):
                            group_key = f"{group_key}:task={task_id}"
                            group_id = group_ids_by_key.get(group_key)
                        if group_id is None:
                            created = self.graphs.create_experiment_group(
                                project_id=project_id,
                                paper_id=chunk["paper_id"],
                                corpus_version_id=corpus_version_id,
                                label=definition.label,
                                section_name=section_name,
                                task_entity_id=task_id,
                                setup=definition.setup,
                                source_confidence=definition.confidence,
                                extraction_job_id=job_id,
                            )
                            group_id = created["experiment_group_id"]
                            group_ids_by_key[group_key] = group_id
                            group_task_ids[group_id] = task_id
                        elif task_id is not None and group_task_ids[group_id] is None:
                            self.graphs.set_experiment_group_task(
                                project_id=project_id,
                                experiment_group_id=group_id,
                                task_entity_id=task_id,
                            )
                            group_task_ids[group_id] = task_id
                        self.graphs.link_experiment_assertion(
                            project_id=project_id,
                            experiment_group_id=group_id,
                            edge_assertion_id=edge["edge_assertion_id"],
                            member_role=relation.relation_role,
                        )
                        group_ids_to_validate.add(group_id)
                        group_entity_ids.setdefault(group_id, set()).update({source["entity_id"], target["entity_id"]})
                unsatisfied_groups = sorted(set(group_definitions) - surviving_local_group_ids)
                if unsatisfied_groups:
                    logger.warning(
                        "Experiment group definitions had no assertion survived validation: "
                        "paper_id=%s chunk_id=%s groups=%s",
                        chunk["paper_id"],
                        chunk["chunk_id"],
                        ",".join(unsatisfied_groups),
                    )
            logger.info(
                "graph_build_end job=%s chunks=%s relinked=%s extracted_new=%s edges=%s attrition=%s",
                job_id,
                len(chunks),
                relinked_chunks,
                extracted_new,
                edges_written,
                chunk_attrition,
            )
            groups_repaired = 0
            for group_id in group_ids_to_validate:
                task_id = group_task_ids.get(group_id)
                if task_id is not None and task_id not in group_entity_ids.get(group_id, set()):
                    # The assertion that tied this group to its task did not survive
                    # verification. Publish the group without the unsupported task
                    # rather than failing every other chunk in the build.
                    logger.warning(
                        "graph_build job=%s group=%s dropped task=%s with no surviving assertion",
                        job_id,
                        group_id,
                        task_id,
                    )
                    self.graphs.clear_experiment_group_task(
                        project_id=project_id,
                        experiment_group_id=group_id,
                    )
                    groups_repaired += 1
                self.graphs.validate_experiment_group(project_id=project_id, experiment_group_id=group_id)

            ledger = PipelineLedger(job_id)
            ledger.record(
                "graph_build_chunks",
                received=len(chunks),
                emitted=len(prepared),
                dropped=chunk_attrition,
                relinked=relinked_chunks,
            )
            ledger.record(
                "graph_build_relations",
                received=relations_proposed,
                emitted=edges_written,
                dropped=relation_attrition,
            )
            ledger.record(
                "graph_build_groups",
                received=len(group_ids_to_validate),
                emitted=len(group_ids_to_validate),
                task_claims_dropped=groups_repaired + mistyped_task_claims,
                mistyped_task_claims=mistyped_task_claims,
            )
            self.content.set_workflow_progress(job_id=job_id, progress={"ledger": ledger.as_list()})
            if review_required:
                reviewing = self.graphs.mark_reviewing(
                    project_id=project_id, graph_version_id=graph["graph_version_id"]
                )
                self.content.set_workflow_status(
                    job_id=job_id,
                    status="hitl_waiting",
                    result_resource_type="graph_version",
                    result_resource_id=reviewing["graph_version_id"],
                )
                log_trace(
                    "graph_build",
                    "completed",
                    status="hitl_waiting",
                    latency_ms=(time.monotonic() - started_at) * 1000,
                    job_id=job_id,
                    graph_version_id=reviewing["graph_version_id"],
                    chunks_received=len(chunks),
                    chunks_extracted=len(prepared),
                    edges_written=edges_written,
                    extraction_failed=chunk_attrition.get("extraction_failed", 0),
                    verification_failed=relation_attrition.get("verification_failed", 0),
                )
                return {"job_id": job_id, **reviewing}
            published = self.graphs.publish(project_id=project_id, graph_version_id=graph["graph_version_id"])
            self.content.set_workflow_status(
                job_id=job_id,
                status="completed",
                result_resource_type="graph_version",
                result_resource_id=published["graph_version_id"],
            )
            log_trace(
                "graph_build",
                "completed",
                latency_ms=(time.monotonic() - started_at) * 1000,
                job_id=job_id,
                graph_version_id=published["graph_version_id"],
                chunks_received=len(chunks),
                chunks_extracted=len(prepared),
                edges_written=edges_written,
                extraction_failed=chunk_attrition.get("extraction_failed", 0),
                verification_failed=relation_attrition.get("verification_failed", 0),
            )
            return {"job_id": job_id, **published}
        except Exception as exc:
            self.content.fail_or_requeue_workflow(job_id=job_id, error_code=type(exc).__name__, error_detail=str(exc))
            log_trace(
                "graph_build",
                "failed",
                status="error",
                latency_ms=(time.monotonic() - started_at) * 1000,
                level=logging.ERROR,
                job_id=job_id,
                error_type=type(exc).__name__,
            )
            raise

    @staticmethod
    def _is_references_section(section_name: str) -> bool:
        normalized = " ".join(section_name.casefold().split())
        return normalized.startswith("references") or normalized.startswith("bibliography")

    @staticmethod
    def _section_scope(section_name: str, requested_scope: str) -> str:
        normalized = " ".join(section_name.casefold().split())
        if any(marker in normalized for marker in _RELATED_WORK_SECTION_MARKERS):
            return "related_work"
        if normalized == "background":
            return "background"
        if normalized in {"", "unknown"}:
            return "uncertain"
        return requested_scope

    @staticmethod
    def _nearby_context(chunks: list[dict[str, Any]], index: int, *, direction: int) -> str:
        neighbor_index = index + direction
        if neighbor_index < 0 or neighbor_index >= len(chunks):
            return ""
        neighbor = chunks[neighbor_index]
        if neighbor.get("paper_id") != chunks[index].get("paper_id"):
            return ""
        text = str(neighbor.get("chunk_text") or "")
        return text[-1000:] if direction < 0 else text[:1000]

    @staticmethod
    def _group_key(
        *,
        paper_id: str,
        chunk_id: str,
        experiment_local_id: str,
        label: str | None,
        setup: dict[str, Any],
    ) -> str:
        normalized_label = " ".join((label or "").casefold().split())
        if not normalized_label:
            return f"{paper_id}:{chunk_id}:{experiment_local_id}"
        return canonical_json(
            {
                "paper_id": paper_id,
                "label": normalized_label,
                "setup": setup,
            }
        )

    def review(
        self,
        *,
        project_id: str,
        job_id: str,
        approve: bool,
    ) -> dict[str, Any]:
        job = self.content.workflow_job(project_id=project_id, job_id=job_id)
        if job is None or job["job_type"] != "graph_build" or job["status"] != "hitl_waiting":
            raise ValueError("Graph build is not awaiting review")
        graph_version_id = job.get("result_resource_id")
        if not graph_version_id:
            raise ValueError("Graph build has no reviewable graph version")
        if not approve:
            result = self.graphs.reject_review(project_id=project_id, graph_version_id=graph_version_id)
            self.content.set_workflow_status(job_id=job_id, status="cancelled")
            return {"job_id": job_id, **result}
        published = self.graphs.publish(project_id=project_id, graph_version_id=graph_version_id)
        self.content.set_workflow_status(
            job_id=job_id,
            status="completed",
            result_resource_type="graph_version",
            result_resource_id=published["graph_version_id"],
        )
        return {"job_id": job_id, **published}
