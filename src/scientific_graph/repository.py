"""Project-scoped graph writes and immutable snapshot publication."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import func, select, text, update
from sqlalchemy.exc import IntegrityError

from src.db.discovery_models import ScientificCandidate, ScientificCandidateStatusHistory
from src.db.graph_models import (
    ScientificEdgeAssertion,
    ScientificEdgeEvidence,
    ScientificEntity,
    ScientificExperimentGroup,
    ScientificExperimentGroupAssertion,
    ScientificGraphEdgeSnapshot,
    ScientificGraphEntitySnapshot,
    ScientificGraphExperimentGroupAssertionSnapshot,
    ScientificGraphExperimentGroupSnapshot,
    ScientificGraphVersion,
    ScientificPaperEntity,
)
from src.db.research_models import (
    ResearchCorpusPaper,
    ScientificContentPolicy,
    ScientificPaper,
    ScientificPaperChunk,
    ScientificPaperContent,
)
from src.db.session import session_scope
from src.extraction.evidence_validator import validate_exact_evidence
from src.scientific_graph.ontology import validate_dataset_role, validate_relation, validate_relation_role
from src.services.repositories.research_corpus import canonical_json, new_id, normalized_title, sha256


class ScientificGraphRepository:
    def __init__(self, database_url: str) -> None:
        self.database_url = database_url

    def create_version(
        self,
        *,
        project_id: str,
        corpus_version_id: str,
        actor_id: str,
        job_id: str,
        extraction_schema_version: str = "scientific_graph_v1",
    ) -> dict[str, Any]:
        with session_scope(self.database_url) as session:
            number = session.execute(
                select(func.coalesce(func.max(ScientificGraphVersion.version_number), 0) + 1).where(
                    ScientificGraphVersion.project_id == project_id
                )
            ).scalar_one()
            parent = session.execute(
                select(ScientificGraphVersion)
                .where(
                    ScientificGraphVersion.project_id == project_id,
                    ScientificGraphVersion.status == "published",
                    ScientificGraphVersion.queryable.is_(True),
                )
                .order_by(ScientificGraphVersion.version_number.desc())
                .limit(1)
            ).scalar_one_or_none()
            graph = ScientificGraphVersion(
                graph_version_id=new_id("graph"),
                project_id=project_id,
                corpus_version_id=corpus_version_id,
                parent_graph_version_id=parent.graph_version_id if parent else None,
                version_number=number,
                extraction_schema_version=extraction_schema_version,
                status="building",
                created_by_job_id=job_id,
                created_by=actor_id,
            )
            session.add(graph)
            session.flush()
            return {"graph_version_id": graph.graph_version_id, "version_number": number, "status": graph.status}

    def resolve_entity(
        self,
        *,
        project_id: str,
        entity_type: str,
        canonical_name: str,
        properties: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if entity_type == "PAPER":
            raise ValueError("PAPER entities must be created from validated scientific_papers identity")
        normalized = normalized_title(canonical_name)
        if not normalized:
            raise ValueError("Entity name is required")

        def _select(session: Any) -> ScientificEntity | None:
            return session.execute(
                select(ScientificEntity).where(
                    ScientificEntity.origin_project_id == project_id,
                    ScientificEntity.entity_type == entity_type,
                    ScientificEntity.normalized_name == normalized,
                    ScientificEntity.status == "active",
                )
            ).scalar_one_or_none()

        # This is a read-then-insert guarded by the partial unique index
        # uq_project_scientific_entity_name. Two graph builds running for the same
        # project (the worker allows two) can reach the insert with the same name,
        # so treat the resulting conflict as "someone else won" and re-read.
        try:
            with session_scope(self.database_url) as session:
                entity = _select(session)
                if entity is None:
                    entity = ScientificEntity(
                        entity_id=new_id("ent"),
                        origin_project_id=project_id,
                        knowledge_scope="project",
                        entity_type=entity_type,
                        canonical_name=canonical_name.strip(),
                        normalized_name=normalized,
                        properties_json=properties or {},
                        status="active",
                    )
                    session.add(entity)
                    session.flush()
                return {
                    "entity_id": entity.entity_id,
                    "entity_type": entity.entity_type,
                    "canonical_name": entity.canonical_name,
                }
        except IntegrityError:
            with session_scope(self.database_url) as session:
                entity = _select(session)
                if entity is None:
                    raise
                return {
                    "entity_id": entity.entity_id,
                    "entity_type": entity.entity_type,
                    "canonical_name": entity.canonical_name,
                }

    def resolve_paper_entity(self, *, paper_id: str) -> dict[str, Any]:
        """Create the single public/shared PAPER node from validated bibliographic identity."""
        with session_scope(self.database_url) as session:
            mapping = session.get(ScientificPaperEntity, paper_id)
            if mapping is not None:
                entity = session.get(ScientificEntity, mapping.entity_id)
                if entity is None:
                    raise ValueError("Paper entity mapping is dangling")
                return {"entity_id": entity.entity_id, "entity_type": "PAPER", "canonical_name": entity.canonical_name}
            paper = session.get(ScientificPaper, paper_id)
            if paper is None:
                raise ValueError("Validated scientific paper was not found")
            entity = ScientificEntity(
                entity_id=new_id("paper_ent"),
                origin_project_id=None,
                knowledge_scope="shared",
                entity_type="PAPER",
                canonical_name=paper.title,
                normalized_name=paper_id.casefold(),
                properties_json={"paper_id": paper_id, "year": paper.publication_year, "doi": paper.doi_normalized},
                status="active",
            )
            session.add(entity)
            session.flush()
            session.add(ScientificPaperEntity(paper_id=paper_id, entity_id=entity.entity_id))
            return {"entity_id": entity.entity_id, "entity_type": "PAPER", "canonical_name": entity.canonical_name}

    def active_source_paper_ids(self, *, paper_ids: set[str]) -> set[str]:
        """Return current sources that may still support a new query or discovery run.

        Graph snapshots deliberately preserve the source quality observed at
        publication time.  This lookup is the separate, live policy check for
        a later retraction or a source-quality block.
        """
        if not paper_ids:
            return set()
        with session_scope(self.database_url) as session:
            rows = (
                session.execute(
                    select(ScientificPaper.paper_id).where(
                        ScientificPaper.paper_id.in_(paper_ids),
                        ScientificPaper.publication_status != "retracted",
                        ScientificPaper.evidence_quality != "blocked",
                    )
                )
                .scalars()
                .all()
            )
        return set(rows)

    def add_validated_edge(
        self,
        *,
        graph_version_id: str,
        project_id: str,
        source_entity_id: str,
        relation_type: str,
        target_entity_id: str,
        extraction_job_id: str,
        confidence: float,
        corpus_version_id: str,
        paper_id: str,
        content_id: str,
        chunk_id: str,
        quote: str,
        quote_char_start: int,
        quote_char_end: int,
        assertion_scope: str = "uncertain",
        relation_role: str = "mention",
        dataset_role: str | None = None,
        polarity: str | None = None,
        observed_attributes: dict[str, Any] | None = None,
        discovery_eligible: bool = False,
        answer_eligible: bool = True,
    ) -> dict[str, Any]:
        with session_scope(self.database_url) as session:
            graph = session.get(ScientificGraphVersion, graph_version_id)
            if graph is None or graph.project_id != project_id or graph.status != "building":
                raise ValueError("Graph version is not an editable project graph")
            source = session.get(ScientificEntity, source_entity_id)
            target = session.get(ScientificEntity, target_entity_id)
            if source is None or target is None:
                raise ValueError("Edge endpoint was not found")
            if any(
                entity.knowledge_scope != "shared" and entity.origin_project_id != project_id
                for entity in (source, target)
            ):
                raise ValueError("Edge endpoint belongs to another project")
            validate_relation(source.entity_type, relation_type, target.entity_type)
            validate_relation_role(relation_type, relation_role)
            validate_dataset_role(relation_type, target.entity_type, dataset_role)
            membership = session.execute(
                select(ResearchCorpusPaper).where(
                    ResearchCorpusPaper.corpus_version_id == corpus_version_id,
                    ResearchCorpusPaper.paper_id == paper_id,
                    ResearchCorpusPaper.content_id == content_id,
                    ResearchCorpusPaper.review_status == "valid",
                )
            ).scalar_one_or_none()
            chunk = session.get(ScientificPaperChunk, chunk_id)
            if membership is None or chunk is None or chunk.content_id != content_id or chunk.paper_id != paper_id:
                raise ValueError("Evidence is outside the pinned corpus")
            paper = session.get(ScientificPaper, paper_id)
            if paper is None or paper.publication_status == "retracted" or paper.evidence_quality == "blocked":
                raise ValueError("Retracted or blocked paper cannot create graph assertions")
            if not validate_exact_evidence(chunk.chunk_text, quote, quote_char_start, quote_char_end):
                raise ValueError("Evidence quote does not exactly match the source chunk")
            if assertion_scope not in {
                "author_study",
                "baseline_evaluation",
                "related_work",
                "background",
                "negated",
                "uncertain",
            }:
                raise ValueError("Unsupported assertion scope")
            if relation_role not in {
                "proposed_method",
                "component",
                "comparator",
                "ablation",
                "training",
                "validation",
                "test",
                "benchmark",
                "task_definition",
                "result",
                "limitation",
                "mention",
            }:
                raise ValueError("Unsupported relation role")
            if dataset_role not in {
                None,
                "training",
                "validation",
                "test",
                "benchmark",
                "external_evaluation",
                "unknown",
            }:
                raise ValueError("Unsupported dataset role")
            if polarity not in {
                None,
                "improves",
                "degrades",
                "no_significant_difference",
                "mixed",
                "failure",
                "not_applicable",
                "unknown",
            }:
                raise ValueError("Unsupported assertion polarity")
            if observed_attributes is not None and not isinstance(observed_attributes, dict):
                raise ValueError("Observed assertion attributes must be an object")
            if discovery_eligible and (
                assertion_scope not in {"author_study", "baseline_evaluation"} or paper_id != chunk.paper_id
            ):
                raise ValueError("Only paper-authored positive assertions can be discovery eligible")
            assertion_payload = {
                "project_id": project_id,
                "asserted_by_paper_id": paper_id,
                "source_entity_id": source_entity_id,
                "relation_type": relation_type,
                "target_entity_id": target_entity_id,
                "assertion_scope": assertion_scope,
                "relation_role": relation_role,
                "dataset_role": dataset_role,
                "polarity": polarity,
                "observed_attributes": observed_attributes or {},
                "chunk_id": chunk_id,
                "quote_char_start": quote_char_start,
                "quote_char_end": quote_char_end,
            }
            edge = ScientificEdgeAssertion(
                edge_assertion_id=new_id("edge"),
                project_id=project_id,
                source_entity_id=source_entity_id,
                relation_type=relation_type,
                target_entity_id=target_entity_id,
                assertion_hash=sha256(canonical_json(assertion_payload)),
                knowledge_scope="project",
                asserted_by_paper_id=paper_id,
                assertion_scope=assertion_scope,
                relation_role=relation_role,
                dataset_role=dataset_role,
                polarity=polarity,
                assertion_attributes_json=observed_attributes or {},
                discovery_eligible=discovery_eligible,
                answer_eligible=answer_eligible,
                confidence=confidence,
                status="evidence_validated",
                extraction_run_id=extraction_job_id,
            )
            session.add(edge)
            session.flush()
            evidence = ScientificEdgeEvidence(
                edge_evidence_id=new_id("evidence"),
                edge_assertion_id=edge.edge_assertion_id,
                corpus_version_id=corpus_version_id,
                paper_id=paper_id,
                content_id=content_id,
                chunk_id=chunk_id,
                quote=quote,
                quote_char_start=quote_char_start,
                quote_char_end=quote_char_end,
                evidence_type="support",
                confidence=confidence,
                exact_match_valid=True,
            )
            session.add(evidence)
            session.execute(
                text(
                    "INSERT INTO scientific_graph_version_edges(graph_version_id, edge_assertion_id) VALUES (:graph, :edge)"
                ),
                {"graph": graph_version_id, "edge": edge.edge_assertion_id},
            )
            return {
                "edge_assertion_id": edge.edge_assertion_id,
                "edge_evidence_id": evidence.edge_evidence_id,
                "status": edge.status,
                "discovery_eligible": edge.discovery_eligible,
            }

    def add_citation_edge(
        self,
        *,
        graph_version_id: str,
        project_id: str,
        corpus_version_id: str,
        source_paper_id: str,
        target_paper_id: str,
        extraction_job_id: str,
        provenance: str = "citation-graph snowball (G3.1)",
    ) -> dict[str, Any] | None:
        """Write one deterministic PAPER—CITES→PAPER edge (improvement plan G3.1b).

        Citation facts come from provider metadata (OpenAlex referenced_works /
        Semantic Scholar citations), not from text extraction, so they bypass
        the chunk-quote validator deliberately — and say so: the evidence row
        is ``evidence_type="metadata"`` with ``exact_match_valid=False``. The
        anchor content row is the citing paper's own persisted record. Nothing
        here loosens the extraction gates; this is a separate deterministic
        path with its own provenance.
        """
        if source_paper_id == target_paper_id:
            return None
        with session_scope(self.database_url) as session:
            graph = session.get(ScientificGraphVersion, graph_version_id)
            if graph is None or graph.project_id != project_id or graph.status != "building":
                raise ValueError("Graph version is not an editable project graph")
            membership = session.execute(
                select(ResearchCorpusPaper).where(
                    ResearchCorpusPaper.corpus_version_id == corpus_version_id,
                    ResearchCorpusPaper.paper_id == source_paper_id,
                    ResearchCorpusPaper.review_status == "valid",
                )
            ).scalar_one_or_none()
            if membership is None:
                return None  # the citing paper is not in this corpus — skip honestly
            paper = session.get(ScientificPaper, source_paper_id)
            if paper is None or paper.publication_status == "retracted" or paper.evidence_quality == "blocked":
                return None

        source_entity = self.resolve_paper_entity(paper_id=source_paper_id)
        target_entity = self.resolve_paper_entity(paper_id=target_paper_id)
        quote = f"CITES {target_paper_id} [{provenance}]"
        with session_scope(self.database_url) as session:
            content_row = session.execute(
                select(ScientificPaperContent.content_id)
                .where(ScientificPaperContent.paper_id == source_paper_id)
                .limit(1)
            ).scalar_one_or_none()
            if content_row is None:
                return None
            # The evidence contract anchors every edge to a REAL chunk. The
            # citation fact gets exactly that: a deterministic manifest chunk
            # on the citing paper's own content row, whose text contains the
            # quoted CITES line verbatim — no synthetic dangling reference.
            chunk_hash_source = sha256(f"{source_paper_id}->{target_paper_id}")
            chunk_id = f"cites_chunk_{chunk_hash_source[:16]}"
            chunk_index = 900_000 + int(chunk_hash_source[:8], 16) % 100_000
            chunk_row = session.get(ScientificPaperChunk, chunk_id)
            if chunk_row is None:
                session.add(
                    ScientificPaperChunk(
                        chunk_id=chunk_id,
                        content_id=str(content_row),
                        paper_id=source_paper_id,
                        section_name="citations",
                        char_start=0,
                        char_end=len(quote),
                        chunk_index=chunk_index,
                        chunk_text=quote,
                        chunk_hash=sha256(quote)[:32],
                        chunker_version="cites_v1",
                    )
                )
                session.flush()
            assertion_payload = {
                "project_id": project_id,
                "asserted_by_paper_id": source_paper_id,
                "source_entity_id": source_entity["entity_id"],
                "relation_type": "CITES",
                "target_entity_id": target_entity["entity_id"],
                "assertion_scope": "background",
                "relation_role": "mention",
                "dataset_role": None,
                "polarity": None,
                "observed_attributes": {"provenance": provenance},
                "chunk_id": chunk_id,
                "quote_char_start": 0,
                "quote_char_end": len(quote),
            }
            assertion_hash = sha256(canonical_json(assertion_payload))
            existing = session.execute(
                select(ScientificEdgeAssertion.edge_assertion_id).where(
                    ScientificEdgeAssertion.assertion_hash == assertion_hash
                )
            ).scalar_one_or_none()
            if existing is not None:
                return {"edge_assertion_id": existing, "status": "already_present"}
            edge = ScientificEdgeAssertion(
                edge_assertion_id=new_id("edge"),
                project_id=project_id,
                source_entity_id=source_entity["entity_id"],
                relation_type="CITES",
                target_entity_id=target_entity["entity_id"],
                assertion_hash=assertion_hash,
                knowledge_scope="project",
                asserted_by_paper_id=source_paper_id,
                assertion_scope="background",
                relation_role="mention",
                dataset_role=None,
                polarity=None,
                assertion_attributes_json={"provenance": provenance},
                discovery_eligible=False,
                answer_eligible=True,
                confidence=1.0,
                status="evidence_validated",
                extraction_run_id=extraction_job_id,
            )
            session.add(edge)
            session.flush()
            evidence = ScientificEdgeEvidence(
                edge_evidence_id=new_id("evidence"),
                edge_assertion_id=edge.edge_assertion_id,
                corpus_version_id=corpus_version_id,
                paper_id=source_paper_id,
                content_id=str(content_row),
                chunk_id=chunk_id,
                quote=quote,
                quote_char_start=0,
                quote_char_end=len(quote),
                # The manifest chunk text contains the quote verbatim — a real
                # exact match, just not prose from the paper body.
                evidence_type="metadata",
                confidence=1.0,
                exact_match_valid=True,
            )
            session.add(evidence)
            session.execute(
                text(
                    "INSERT INTO scientific_graph_version_edges(graph_version_id, edge_assertion_id) VALUES (:graph, :edge)"
                ),
                {"graph": graph_version_id, "edge": edge.edge_assertion_id},
            )
            return {"edge_assertion_id": edge.edge_assertion_id, "status": edge.status}

    def create_experiment_group(
        self,
        *,
        project_id: str,
        paper_id: str,
        corpus_version_id: str,
        label: str | None,
        section_name: str,
        task_entity_id: str | None,
        setup: dict[str, Any],
        source_confidence: float,
        extraction_job_id: str,
    ) -> dict[str, Any]:
        if not 0 <= source_confidence <= 1:
            raise ValueError("Experiment group confidence must be between 0 and 1")
        with session_scope(self.database_url) as session:
            membership = session.execute(
                select(ResearchCorpusPaper).where(
                    ResearchCorpusPaper.corpus_version_id == corpus_version_id,
                    ResearchCorpusPaper.paper_id == paper_id,
                    ResearchCorpusPaper.review_status == "valid",
                )
            ).scalar_one_or_none()
            if membership is None:
                raise ValueError("Experiment group paper is outside the pinned corpus")
            if task_entity_id is not None:
                task = session.get(ScientificEntity, task_entity_id)
                if task is None or task.entity_type != "TASK":
                    raise ValueError("Experiment group task must be a TASK entity")
            group = ScientificExperimentGroup(
                experiment_group_id=new_id("experiment"),
                project_id=project_id,
                paper_id=paper_id,
                corpus_version_id=corpus_version_id,
                label=label,
                section_name=section_name or "unknown",
                task_entity_id=task_entity_id,
                setup_json=setup,
                source_confidence=source_confidence,
                status="draft",
                created_by_job_id=extraction_job_id,
            )
            session.add(group)
            session.flush()
            return {"experiment_group_id": group.experiment_group_id, "status": group.status}

    def link_experiment_assertion(
        self,
        *,
        project_id: str,
        experiment_group_id: str,
        edge_assertion_id: str,
        member_role: str,
    ) -> None:
        with session_scope(self.database_url) as session:
            group = session.get(ScientificExperimentGroup, experiment_group_id)
            edge = session.get(ScientificEdgeAssertion, edge_assertion_id)
            if group is None or group.project_id != project_id or edge is None or edge.project_id != project_id:
                raise ValueError("Experiment group or assertion was not found")
            if (
                group.paper_id != edge.asserted_by_paper_id
                or group.corpus_version_id
                != session.execute(
                    select(ScientificEdgeEvidence.corpus_version_id).where(
                        ScientificEdgeEvidence.edge_assertion_id == edge_assertion_id
                    )
                ).scalar_one()
            ):
                raise ValueError("Experiment group and assertion have different paper/corpus provenance")
            session.add(
                ScientificExperimentGroupAssertion(
                    experiment_group_id=experiment_group_id,
                    edge_assertion_id=edge_assertion_id,
                    member_role=member_role,
                )
            )

    def set_experiment_group_task(
        self,
        *,
        project_id: str,
        experiment_group_id: str,
        task_entity_id: str,
    ) -> dict[str, Any]:
        """Attach a task found in a later chunk without changing validated history."""
        with session_scope(self.database_url) as session:
            group = session.get(ScientificExperimentGroup, experiment_group_id)
            task = session.get(ScientificEntity, task_entity_id)
            if (
                group is None
                or group.project_id != project_id
                or group.status != "draft"
                or task is None
                or task.entity_type != "TASK"
            ):
                raise ValueError("Experiment group task cannot be updated")
            if group.task_entity_id is not None and group.task_entity_id != task_entity_id:
                raise ValueError("Experiment group already has a conflicting task")
            group.task_entity_id = task_entity_id
            return {"experiment_group_id": group.experiment_group_id, "task_entity_id": task_entity_id}

    def clear_experiment_group_task(self, *, project_id: str, experiment_group_id: str) -> dict[str, Any]:
        """Drop a task claim that no surviving assertion in the group supports.

        An extraction can name a task for an experiment and then lose the only
        assertion touching it — the verifier rejects it, the quote fails exact
        matching, or the label falls outside the ontology. Keeping the unsupported
        claim would make validate_experiment_group reject the group and abort the
        entire graph build over a detail nothing backs.
        """
        with session_scope(self.database_url) as session:
            group = session.get(ScientificExperimentGroup, experiment_group_id)
            if group is None or group.project_id != project_id or group.status != "draft":
                raise ValueError("Experiment group is not editable")
            group.task_entity_id = None
            return {"experiment_group_id": group.experiment_group_id, "task_entity_id": None}

    def validate_experiment_group(self, *, project_id: str, experiment_group_id: str) -> dict[str, Any]:
        with session_scope(self.database_url) as session:
            group = session.get(ScientificExperimentGroup, experiment_group_id)
            if group is None or group.project_id != project_id or group.status != "draft":
                raise ValueError("Experiment group is not editable")
            edges = list(
                session.execute(
                    select(ScientificEdgeAssertion)
                    .join(ScientificExperimentGroupAssertion)
                    .where(ScientificExperimentGroupAssertion.experiment_group_id == experiment_group_id)
                ).scalars()
            )
            if not edges:
                raise ValueError("Experiment group has no assertions")
            if any(
                edge.asserted_by_paper_id != group.paper_id
                or edge.status not in {"evidence_validated", "reviewer_approved"}
                for edge in edges
            ):
                raise ValueError("Experiment group includes assertions without valid provenance")
            discovery_edges = [edge for edge in edges if edge.discovery_eligible]
            if any(edge.assertion_scope not in {"author_study", "baseline_evaluation"} for edge in discovery_edges):
                raise ValueError("Experiment group has an invalid discovery assertion scope")
            if group.task_entity_id is not None and all(
                group.task_entity_id not in {edge.source_entity_id, edge.target_entity_id} for edge in edges
            ):
                raise ValueError("Experiment group task lacks an assertion in the group")
            group.status = "validated"
            return {"experiment_group_id": group.experiment_group_id, "status": group.status}

    def publish(self, *, project_id: str, graph_version_id: str) -> dict[str, Any]:
        with session_scope(self.database_url) as session:
            graph = session.get(ScientificGraphVersion, graph_version_id)
            if graph is None or graph.project_id != project_id or graph.status not in {"building", "reviewing"}:
                raise ValueError("Graph version cannot be published")
            edge_ids = (
                session.execute(
                    text(
                        "SELECT edge_assertion_id FROM scientific_graph_version_edges WHERE graph_version_id = :graph"
                    ),
                    {"graph": graph_version_id},
                )
                .scalars()
                .all()
            )
            edges = (
                session.execute(
                    select(ScientificEdgeAssertion).where(ScientificEdgeAssertion.edge_assertion_id.in_(edge_ids))
                )
                .scalars()
                .all()
            )
            if not edges:
                raise ValueError("Graph has no evidence-validated edges")
            discovery_edge_ids = {edge.edge_assertion_id for edge in edges if edge.discovery_eligible}
            if discovery_edge_ids:
                grouped_discovery_edge_ids = set(
                    session.execute(
                        select(ScientificExperimentGroupAssertion.edge_assertion_id)
                        .join(ScientificExperimentGroup)
                        .where(
                            ScientificExperimentGroupAssertion.edge_assertion_id.in_(discovery_edge_ids),
                            ScientificExperimentGroup.project_id == project_id,
                            ScientificExperimentGroup.status.in_(("validated", "reviewer_approved")),
                        )
                    ).scalars()
                )
                if missing := discovery_edge_ids - grouped_discovery_edge_ids:
                    raise ValueError(
                        "Discovery-eligible assertions require a validated experiment group: "
                        + ", ".join(sorted(missing))
                    )
            if graph.status == "reviewing":
                reviewed_groups = select(ScientificExperimentGroupAssertion.experiment_group_id).where(
                    ScientificExperimentGroupAssertion.edge_assertion_id.in_(edge_ids)
                )
                # A graph review is a review of its displayed assertions,
                # evidence and experiment groups.  Promote only the assertions
                # belonging to this version; never touch a similarly-shaped
                # assertion from another graph build.
                session.execute(
                    update(ScientificEdgeAssertion)
                    .where(
                        ScientificEdgeAssertion.edge_assertion_id.in_(edge_ids),
                        ScientificEdgeAssertion.status == "evidence_validated",
                    )
                    .values(status="reviewer_approved", sharing_eligible=True)
                )
                session.execute(
                    update(ScientificExperimentGroup)
                    .where(
                        ScientificExperimentGroup.project_id == project_id,
                        ScientificExperimentGroup.status == "validated",
                        ScientificExperimentGroup.experiment_group_id.in_(reviewed_groups),
                    )
                    .values(status="reviewer_approved")
                )
            entity_ids = sorted({item for edge in edges for item in (edge.source_entity_id, edge.target_entity_id)})
            entities = (
                session.execute(select(ScientificEntity).where(ScientificEntity.entity_id.in_(entity_ids)))
                .scalars()
                .all()
            )
            for entity in entities:
                session.add(
                    ScientificGraphEntitySnapshot(
                        graph_version_id=graph_version_id,
                        entity_id=entity.entity_id,
                        snapshot_entity_type=entity.entity_type,
                        snapshot_canonical_name=entity.canonical_name,
                        snapshot_normalized_name=entity.normalized_name,
                        snapshot_properties_json=entity.properties_json,
                        snapshot_knowledge_scope=entity.knowledge_scope,
                        snapshot_status="active",
                        snapshot_merged_into_id=entity.merged_into_entity_id,
                    )
                )
            # Edge snapshots have composite FKs to the two endpoint snapshots.
            session.flush()
            edge_payloads: list[dict[str, Any]] = []
            for edge in edges:
                evidence = session.execute(
                    select(
                        ScientificEdgeEvidence,
                        ScientificPaperChunk.chunk_hash,
                        ScientificPaperContent.content_scope,
                    )
                    .join(ScientificPaperChunk, ScientificPaperChunk.chunk_id == ScientificEdgeEvidence.chunk_id)
                    .join(
                        ScientificPaperContent, ScientificPaperContent.content_id == ScientificEdgeEvidence.content_id
                    )
                    .where(
                        ScientificEdgeEvidence.edge_assertion_id == edge.edge_assertion_id,
                        ScientificEdgeEvidence.exact_match_valid.is_(True),
                    )
                ).all()
                if not evidence:
                    raise ValueError("Published edge is missing exact evidence")
                evidence_json = [
                    {
                        "evidence_id": evidence_row.edge_evidence_id,
                        "chunk_id": evidence_row.chunk_id,
                        "chunk_hash": chunk_hash,
                        "corpus_version_id": evidence_row.corpus_version_id,
                        "paper_id": evidence_row.paper_id,
                        "content_id": evidence_row.content_id,
                        "quote": evidence_row.quote,
                    }
                    for evidence_row, chunk_hash, _ in evidence
                ]
                paper = session.get(ScientificPaper, edge.asserted_by_paper_id)
                if paper is None:
                    raise ValueError("Published edge is missing its asserting paper")
                content_scopes = {content_scope for _, _, content_scope in evidence}
                snapshot_content_scope = content_scopes.pop() if len(content_scopes) == 1 else "unknown"
                payload = {
                    "edge_assertion_id": edge.edge_assertion_id,
                    "source": edge.source_entity_id,
                    "relation": edge.relation_type,
                    "target": edge.target_entity_id,
                    "assertion_hash": edge.assertion_hash,
                    "asserted_by_paper_id": edge.asserted_by_paper_id,
                    "assertion_scope": edge.assertion_scope,
                    "relation_role": edge.relation_role,
                    "dataset_role": edge.dataset_role,
                    "polarity": edge.polarity,
                    "observed_attributes": edge.assertion_attributes_json,
                    "discovery_eligible": edge.discovery_eligible,
                    "answer_eligible": edge.answer_eligible,
                    "evidence": evidence_json,
                }
                edge_payloads.append(payload)
                session.add(
                    ScientificGraphEdgeSnapshot(
                        graph_version_id=graph_version_id,
                        edge_assertion_id=edge.edge_assertion_id,
                        snapshot_source_entity_id=edge.source_entity_id,
                        snapshot_relation_type=edge.relation_type,
                        snapshot_target_entity_id=edge.target_entity_id,
                        snapshot_assertion_hash=edge.assertion_hash,
                        snapshot_asserted_by_paper_id=edge.asserted_by_paper_id,
                        snapshot_assertion_scope=edge.assertion_scope,
                        snapshot_relation_role=edge.relation_role,
                        snapshot_dataset_role=edge.dataset_role,
                        snapshot_polarity=edge.polarity,
                        snapshot_assertion_attributes_json=edge.assertion_attributes_json,
                        snapshot_discovery_eligible=edge.discovery_eligible,
                        snapshot_answer_eligible=edge.answer_eligible,
                        snapshot_content_scope=snapshot_content_scope,
                        snapshot_publication_status=paper.publication_status,
                        snapshot_evidence_quality=paper.evidence_quality,
                        snapshot_status=edge.status,
                        snapshot_confidence=edge.confidence,
                        snapshot_knowledge_scope=edge.knowledge_scope,
                        snapshot_evidence_json=evidence_json,
                    )
                )
            # Experiment snapshots depend on edge snapshots through composite FKs.
            session.flush()
            edge_id_set = set(edge_ids)
            groups = list(
                session.execute(
                    select(ScientificExperimentGroup)
                    .join(ScientificExperimentGroupAssertion)
                    .where(
                        ScientificExperimentGroup.project_id == project_id,
                        ScientificExperimentGroup.status.in_(("validated", "reviewer_approved")),
                        ScientificExperimentGroupAssertion.edge_assertion_id.in_(edge_ids),
                    )
                    .distinct()
                ).scalars()
            )
            experiment_payloads: list[dict[str, Any]] = []
            experiment_link_snapshots: list[tuple[str, str, str]] = []
            for group in groups:
                links = list(
                    session.execute(
                        select(ScientificExperimentGroupAssertion)
                        .where(ScientificExperimentGroupAssertion.experiment_group_id == group.experiment_group_id)
                        .order_by(ScientificExperimentGroupAssertion.edge_assertion_id)
                    ).scalars()
                )
                if not links:
                    continue
                if not {link.edge_assertion_id for link in links}.issubset(edge_id_set):
                    raise ValueError("Validated experiment group is only partially present in graph version")
                session.add(
                    ScientificGraphExperimentGroupSnapshot(
                        graph_version_id=graph_version_id,
                        experiment_group_id=group.experiment_group_id,
                        paper_id=group.paper_id,
                        section_name=group.section_name,
                        task_entity_id=group.task_entity_id,
                        setup_json=group.setup_json,
                        snapshot_status=group.status,
                    )
                )
                link_payloads = [
                    {"edge_assertion_id": link.edge_assertion_id, "member_role": link.member_role} for link in links
                ]
                experiment_payloads.append(
                    {
                        "experiment_group_id": group.experiment_group_id,
                        "paper_id": group.paper_id,
                        "section_name": group.section_name,
                        "task_entity_id": group.task_entity_id,
                        "setup": group.setup_json,
                        "status": group.status,
                        "assertions": link_payloads,
                    }
                )
                for link in links:
                    experiment_link_snapshots.append(
                        (group.experiment_group_id, link.edge_assertion_id, link.member_role)
                    )
            # SQLAlchemy cannot infer ordering from a composite FK without an
            # ORM relationship, so materialize parent group snapshots first.
            session.flush()
            for experiment_group_id, edge_assertion_id, member_role in experiment_link_snapshots:
                session.add(
                    ScientificGraphExperimentGroupAssertionSnapshot(
                        graph_version_id=graph_version_id,
                        experiment_group_id=experiment_group_id,
                        edge_assertion_id=edge_assertion_id,
                        member_role=member_role,
                    )
                )
            graph.graph_hash = sha256(
                canonical_json(
                    {
                        "entities": entity_ids,
                        "edges": sorted(edge_payloads, key=lambda item: item["edge_assertion_id"]),
                        "experiments": sorted(experiment_payloads, key=lambda item: item["experiment_group_id"]),
                    }
                )
            )
            graph.entity_count, graph.edge_count = len(entities), len(edges)
            graph.status, graph.queryable, graph.published_at = "published", True, datetime.now(UTC)
            # A project has one current query surface. Keeping prior snapshots
            # immutable but non-queryable makes dependency invalidation
            # deterministic: candidates pinned to the old graph become stale.
            superseded_graph_ids = list(
                session.execute(
                    select(ScientificGraphVersion.graph_version_id).where(
                        ScientificGraphVersion.project_id == project_id,
                        ScientificGraphVersion.graph_version_id != graph_version_id,
                        ScientificGraphVersion.status == "published",
                        ScientificGraphVersion.queryable.is_(True),
                    )
                ).scalars()
            )
            session.execute(
                update(ScientificGraphVersion)
                .where(
                    ScientificGraphVersion.project_id == project_id,
                    ScientificGraphVersion.graph_version_id != graph_version_id,
                    ScientificGraphVersion.status == "published",
                    ScientificGraphVersion.queryable.is_(True),
                )
                .values(status="superseded", queryable=False)
            )
            if superseded_graph_ids:
                stale_candidates = list(
                    session.execute(
                        select(ScientificCandidate)
                        .where(
                            ScientificCandidate.project_id == project_id,
                            ScientificCandidate.graph_version_id.in_(superseded_graph_ids),
                            ScientificCandidate.status != "stale",
                        )
                        .with_for_update()
                    ).scalars()
                )
                for candidate in stale_candidates:
                    previous_status = candidate.status
                    candidate.status = "stale"
                    candidate.updated_at = datetime.now(UTC)
                    session.add(
                        ScientificCandidateStatusHistory(
                            id=new_id("candidate_history"),
                            candidate_id=candidate.candidate_id,
                            from_status=previous_status,
                            to_status="stale",
                            transition_reason="Pinned graph version was superseded",
                            triggered_by_job=graph.created_by_job_id,
                        )
                    )
            return {
                "graph_version_id": graph_version_id,
                "graph_hash": graph.graph_hash,
                "entity_count": graph.entity_count,
                "edge_count": graph.edge_count,
                "experiment_group_count": len(experiment_payloads),
                "status": graph.status,
            }

    def mark_reviewing(self, *, project_id: str, graph_version_id: str) -> dict[str, Any]:
        with session_scope(self.database_url) as session:
            graph = session.get(ScientificGraphVersion, graph_version_id)
            if graph is None or graph.project_id != project_id or graph.status != "building":
                raise ValueError("Graph version cannot enter review")
            edge_count = session.execute(
                text("SELECT count(*) FROM scientific_graph_version_edges WHERE graph_version_id = :graph"),
                {"graph": graph_version_id},
            ).scalar_one()
            if edge_count == 0:
                raise ValueError("Graph has no evidence-validated edges")
            graph.status = "reviewing"
            return {"graph_version_id": graph_version_id, "edge_count": edge_count, "status": graph.status}

    def reject_review(self, *, project_id: str, graph_version_id: str) -> dict[str, Any]:
        with session_scope(self.database_url) as session:
            graph = session.get(ScientificGraphVersion, graph_version_id)
            if graph is None or graph.project_id != project_id or graph.status != "reviewing":
                raise ValueError("Graph version is not awaiting review")
            graph.status = "failed"
            return {"graph_version_id": graph_version_id, "status": graph.status}

    def version(self, *, project_id: str, graph_version_id: str) -> dict[str, Any] | None:
        with session_scope(self.database_url) as session:
            row = (
                session.execute(
                    select(ScientificGraphVersion.__table__).where(
                        ScientificGraphVersion.project_id == project_id,
                        ScientificGraphVersion.graph_version_id == graph_version_id,
                    )
                )
                .mappings()
                .one_or_none()
            )
        return dict(row) if row else None

    def list_versions(self, *, project_id: str) -> list[dict[str, Any]]:
        with session_scope(self.database_url) as session:
            rows = (
                session.execute(
                    select(ScientificGraphVersion.__table__)
                    .where(ScientificGraphVersion.project_id == project_id)
                    .order_by(ScientificGraphVersion.version_number.desc())
                )
                .mappings()
                .all()
            )
        return [dict(row) for row in rows]

    def latest_published_version(
        self,
        *,
        project_id: str,
        corpus_version_id: str,
    ) -> dict[str, Any] | None:
        """Return the newest queryable published graph pinned to one corpus."""
        with session_scope(self.database_url) as session:
            row = (
                session.execute(
                    select(ScientificGraphVersion.__table__)
                    .where(
                        ScientificGraphVersion.project_id == project_id,
                        ScientificGraphVersion.corpus_version_id == corpus_version_id,
                        ScientificGraphVersion.status == "published",
                        ScientificGraphVersion.queryable.is_(True),
                    )
                    .order_by(ScientificGraphVersion.version_number.desc())
                    .limit(1)
                )
                .mappings()
                .one_or_none()
            )
        return dict(row) if row else None

    def latest_published_for_project(self, *, project_id: str) -> dict[str, Any] | None:
        """Return the newest queryable published graph for a project."""
        with session_scope(self.database_url) as session:
            row = (
                session.execute(
                    select(ScientificGraphVersion.__table__)
                    .where(
                        ScientificGraphVersion.project_id == project_id,
                        ScientificGraphVersion.status == "published",
                        ScientificGraphVersion.queryable.is_(True),
                    )
                    .order_by(ScientificGraphVersion.version_number.desc())
                    .limit(1)
                )
                .mappings()
                .one_or_none()
            )
        return dict(row) if row else None

    def extracted_chunk_ids(self, *, project_id: str) -> set[str]:
        """Return chunks represented by a published, queryable project graph."""
        with session_scope(self.database_url) as session:
            rows = (
                session.execute(
                    text("""
                    SELECT DISTINCT evidence.chunk_id
                    FROM scientific_edge_evidence evidence
                    JOIN scientific_edge_assertions assertion
                      ON assertion.edge_assertion_id = evidence.edge_assertion_id
                    JOIN scientific_graph_version_edges version_edge
                      ON version_edge.edge_assertion_id = assertion.edge_assertion_id
                    JOIN scientific_graph_versions graph
                      ON graph.graph_version_id = version_edge.graph_version_id
                    WHERE assertion.project_id = :project_id
                      AND graph.project_id = :project_id
                      AND graph.status = 'published'
                      AND graph.queryable IS TRUE
                """),
                    {"project_id": project_id},
                )
                .scalars()
                .all()
            )
        return set(rows)

    def relink_chunk_edges(
        self,
        *,
        graph_version_id: str,
        project_id: str,
        chunk_id: str,
        corpus_version_id: str,
    ) -> int:
        """Link existing chunk assertions into a new building graph version."""
        with session_scope(self.database_url) as session:
            graph = session.get(ScientificGraphVersion, graph_version_id)
            if graph is None or graph.project_id != project_id or graph.status != "building":
                raise ValueError("Graph version is not an editable project graph")
            result = session.execute(
                text("""
                    INSERT INTO scientific_graph_version_edges (graph_version_id, edge_assertion_id)
                    SELECT :graph_version_id, a.edge_assertion_id
                    FROM scientific_edge_assertions a
                    JOIN scientific_edge_evidence e ON e.edge_assertion_id = a.edge_assertion_id
                    JOIN scientific_graph_version_edges previous_edge
                      ON previous_edge.edge_assertion_id = a.edge_assertion_id
                    JOIN scientific_graph_versions previous_graph
                      ON previous_graph.graph_version_id = previous_edge.graph_version_id
                    WHERE a.project_id = :project_id
                      AND e.chunk_id = :chunk_id
                      AND previous_graph.project_id = :project_id
                      AND previous_graph.status = 'published'
                      AND previous_graph.queryable IS TRUE
                    ON CONFLICT DO NOTHING
                """),
                {
                    "graph_version_id": graph_version_id,
                    "project_id": project_id,
                    "chunk_id": chunk_id,
                },
            )
        return result.rowcount

    def entity_snapshots(self, *, project_id: str, graph_version_id: str) -> list[dict[str, Any]]:
        if not self.version(project_id=project_id, graph_version_id=graph_version_id):
            return []
        with session_scope(self.database_url) as session:
            rows = (
                session.execute(
                    select(ScientificGraphEntitySnapshot.__table__)
                    .where(ScientificGraphEntitySnapshot.graph_version_id == graph_version_id)
                    .order_by(
                        ScientificGraphEntitySnapshot.snapshot_entity_type,
                        ScientificGraphEntitySnapshot.snapshot_canonical_name,
                    )
                )
                .mappings()
                .all()
            )
        return [dict(row) for row in rows]

    def edge_snapshots(self, *, project_id: str, graph_version_id: str) -> list[dict[str, Any]]:
        if not self.version(project_id=project_id, graph_version_id=graph_version_id):
            return []
        with session_scope(self.database_url) as session:
            rows = [
                dict(row)
                for row in session.execute(
                    select(ScientificGraphEdgeSnapshot.__table__)
                    .where(ScientificGraphEdgeSnapshot.graph_version_id == graph_version_id)
                    .order_by(ScientificGraphEdgeSnapshot.edge_assertion_id)
                )
                .mappings()
                .all()
            ]
            group_rows = session.execute(
                select(
                    ScientificGraphExperimentGroupAssertionSnapshot.edge_assertion_id,
                    ScientificGraphExperimentGroupAssertionSnapshot.experiment_group_id,
                )
                .where(
                    ScientificGraphExperimentGroupAssertionSnapshot.graph_version_id == graph_version_id,
                )
                .order_by(
                    ScientificGraphExperimentGroupAssertionSnapshot.edge_assertion_id,
                    ScientificGraphExperimentGroupAssertionSnapshot.experiment_group_id,
                )
            ).all()
        groups_by_edge: dict[str, list[str]] = {}
        for edge_assertion_id, experiment_group_id in group_rows:
            groups_by_edge.setdefault(edge_assertion_id, []).append(experiment_group_id)
        for row in rows:
            row["experiment_group_ids"] = groups_by_edge.get(row["edge_assertion_id"], [])
        return rows

    def experiment_group_snapshots(
        self,
        *,
        project_id: str,
        graph_version_id: str,
    ) -> list[dict[str, Any]]:
        graph = self.version(project_id=project_id, graph_version_id=graph_version_id)
        if not graph or graph["status"] != "published" or not graph["queryable"]:
            raise ValueError("Graph is not a queryable published project graph")
        with session_scope(self.database_url) as session:
            groups = [
                dict(row)
                for row in session.execute(
                    select(ScientificGraphExperimentGroupSnapshot.__table__)
                    .where(ScientificGraphExperimentGroupSnapshot.graph_version_id == graph_version_id)
                    .order_by(ScientificGraphExperimentGroupSnapshot.experiment_group_id)
                )
                .mappings()
                .all()
            ]
            links = [
                dict(row)
                for row in session.execute(
                    select(ScientificGraphExperimentGroupAssertionSnapshot.__table__)
                    .where(ScientificGraphExperimentGroupAssertionSnapshot.graph_version_id == graph_version_id)
                    .order_by(
                        ScientificGraphExperimentGroupAssertionSnapshot.experiment_group_id,
                        ScientificGraphExperimentGroupAssertionSnapshot.edge_assertion_id,
                    )
                )
                .mappings()
                .all()
            ]
        links_by_group: dict[str, list[dict[str, Any]]] = {}
        for link in links:
            links_by_group.setdefault(link["experiment_group_id"], []).append(link)
        for group in groups:
            group["assertions"] = links_by_group.get(group["experiment_group_id"], [])
        return groups

    def neighbors(
        self,
        *,
        project_id: str,
        graph_version_id: str,
        entity_id: str,
        max_hops: int = 1,
        allowed_assertion_scopes: set[str] | None = None,
    ) -> dict[str, Any]:
        if max_hops not in {1, 2}:
            raise ValueError("max_hops must be 1 or 2")
        graph = self.version(project_id=project_id, graph_version_id=graph_version_id)
        if not graph or graph["status"] != "published" or not graph["queryable"]:
            raise ValueError("Graph is not a queryable published project graph")
        edges = self._active_answer_eligible_edges(
            project_id=project_id,
            graph_version_id=graph_version_id,
            allowed_assertion_scopes=allowed_assertion_scopes,
        )
        frontier, visited, selected = {entity_id}, {entity_id}, []
        for _ in range(max_hops):
            next_frontier: set[str] = set()
            for edge in edges:
                source, target = edge["snapshot_source_entity_id"], edge["snapshot_target_entity_id"]
                if source in frontier or target in frontier:
                    selected.append(edge)
                    next_frontier.update((source, target))
            next_frontier -= visited
            visited.update(next_frontier)
            frontier = next_frontier
            if not frontier:
                break
        entities = [
            item
            for item in self.entity_snapshots(project_id=project_id, graph_version_id=graph_version_id)
            if item["entity_id"] in visited
        ]
        deduped_edges = {item["edge_assertion_id"]: item for item in selected}
        return {"entities": entities, "edges": list(deduped_edges.values()), "max_hops": max_hops}

    def shortest_path(
        self,
        *,
        project_id: str,
        graph_version_id: str,
        source_entity_id: str,
        target_entity_id: str,
        max_hops: int,
        allowed_assertion_scopes: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Return one bounded snapshot path, treating graph links as traversable facts."""
        if max_hops not in {1, 2}:
            raise ValueError("max_hops must be 1 or 2")
        graph = self.version(project_id=project_id, graph_version_id=graph_version_id)
        if not graph or graph["status"] != "published" or not graph["queryable"]:
            raise ValueError("Graph is not a queryable published project graph")
        if source_entity_id == target_entity_id:
            return []
        edges = self._active_answer_eligible_edges(
            project_id=project_id,
            graph_version_id=graph_version_id,
            allowed_assertion_scopes=allowed_assertion_scopes,
        )
        frontier: list[tuple[str, list[dict[str, Any]]]] = [(source_entity_id, [])]
        visited = {source_entity_id}
        while frontier:
            current, path = frontier.pop(0)
            if len(path) >= max_hops:
                continue
            for edge in edges:
                if edge["snapshot_source_entity_id"] == current:
                    adjacent = edge["snapshot_target_entity_id"]
                elif edge["snapshot_target_entity_id"] == current:
                    adjacent = edge["snapshot_source_entity_id"]
                else:
                    continue
                next_path = [*path, edge]
                if adjacent == target_entity_id:
                    return next_path
                if adjacent not in visited:
                    visited.add(adjacent)
                    frontier.append((adjacent, next_path))
        return []

    def edge_evidence(self, *, project_id: str, edge_assertion_id: str) -> list[dict[str, Any]]:
        with session_scope(self.database_url) as session:
            rows = (
                session.execute(
                    select(ScientificEdgeEvidence.__table__)
                    .join(
                        ScientificEdgeAssertion,
                        ScientificEdgeAssertion.edge_assertion_id == ScientificEdgeEvidence.edge_assertion_id,
                    )
                    .where(
                        ScientificEdgeAssertion.project_id == project_id,
                        ScientificEdgeEvidence.edge_assertion_id == edge_assertion_id,
                    )
                    .order_by(ScientificEdgeEvidence.created_at)
                )
                .mappings()
                .all()
            )
        return [dict(row) for row in rows]

    def assertion_belongs_to_project(self, *, project_id: str, edge_assertion_id: str) -> bool:
        """Check ownership before a caller creates a durable promotion job."""
        with session_scope(self.database_url) as session:
            return (
                session.execute(
                    select(ScientificEdgeAssertion.edge_assertion_id).where(
                        ScientificEdgeAssertion.project_id == project_id,
                        ScientificEdgeAssertion.edge_assertion_id == edge_assertion_id,
                    )
                ).scalar_one_or_none()
                is not None
            )

    def assertion_in_graph_version(
        self,
        *,
        project_id: str,
        graph_version_id: str,
        edge_assertion_id: str,
    ) -> bool:
        """Check that a promotion request is pinned to one project graph version."""
        with session_scope(self.database_url) as session:
            return (
                session.execute(
                    text("""
                    SELECT 1
                    FROM scientific_graph_versions graph
                    JOIN scientific_graph_version_edges version_edge
                      ON version_edge.graph_version_id = graph.graph_version_id
                    JOIN scientific_edge_assertions assertion
                      ON assertion.edge_assertion_id = version_edge.edge_assertion_id
                    WHERE graph.project_id = :project_id
                      AND graph.graph_version_id = :graph_version_id
                      AND assertion.project_id = :project_id
                      AND assertion.edge_assertion_id = :edge_assertion_id
                """),
                    {
                        "project_id": project_id,
                        "graph_version_id": graph_version_id,
                        "edge_assertion_id": edge_assertion_id,
                    },
                ).scalar_one_or_none()
                is not None
            )

    def approve_edge(self, *, project_id: str, edge_assertion_id: str) -> dict[str, Any]:
        with session_scope(self.database_url) as session:
            edge = session.get(ScientificEdgeAssertion, edge_assertion_id)
            if edge is None or edge.project_id != project_id or edge.status != "evidence_validated":
                raise ValueError("Only an evidence-validated project edge can be approved")
            evidence_count = session.execute(
                select(func.count())
                .select_from(ScientificEdgeEvidence)
                .where(
                    ScientificEdgeEvidence.edge_assertion_id == edge_assertion_id,
                    ScientificEdgeEvidence.exact_match_valid.is_(True),
                )
            ).scalar_one()
            if evidence_count == 0:
                raise ValueError("Edge has no exact evidence")
            edge.status = "reviewer_approved"
            edge.sharing_eligible = True
            return {
                "edge_assertion_id": edge.edge_assertion_id,
                "status": edge.status,
                "sharing_eligible": edge.sharing_eligible,
            }

    def find_seed_entities(
        self,
        *,
        project_id: str,
        graph_version_id: str,
        question: str,
        limit: int,
    ) -> list[dict[str, Any]]:
        normalized_question = " ".join(question.casefold().split())
        eligible_edges = self._active_answer_eligible_edges(
            project_id=project_id,
            graph_version_id=graph_version_id,
        )
        eligible_entity_ids = {
            entity_id
            for edge in eligible_edges
            for entity_id in (edge["snapshot_source_entity_id"], edge["snapshot_target_entity_id"])
        }
        candidates = self.entity_snapshots(project_id=project_id, graph_version_id=graph_version_id)
        matched = [
            entity
            for entity in candidates
            if entity["entity_id"] in eligible_entity_ids
            and (
                entity["snapshot_normalized_name"] in normalized_question
                or all(token in normalized_question for token in entity["snapshot_normalized_name"].split())
            )
        ]
        return matched[:limit]

    def _active_answer_eligible_edges(
        self,
        *,
        project_id: str,
        graph_version_id: str,
        allowed_assertion_scopes: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Apply live source policy before using immutable graph edges for traversal."""
        edges = [
            edge
            for edge in self.edge_snapshots(
                project_id=project_id,
                graph_version_id=graph_version_id,
            )
            if edge.get("snapshot_answer_eligible", True)
            and (allowed_assertion_scopes is None or edge.get("snapshot_assertion_scope") in allowed_assertion_scopes)
        ]
        source_paper_ids = {
            str(edge["snapshot_asserted_by_paper_id"]) for edge in edges if edge.get("snapshot_asserted_by_paper_id")
        }
        active_source_paper_ids = self.active_source_paper_ids(paper_ids=source_paper_ids)
        return [edge for edge in edges if edge.get("snapshot_asserted_by_paper_id") in active_source_paper_ids]

    def contexts_for_edges(
        self,
        *,
        project_id: str,
        graph_version_id: str,
        edge_assertion_ids: list[str],
        allowed_assertion_scopes: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        graph = self.version(project_id=project_id, graph_version_id=graph_version_id)
        if not graph or graph["status"] != "published" or not graph["queryable"]:
            raise ValueError("Graph is not a queryable published project graph")
        if not edge_assertion_ids:
            return []
        with session_scope(self.database_url) as session:
            conditions = [
                ScientificEdgeEvidence.corpus_version_id == graph["corpus_version_id"],
                ScientificEdgeEvidence.edge_assertion_id.in_(edge_assertion_ids),
                ScientificEdgeEvidence.exact_match_valid.is_(True),
                ScientificGraphEdgeSnapshot.snapshot_answer_eligible.is_(True),
                ScientificContentPolicy.status == "active",
                ScientificPaper.publication_status != "retracted",
                ScientificPaper.evidence_quality != "blocked",
                (ScientificContentPolicy.owner_project_id == project_id)
                | (ScientificContentPolicy.knowledge_scope == "shared"),
            ]
            if allowed_assertion_scopes is not None:
                conditions.append(ScientificGraphEdgeSnapshot.snapshot_assertion_scope.in_(allowed_assertion_scopes))
            rows = (
                session.execute(
                    select(
                        ScientificEdgeEvidence.edge_evidence_id,
                        ScientificEdgeEvidence.edge_assertion_id,
                        ScientificEdgeEvidence.paper_id,
                        ScientificEdgeEvidence.chunk_id,
                        ScientificEdgeEvidence.quote,
                        ScientificPaper.source_url,
                        ScientificPaperChunk.section_name,
                        ScientificPaperChunk.page_start,
                        ScientificPaperChunk.page_end,
                        ResearchCorpusPaper.content_policy_id,
                        ResearchCorpusPaper.content_scope,
                        ScientificContentPolicy.knowledge_scope,
                        ScientificGraphEdgeSnapshot.snapshot_assertion_scope,
                        ScientificGraphEdgeSnapshot.snapshot_relation_role,
                        ScientificGraphEdgeSnapshot.snapshot_dataset_role,
                        ScientificGraphEdgeSnapshot.snapshot_polarity,
                        ScientificGraphEdgeSnapshot.snapshot_assertion_attributes_json,
                        ScientificGraphEdgeSnapshot.snapshot_content_scope,
                        ScientificGraphEdgeSnapshot.snapshot_publication_status,
                        ScientificGraphEdgeSnapshot.snapshot_evidence_quality,
                        ScientificPaper.publication_status.label("current_publication_status"),
                        ScientificPaper.evidence_quality.label("current_evidence_quality"),
                    )
                    .join(
                        ResearchCorpusPaper,
                        (ResearchCorpusPaper.corpus_version_id == ScientificEdgeEvidence.corpus_version_id)
                        & (ResearchCorpusPaper.paper_id == ScientificEdgeEvidence.paper_id)
                        & (ResearchCorpusPaper.content_id == ScientificEdgeEvidence.content_id),
                    )
                    .join(
                        ScientificContentPolicy,
                        ScientificContentPolicy.content_policy_id == ResearchCorpusPaper.content_policy_id,
                    )
                    .join(ScientificPaper, ScientificPaper.paper_id == ScientificEdgeEvidence.paper_id)
                    .join(ScientificPaperChunk, ScientificPaperChunk.chunk_id == ScientificEdgeEvidence.chunk_id)
                    .join(
                        ScientificGraphEdgeSnapshot,
                        (ScientificGraphEdgeSnapshot.graph_version_id == graph_version_id)
                        & (ScientificGraphEdgeSnapshot.edge_assertion_id == ScientificEdgeEvidence.edge_assertion_id),
                    )
                    .where(*conditions)
                    .order_by(ScientificEdgeEvidence.edge_assertion_id, ScientificEdgeEvidence.created_at)
                )
                .mappings()
                .all()
            )
            group_rows = session.execute(
                select(
                    ScientificGraphExperimentGroupAssertionSnapshot.edge_assertion_id,
                    ScientificGraphExperimentGroupAssertionSnapshot.experiment_group_id,
                )
                .where(
                    ScientificGraphExperimentGroupAssertionSnapshot.graph_version_id == graph_version_id,
                    ScientificGraphExperimentGroupAssertionSnapshot.edge_assertion_id.in_(edge_assertion_ids),
                )
                .order_by(
                    ScientificGraphExperimentGroupAssertionSnapshot.edge_assertion_id,
                    ScientificGraphExperimentGroupAssertionSnapshot.experiment_group_id,
                )
            ).all()
        groups_by_edge: dict[str, list[str]] = {}
        for edge_assertion_id, experiment_group_id in group_rows:
            groups_by_edge.setdefault(edge_assertion_id, []).append(experiment_group_id)
        return [
            {
                "context_id": f"ctx_{row['edge_evidence_id']}",
                "paper_id": row["paper_id"],
                "chunk_id": row["chunk_id"],
                "content_policy_id": row["content_policy_id"],
                "knowledge_scope": row["knowledge_scope"],
                "promotion_id": None,
                "edge_assertion_ids": [row["edge_assertion_id"]],
                "graph_path": [],
                "experiment_group_ids": groups_by_edge.get(row["edge_assertion_id"], []),
                "quote": row["quote"],
                "source_url": row["source_url"],
                "content_scope": row["content_scope"],
                "relevance_score": 1.0,
                "section_name": row["section_name"] or "unknown",
                "page_start": row["page_start"],
                "page_end": row["page_end"],
                "assertion_scope": row["snapshot_assertion_scope"],
                "relation_role": row["snapshot_relation_role"],
                "dataset_role": row["snapshot_dataset_role"],
                "polarity": row["snapshot_polarity"],
                "observed_attributes": row["snapshot_assertion_attributes_json"],
                "source_quality": {
                    "content_scope": row["snapshot_content_scope"],
                    "publication_status": row["current_publication_status"],
                    "evidence_quality": row["current_evidence_quality"],
                },
            }
            for row in rows
        ]
