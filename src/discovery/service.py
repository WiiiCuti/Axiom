"""Deterministic Model-Dataset-Task generation and gated validation."""

from __future__ import annotations

from typing import Any

from src.corpus_curation.repository import CorpusCurationRepository
from src.discovery.repository import DiscoveryRepository
from src.scientific_graph.repository import ScientificGraphRepository
from src.services.academic_search import AcademicSearchService
from src.services.repositories.research_corpus import ResearchContentRepository, normalized_title
from src.shared_knowledge.shared_graph_repository import SharedGraphRepository


class DiscoveryService:
    STRATEGY_VERSION = "MODEL_DATASET_TASK_v1"
    _COMPATIBILITY_FIELDS = frozenset(
        {
            "domain",
            "input_format",
            "output_format",
            "language",
            "license",
            "dataset_size",
            "metrics",
            "known_limitations",
            "compatible",
        }
    )
    _FEASIBILITY_FIELDS = frozenset({"code_available", "weights_available", "license"})
    _COUNTEREVIDENCE_TERMS = ("limitation", "failure", "fails", "degrad", "not work")

    def __init__(self, database_url: str, search_provider: Any | None = None) -> None:
        self.database_url = database_url
        self.repository = DiscoveryRepository(database_url)
        self.graphs = ScientificGraphRepository(database_url)
        self.shared = SharedGraphRepository(database_url)
        self.corpora = CorpusCurationRepository(database_url)
        self.workflows = ResearchContentRepository(database_url)
        self.search_provider = search_provider or AcademicSearchService()

    def enqueue(
        self,
        *,
        project_id: str,
        graph_version_id: str,
        shared_graph_version_id: str | None,
        discovery_scope: str,
        actor_id: str,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        graph = self.graphs.version(project_id=project_id, graph_version_id=graph_version_id)
        if not graph or graph["status"] != "published" or not graph["queryable"]:
            raise ValueError("Discovery requires a published queryable project graph")
        if graph.get("extraction_schema_version") != "scientific_core":
            raise ValueError("Discovery requires a graph built with the scientific_core extraction schema")
        corpus = self.corpora.corpus(
            project_id=project_id,
            corpus_version_id=graph["corpus_version_id"],
        )
        if not corpus or corpus["status"] != "ready" or not corpus["queryable"]:
            raise ValueError("Discovery requires the graph's pinned queryable corpus")
        if discovery_scope == "project_plus_shared":
            if (
                not shared_graph_version_id
                or self.shared.version(shared_graph_version_id=shared_graph_version_id) is None
            ):
                raise ValueError("Cross-project discovery requires a pinned published shared graph")
        elif shared_graph_version_id is not None:
            raise ValueError("project_only discovery cannot use a shared graph")
        existing = self.repository.run_for_identity(
            project_id=project_id,
            graph_version_id=graph_version_id,
            shared_graph_version_id=shared_graph_version_id,
            discovery_scope=discovery_scope,
        )
        if existing is not None and existing["status"] != "failed":
            return {"job_id": existing["workflow_job_id"], **existing}
        retry_of_job_id = existing["workflow_job_id"] if existing is not None else None
        checkpoint_thread_id = (
            f"discovery:{project_id}:{graph_version_id}:{shared_graph_version_id or 'project'}"
            if retry_of_job_id is None
            else f"discovery:{project_id}:{graph_version_id}:{shared_graph_version_id or 'project'}:retry:{retry_of_job_id}"
        )
        job = self.workflows.create_workflow_job(
            project_id=project_id,
            requested_by=actor_id,
            job_type="discovery",
            dedupe_key=f"{graph_version_id}:{shared_graph_version_id or 'project'}",
            input_json={
                "graph_version_id": graph_version_id,
                "shared_graph_version_id": shared_graph_version_id,
                "discovery_scope": discovery_scope,
                "retry_of_workflow_job_id": retry_of_job_id,
            },
            checkpoint_thread_id=checkpoint_thread_id,
            idempotency_key=idempotency_key,
        )
        existing = self.repository.run_for_workflow(project_id=project_id, workflow_job_id=job["job_id"])
        if existing is not None:
            return {"job_id": job["job_id"], **existing}
        run = self.repository.create_run(
            project_id=project_id,
            graph_version_id=graph_version_id,
            shared_graph_version_id=shared_graph_version_id,
            discovery_scope=discovery_scope,
            strategy_version=self.STRATEGY_VERSION,
            workflow_job_id=job["job_id"],
            actor_id=actor_id,
        )
        return {"job_id": job["job_id"], **run}

    def run(self, *, project_id: str, run_id: str) -> dict[str, Any]:
        run = self.repository.run(project_id=project_id, run_id=run_id)
        if run is None:
            raise ValueError("Discovery run was not found")
        self.workflows.set_workflow_status(job_id=run["workflow_job_id"], status="running")
        self.repository.set_run_status(project_id=project_id, run_id=run_id, status="running")
        try:
            project_entities = self.graphs.entity_snapshots(
                project_id=project_id, graph_version_id=run["graph_version_id"]
            )
            project_edges = self.graphs.edge_snapshots(project_id=project_id, graph_version_id=run["graph_version_id"])
            project_edges = self._current_source_edges(project_edges)
            project_groups = self.graphs.experiment_group_snapshots(
                project_id=project_id, graph_version_id=run["graph_version_id"]
            )
            project_facts, project_dataset_tasks = self._experiment_facts(
                project_entities,
                project_edges,
                project_groups,
                "project",
            )
            dataset_tasks = list(project_dataset_tasks)
            if run["shared_graph_version_id"]:
                shared_entities = self.shared.entity_snapshots(shared_graph_version_id=run["shared_graph_version_id"])
                shared_edges = self.shared.edge_snapshots(shared_graph_version_id=run["shared_graph_version_id"])
                # dataset/task compatibility through an explicit shared
                # SUPPORTS_TASK relation; it must not provide model/dataset
                # experiment combinations via flat edge joins.
                dataset_tasks.extend(self._dataset_support_edges(shared_entities, shared_edges))
            candidates = self._generate(run, project_facts, project_facts, dataset_tasks)
            self.repository.set_run_status(project_id=project_id, run_id=run_id, status="completed")
            self.workflows.set_workflow_status(
                job_id=run["workflow_job_id"],
                status="completed",
                result_resource_type="discovery_run",
                result_resource_id=run_id,
            )
            return {
                "discovery_run_id": run_id,
                "status": "completed",
                "candidate_count": len(candidates),
                "candidates": candidates,
            }
        except Exception as exc:
            self.repository.set_run_status(project_id=project_id, run_id=run_id, status="failed")
            self.workflows.fail_or_requeue_workflow(
                job_id=run["workflow_job_id"],
                error_code=type(exc).__name__,
                error_detail=str(exc),
            )
            raise

    async def validate_candidate(self, *, project_id: str, candidate_id: str) -> dict[str, Any]:
        candidate = self.repository.candidate(project_id=project_id, candidate_id=candidate_id)
        if candidate is None:
            raise ValueError("Candidate was not found")
        if not self._versions_queryable(candidate):
            if candidate["status"] != "stale":
                candidate = self.repository.transition(
                    project_id=project_id,
                    candidate_id=candidate_id,
                    expected_from_status=candidate["status"],
                    to_status="stale",
                    reason="Pinned graph version is no longer queryable",
                )
            return candidate
        if not self._candidate_sources_active(candidate):
            if candidate["status"] != "stale":
                candidate = self.repository.transition(
                    project_id=project_id,
                    candidate_id=candidate_id,
                    expected_from_status=candidate["status"],
                    to_status="stale",
                    reason="A candidate evidence source is retracted or blocked",
                )
            return candidate
        if candidate["status"] not in {"generated", "uncertain"}:
            raise ValueError("Candidate is not eligible for validation")
        current = candidate["status"]
        candidate = self.repository.transition(
            project_id=project_id,
            candidate_id=candidate_id,
            expected_from_status=current,
            to_status="validating_novelty",
            reason="External novelty search started",
        )
        components = candidate["components_json"]
        query = f"{components['model']['name']} {components['dataset']['name']} {components['task']['name']}"
        papers, warnings = await self.search_provider.search(query, 20)
        direct = [paper for paper in papers if self._direct_combination(paper, components)]
        novelty_result = {
            "direct_existing_work": bool(direct),
            "absence_conclusion": "existing_work_observed" if direct else "not_observed_in_searched_external_results",
            "warnings": warnings,
        }
        self.repository.add_validation(
            candidate_id=candidate_id,
            validator_type="novelty",
            input_payload={"query": query, "result_ids": [item.get("paper_id") for item in papers]},
            status="failed" if direct else "passed",
            result=novelty_result,
            search_query=query,
            search_source="openalex",
            evidence_paper_ids=[str(item["paper_id"]) for item in direct],
        )
        if direct:
            return self.repository.transition(
                project_id=project_id,
                candidate_id=candidate_id,
                expected_from_status="validating_novelty",
                to_status="existing_work_found",
                reason="Direct external work matched model, dataset and task",
            )
        candidate = self.repository.transition(
            project_id=project_id,
            candidate_id=candidate_id,
            expected_from_status="validating_novelty",
            to_status="validating_compatibility",
            reason="No direct match observed; compatibility validation required",
        )
        dataset_properties = components["dataset"].get("properties") or {}
        missing = sorted(self._COMPATIBILITY_FIELDS - set(dataset_properties))
        compatible = dataset_properties.get("compatible")
        self.repository.add_validation(
            candidate_id=candidate_id,
            validator_type="compatibility",
            input_payload={"dataset": components["dataset"]},
            status="failed" if compatible is False else ("uncertain" if missing else "passed"),
            result={"compatible": compatible, "missing_compatibility_fields": missing},
        )
        if compatible is False:
            return self.repository.transition(
                project_id=project_id,
                candidate_id=candidate_id,
                expected_from_status="validating_compatibility",
                to_status="rejected",
                reason="Dataset compatibility hard constraint failed",
            )
        if missing:
            return self.repository.transition(
                project_id=project_id,
                candidate_id=candidate_id,
                expected_from_status="validating_compatibility",
                to_status="uncertain",
                reason=f"Missing compatibility fields: {', '.join(missing)}",
            )
        candidate = self.repository.transition(
            project_id=project_id,
            candidate_id=candidate_id,
            expected_from_status="validating_compatibility",
            to_status="validating_counterevidence",
            reason="Dataset compatibility passed",
        )
        counter_query = f"{query} limitation failure"
        counter_papers, counter_warnings = await self.search_provider.search(counter_query, 20)
        counterevidence = [
            paper
            for paper in counter_papers
            if self._direct_combination(paper, components) and self._has_counterevidence_signal(paper)
        ]
        self.repository.add_validation(
            candidate_id=candidate_id,
            validator_type="counterevidence",
            input_payload={"query": counter_query, "result_ids": [item.get("paper_id") for item in counter_papers]},
            status="uncertain" if counterevidence or counter_warnings else "passed",
            result={
                "searched": True,
                "counterevidence_found": bool(counterevidence),
                "warnings": counter_warnings,
                "evidence_paper_ids": [item.get("paper_id") for item in counterevidence],
            },
            search_query=counter_query,
            search_source="openalex",
            evidence_paper_ids=[str(item["paper_id"]) for item in counterevidence if item.get("paper_id")],
        )
        if counterevidence or counter_warnings:
            return self.repository.transition(
                project_id=project_id,
                candidate_id=candidate_id,
                expected_from_status="validating_counterevidence",
                to_status="uncertain",
                reason="External counterevidence requires reviewer assessment",
            )
        candidate = self.repository.transition(
            project_id=project_id,
            candidate_id=candidate_id,
            expected_from_status="validating_counterevidence",
            to_status="validating_scientific_value",
            reason="Counterevidence search completed",
        )
        path_count = len(set(components["evidence_paper_ids"]))
        self.repository.add_validation(
            candidate_id=candidate_id,
            validator_type="scientific_value",
            input_payload={"evidence_paper_ids": components["evidence_paper_ids"]},
            status="passed" if path_count >= 2 else "uncertain",
            result={"critical_evidence_paths": path_count},
        )
        if path_count < 2:
            return self.repository.transition(
                project_id=project_id,
                candidate_id=candidate_id,
                expected_from_status="validating_scientific_value",
                to_status="uncertain",
                reason="Fewer than two independent evidence paths",
            )
        candidate = self.repository.transition(
            project_id=project_id,
            candidate_id=candidate_id,
            expected_from_status="validating_scientific_value",
            to_status="validating_feasibility",
            reason="Scientific value evidence gate passed",
        )
        model_properties = components["model"].get("properties") or {}
        feasibility_values = {
            "code_available": model_properties.get("code_available"),
            "weights_available": model_properties.get("weights_available"),
            "license": model_properties.get("license") or dataset_properties.get("license"),
        }
        missing_feasibility = sorted(key for key in self._FEASIBILITY_FIELDS if feasibility_values.get(key) is None)
        source_requires_reviewer = bool(components.get("source_quality", {}).get("requires_reviewer"))
        feasibility_uncertain = bool(missing_feasibility) or source_requires_reviewer
        self.repository.add_validation(
            candidate_id=candidate_id,
            validator_type="feasibility",
            input_payload={
                "model_properties": model_properties,
                "dataset_properties": dataset_properties,
                "source_quality": components.get("source_quality", {}),
            },
            status="uncertain" if feasibility_uncertain else "passed",
            result={
                "feasible": not missing_feasibility,
                "missing_fields": missing_feasibility,
                "source_requires_reviewer": source_requires_reviewer,
                **feasibility_values,
            },
        )
        if feasibility_uncertain:
            reason = (
                "Source quality requires reviewer approval"
                if source_requires_reviewer
                else f"Missing feasibility fields: {', '.join(missing_feasibility)}"
            )
            return self.repository.transition(
                project_id=project_id,
                candidate_id=candidate_id,
                expected_from_status="validating_feasibility",
                to_status="uncertain",
                reason=reason,
            )
        return self.repository.transition(
            project_id=project_id,
            candidate_id=candidate_id,
            expected_from_status="validating_feasibility",
            to_status="validated_candidate",
            reason="All required validation gates passed; not a claim of global novelty",
        )

    def review_candidate(
        self,
        *,
        project_id: str,
        candidate_id: str,
        approve: bool,
        reason: str,
    ) -> dict[str, Any]:
        candidate = self.repository.candidate(project_id=project_id, candidate_id=candidate_id)
        if candidate is None:
            raise ValueError("Candidate was not found")
        if approve and candidate["status"] == "uncertain":
            if not self._source_quality_review_ready(candidate):
                raise ValueError("Uncertain candidate is missing a completed source-quality review path")
        elif approve and candidate["status"] != "validated_candidate":
            raise ValueError("Only a fully validated candidate can be reviewer-approved")
        if not approve and candidate["status"] not in {"validated_candidate", "uncertain"}:
            raise ValueError("Candidate is not awaiting reviewer disposition")
        return self.repository.transition(
            project_id=project_id,
            candidate_id=candidate_id,
            expected_from_status=candidate["status"],
            to_status="reviewer_approved" if approve else "reviewer_rejected",
            reason=reason,
        )

    def research_question(self, *, project_id: str, candidate_id: str) -> dict[str, Any]:
        candidate = self._validated(candidate_id, project_id)
        item = candidate["components_json"]
        return {
            "candidate_id": candidate_id,
            "research_question": (
                f"How does {item['model']['name']} perform on {item['dataset']['name']} "
                f"for {item['task']['name']} under the documented compatibility constraints?"
            ),
            "scope": "candidate derived from pinned graphs and externally checked; global novelty is not claimed",
        }

    def experiment(self, *, project_id: str, candidate_id: str) -> dict[str, Any]:
        candidate = self._validated(candidate_id, project_id)
        item = candidate["components_json"]
        return {
            "candidate_id": candidate_id,
            "experiment": {
                "model": item["model"]["name"],
                "dataset": item["dataset"]["name"],
                "task": item["task"]["name"],
                "controls": ["document preprocessing", "evaluation split", "random seed"],
                "metrics": item["dataset"]["properties"].get("metrics", []),
                "requires_human_protocol_review": True,
            },
        }

    def _generate(
        self,
        run: dict[str, Any],
        project_facts: list[dict[str, Any]],
        all_facts: list[dict[str, Any]],
        dataset_tasks: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        intents: list[dict[str, Any]] = []
        for facts in project_facts:
            for model in facts["models"]:
                for task in facts["tasks"]:
                    intents.append(
                        {
                            "model": model,
                            "task": task,
                            "paper_id": facts["paper_id"],
                            "source_quality": facts["source_quality"],
                        }
                    )
        observed = {
            (model["normalized"], dataset["normalized"], task["normalized"])
            for facts in all_facts
            for model in facts["models"]
            for dataset in facts["datasets"]
            for task in facts["tasks"]
        }
        generated: list[dict[str, Any]] = []
        seen: set[tuple[str, str, str]] = set()
        for intent in intents:
            for link in dataset_tasks:
                if link["task"]["normalized"] != intent["task"]["normalized"]:
                    continue
                key = (intent["model"]["normalized"], link["dataset"]["normalized"], intent["task"]["normalized"])
                if key in observed or key in seen:
                    continue
                evidence_papers = sorted({intent["paper_id"], *link["paper_ids"]})
                if len(evidence_papers) < 2:
                    continue
                seen.add(key)
                source_quality = self._combine_source_quality(
                    intent["source_quality"],
                    link.get("source_quality", {}),
                )
                components = {
                    "model": intent["model"],
                    "dataset": link["dataset"],
                    "task": intent["task"],
                    "evidence_paper_ids": evidence_papers,
                    "observation": "not_observed_in_pinned_graphs",
                    "source_scopes": sorted({"project", link["scope"]}),
                    "source_quality": source_quality,
                }
                generated.append(
                    self.repository.add_candidate(
                        run=run,
                        components=components,
                        scoped_statement=(
                            f"The combination {intent['model']['name']} + {link['dataset']['name']} + "
                            f"{intent['task']['name']} was not observed in the pinned graph versions."
                        ),
                        uncertainty="Internal graph absence is not evidence of global novelty.",
                    )
                )
        return generated

    @staticmethod
    def _experiment_facts(
        entities: list[dict[str, Any]],
        edges: list[dict[str, Any]],
        experiment_groups: list[dict[str, Any]],
        scope: str,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        by_id = {
            row["entity_id"]: {
                "entity_id": row["entity_id"],
                "type": row["snapshot_entity_type"],
                "name": row["snapshot_canonical_name"],
                "normalized": row["snapshot_normalized_name"],
                "properties": row["snapshot_properties_json"],
                "scope": scope,
            }
            for row in entities
        }
        edges_by_id = {edge["edge_assertion_id"]: edge for edge in edges}
        facts: list[dict[str, Any]] = []
        dataset_tasks: list[dict[str, Any]] = []
        for group in experiment_groups:
            group_edges = [
                edges_by_id[link["edge_assertion_id"]]
                for link in group["assertions"]
                if link["edge_assertion_id"] in edges_by_id
            ]
            discovery_edges = [
                edge
                for edge in group_edges
                if edge.get("snapshot_discovery_eligible", False)
                and edge.get("snapshot_asserted_by_paper_id") == group["paper_id"]
                and edge.get("snapshot_assertion_scope") in {"author_study", "baseline_evaluation"}
                and edge.get("snapshot_publication_status") != "retracted"
                and edge.get("snapshot_evidence_quality", "normal") != "blocked"
            ]
            if not discovery_edges:
                continue
            entity_ids = {
                item
                for edge in discovery_edges
                for item in (edge["snapshot_source_entity_id"], edge["snapshot_target_entity_id"])
            }
            if group.get("task_entity_id"):
                entity_ids.add(group["task_entity_id"])
            group_entities = [by_id[entity_id] for entity_id in entity_ids if entity_id in by_id]
            current = {
                "experiment_group_id": group["experiment_group_id"],
                "paper_id": group["paper_id"],
                "models": [entity for entity in group_entities if entity["type"] == "MODEL"],
                "datasets": [entity for entity in group_entities if entity["type"] == "DATASET"],
                "tasks": [entity for entity in group_entities if entity["type"] == "TASK"],
                "scope": scope,
                "source_quality": {
                    "publication_statuses": sorted(
                        {edge.get("snapshot_publication_status", "unknown") for edge in discovery_edges}
                    ),
                    "evidence_qualities": sorted(
                        {edge.get("snapshot_evidence_quality", "normal") for edge in discovery_edges}
                    ),
                },
            }
            facts.append(current)
            for dataset in current["datasets"]:
                for task in current["tasks"]:
                    dataset_tasks.append(
                        {
                            "dataset": dataset,
                            "task": task,
                            "paper_ids": [current["paper_id"]],
                            "scope": scope,
                            "source_quality": current["source_quality"],
                        }
                    )
        return facts, dataset_tasks

    def _current_source_edges(self, edges: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Do not reuse a sealed assertion after its source is retracted/blocked."""
        source_ids = {
            str(edge["snapshot_asserted_by_paper_id"]) for edge in edges if edge.get("snapshot_asserted_by_paper_id")
        }
        active = self.graphs.active_source_paper_ids(paper_ids=source_ids)
        return [edge for edge in edges if edge.get("snapshot_asserted_by_paper_id") in active]

    @staticmethod
    def _dataset_support_edges(
        entities: list[dict[str, Any]],
        edges: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        by_id = {
            row["entity_id"]: {
                "entity_id": row["entity_id"],
                "type": row["snapshot_entity_type"],
                "name": row["snapshot_canonical_name"],
                "normalized": row["snapshot_normalized_name"],
                "properties": row["snapshot_properties_json"],
                "scope": "shared",
            }
            for row in entities
        }
        links: list[dict[str, Any]] = []
        for edge in edges:
            if edge["snapshot_relation_type"] != "SUPPORTS_TASK":
                continue
            dataset = by_id.get(edge["snapshot_source_entity_id"])
            task = by_id.get(edge["snapshot_target_entity_id"])
            if dataset is None or task is None or dataset["type"] != "DATASET" or task["type"] != "TASK":
                continue
            paper_ids = sorted(
                {str(item.get("paper_id") or "") for item in edge["snapshot_evidence_json"] if item.get("paper_id")}
            )
            links.append(
                {
                    "dataset": dataset,
                    "task": task,
                    "paper_ids": paper_ids,
                    "scope": "shared",
                    "source_quality": {
                        "publication_statuses": ["unknown"],
                        "evidence_qualities": ["normal"],
                    },
                }
            )
        return links

    @classmethod
    def _combine_source_quality(cls, *sources: dict[str, Any]) -> dict[str, Any]:
        publication_statuses = sorted(
            {status for source in sources for status in source.get("publication_statuses", [])} or {"unknown"}
        )
        evidence_qualities = sorted(
            {quality for source in sources for quality in source.get("evidence_qualities", [])} or {"normal"}
        )
        return {
            "publication_statuses": publication_statuses,
            "evidence_qualities": evidence_qualities,
            "requires_reviewer": ("preprint" in publication_statuses or "caution" in evidence_qualities),
        }

    @classmethod
    def _has_counterevidence_signal(cls, paper: dict[str, Any]) -> bool:
        haystack = normalized_title(f"{paper.get('title', '')} {paper.get('abstract', '')}")
        return any(term in haystack for term in cls._COUNTEREVIDENCE_TERMS)

    @staticmethod
    def _source_quality_review_ready(candidate: dict[str, Any]) -> bool:
        if not candidate["components_json"].get("source_quality", {}).get("requires_reviewer"):
            return False
        statuses = {item["validator_type"]: item["status"] for item in candidate.get("validation_runs", [])}
        return (
            all(
                statuses.get(kind) == "passed"
                for kind in (
                    "novelty",
                    "compatibility",
                    "counterevidence",
                    "scientific_value",
                )
            )
            and statuses.get("feasibility") == "uncertain"
        )

    def _versions_queryable(self, candidate: dict[str, Any]) -> bool:
        graph = self.graphs.version(project_id=candidate["project_id"], graph_version_id=candidate["graph_version_id"])
        if not graph or graph["status"] != "published" or not graph["queryable"]:
            return False
        corpus = self.corpora.corpus(
            project_id=candidate["project_id"],
            corpus_version_id=graph["corpus_version_id"],
        )
        if not corpus or corpus["status"] != "ready" or not corpus["queryable"]:
            return False
        shared_id = candidate["shared_graph_version_id"]
        return not shared_id or self.shared.version(shared_graph_version_id=shared_id) is not None

    def _candidate_sources_active(self, candidate: dict[str, Any]) -> bool:
        paper_ids = {
            str(paper_id) for paper_id in candidate["components_json"].get("evidence_paper_ids", []) if paper_id
        }
        return bool(paper_ids) and paper_ids <= self.graphs.active_source_paper_ids(paper_ids=paper_ids)

    @staticmethod
    def _direct_combination(paper: dict[str, Any], components: dict[str, Any]) -> bool:
        haystack = normalized_title(f"{paper.get('title', '')} {paper.get('abstract', '')}")
        return all(normalized_title(components[key]["name"]) in haystack for key in ("model", "dataset", "task"))

    def _validated(self, candidate_id: str, project_id: str) -> dict[str, Any]:
        candidate = self.repository.candidate(project_id=project_id, candidate_id=candidate_id)
        if candidate is None or candidate["status"] not in {"validated_candidate", "reviewer_approved"}:
            raise ValueError("Research outputs require a validated candidate")
        return candidate
