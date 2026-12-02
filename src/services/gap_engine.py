"""Bounded research-gap candidates from graph structure and corpus evidence."""

from __future__ import annotations

from typing import Any

from src.scientific_graph.repository import ScientificGraphRepository
from src.services.research_vector_store import ResearchVectorStore
from src.services.vector_store import VectorStoreError

GAP_EVIDENCE_SECTIONS = frozenset({"future work", "limitations"})


class GapEngine:
    def __init__(self, database_url: str) -> None:
        self.graphs = ScientificGraphRepository(database_url)
        try:
            self.vectors: ResearchVectorStore | None = ResearchVectorStore(database_url=database_url)
        except VectorStoreError:
            self.vectors = None

    async def detect_gaps(
        self,
        *,
        project_id: str,
        graph_version_id: str,
        corpus_version_id: str,
        topic: str,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """Return structural candidates plus author-stated evidence when available."""
        structural = self._find_missing_evaluations(project_id, graph_version_id)
        try:
            textual = await self._find_gap_evidence(
                project_id=project_id,
                corpus_version_id=corpus_version_id,
                query=topic,
            )
        except VectorStoreError:
            textual = []

        results: list[dict[str, Any]] = []
        for gap in structural:
            supporting = [
                chunk
                for chunk in textual
                if gap["subject"].casefold() in str(chunk.get("chunk_text") or "").casefold()
                or gap["object"].casefold() in str(chunk.get("chunk_text") or "").casefold()
            ]
            results.append(
                {
                    "gap_type": "missing_evaluation",
                    "description": f"{gap['subject']} has no observed EVALUATES_ON relation to {gap['object']} in this corpus.",
                    "confidence": "HIGH" if supporting else "MEDIUM",
                    "evidence_chunks": supporting[:3],
                }
            )

        used_chunks = {str(chunk.get("chunk_id")) for result in results for chunk in result["evidence_chunks"]}
        for chunk in textual:
            if str(chunk.get("chunk_id")) in used_chunks:
                continue
            results.append(
                {
                    "gap_type": "textual_mention",
                    "description": str(chunk.get("chunk_text") or "")[:300],
                    "confidence": "LOW",
                    "evidence_chunks": [chunk],
                }
            )

        order = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
        results.sort(key=lambda result: order[result["confidence"]])
        return results[:limit]

    async def enrich_gaps(
        self,
        *,
        project_id: str,
        graph_version_id: str,
        corpus_version_id: str,
        gaps: list[dict[str, Any]],
    ) -> dict[str, dict[str, str]]:
        """Attach graph-derived classification to grounded review gap candidates."""
        candidates = await self.detect_gaps(
            project_id=project_id,
            graph_version_id=graph_version_id,
            corpus_version_id=corpus_version_id,
            topic=" ".join(str(gap.get("aspect") or "") for gap in gaps),
        )
        enriched: dict[str, dict[str, str]] = {}
        for gap in gaps:
            aspect = str(gap.get("aspect") or "").casefold()
            candidate = next(
                (item for item in candidates if aspect and aspect in item["description"].casefold()),
                None,
            )
            if candidate is None:
                continue
            enriched[str(gap["gap_id"])] = {
                "gap_type": "evaluation" if candidate["gap_type"] == "missing_evaluation" else "topical",
                "confidence": str(candidate["confidence"]).lower(),
            }
        return enriched

    def detect_from_shared_graph(
        self,
        *,
        shared_graph_version_id: str,
        topic: str,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """Return structural missing-evaluation candidates from a shared graph."""
        from src.shared_knowledge.shared_graph_repository import SharedGraphRepository

        shared = SharedGraphRepository(self.graphs.database_url)
        entities = shared.entity_snapshots(shared_graph_version_id=shared_graph_version_id)
        edges = shared.edge_snapshots(shared_graph_version_id=shared_graph_version_id)
        topic_lower = topic.casefold()
        methods = [
            entity
            for entity in entities
            if entity.get("snapshot_entity_type") == "METHOD"
            and topic_lower in str(entity.get("snapshot_canonical_name") or "").casefold()
        ]
        datasets = [entity for entity in entities if entity.get("snapshot_entity_type") == "DATASET"]
        evaluated = {
            (edge["snapshot_source_entity_id"], edge["snapshot_target_entity_id"])
            for edge in edges
            if edge.get("snapshot_relation_type") == "EVALUATES_ON"
        }
        return [
            {
                "gap_type": "missing_evaluation",
                "method": {"entity_id": method["entity_id"], "canonical_name": method["snapshot_canonical_name"]},
                "dataset": {"entity_id": dataset["entity_id"], "canonical_name": dataset["snapshot_canonical_name"]},
                "confidence": "high",
                "description": (
                    f"{method['snapshot_canonical_name']} has no EVALUATES_ON relation "
                    f"to {dataset['snapshot_canonical_name']} in shared corpus."
                ),
            }
            for method in methods
            for dataset in datasets
            if (method["entity_id"], dataset["entity_id"]) not in evaluated
        ][:limit]

    def _find_missing_evaluations(
        self,
        project_id: str,
        graph_version_id: str,
    ) -> list[dict[str, str]]:
        entities = self.graphs.entity_snapshots(
            project_id=project_id,
            graph_version_id=graph_version_id,
        )
        methods = [entity for entity in entities if entity.get("snapshot_entity_type") == "METHOD"]
        datasets = [entity for entity in entities if entity.get("snapshot_entity_type") == "DATASET"]
        evaluated = {
            (edge["snapshot_source_entity_id"], edge["snapshot_target_entity_id"])
            for edge in self.graphs.edge_snapshots(
                project_id=project_id,
                graph_version_id=graph_version_id,
            )
            if edge.get("snapshot_relation_type") == "EVALUATES_ON" and edge.get("snapshot_answer_eligible", True)
        }
        return [
            {
                "subject": str(method["snapshot_canonical_name"]),
                "object": str(dataset["snapshot_canonical_name"]),
            }
            for method in methods
            for dataset in datasets
            if (method["entity_id"], dataset["entity_id"]) not in evaluated
        ][:20]

    async def _find_gap_evidence(
        self,
        *,
        project_id: str,
        corpus_version_id: str,
        query: str,
    ) -> list[dict[str, Any]]:
        if self.vectors is None:
            return []
        chunks = await self.vectors.query_evidence(
            project_id=project_id,
            corpus_version_id=corpus_version_id,
            query=query,
            limit=10,
        )
        return [chunk for chunk in chunks if str(chunk.get("section_name") or "").casefold() in GAP_EVIDENCE_SECTIONS]
