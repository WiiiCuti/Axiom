"""Read-only access to sealed shared graph snapshots and reusable evidence."""

from __future__ import annotations

from typing import Any

from sqlalchemy import or_, select

from src.db.research_models import ScientificContentPolicy, ScientificPaper, ScientificPaperChunk
from src.db.session import session_scope
from src.db.shared_models import (
    ScientificEdgePromotion,
    ScientificEdgePromotionEvidence,
    SharedGraphEdgeSnapshot,
    SharedGraphEntitySnapshot,
    SharedGraphVersionPromotion,
    SharedScientificGraphVersion,
)


class SharedGraphRepository:
    def __init__(self, database_url: str) -> None:
        self.database_url = database_url

    def list_versions(self) -> list[dict[str, Any]]:
        with session_scope(self.database_url) as session:
            rows = (
                session.execute(
                    select(SharedScientificGraphVersion.__table__)
                    .where(
                        SharedScientificGraphVersion.status == "published",
                        SharedScientificGraphVersion.queryable.is_(True),
                    )
                    .order_by(SharedScientificGraphVersion.version_number.desc())
                )
                .mappings()
                .all()
            )
        return [dict(row) for row in rows]

    def version(self, *, shared_graph_version_id: str) -> dict[str, Any] | None:
        with session_scope(self.database_url) as session:
            row = (
                session.execute(
                    select(SharedScientificGraphVersion.__table__).where(
                        SharedScientificGraphVersion.shared_graph_version_id == shared_graph_version_id,
                        SharedScientificGraphVersion.status == "published",
                        SharedScientificGraphVersion.queryable.is_(True),
                    )
                )
                .mappings()
                .one_or_none()
            )
        return dict(row) if row else None

    def find_seed_entities(
        self,
        *,
        shared_graph_version_id: str,
        question: str,
        limit: int,
    ) -> list[dict[str, Any]]:
        self._require_queryable(shared_graph_version_id)
        normalized = " ".join(question.casefold().split())
        with session_scope(self.database_url) as session:
            rows = (
                session.execute(
                    select(SharedGraphEntitySnapshot.__table__)
                    .where(SharedGraphEntitySnapshot.shared_graph_version_id == shared_graph_version_id)
                    .order_by(SharedGraphEntitySnapshot.snapshot_normalized_name)
                )
                .mappings()
                .all()
            )
        return [dict(row) for row in rows if row["snapshot_normalized_name"] in normalized][:limit]

    def entity_snapshots(self, *, shared_graph_version_id: str) -> list[dict[str, Any]]:
        self._require_queryable(shared_graph_version_id)
        with session_scope(self.database_url) as session:
            rows = (
                session.execute(
                    select(SharedGraphEntitySnapshot.__table__).where(
                        SharedGraphEntitySnapshot.shared_graph_version_id == shared_graph_version_id
                    )
                )
                .mappings()
                .all()
            )
        return [dict(row) for row in rows]

    def edge_snapshots(self, *, shared_graph_version_id: str) -> list[dict[str, Any]]:
        self._require_queryable(shared_graph_version_id)
        with session_scope(self.database_url) as session:
            rows = (
                session.execute(
                    select(SharedGraphEdgeSnapshot.__table__).where(
                        SharedGraphEdgeSnapshot.shared_graph_version_id == shared_graph_version_id
                    )
                )
                .mappings()
                .all()
            )
        return [dict(row) for row in rows]

    def neighbors(
        self,
        *,
        shared_graph_version_id: str,
        entity_id: str,
        max_hops: int,
    ) -> dict[str, Any]:
        if max_hops not in {1, 2}:
            raise ValueError("Shared traversal supports one or two hops")
        self._require_queryable(shared_graph_version_id)
        frontier = {entity_id}
        visited = {entity_id}
        edges: dict[str, dict[str, Any]] = {}
        with session_scope(self.database_url) as session:
            for _ in range(max_hops):
                if not frontier:
                    break
                rows = (
                    session.execute(
                        select(SharedGraphEdgeSnapshot.__table__).where(
                            SharedGraphEdgeSnapshot.shared_graph_version_id == shared_graph_version_id,
                            or_(
                                SharedGraphEdgeSnapshot.snapshot_source_entity_id.in_(frontier),
                                SharedGraphEdgeSnapshot.snapshot_target_entity_id.in_(frontier),
                            ),
                        )
                    )
                    .mappings()
                    .all()
                )
                next_frontier: set[str] = set()
                for row in rows:
                    item = dict(row)
                    edges[item["promotion_id"]] = item
                    next_frontier.update((item["snapshot_source_entity_id"], item["snapshot_target_entity_id"]))
                next_frontier -= visited
                visited.update(next_frontier)
                frontier = next_frontier
        return {"entity_ids": sorted(visited), "edges": list(edges.values())}

    def contexts_for_promotions(
        self,
        *,
        shared_graph_version_id: str,
        promotion_ids: list[str],
    ) -> list[dict[str, Any]]:
        if not promotion_ids:
            return []
        self._require_queryable(shared_graph_version_id)
        with session_scope(self.database_url) as session:
            snapshots = (
                session.execute(
                    select(SharedGraphEdgeSnapshot).where(
                        SharedGraphEdgeSnapshot.shared_graph_version_id == shared_graph_version_id,
                        SharedGraphEdgeSnapshot.promotion_id.in_(promotion_ids),
                    )
                )
                .scalars()
                .all()
            )
            contexts: list[dict[str, Any]] = []
            for snapshot in snapshots:
                for evidence in snapshot.snapshot_evidence_json:
                    policy = session.get(ScientificContentPolicy, evidence["content_policy_id"])
                    chunk = session.get(ScientificPaperChunk, evidence["chunk_id"])
                    if (
                        policy is None
                        or policy.status != "active"
                        or policy.knowledge_scope != "shared"
                        or policy.approved_for_reuse_at is None
                        or chunk is None
                        or chunk.chunk_hash != evidence["chunk_hash"]
                    ):
                        continue
                    paper = session.get(ScientificPaper, chunk.paper_id)
                    if paper is None or paper.publication_status == "retracted" or paper.evidence_quality == "blocked":
                        continue
                    contexts.append(
                        {
                            "context_id": f"shared:{shared_graph_version_id}:{snapshot.promotion_id}:{chunk.chunk_id}",
                            "paper_id": paper.paper_id,
                            "chunk_id": chunk.chunk_id,
                            "content_policy_id": policy.content_policy_id,
                            "knowledge_scope": "shared",
                            "promotion_id": snapshot.promotion_id,
                            "edge_assertion_ids": [],
                            "graph_path": [
                                snapshot.snapshot_source_entity_id,
                                snapshot.snapshot_relation_type,
                                snapshot.snapshot_target_entity_id,
                            ],
                            "quote": evidence["quote"],
                            "source_url": paper.source_url,
                            "content_scope": "evidence",
                            "relevance_score": 1.0,
                            "section_name": chunk.section_name or "unknown",
                            "page_start": chunk.page_start,
                            "page_end": chunk.page_end,
                            "assertion_scope": "shared_reviewed",
                            "relation_role": "unknown",
                            "dataset_role": None,
                            "polarity": None,
                            "source_quality": {
                                "content_scope": "evidence",
                                "publication_status": paper.publication_status,
                                "evidence_quality": paper.evidence_quality,
                            },
                        }
                    )
        return contexts

    def search_library(
        self,
        *,
        shared_graph_version_id: str,
        query: str,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        if limit < 1 or limit > 50:
            raise ValueError("limit must be between 1 and 50")
        self._require_queryable(shared_graph_version_id)
        pattern = f"%{' '.join(query.split())}%"
        with session_scope(self.database_url) as session:
            rows = (
                session.execute(
                    select(
                        ScientificPaper.paper_id,
                        ScientificPaper.title,
                        ScientificPaper.abstract,
                        ScientificPaper.authors_json.label("authors"),
                        ScientificPaper.publication_year,
                        ScientificPaper.language,
                        ScientificPaper.doi_normalized,
                        ScientificPaper.source_url,
                        ScientificEdgePromotion.promotion_id,
                        ScientificContentPolicy.content_policy_id,
                        ScientificPaperChunk.chunk_id,
                        ScientificPaperChunk.chunk_hash,
                    )
                    .select_from(SharedGraphVersionPromotion)
                    .join(
                        ScientificEdgePromotion,
                        ScientificEdgePromotion.promotion_id == SharedGraphVersionPromotion.promotion_id,
                    )
                    .join(
                        ScientificEdgePromotionEvidence,
                        ScientificEdgePromotionEvidence.promotion_id == ScientificEdgePromotion.promotion_id,
                    )
                    .join(
                        ScientificPaperChunk,
                        ScientificPaperChunk.chunk_id == ScientificEdgePromotionEvidence.chunk_id,
                    )
                    .join(ScientificPaper, ScientificPaper.paper_id == ScientificPaperChunk.paper_id)
                    .join(
                        ScientificContentPolicy,
                        ScientificContentPolicy.content_policy_id == ScientificEdgePromotionEvidence.content_policy_id,
                    )
                    .where(
                        SharedGraphVersionPromotion.shared_graph_version_id == shared_graph_version_id,
                        ScientificEdgePromotion.status == "approved",
                        ScientificContentPolicy.status == "active",
                        ScientificContentPolicy.knowledge_scope == "shared",
                        ScientificContentPolicy.approved_for_reuse_at.is_not(None),
                        ScientificPaper.publication_status != "retracted",
                        ScientificPaper.evidence_quality != "blocked",
                        ScientificPaper.title.ilike(pattern),
                    )
                    .distinct(ScientificPaper.paper_id, ScientificEdgePromotion.promotion_id)
                    .limit(limit)
                )
                .mappings()
                .all()
            )
        return [
            {
                **dict(row),
                "year": row["publication_year"],
                "doi": row["doi_normalized"],
                "url": row["source_url"],
                "is_open_access": True,
            }
            for row in rows
        ]

    def list_promotions(self, *, source_project_id: str) -> list[dict[str, Any]]:
        with session_scope(self.database_url) as session:
            rows = (
                session.execute(
                    select(ScientificEdgePromotion.__table__)
                    .where(ScientificEdgePromotion.source_project_id == source_project_id)
                    .order_by(ScientificEdgePromotion.requested_at.desc())
                )
                .mappings()
                .all()
            )
        return [dict(row) for row in rows]

    def _require_queryable(self, shared_graph_version_id: str) -> None:
        if self.version(shared_graph_version_id=shared_graph_version_id) is None:
            raise ValueError("Shared graph version is not published and queryable")
