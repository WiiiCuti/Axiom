"""Reviewer-gated promotion into immutable, cumulative shared graph versions."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import func, select

from src.db.discovery_models import ScientificCandidate, ScientificCandidateStatusHistory
from src.db.graph_models import ScientificEdgeAssertion, ScientificEdgeEvidence, ScientificEntity
from src.db.research_models import ScientificContentPolicy, ScientificPaperChunk
from src.db.session import session_scope
from src.db.shared_models import (
    ScientificEdgePromotion,
    ScientificEdgePromotionEvidence,
    ScientificEntityPromotion,
    SharedGraphEdgeSnapshot,
    SharedGraphEntitySnapshot,
    SharedGraphVersionPromotion,
    SharedGraphVersionRevocationEvent,
    SharedScientificGraphVersion,
)
from src.services.repositories.research_corpus import ResearchContentRepository, canonical_json, new_id, sha256


class KnowledgePromotionService:
    """Promote reviewed project assertions without copying their source text."""

    def __init__(self, database_url: str) -> None:
        self.database_url = database_url
        self.workflows = ResearchContentRepository(database_url)

    def propose_edge(
        self,
        *,
        project_id: str,
        edge_assertion_id: str,
        requested_by: str,
    ) -> dict[str, Any]:
        """Validate policy/evidence and create a proposal waiting for reviewer approval."""
        job = self.enqueue_edge_proposal(
            project_id=project_id,
            edge_assertion_id=edge_assertion_id,
            requested_by=requested_by,
        )
        self.workflows.set_workflow_status(job_id=job["job_id"], status="running")
        return self._prepare_proposal(
            job=job,
            project_id=project_id,
            edge_assertion_id=edge_assertion_id,
            requested_by=requested_by,
        )

    def enqueue_edge_proposal(
        self,
        *,
        project_id: str,
        edge_assertion_id: str,
        requested_by: str,
    ) -> dict[str, Any]:
        """Create a leaseable proposal job for the durable worker."""
        return self.workflows.create_workflow_job(
            project_id=project_id,
            requested_by=requested_by,
            job_type="knowledge_promotion",
            dedupe_key=edge_assertion_id,
            input_json={"edge_assertion_id": edge_assertion_id},
            checkpoint_thread_id=f"promotion:{project_id}:{edge_assertion_id}",
        )

    def resume_job(self, *, project_id: str, job_id: str) -> dict[str, Any]:
        """Resume a claimed promotion/revocation workflow after a worker lease."""
        job = self.workflows.workflow_job(project_id=project_id, job_id=job_id)
        if job is None or job["job_type"] != "knowledge_promotion" or job["status"] != "running":
            raise ValueError("Promotion workflow is not running")
        values = job["input_json"]
        if "edge_assertion_id" in values:
            return self._prepare_proposal(
                job=job,
                project_id=project_id,
                edge_assertion_id=str(values["edge_assertion_id"]),
                requested_by=str(job["requested_by"]),
            )
        if "promotion_id" in values:
            return self._execute_revoke(
                job=job,
                project_id=project_id,
                promotion_id=str(values["promotion_id"]),
                reviewer_id=str(job["requested_by"]),
                reason=str(values["reason"]),
            )
        raise ValueError("Promotion workflow has unsupported input")

    def _prepare_proposal(
        self,
        *,
        job: dict[str, Any],
        project_id: str,
        edge_assertion_id: str,
        requested_by: str,
    ) -> dict[str, Any]:
        try:
            with session_scope(self.database_url) as session:
                edge = self._reviewed_project_edge(session, project_id, edge_assertion_id)
                source = session.get(ScientificEntity, edge.source_entity_id)
                target = session.get(ScientificEntity, edge.target_entity_id)
                if source is None or target is None:
                    raise ValueError("Promotion endpoint is missing")
                shared_source = self._shared_entity(session, source, project_id, requested_by)
                shared_target = self._shared_entity(session, target, project_id, requested_by)
                evidence_snapshot, policy_links = self._eligible_evidence(session, edge_assertion_id)
                snapshot = {
                    "source_entity_id": shared_source.entity_id,
                    "relation_type": edge.relation_type,
                    "target_entity_id": shared_target.entity_id,
                    "source_assertion_hash": edge.assertion_hash,
                    "evidence": evidence_snapshot,
                }
                promotion = ScientificEdgePromotion(
                    promotion_id=new_id("promotion"),
                    source_project_id=project_id,
                    source_edge_assertion_id=edge_assertion_id,
                    shared_source_entity_id=shared_source.entity_id,
                    shared_target_entity_id=shared_target.entity_id,
                    relation_type=edge.relation_type,
                    promotion_hash=sha256(canonical_json(snapshot)),
                    status="reviewer_review",
                    promotion_snapshot_json=snapshot,
                    policy_result_json={"eligible": True, "checked_at": datetime.now(UTC).isoformat()},
                    promotion_job_id=job["job_id"],
                    requested_by=requested_by,
                )
                session.add(promotion)
                session.flush()
                for evidence, chunk_hash, policy_id in policy_links:
                    session.add(
                        ScientificEdgePromotionEvidence(
                            id=new_id("promotion_evidence"),
                            promotion_id=promotion.promotion_id,
                            edge_evidence_id=evidence.edge_evidence_id,
                            content_id=evidence.content_id,
                            chunk_id=evidence.chunk_id,
                            content_policy_id=policy_id,
                            chunk_hash_snapshot=chunk_hash,
                            quote_snapshot=evidence.quote,
                        )
                    )
                promotion_id = promotion.promotion_id
            self.workflows.set_workflow_status(job_id=job["job_id"], status="hitl_waiting")
            return {"job_id": job["job_id"], "promotion_id": promotion_id, "status": "reviewer_review"}
        except Exception as exc:
            self._fail_job(job["job_id"], exc)
            raise

    def review_proposal(
        self,
        *,
        project_id: str,
        promotion_id: str,
        reviewer_id: str,
        approve: bool,
    ) -> dict[str, Any]:
        """Approve/reject one proposal; approval publishes the next cumulative version."""
        try:
            with session_scope(self.database_url) as session:
                promotion = session.get(ScientificEdgePromotion, promotion_id)
                if (
                    promotion is None
                    or promotion.source_project_id != project_id
                    or promotion.status != "reviewer_review"
                ):
                    raise ValueError("Promotion proposal is not awaiting review")
                promotion.reviewed_by = reviewer_id
                promotion.reviewed_at = datetime.now(UTC)
                if not approve:
                    promotion.status = "rejected"
                    job_id = promotion.promotion_job_id
                    result = {"job_id": job_id, "promotion_id": promotion_id, "status": "rejected"}
                else:
                    self._validate_saved_evidence(session, promotion)
                    promotion.status = "approved"
                    session.flush()
                    result = {
                        "job_id": promotion.promotion_job_id,
                        "promotion_id": promotion_id,
                        **self._publish_next_shared_version(
                            session, actor_id=reviewer_id, job_id=promotion.promotion_job_id
                        ),
                    }
                    job_id = promotion.promotion_job_id
            self.workflows.set_workflow_status(
                job_id=job_id,
                status="completed" if approve else "cancelled",
                result_resource_type="shared_graph_version" if approve else "promotion",
                result_resource_id=result.get("shared_graph_version_id", promotion_id),
            )
            return result
        except Exception as exc:
            job_id = self._promotion_job_id(promotion_id)
            if job_id:
                self._fail_job(job_id, exc)
            raise

    def promote_edge(
        self,
        *,
        project_id: str,
        edge_assertion_id: str,
        reviewer_id: str,
    ) -> dict[str, Any]:
        """Compatibility helper for an explicit reviewer performing both steps."""
        proposal = self.propose_edge(
            project_id=project_id, edge_assertion_id=edge_assertion_id, requested_by=reviewer_id
        )
        return self.review_proposal(
            project_id=project_id,
            promotion_id=proposal["promotion_id"],
            reviewer_id=reviewer_id,
            approve=True,
        )

    def revoke_promotion(
        self,
        *,
        project_id: str,
        promotion_id: str,
        reviewer_id: str,
        reason: str,
    ) -> dict[str, Any]:
        """Invalidate the containing version and publish a replacement without the edge."""
        if not reason.strip():
            raise ValueError("A revocation reason is required")
        job = self.enqueue_revocation(
            project_id=project_id,
            promotion_id=promotion_id,
            reviewer_id=reviewer_id,
            reason=reason,
        )
        self.workflows.set_workflow_status(job_id=job["job_id"], status="running")
        return self._execute_revoke(
            job=job,
            project_id=project_id,
            promotion_id=promotion_id,
            reviewer_id=reviewer_id,
            reason=reason,
        )

    def enqueue_revocation(
        self,
        *,
        project_id: str,
        promotion_id: str,
        reviewer_id: str,
        reason: str,
    ) -> dict[str, Any]:
        """Create a leaseable revocation job for the durable worker."""
        if not reason.strip():
            raise ValueError("A revocation reason is required")
        return self.workflows.create_workflow_job(
            project_id=project_id,
            requested_by=reviewer_id,
            job_type="knowledge_promotion",
            dedupe_key=f"revoke:{promotion_id}",
            input_json={"promotion_id": promotion_id, "reason": reason},
            checkpoint_thread_id=f"promotion-revoke:{promotion_id}",
        )

    def _execute_revoke(
        self,
        *,
        job: dict[str, Any],
        project_id: str,
        promotion_id: str,
        reviewer_id: str,
        reason: str,
    ) -> dict[str, Any]:
        try:
            with session_scope(self.database_url) as session:
                promotion = session.get(ScientificEdgePromotion, promotion_id)
                if promotion is None or promotion.source_project_id != project_id or promotion.status != "approved":
                    raise ValueError("Only an approved project promotion can be revoked")
                current = session.execute(
                    select(SharedScientificGraphVersion)
                    .join(
                        SharedGraphVersionPromotion,
                        SharedGraphVersionPromotion.shared_graph_version_id
                        == SharedScientificGraphVersion.shared_graph_version_id,
                    )
                    .where(
                        SharedGraphVersionPromotion.promotion_id == promotion_id,
                        SharedScientificGraphVersion.status == "published",
                    )
                    .order_by(SharedScientificGraphVersion.version_number.desc())
                    .limit(1)
                ).scalar_one_or_none()
                if current is None:
                    raise ValueError("Promotion is not part of a published shared graph")
                promotion.status = "revoked"
                promotion.revoked_at = datetime.now(UTC)
                current.queryable = False
                current.contains_revoked_promotion = True
                current.invalidated_at = datetime.now(UTC)
                current.invalidation_reason = reason.strip()
                session.flush()
                published = self._publish_next_shared_version(session, actor_id=reviewer_id, job_id=job["job_id"])
                session.add(
                    SharedGraphVersionRevocationEvent(
                        event_id=new_id("revocation"),
                        shared_graph_version_id=current.shared_graph_version_id,
                        promotion_id=promotion_id,
                        revoked_by=reviewer_id,
                        revocation_reason=reason.strip(),
                        new_version_id=published["shared_graph_version_id"],
                    )
                )
            self.workflows.set_workflow_status(
                job_id=job["job_id"],
                status="completed",
                result_resource_type="shared_graph_version",
                result_resource_id=published["shared_graph_version_id"],
            )
            return {"job_id": job["job_id"], "promotion_id": promotion_id, **published}
        except Exception as exc:
            self._fail_job(job["job_id"], exc)
            raise

    @staticmethod
    def _reviewed_project_edge(
        session: Any,
        project_id: str,
        edge_assertion_id: str,
    ) -> ScientificEdgeAssertion:
        edge = session.get(ScientificEdgeAssertion, edge_assertion_id)
        if edge is None or edge.project_id != project_id or edge.status != "reviewer_approved":
            raise ValueError("Promotion requires a reviewer-approved project edge")
        return edge

    @staticmethod
    def _eligible_evidence(
        session: Any,
        edge_assertion_id: str,
    ) -> tuple[list[dict[str, Any]], list[tuple[ScientificEdgeEvidence, str, str]]]:
        rows = session.execute(
            select(ScientificEdgeEvidence, ScientificPaperChunk.chunk_hash)
            .join(ScientificPaperChunk, ScientificPaperChunk.chunk_id == ScientificEdgeEvidence.chunk_id)
            .where(
                ScientificEdgeEvidence.edge_assertion_id == edge_assertion_id,
                ScientificEdgeEvidence.exact_match_valid.is_(True),
            )
            .order_by(ScientificEdgeEvidence.edge_evidence_id)
        ).all()
        if not rows:
            raise ValueError("Promotion has no exact evidence")
        snapshot: list[dict[str, Any]] = []
        links: list[tuple[ScientificEdgeEvidence, str, str]] = []
        for evidence, chunk_hash in rows:
            policy = session.execute(
                select(ScientificContentPolicy).where(
                    ScientificContentPolicy.content_id == evidence.content_id,
                    ScientificContentPolicy.knowledge_scope == "shared",
                    ScientificContentPolicy.status == "active",
                    ScientificContentPolicy.approved_for_reuse_at.is_not(None),
                )
            ).scalar_one_or_none()
            if policy is None:
                raise ValueError("Evidence content lacks an active shared policy")
            snapshot.append(
                {
                    "evidence_id": evidence.edge_evidence_id,
                    "paper_id": evidence.paper_id,
                    "content_id": evidence.content_id,
                    "chunk_id": evidence.chunk_id,
                    "chunk_hash": chunk_hash,
                    "quote": evidence.quote,
                    "content_policy_id": policy.content_policy_id,
                }
            )
            links.append((evidence, chunk_hash, policy.content_policy_id))
        return snapshot, links

    @staticmethod
    def _validate_saved_evidence(session: Any, promotion: ScientificEdgePromotion) -> None:
        rows = session.execute(
            select(ScientificEdgePromotionEvidence, ScientificContentPolicy, ScientificPaperChunk)
            .join(
                ScientificContentPolicy,
                ScientificContentPolicy.content_policy_id == ScientificEdgePromotionEvidence.content_policy_id,
            )
            .join(ScientificPaperChunk, ScientificPaperChunk.chunk_id == ScientificEdgePromotionEvidence.chunk_id)
            .where(ScientificEdgePromotionEvidence.promotion_id == promotion.promotion_id)
        ).all()
        if not rows:
            raise ValueError("Promotion evidence snapshot is empty")
        for evidence, policy, chunk in rows:
            if (
                policy.status != "active"
                or policy.knowledge_scope != "shared"
                or policy.approved_for_reuse_at is None
                or chunk.chunk_hash != evidence.chunk_hash_snapshot
                or evidence.quote_snapshot not in chunk.chunk_text
            ):
                raise ValueError("Promotion evidence or reuse policy changed before approval")

    @staticmethod
    def _shared_entity(
        session: Any,
        source: ScientificEntity,
        project_id: str,
        reviewer_id: str,
    ) -> ScientificEntity:
        if source.knowledge_scope == "shared":
            return source
        shared = session.execute(
            select(ScientificEntity).where(
                ScientificEntity.knowledge_scope == "shared",
                ScientificEntity.entity_type == source.entity_type,
                ScientificEntity.normalized_name == source.normalized_name,
                ScientificEntity.status == "active",
            )
        ).scalar_one_or_none()
        if shared is None:
            shared = ScientificEntity(
                entity_id=new_id("shared_ent"),
                origin_project_id=None,
                knowledge_scope="shared",
                entity_type=source.entity_type,
                canonical_name=source.canonical_name,
                normalized_name=source.normalized_name,
                properties_json={},
                status="active",
            )
            session.add(shared)
            session.flush()
            resolution_method = "reviewer_create"
        else:
            resolution_method = "exact_shared"
        existing = session.execute(
            select(ScientificEntityPromotion).where(
                ScientificEntityPromotion.source_entity_id == source.entity_id,
                ScientificEntityPromotion.status == "approved",
            )
        ).scalar_one_or_none()
        if existing is None:
            promotion_hash = sha256(canonical_json({"source": source.entity_id, "shared": shared.entity_id}))
            session.add(
                ScientificEntityPromotion(
                    entity_promotion_id=new_id("entity_promotion"),
                    source_project_id=project_id,
                    source_entity_id=source.entity_id,
                    shared_entity_id=shared.entity_id,
                    promotion_hash=promotion_hash,
                    resolution_method=resolution_method,
                    status="approved",
                    reviewed_by=reviewer_id,
                    review_snapshot_json={
                        "source_name": source.canonical_name,
                        "shared_name": shared.canonical_name,
                    },
                )
            )
        elif existing.shared_entity_id != shared.entity_id:
            raise ValueError("Project entity is already mapped to another shared entity")
        return shared

    @classmethod
    def _publish_next_shared_version(
        cls,
        session: Any,
        *,
        actor_id: str,
        job_id: str,
    ) -> dict[str, Any]:
        promotions = list(
            session.execute(
                select(ScientificEdgePromotion)
                .where(ScientificEdgePromotion.status == "approved")
                .order_by(ScientificEdgePromotion.promotion_id)
            ).scalars()
        )
        number = session.execute(
            select(func.coalesce(func.max(SharedScientificGraphVersion.version_number), 0) + 1)
        ).scalar_one()
        previous = session.execute(
            select(SharedScientificGraphVersion)
            .where(SharedScientificGraphVersion.status == "published")
            .order_by(SharedScientificGraphVersion.version_number.desc())
            .limit(1)
        ).scalar_one_or_none()

        entities: dict[str, ScientificEntity] = {}
        edge_payloads: list[dict[str, Any]] = []
        for promotion in promotions:
            cls._validate_saved_evidence(session, promotion)
            source = session.get(ScientificEntity, promotion.shared_source_entity_id)
            target = session.get(ScientificEntity, promotion.shared_target_entity_id)
            if (
                source is None
                or target is None
                or source.knowledge_scope != "shared"
                or target.knowledge_scope != "shared"
            ):
                raise ValueError("Shared promotion endpoint is invalid")
            entities[source.entity_id] = source
            entities[target.entity_id] = target
            edge_payloads.append(
                {
                    "promotion_id": promotion.promotion_id,
                    "promotion_hash": promotion.promotion_hash,
                    "source_entity_id": source.entity_id,
                    "relation_type": promotion.relation_type,
                    "target_entity_id": target.entity_id,
                    "evidence": promotion.promotion_snapshot_json["evidence"],
                }
            )

        graph_payload = {
            "entities": [
                {
                    "entity_id": entity.entity_id,
                    "entity_type": entity.entity_type,
                    "canonical_name": entity.canonical_name,
                    "normalized_name": entity.normalized_name,
                    "properties": entity.properties_json,
                }
                for entity in sorted(entities.values(), key=lambda item: item.entity_id)
            ],
            "edges": edge_payloads,
        }
        version = SharedScientificGraphVersion(
            shared_graph_version_id=new_id("shared_graph"),
            parent_shared_graph_version_id=previous.shared_graph_version_id if previous else None,
            version_number=number,
            graph_hash=sha256(canonical_json(graph_payload)),
            status="building",
            promotion_count=len(promotions),
            created_by_job_id=job_id,
            created_by=actor_id,
        )
        session.add(version)
        session.flush()
        for promotion in promotions:
            session.add(
                SharedGraphVersionPromotion(
                    shared_graph_version_id=version.shared_graph_version_id,
                    promotion_id=promotion.promotion_id,
                )
            )
        for entity in entities.values():
            session.add(
                SharedGraphEntitySnapshot(
                    shared_graph_version_id=version.shared_graph_version_id,
                    entity_id=entity.entity_id,
                    snapshot_entity_type=entity.entity_type,
                    snapshot_canonical_name=entity.canonical_name,
                    snapshot_normalized_name=entity.normalized_name,
                    snapshot_properties_json=entity.properties_json,
                    snapshot_status="active",
                )
            )
        session.flush()
        for payload in edge_payloads:
            session.add(
                SharedGraphEdgeSnapshot(
                    shared_graph_version_id=version.shared_graph_version_id,
                    promotion_id=payload["promotion_id"],
                    snapshot_source_entity_id=payload["source_entity_id"],
                    snapshot_relation_type=payload["relation_type"],
                    snapshot_target_entity_id=payload["target_entity_id"],
                    snapshot_promotion_hash=payload["promotion_hash"],
                    snapshot_evidence_json=payload["evidence"],
                )
            )
        session.flush()
        version.status = "published"
        version.queryable = True
        version.published_at = datetime.now(UTC)
        if previous:
            previous.status = "superseded"
            previous.queryable = False
            stale_candidates = list(
                session.execute(
                    select(ScientificCandidate)
                    .where(
                        ScientificCandidate.shared_graph_version_id == previous.shared_graph_version_id,
                        ScientificCandidate.status != "stale",
                    )
                    .with_for_update()
                ).scalars()
            )
            for candidate in stale_candidates:
                prior_status = candidate.status
                candidate.status = "stale"
                candidate.updated_at = datetime.now(UTC)
                session.add(
                    ScientificCandidateStatusHistory(
                        id=new_id("candidate_history"),
                        candidate_id=candidate.candidate_id,
                        from_status=prior_status,
                        to_status="stale",
                        transition_reason="Pinned shared graph version was superseded",
                        triggered_by_job=job_id,
                    )
                )
        return {
            "shared_graph_version_id": version.shared_graph_version_id,
            "graph_hash": version.graph_hash,
            "promotion_count": version.promotion_count,
            "status": "published",
        }

    def _promotion_job_id(self, promotion_id: str) -> str | None:
        with session_scope(self.database_url) as session:
            return session.execute(
                select(ScientificEdgePromotion.promotion_job_id).where(
                    ScientificEdgePromotion.promotion_id == promotion_id
                )
            ).scalar_one_or_none()

    def _fail_job(self, job_id: str, exc: Exception) -> None:
        self.workflows.fail_or_requeue_workflow(
            job_id=job_id,
            error_code=type(exc).__name__,
            error_detail=str(exc),
        )
