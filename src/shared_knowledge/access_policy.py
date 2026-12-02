"""Content authorization and shared-policy promotion without copying text."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import or_, select, update

from src.db.graph_models import ScientificGraphVersion
from src.db.models import WorkspaceMembership
from src.db.research_models import (
    ResearchCorpusPaper,
    ResearchCorpusVersion,
    ScientificContentAccessGrant,
    ScientificContentPolicy,
    ScientificPaperContent,
)
from src.db.session import session_scope
from src.db.shared_models import (
    ScientificEdgePromotionEvidence,
    SharedGraphVersionPromotion,
    SharedScientificGraphVersion,
)
from src.services.repositories.research_corpus import canonical_json, new_id, sha256

_REUSABLE_LICENSES = frozenset({"cc0-1.0", "cc-by-4.0", "cc-by-sa-4.0", "public-domain"})


class ContentAccessPolicyService:
    def __init__(self, database_url: str) -> None:
        self.database_url = database_url

    def authorize(
        self,
        *,
        content_policy_id: str,
        actor_id: str,
        project_id: str,
        grant_type: str = "read",
    ) -> bool:
        if grant_type not in {"read", "reuse"}:
            raise ValueError("Unsupported content grant type")
        with session_scope(self.database_url) as session:
            policy = session.get(ScientificContentPolicy, content_policy_id)
            if policy is None or policy.status != "active":
                return False
            if policy.knowledge_scope == "shared":
                return policy.approved_for_reuse_at is not None
            membership = session.execute(
                select(WorkspaceMembership).where(
                    WorkspaceMembership.project_id == policy.owner_project_id,
                    WorkspaceMembership.actor_id == actor_id,
                )
            ).scalar_one_or_none()
            if grant_type == "read" and policy.knowledge_scope == "project" and membership:
                return True
            if policy.knowledge_scope == "private" and membership and policy.created_by == actor_id:
                return True
            grant = session.execute(
                select(ScientificContentAccessGrant).where(
                    ScientificContentAccessGrant.content_policy_id == content_policy_id,
                    ScientificContentAccessGrant.grant_type == grant_type,
                    ScientificContentAccessGrant.revoked_at.is_(None),
                    or_(
                        ScientificContentAccessGrant.grantee_actor_id == actor_id,
                        ScientificContentAccessGrant.grantee_project_id == project_id,
                    ),
                )
            ).scalar_one_or_none()
            return grant is not None

    def promote_to_shared(
        self,
        *,
        content_policy_id: str,
        reviewer_id: str,
        project_id: str,
        policy_snapshot: dict[str, Any],
    ) -> dict[str, Any]:
        """Create a new shared policy pointing to the same immutable artifact.

        ``project_id`` is checked against the parent policy's owner so a
        reviewer in one project can't promote content they were never granted
        — this method had no HTTP caller before, so nothing enforced it yet.
        """
        with session_scope(self.database_url) as session:
            parent = session.get(ScientificContentPolicy, content_policy_id)
            if (
                parent is None
                or parent.status != "active"
                or parent.knowledge_scope == "shared"
                or parent.owner_project_id != project_id
            ):
                raise ValueError("An active project/private parent policy owned by this project is required")
            content = session.get(ScientificPaperContent, parent.content_id)
            if content is None:
                raise ValueError("Content artifact was not found")
            license_id = str(content.license_metadata_json.get("spdx_id") or "").casefold()
            reusable = bool(content.license_metadata_json.get("reuse_allowed")) or license_id in _REUSABLE_LICENSES
            if not reusable:
                raise ValueError("Content license does not explicitly permit shared reuse")
            existing = session.execute(
                select(ScientificContentPolicy).where(
                    ScientificContentPolicy.content_id == content.content_id,
                    ScientificContentPolicy.knowledge_scope == "shared",
                    ScientificContentPolicy.status == "active",
                )
            ).scalar_one_or_none()
            if existing:
                return self._row(existing)
            snapshot = {
                **policy_snapshot,
                "parent_content_policy_id": content_policy_id,
                "content_id": content.content_id,
                "content_hash": content.content_hash,
                "license_metadata": content.license_metadata_json,
            }
            policy = ScientificContentPolicy(
                content_policy_id=new_id("cpol"),
                content_id=content.content_id,
                parent_content_policy_id=content_policy_id,
                owner_project_id=None,
                knowledge_scope="shared",
                status="active",
                sharing_policy_hash=sha256(canonical_json(snapshot)),
                policy_snapshot_json=snapshot,
                approved_for_reuse_at=datetime.now(UTC),
                created_by=reviewer_id,
            )
            session.add(policy)
            session.flush()
            return self._row(policy)

    def revoke_policy(self, *, content_policy_id: str, revoked_by: str, reason: str) -> dict[str, int]:
        """Revoke future access and invalidate every derived query surface."""
        if not reason.strip():
            raise ValueError("A policy revocation reason is required")
        now = datetime.now(UTC)
        with session_scope(self.database_url) as session:
            policy = session.get(ScientificContentPolicy, content_policy_id)
            if policy is None or policy.status != "active":
                raise ValueError("Only an active content policy can be revoked")
            if policy.created_by != revoked_by:
                raise ValueError("Only the policy owner/reviewer may revoke this policy")
            policy.status = "revoked"
            policy.revoked_at = now
            corpus_ids = list(
                session.execute(
                    select(ResearchCorpusPaper.corpus_version_id).where(
                        ResearchCorpusPaper.content_policy_id == content_policy_id
                    )
                ).scalars()
            )
            corpus_count = session.execute(
                update(ResearchCorpusVersion)
                .where(
                    ResearchCorpusVersion.corpus_version_id.in_(corpus_ids),
                    ResearchCorpusVersion.queryable.is_(True),
                )
                .values(queryable=False, invalidated_at=now, invalidation_reason=reason.strip())
            ).rowcount
            graph_count = session.execute(
                update(ScientificGraphVersion)
                .where(
                    ScientificGraphVersion.corpus_version_id.in_(corpus_ids),
                    ScientificGraphVersion.queryable.is_(True),
                )
                .values(queryable=False, invalidated_at=now, invalidation_reason=reason.strip())
            ).rowcount
            shared_ids = list(
                session.execute(
                    select(SharedGraphVersionPromotion.shared_graph_version_id)
                    .join(
                        ScientificEdgePromotionEvidence,
                        ScientificEdgePromotionEvidence.promotion_id == SharedGraphVersionPromotion.promotion_id,
                    )
                    .where(ScientificEdgePromotionEvidence.content_policy_id == content_policy_id)
                ).scalars()
            )
            shared_count = session.execute(
                update(SharedScientificGraphVersion)
                .where(
                    SharedScientificGraphVersion.shared_graph_version_id.in_(shared_ids),
                    SharedScientificGraphVersion.queryable.is_(True),
                )
                .values(queryable=False, invalidated_at=now, invalidation_reason=reason.strip())
            ).rowcount
            return {
                "corpus_versions_invalidated": int(corpus_count or 0),
                "graph_versions_invalidated": int(graph_count or 0),
                "shared_graph_versions_invalidated": int(shared_count or 0),
            }

    def revoke_grant(self, *, content_access_grant_id: str, revoked_by: str, reason: str) -> dict[str, int]:
        """Revoke a project reuse grant and invalidate its derived artifacts.

        An actor-only grant has no project-level artifact dependency to infer, so
        it is simply revoked. A project grant is different: any corpus in that
        destination project that pinned the policy can no longer serve queries.
        """
        if not reason.strip():
            raise ValueError("A grant revocation reason is required")
        now = datetime.now(UTC)
        with session_scope(self.database_url) as session:
            grant = session.get(ScientificContentAccessGrant, content_access_grant_id)
            if grant is None or grant.revoked_at is not None:
                raise ValueError("Only an active content access grant can be revoked")
            if grant.granted_by != revoked_by:
                raise ValueError("Only the grant issuer may revoke this grant")
            grant.revoked_at = now
            if not grant.grantee_project_id:
                return {"corpus_versions_invalidated": 0, "graph_versions_invalidated": 0}
            corpus_ids = list(
                session.execute(
                    select(ResearchCorpusPaper.corpus_version_id)
                    .join(
                        ResearchCorpusVersion,
                        ResearchCorpusVersion.corpus_version_id == ResearchCorpusPaper.corpus_version_id,
                    )
                    .where(
                        ResearchCorpusPaper.content_policy_id == grant.content_policy_id,
                        ResearchCorpusVersion.project_id == grant.grantee_project_id,
                    )
                ).scalars()
            )
            corpus_count = session.execute(
                update(ResearchCorpusVersion)
                .where(
                    ResearchCorpusVersion.corpus_version_id.in_(corpus_ids),
                    ResearchCorpusVersion.queryable.is_(True),
                )
                .values(queryable=False, invalidated_at=now, invalidation_reason=reason.strip())
            ).rowcount
            graph_count = session.execute(
                update(ScientificGraphVersion)
                .where(
                    ScientificGraphVersion.corpus_version_id.in_(corpus_ids),
                    ScientificGraphVersion.queryable.is_(True),
                )
                .values(queryable=False, invalidated_at=now, invalidation_reason=reason.strip())
            ).rowcount
            return {
                "corpus_versions_invalidated": int(corpus_count or 0),
                "graph_versions_invalidated": int(graph_count or 0),
            }

    @staticmethod
    def _row(policy: ScientificContentPolicy) -> dict[str, Any]:
        return {
            "content_policy_id": policy.content_policy_id,
            "content_id": policy.content_id,
            "parent_content_policy_id": policy.parent_content_policy_id,
            "knowledge_scope": policy.knowledge_scope,
            "status": policy.status,
            "sharing_policy_hash": policy.sharing_policy_hash,
        }
