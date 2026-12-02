from __future__ import annotations

import hashlib
import json
import secrets
import threading
from contextlib import nullcontext
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

from sqlalchemy import and_, delete, func, literal, or_, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert

from src.config import get_settings
from src.db.models import (
    WorkspaceActionProposal,
    WorkspaceActor,
    WorkspaceAuditEvent,
    WorkspaceConversation,
    WorkspaceEvent,
    WorkspaceGap,
    WorkspaceGapDecision,
    WorkspaceInvitation,
    WorkspaceMembership,
    WorkspaceMemory,
    WorkspaceMessage,
    WorkspaceMessageCitation,
    WorkspaceProject,
    WorkspaceReportVersion,
    WorkspaceResearchPlan,
    WorkspaceReviewAssignment,
    WorkspaceReviewerFeedback,
    WorkspaceReviewJob,
    WorkspaceReviewSubmission,
    WorkspaceSession,
)
from src.db.research_models import ResearchClaim, ResearchEvidenceLedgerEntry
from src.db.session import session_scope
from src.services.repositories.database import is_postgres_url, run_migrations


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex}"


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def content_hash(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def _loads(value: str | None, default: Any) -> Any:
    return json.loads(value) if value else default


_COUNTER_SEARCH_ATTEMPT_FIELDS = (
    "requested_query",
    "executed_query",
    "successful_sources",
    "failed_sources",
    "warnings",
    "result_count",
    "candidate_count",
    "internal_conflict_count",
    "error",
)


def counter_search_evidence_entries(report: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten Phase A/B evidence from one report into immutable snapshots.

    This is intentionally a projection, not a new evidence source. It neither
    searches, downloads, nor adds any candidate to the research corpus.
    """
    entries: list[dict[str, Any]] = []
    for gap in report.get("potential_gaps") or []:
        if not isinstance(gap, dict):
            continue
        gap_id = str(gap.get("gap_id") or "") or None
        status = str(gap.get("verification_status") or "") or None
        context = {
            "aspect": gap.get("aspect"),
            "scope_statement": gap.get("scope_statement"),
            "counter_search_query": gap.get("counter_search_query"),
        }
        for attempt_index, attempt in enumerate(gap.get("counter_search_attempts") or []):
            if not isinstance(attempt, dict):
                continue
            payload = {key: attempt.get(key) for key in _COUNTER_SEARCH_ATTEMPT_FIELDS if key in attempt}
            entries.append(
                {
                    "gap_id": gap_id,
                    "paper_id": None,
                    "entry_type": "counter_search_attempt",
                    "verification_status": status,
                    "relation": None,
                    "evidence_quote": None,
                    "quote_validated": None,
                    "payload_json": {**context, "attempt_index": attempt_index, **payload},
                }
            )
        for entry_type, field in (
            ("counter_evidence_candidate", "counter_evidence_candidates"),
            ("internal_consistency_conflict", "internal_consistency_conflicts"),
        ):
            for candidate in gap.get(field) or []:
                if not isinstance(candidate, dict):
                    continue
                entries.append(
                    {
                        "gap_id": gap_id,
                        "paper_id": str(candidate.get("paper_id") or "") or None,
                        "entry_type": entry_type,
                        "verification_status": status,
                        "relation": None,
                        "evidence_quote": None,
                        "quote_validated": None,
                        "payload_json": {**context, "candidate": dict(candidate)},
                    }
                )
        candidates_by_id = {
            str(candidate.get("paper_id")): candidate
            for candidate in gap.get("counter_evidence_candidates") or []
            if isinstance(candidate, dict) and candidate.get("paper_id")
        }
        for adjudication in gap.get("counter_evidence_adjudications") or []:
            if not isinstance(adjudication, dict):
                continue
            paper_id = str(adjudication.get("paper_id") or "") or None
            entries.append(
                {
                    "gap_id": gap_id,
                    "paper_id": paper_id,
                    "entry_type": "abstract_adjudication",
                    "verification_status": status,
                    "relation": str(adjudication.get("relation") or "") or None,
                    "evidence_quote": adjudication.get("evidence_quote"),
                    "quote_validated": adjudication.get("quote_validated"),
                    "payload_json": {
                        **context,
                        "adjudication": dict(adjudication),
                        "candidate": dict(candidates_by_id[paper_id]) if paper_id in candidates_by_id else None,
                    },
                }
            )
    return entries


def _invitation_row(row: Any) -> dict[str, Any]:
    value = dict(row)
    value.pop("token_hash", None)
    return value


class ProjectResearchBusyError(RuntimeError):
    """ProjectResearchBusyError component."""


# The prevent_parallel_project_research() trigger signals the concurrency cap by
# raising with these names. Recognising them keeps a bounded-capacity condition a
# 409 for the caller instead of surfacing as an unhandled 500.
_PROJECT_BUSY_MARKERS = ("PROJECT_RESEARCH_QUEUE_LIMIT", "PROJECT_RESEARCH_BUSY")


def _is_project_busy(error: BaseException) -> bool:
    message = str(error)
    return any(marker in message for marker in _PROJECT_BUSY_MARKERS)


class WorkspaceRepository:
    """WorkspaceRepository component."""

    def __init__(self, database_url: str | None = None) -> None:
        settings = get_settings()
        self.database_url = database_url or settings.product_database_url or settings.database_url
        self.is_postgres = is_postgres_url(self.database_url)
        self.path = None
        self._lock = threading.RLock()
        self.initialize()

    def _connect(self) -> Any:
        return session_scope(self.database_url)

    def _write_lock(self) -> Any:
        """Execute write lock."""
        return nullcontext() if self.is_postgres else self._lock

    def initialize(self) -> None:
        with self._lock:
            run_migrations(self.database_url)

    def upsert_actor(
        self,
        actor_id: str,
        display_name: str | None = None,
        email: str | None = None,
        image_url: str | None = None,
        actor_type: str | None = None,
    ) -> dict[str, Any]:
        now = utc_now()
        actor_insert = pg_insert(WorkspaceActor)
        stmt = (
            actor_insert.values(
                actor_id=actor_id,
                display_name=display_name or actor_id,
                actor_type=actor_type or "researcher",
                email=email,
                image_url=image_url,
                deleted_at=None,
                created_at=now,
                updated_at=now,
            )
            .on_conflict_do_update(
                index_elements=[WorkspaceActor.actor_id],
                set_={
                    "display_name": func.coalesce(
                        func.nullif(actor_insert.excluded.display_name, ""), WorkspaceActor.display_name
                    ),
                    "email": func.coalesce(actor_insert.excluded.email, WorkspaceActor.email),
                    "image_url": func.coalesce(actor_insert.excluded.image_url, WorkspaceActor.image_url),
                    "deleted_at": None,
                    "updated_at": actor_insert.excluded.updated_at,
                    **({"actor_type": actor_type} if actor_type else {}),
                },
            )
            .returning(*WorkspaceActor.__table__.c)
        )
        with self._write_lock(), self._connect() as connection:
            row = connection.execute(stmt).mappings().one_or_none()
        return dict(row) if row else {}

    def soft_delete_actor(self, actor_id: str) -> None:
        with self._write_lock(), self._connect() as connection:
            now = utc_now()
            connection.execute(
                update(WorkspaceActor)
                .where(WorkspaceActor.actor_id == actor_id)
                .values(deleted_at=now, email=None, image_url=None, updated_at=now)
            )

    def create_session(self, bootstrap_token: str) -> tuple[str, dict[str, Any], str]:
        role, separator, actor_id = bootstrap_token.partition(":")
        if not separator or role not in {"researcher", "reviewer", "admin"} or not actor_id.strip():
            raise ValueError("Invalid pilot bootstrap token")
        actor_id = actor_id.strip()[:100]
        now = utc_now()
        expires_at = (datetime.now(UTC) + timedelta(hours=12)).isoformat()
        raw_token = secrets.token_urlsafe(32)
        token_hash = hashlib.sha256(raw_token.encode()).hexdigest()
        with self._write_lock(), self._connect() as connection:
            connection.execute(
                pg_insert(WorkspaceActor)
                .values(
                    actor_id=actor_id,
                    display_name=actor_id,
                    actor_type=role,
                    created_at=now,
                    updated_at=now,
                )
                .on_conflict_do_update(
                    index_elements=[WorkspaceActor.actor_id],
                    set_={"actor_type": role, "updated_at": now},
                )
            )
            connection.execute(
                pg_insert(WorkspaceSession).values(
                    session_hash=token_hash,
                    actor_id=actor_id,
                    expires_at=expires_at,
                    created_at=now,
                )
            )
        return raw_token, {"actor_id": actor_id, "display_name": actor_id, "actor_type": role}, expires_at

    def resolve_session(self, raw_token: str | None) -> dict[str, Any] | None:
        if not raw_token:
            return None
        token_hash = hashlib.sha256(raw_token.encode()).hexdigest()
        with self._connect() as connection:
            row = (
                connection.execute(
                    select(WorkspaceActor.__table__)
                    .select_from(
                        WorkspaceSession.__table__.join(
                            WorkspaceActor.__table__, WorkspaceActor.actor_id == WorkspaceSession.actor_id
                        )
                    )
                    .where(
                        WorkspaceSession.session_hash == token_hash,
                        WorkspaceSession.revoked_at.is_(None),
                        WorkspaceSession.expires_at > utc_now(),
                    )
                )
                .mappings()
                .one_or_none()
            )
        return dict(row) if row else None

    def revoke_session(self, raw_token: str) -> None:
        token_hash = hashlib.sha256(raw_token.encode()).hexdigest()
        with self._write_lock(), self._connect() as connection:
            connection.execute(
                update(WorkspaceSession).where(WorkspaceSession.session_hash == token_hash).values(revoked_at=utc_now())
            )

    def create_project(self, actor_id: str, name: str, description: str) -> dict[str, Any]:
        project_id, now = new_id("prj"), utc_now()
        with self._write_lock(), self._connect() as connection:
            project = (
                connection.execute(
                    pg_insert(WorkspaceProject)
                    .values(
                        project_id=project_id,
                        name=name,
                        description=description,
                        owner_id=actor_id,
                        active_report_version_id=None,
                        created_at=now,
                        updated_at=now,
                    )
                    .returning(*WorkspaceProject.__table__.c)
                )
                .mappings()
                .one()
            )
            connection.execute(
                pg_insert(WorkspaceMembership).values(
                    project_id=project_id,
                    actor_id=actor_id,
                    project_role="owner",
                    created_at=now,
                )
            )
        return dict(project)

    def get_project(self, project_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = (
                connection.execute(select(WorkspaceProject.__table__).where(WorkspaceProject.project_id == project_id))
                .mappings()
                .one_or_none()
            )
        return dict(row) if row else None

    def list_memberships(self, actor_id: str) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = (
                connection.execute(
                    select(WorkspaceMembership.__table__, WorkspaceProject.name)
                    .select_from(
                        WorkspaceMembership.__table__.join(
                            WorkspaceProject.__table__, WorkspaceProject.project_id == WorkspaceMembership.project_id
                        )
                    )
                    .where(WorkspaceMembership.actor_id == actor_id)
                    .order_by(WorkspaceMembership.created_at)
                )
                .mappings()
                .all()
            )
        return [dict(row) for row in rows]

    def list_projects(self, actor_id: str) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = (
                connection.execute(
                    select(WorkspaceProject.__table__, WorkspaceMembership.project_role)
                    .select_from(
                        WorkspaceMembership.__table__.join(
                            WorkspaceProject.__table__, WorkspaceProject.project_id == WorkspaceMembership.project_id
                        )
                    )
                    .where(WorkspaceMembership.actor_id == actor_id)
                    .order_by(WorkspaceProject.updated_at.desc())
                )
                .mappings()
                .all()
            )
        return [dict(row) for row in rows]

    def membership(self, project_id: str, actor_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = (
                connection.execute(
                    select(WorkspaceMembership.__table__).where(
                        WorkspaceMembership.project_id == project_id,
                        WorkspaceMembership.actor_id == actor_id,
                    )
                )
                .mappings()
                .one_or_none()
            )
        return dict(row) if row else None

    def add_member(self, project_id: str, actor_id: str, role: str) -> dict[str, Any]:
        now = utc_now()
        actor_type = "reviewer" if role == "reviewer" else "researcher"
        with self._write_lock(), self._connect() as connection:
            connection.execute(
                pg_insert(WorkspaceActor)
                .values(
                    actor_id=actor_id,
                    display_name=actor_id,
                    actor_type=actor_type,
                    created_at=now,
                    updated_at=now,
                )
                .on_conflict_do_nothing(index_elements=[WorkspaceActor.actor_id])
            )
            connection.execute(
                pg_insert(WorkspaceMembership)
                .values(project_id=project_id, actor_id=actor_id, project_role=role, created_at=now)
                .on_conflict_do_update(
                    index_elements=[WorkspaceMembership.project_id, WorkspaceMembership.actor_id],
                    set_={"project_role": role, "created_at": now},
                )
            )
        return self.membership(project_id, actor_id) or {}

    def list_project_members(self, project_id: str) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = (
                connection.execute(
                    select(WorkspaceMembership.__table__, WorkspaceActor.display_name, WorkspaceActor.actor_type)
                    .select_from(
                        WorkspaceMembership.__table__.join(
                            WorkspaceActor.__table__, WorkspaceActor.actor_id == WorkspaceMembership.actor_id
                        )
                    )
                    .where(WorkspaceMembership.project_id == project_id)
                    .order_by(WorkspaceMembership.created_at)
                )
                .mappings()
                .all()
            )
        return [dict(row) for row in rows]

    def list_review_links(self, project_id: str) -> list[dict[str, Any]]:
        with self._connect() as connection:
            latest_report_version_id = (
                select(WorkspaceReportVersion.report_version_id)
                .where(
                    WorkspaceReportVersion.project_id == WorkspaceReviewJob.project_id,
                    WorkspaceReportVersion.job_id == WorkspaceReviewJob.job_id,
                )
                .order_by(WorkspaceReportVersion.version_number.desc())
                .limit(1)
                .correlate(WorkspaceReviewJob.__table__)
                .scalar_subquery()
            )
            rows = (
                connection.execute(
                    select(
                        WorkspaceReviewJob.__table__,
                        WorkspaceActor.display_name.label("requested_by_name"),
                        WorkspaceReportVersion.report_version_id,
                        WorkspaceReportVersion.version_number,
                        WorkspaceReportVersion.created_at.label("report_created_at"),
                    )
                    .select_from(
                        WorkspaceReviewJob.__table__.join(
                            WorkspaceActor.__table__, WorkspaceActor.actor_id == WorkspaceReviewJob.requested_by
                        ).outerjoin(
                            WorkspaceReportVersion.__table__,
                            WorkspaceReportVersion.report_version_id == latest_report_version_id,
                        )
                    )
                    .where(WorkspaceReviewJob.project_id == project_id)
                    .order_by(WorkspaceReviewJob.created_at.desc())
                )
                .mappings()
                .all()
            )
        return [dict(row) for row in rows]

    def create_invitation(
        self, project_id: str, job_id: str, email: str, invited_by: str, ttl_days: int = 7
    ) -> tuple[dict[str, Any], str]:
        invitation_id, raw_token, now = new_id("inv"), secrets.token_urlsafe(32), utc_now()
        expires_at = (datetime.now(UTC) + timedelta(days=ttl_days)).isoformat()
        token_hash = hashlib.sha256(raw_token.encode()).hexdigest()
        normalized_email = email.strip().lower()
        with self._write_lock(), self._connect() as connection:
            row = (
                connection.execute(
                    pg_insert(WorkspaceInvitation)
                    .values(
                        invitation_id=invitation_id,
                        project_id=project_id,
                        job_id=job_id,
                        email=normalized_email,
                        token_hash=token_hash,
                        status="pending",
                        invited_by=invited_by,
                        expires_at=expires_at,
                        created_at=now,
                    )
                    .on_conflict_do_update(
                        index_elements=[
                            WorkspaceInvitation.project_id,
                            WorkspaceInvitation.job_id,
                            WorkspaceInvitation.email,
                        ],
                        set_={
                            "token_hash": token_hash,
                            "status": "pending",
                            "invited_by": invited_by,
                            "expires_at": expires_at,
                            "created_at": now,
                            "accepted_by": None,
                            "responded_at": None,
                            "email_delivery_status": "not_configured",
                            "email_attempts": 0,
                            "last_email_attempt_at": None,
                            "email_sent_at": None,
                            "email_error": None,
                            "resend_email_id": None,
                        },
                    )
                    .returning(*WorkspaceInvitation.__table__.c)
                )
                .mappings()
                .one()
            )
        return _invitation_row(row), raw_token

    def invitation_context(self, project_id: str, invitation_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = (
                connection.execute(
                    select(
                        WorkspaceInvitation.__table__,
                        WorkspaceProject.name.label("project_name"),
                        WorkspaceReviewJob.topic,
                        WorkspaceActor.display_name.label("inviter_name"),
                    )
                    .select_from(
                        WorkspaceInvitation.__table__.join(
                            WorkspaceProject.__table__, WorkspaceProject.project_id == WorkspaceInvitation.project_id
                        )
                        .join(
                            WorkspaceReviewJob.__table__,
                            and_(
                                WorkspaceReviewJob.project_id == WorkspaceInvitation.project_id,
                                WorkspaceReviewJob.job_id == WorkspaceInvitation.job_id,
                            ),
                        )
                        .join(WorkspaceActor.__table__, WorkspaceActor.actor_id == WorkspaceInvitation.invited_by)
                    )
                    .where(
                        WorkspaceInvitation.project_id == project_id,
                        WorkspaceInvitation.invitation_id == invitation_id,
                    )
                )
                .mappings()
                .one_or_none()
            )
        return _invitation_row(row) if row else None

    def mark_invitation_email_delivery(
        self,
        project_id: str,
        invitation_id: str,
        delivery_status: str,
        *,
        resend_email_id: str | None = None,
        error: str | None = None,
    ) -> dict[str, Any] | None:
        now = utc_now()
        attempted = delivery_status in {"sent", "failed"}
        with self._write_lock(), self._connect() as connection:
            connection.execute(
                update(WorkspaceInvitation)
                .where(
                    WorkspaceInvitation.project_id == project_id,
                    WorkspaceInvitation.invitation_id == invitation_id,
                )
                .values(
                    email_delivery_status=delivery_status,
                    email_attempts=WorkspaceInvitation.email_attempts + (1 if attempted else 0),
                    last_email_attempt_at=now if attempted else WorkspaceInvitation.last_email_attempt_at,
                    email_sent_at=now if delivery_status == "sent" else WorkspaceInvitation.email_sent_at,
                    email_error=error[:1000] if error else None,
                    resend_email_id=func.coalesce(literal(resend_email_id), WorkspaceInvitation.resend_email_id),
                )
            )
        return self.invitation_context(project_id, invitation_id)

    def rotate_invitation_token(
        self, project_id: str, invitation_id: str, min_interval_seconds: int
    ) -> tuple[dict[str, Any], str]:
        invitation = self.invitation_context(project_id, invitation_id)
        if not invitation or invitation["status"] != "pending" or invitation["expires_at"] <= utc_now():
            raise ValueError("Invitation is invalid, expired, or already used")
        last_attempt = invitation.get("last_email_attempt_at")
        if last_attempt:
            elapsed = datetime.now(UTC) - datetime.fromisoformat(last_attempt)
            if elapsed.total_seconds() < min_interval_seconds:
                remaining = max(1, min_interval_seconds - int(elapsed.total_seconds()))
                raise RuntimeError(f"Please wait {remaining} seconds before sending again")
        raw_token = secrets.token_urlsafe(32)
        token_hash = hashlib.sha256(raw_token.encode()).hexdigest()
        with self._write_lock(), self._connect() as connection:
            connection.execute(
                update(WorkspaceInvitation)
                .where(
                    WorkspaceInvitation.project_id == project_id,
                    WorkspaceInvitation.invitation_id == invitation_id,
                )
                .values(
                    token_hash=token_hash,
                    email_delivery_status="not_configured",
                    email_error=None,
                    resend_email_id=None,
                )
            )
        refreshed = self.invitation_context(project_id, invitation_id)
        if not refreshed:
            raise ValueError("Invitation not found")
        return refreshed, raw_token

    def get_invitation(self, raw_token: str) -> dict[str, Any] | None:
        token_hash = hashlib.sha256(raw_token.encode()).hexdigest()
        with self._connect() as connection:
            row = (
                connection.execute(
                    select(WorkspaceInvitation.__table__, WorkspaceProject.name.label("project_name"))
                    .select_from(
                        WorkspaceInvitation.__table__.join(
                            WorkspaceProject.__table__, WorkspaceProject.project_id == WorkspaceInvitation.project_id
                        )
                    )
                    .where(WorkspaceInvitation.token_hash == token_hash)
                )
                .mappings()
                .one_or_none()
            )
        invitation = _invitation_row(row) if row else None
        if invitation and invitation["status"] == "pending" and invitation["expires_at"] < utc_now():
            with self._write_lock(), self._connect() as connection:
                connection.execute(
                    update(WorkspaceInvitation)
                    .where(WorkspaceInvitation.invitation_id == invitation["invitation_id"])
                    .values(status="expired", responded_at=utc_now())
                )
            invitation["status"] = "expired"
        return invitation

    def accept_invitation(self, raw_token: str, actor_id: str) -> dict[str, Any]:
        invitation = self.get_invitation(raw_token)
        if not invitation or invitation["status"] != "pending":
            raise ValueError("Invitation is invalid, expired, or already used")
        now, assignment_id = utc_now(), new_id("asg")
        with self._write_lock(), self._connect() as connection:
            connection.execute(
                pg_insert(WorkspaceMembership)
                .values(
                    project_id=invitation["project_id"],
                    actor_id=actor_id,
                    project_role="reviewer",
                    created_at=now,
                )
                .on_conflict_do_nothing(index_elements=[WorkspaceMembership.project_id, WorkspaceMembership.actor_id])
            )
            connection.execute(
                pg_insert(WorkspaceReviewAssignment)
                .values(
                    assignment_id=assignment_id,
                    project_id=invitation["project_id"],
                    job_id=invitation["job_id"],
                    reviewer_id=actor_id,
                    invitation_id=invitation["invitation_id"],
                    status="assigned",
                    assigned_at=now,
                )
                .on_conflict_do_update(
                    index_elements=[WorkspaceReviewAssignment.job_id, WorkspaceReviewAssignment.reviewer_id],
                    set_={"status": "assigned", "invitation_id": invitation["invitation_id"]},
                )
            )
            connection.execute(
                update(WorkspaceInvitation)
                .where(WorkspaceInvitation.invitation_id == invitation["invitation_id"])
                .values(status="accepted", accepted_by=actor_id, responded_at=now)
            )
        return self.assignment(invitation["job_id"], actor_id) or {}

    def decline_invitation(self, raw_token: str, actor_id: str) -> dict[str, Any]:
        invitation = self.get_invitation(raw_token)
        if not invitation or invitation["status"] != "pending":
            raise ValueError("Invitation is invalid, expired, or already used")
        with self._write_lock(), self._connect() as connection:
            connection.execute(
                update(WorkspaceInvitation)
                .where(WorkspaceInvitation.invitation_id == invitation["invitation_id"])
                .values(status="declined", accepted_by=actor_id, responded_at=utc_now())
            )
        invitation["status"] = "declined"
        invitation["accepted_by"] = actor_id
        return invitation

    def revoke_invitation(self, project_id: str, invitation_id: str) -> bool:
        with self._write_lock(), self._connect() as connection:
            row = (
                connection.execute(
                    select(WorkspaceInvitation.status).where(
                        WorkspaceInvitation.project_id == project_id,
                        WorkspaceInvitation.invitation_id == invitation_id,
                    )
                )
                .mappings()
                .one_or_none()
            )
            if not row or row["status"] != "pending":
                return False
            connection.execute(
                update(WorkspaceInvitation)
                .where(WorkspaceInvitation.invitation_id == invitation_id)
                .values(status="revoked", responded_at=utc_now())
            )
        return True

    def list_invitations(self, project_id: str, job_id: str) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = (
                connection.execute(
                    select(
                        WorkspaceInvitation.invitation_id,
                        WorkspaceInvitation.project_id,
                        WorkspaceInvitation.job_id,
                        WorkspaceInvitation.email,
                        WorkspaceInvitation.status,
                        WorkspaceInvitation.invited_by,
                        WorkspaceInvitation.accepted_by,
                        WorkspaceInvitation.expires_at,
                        WorkspaceInvitation.created_at,
                        WorkspaceInvitation.responded_at,
                        WorkspaceInvitation.email_delivery_status,
                        WorkspaceInvitation.email_attempts,
                        WorkspaceInvitation.last_email_attempt_at,
                        WorkspaceInvitation.email_sent_at,
                        WorkspaceInvitation.email_error,
                        WorkspaceInvitation.resend_email_id,
                    )
                    .where(WorkspaceInvitation.project_id == project_id, WorkspaceInvitation.job_id == job_id)
                    .order_by(WorkspaceInvitation.created_at.desc())
                )
                .mappings()
                .all()
            )
        return [dict(row) for row in rows]

    def assignment(self, job_id: str, actor_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = (
                connection.execute(
                    select(WorkspaceReviewAssignment.__table__).where(
                        WorkspaceReviewAssignment.job_id == job_id,
                        WorkspaceReviewAssignment.reviewer_id == actor_id,
                        WorkspaceReviewAssignment.status != "revoked",
                    )
                )
                .mappings()
                .one_or_none()
            )
        return dict(row) if row else None

    def list_assignments(self, actor_id: str) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = (
                connection.execute(
                    select(
                        WorkspaceReviewAssignment.__table__,
                        WorkspaceProject.name.label("project_name"),
                        WorkspaceReviewJob.requested_by,
                        WorkspaceReviewJob.topic,
                        WorkspaceReviewJob.created_at.label("review_created_at"),
                        WorkspaceReportVersion.report_version_id,
                        WorkspaceReportVersion.version_number,
                    )
                    .select_from(
                        WorkspaceReviewAssignment.__table__.join(
                            WorkspaceProject.__table__,
                            WorkspaceProject.project_id == WorkspaceReviewAssignment.project_id,
                        )
                        .join(
                            WorkspaceReviewJob.__table__, WorkspaceReviewJob.job_id == WorkspaceReviewAssignment.job_id
                        )
                        .outerjoin(
                            WorkspaceReportVersion.__table__,
                            and_(
                                WorkspaceReportVersion.project_id == WorkspaceReviewAssignment.project_id,
                                WorkspaceReportVersion.job_id == WorkspaceReviewAssignment.job_id,
                            ),
                        )
                    )
                    .where(WorkspaceReviewAssignment.reviewer_id == actor_id)
                    .order_by(WorkspaceReviewAssignment.assigned_at.desc())
                )
                .mappings()
                .all()
            )
        return [dict(row) for row in rows]

    def record_review_submission(
        self,
        project_id: str,
        job_id: str,
        report_version_id: str,
        reviewer_id: str,
        review_type: str,
        decision: str,
        note: str,
        decisions: list[dict[str, Any]],
        reference_checks: list[dict[str, Any]],
    ) -> dict[str, Any]:
        submission_id, now = new_id("sub"), utc_now()
        with self._write_lock(), self._connect() as connection:
            connection.execute(
                pg_insert(WorkspaceReviewSubmission)
                .values(
                    submission_id=submission_id,
                    project_id=project_id,
                    job_id=job_id,
                    report_version_id=report_version_id,
                    reviewer_id=reviewer_id,
                    review_type=review_type,
                    decision=decision,
                    note=note,
                    decisions_json=canonical_json(decisions),
                    reference_checks_json=canonical_json(reference_checks),
                    submitted_at=now,
                )
                .on_conflict_do_update(
                    index_elements=[
                        WorkspaceReviewSubmission.job_id,
                        WorkspaceReviewSubmission.reviewer_id,
                        WorkspaceReviewSubmission.report_version_id,
                    ],
                    set_={
                        "review_type": review_type,
                        "decision": decision,
                        "note": note,
                        "decisions_json": canonical_json(decisions),
                        "reference_checks_json": canonical_json(reference_checks),
                        "submitted_at": now,
                    },
                )
            )
            connection.execute(
                update(WorkspaceReviewAssignment)
                .where(
                    WorkspaceReviewAssignment.job_id == job_id,
                    WorkspaceReviewAssignment.reviewer_id == reviewer_id,
                )
                .values(status="submitted", submitted_at=now)
            )
            row = (
                connection.execute(
                    select(WorkspaceReviewSubmission.__table__).where(
                        WorkspaceReviewSubmission.job_id == job_id,
                        WorkspaceReviewSubmission.reviewer_id == reviewer_id,
                        WorkspaceReviewSubmission.report_version_id == report_version_id,
                    )
                )
                .mappings()
                .one_or_none()
            )
        if not row:
            return {}
        value = dict(row)
        value["decisions"] = _loads(value.pop("decisions_json"), [])
        value["reference_checks"] = _loads(value.pop("reference_checks_json"), [])
        return value

    def link_review_job(
        self,
        project_id: str,
        job_id: str,
        actor_id: str,
        purpose: str,
        topic: str = "",
        max_results: int = 10,
        conversation_id: str | None = None,
    ) -> None:
        project = self.get_project(project_id)
        try:
            with self._write_lock(), self._connect() as connection:
                connection.execute(
                    pg_insert(WorkspaceReviewJob).values(
                        project_id=project_id,
                        job_id=job_id,
                        conversation_id=conversation_id,
                        requested_by=actor_id,
                        parent_report_version_id=project.get("active_report_version_id") if project else None,
                        purpose=purpose,
                        topic=topic,
                        max_results=max_results,
                        status="queued",
                        created_at=utc_now(),
                    )
                )
        except Exception as exc:
            if _is_project_busy(exc):
                raise self._project_busy(project_id, job_id) from exc
            raise

    def _project_busy(self, project_id: str, job_id: str) -> ProjectResearchBusyError:
        """Name the job that is holding the project's agent capacity."""
        blocking = [
            link
            for link in self.list_review_links(project_id)
            if link["job_id"] != job_id and link.get("status") in {"running", "resuming"}
        ]
        return ProjectResearchBusyError(str(blocking[0]["job_id"]) if blocking else project_id)

    def update_review_status(self, job_id: str, status: str) -> None:
        with self._write_lock(), self._connect() as connection:
            link = (
                connection.execute(select(WorkspaceReviewJob.__table__).where(WorkspaceReviewJob.job_id == job_id))
                .mappings()
                .one_or_none()
            )
            if not link:
                return
            try:
                connection.execute(
                    update(WorkspaceReviewJob).where(WorkspaceReviewJob.job_id == job_id).values(status=status)
                )
            except Exception as exc:
                if _is_project_busy(exc):
                    raise self._project_busy(str(link["project_id"]), job_id) from exc
                raise

    def project_for_job(self, job_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = (
                connection.execute(select(WorkspaceReviewJob.__table__).where(WorkspaceReviewJob.job_id == job_id))
                .mappings()
                .one_or_none()
            )
        return dict(row) if row else None

    def latest_review_job(self, project_id: str) -> dict[str, Any] | None:
        """Newest axiom job link for a project, independent of lazy version sync.

        ws_project_review_jobs rows exist from the moment a review is requested,
        unlike report versions (materialized on demand by capability reads) —
        so this is the robust anchor when an action executes before any
        version snapshot exists.
        """
        with self._connect() as connection:
            row = (
                connection.execute(
                    select(WorkspaceReviewJob.__table__)
                    .where(WorkspaceReviewJob.project_id == project_id)
                    .order_by(WorkspaceReviewJob.created_at.desc())
                    .limit(1)
                )
                .mappings()
                .one_or_none()
            )
        return dict(row) if row else None

    def delete_review(self, project_id: str, job_id: str) -> dict[str, Any] | None:
        """Execute delete review."""
        with self._write_lock(), self._connect() as connection:
            review = (
                connection.execute(
                    select(WorkspaceReviewJob.__table__).where(
                        WorkspaceReviewJob.project_id == project_id,
                        WorkspaceReviewJob.job_id == job_id,
                    )
                )
                .mappings()
                .one_or_none()
            )
            if not review:
                return None

            version_rows = (
                connection.execute(
                    select(WorkspaceReportVersion.report_version_id, WorkspaceReportVersion.version_number)
                    .where(WorkspaceReportVersion.project_id == project_id, WorkspaceReportVersion.job_id == job_id)
                    .order_by(WorkspaceReportVersion.version_number.desc())
                )
                .mappings()
                .all()
            )
            version_ids = [str(version["report_version_id"]) for version in version_rows]
            version_id = version_ids[0] if version_ids else None
            replacement = (
                connection.execute(
                    select(WorkspaceReportVersion.report_version_id)
                    .where(WorkspaceReportVersion.project_id == project_id)
                    .where(or_(WorkspaceReportVersion.job_id.is_(None), WorkspaceReportVersion.job_id != job_id))
                    .order_by(WorkspaceReportVersion.created_at.desc())
                    .limit(1)
                )
                .mappings()
                .one_or_none()
            )
            replacement_id = replacement["report_version_id"] if replacement else None

            for owned_version_id in version_ids:
                connection.execute(
                    delete(ResearchEvidenceLedgerEntry).where(
                        ResearchEvidenceLedgerEntry.report_version_id == owned_version_id
                    )
                )
                connection.execute(
                    delete(WorkspaceMessageCitation).where(
                        or_(
                            WorkspaceMessageCitation.report_version_id == owned_version_id,
                            WorkspaceMessageCitation.message_id.in_(
                                select(WorkspaceMessage.message_id).where(
                                    WorkspaceMessage.report_version_id == owned_version_id
                                )
                            ),
                        )
                    )
                )
                connection.execute(
                    delete(WorkspaceMessage).where(WorkspaceMessage.report_version_id == owned_version_id)
                )
                connection.execute(
                    delete(WorkspaceGapDecision).where(WorkspaceGapDecision.report_version_id == owned_version_id)
                )
                connection.execute(delete(WorkspaceGap).where(WorkspaceGap.report_version_id == owned_version_id))
                connection.execute(
                    delete(WorkspaceReviewerFeedback).where(
                        WorkspaceReviewerFeedback.report_version_id == owned_version_id
                    )
                )
                connection.execute(delete(WorkspaceMemory).where(WorkspaceMemory.report_version_id == owned_version_id))
                connection.execute(
                    delete(WorkspaceActionProposal).where(
                        or_(
                            WorkspaceActionProposal.base_report_version_id == owned_version_id,
                            WorkspaceActionProposal.result_report_version_id == owned_version_id,
                            WorkspaceActionProposal.executed_job_id == job_id,
                        )
                    )
                )
                connection.execute(
                    update(WorkspaceConversation)
                    .where(WorkspaceConversation.active_report_version_id == owned_version_id)
                    .values(active_report_version_id=replacement_id)
                )
                connection.execute(
                    update(WorkspaceReportVersion)
                    .where(WorkspaceReportVersion.parent_report_version_id == owned_version_id)
                    .values(parent_report_version_id=None)
                )
                connection.execute(
                    update(WorkspaceReviewJob)
                    .where(WorkspaceReviewJob.parent_report_version_id == owned_version_id)
                    .values(parent_report_version_id=None)
                )
                connection.execute(
                    update(WorkspaceProject)
                    .where(
                        WorkspaceProject.project_id == project_id,
                        WorkspaceProject.active_report_version_id == owned_version_id,
                    )
                    .values(active_report_version_id=replacement_id, updated_at=utc_now())
                )

            connection.execute(delete(WorkspaceReviewSubmission).where(WorkspaceReviewSubmission.job_id == job_id))
            connection.execute(delete(WorkspaceReviewAssignment).where(WorkspaceReviewAssignment.job_id == job_id))
            connection.execute(delete(WorkspaceInvitation).where(WorkspaceInvitation.job_id == job_id))
            connection.execute(delete(WorkspaceActionProposal).where(WorkspaceActionProposal.executed_job_id == job_id))
            connection.execute(
                delete(WorkspaceReportVersion).where(
                    WorkspaceReportVersion.project_id == project_id, WorkspaceReportVersion.job_id == job_id
                )
            )
            connection.execute(
                delete(WorkspaceReviewJob).where(
                    WorkspaceReviewJob.project_id == project_id, WorkspaceReviewJob.job_id == job_id
                )
            )
        return {
            "project_id": project_id,
            "job_id": job_id,
            "report_version_id": version_id,
            "report_version_ids": version_ids,
            "replacement_report_version_id": replacement_id,
        }

    def delete_project(self, project_id: str) -> dict[str, Any] | None:
        """Execute delete project."""
        from src.db.research_models import ResearchWorkflowJob
        from src.experiments.models import ExperimentRun

        with self._write_lock(), self._connect() as connection:
            project = (
                connection.execute(select(WorkspaceProject.__table__).where(WorkspaceProject.project_id == project_id))
                .mappings()
                .one_or_none()
            )
            if not project:
                return None
            job_rows = (
                connection.execute(select(WorkspaceReviewJob.job_id).where(WorkspaceReviewJob.project_id == project_id))
                .mappings()
                .all()
            )
            job_ids = [row["job_id"] for row in job_rows]

            connection.execute(
                delete(WorkspaceMessageCitation).where(
                    or_(
                        WorkspaceMessageCitation.project_id == project_id,
                        WorkspaceMessageCitation.message_id.in_(
                            select(WorkspaceMessage.message_id)
                            .select_from(
                                WorkspaceMessage.__table__.join(
                                    WorkspaceConversation.__table__,
                                    WorkspaceConversation.conversation_id == WorkspaceMessage.conversation_id,
                                )
                            )
                            .where(WorkspaceConversation.project_id == project_id)
                        ),
                    )
                )
            )
            connection.execute(
                delete(WorkspaceMessage).where(
                    WorkspaceMessage.conversation_id.in_(
                        select(WorkspaceConversation.conversation_id).where(
                            WorkspaceConversation.project_id == project_id
                        )
                    )
                )
            )
            connection.execute(delete(WorkspaceGapDecision).where(WorkspaceGapDecision.project_id == project_id))
            connection.execute(
                delete(WorkspaceReviewerFeedback).where(WorkspaceReviewerFeedback.project_id == project_id)
            )
            connection.execute(delete(WorkspaceGap).where(WorkspaceGap.project_id == project_id))
            connection.execute(
                delete(WorkspaceReviewSubmission).where(WorkspaceReviewSubmission.project_id == project_id)
            )
            connection.execute(
                delete(WorkspaceReviewAssignment).where(WorkspaceReviewAssignment.project_id == project_id)
            )
            connection.execute(
                delete(ResearchEvidenceLedgerEntry).where(ResearchEvidenceLedgerEntry.project_id == project_id)
            )
            connection.execute(delete(WorkspaceInvitation).where(WorkspaceInvitation.project_id == project_id))
            connection.execute(delete(WorkspaceActionProposal).where(WorkspaceActionProposal.project_id == project_id))
            connection.execute(delete(WorkspaceMemory).where(WorkspaceMemory.project_id == project_id))
            connection.execute(delete(WorkspaceConversation).where(WorkspaceConversation.project_id == project_id))
            connection.execute(delete(ExperimentRun).where(ExperimentRun.project_id == project_id))
            connection.execute(
                delete(ResearchWorkflowJob).where(
                    ResearchWorkflowJob.project_id == project_id, ResearchWorkflowJob.job_type == "experiment"
                )
            )
            connection.execute(delete(WorkspaceReportVersion).where(WorkspaceReportVersion.project_id == project_id))
            connection.execute(delete(WorkspaceReviewJob).where(WorkspaceReviewJob.project_id == project_id))
            connection.execute(delete(WorkspaceMembership).where(WorkspaceMembership.project_id == project_id))
            connection.execute(delete(WorkspaceAuditEvent).where(WorkspaceAuditEvent.project_id == project_id))
            connection.execute(delete(WorkspaceEvent).where(WorkspaceEvent.project_id == project_id))
            connection.execute(delete(WorkspaceProject).where(WorkspaceProject.project_id == project_id))
        return {"project_id": project_id, "job_ids": job_ids}

    def create_report_version(
        self, project_id: str, report: dict[str, Any], actor_id: str, reason: str, job_id: str | None = None
    ) -> dict[str, Any]:
        now, version_id = utc_now(), new_id("rv")
        report_json = canonical_json(report)
        with self._write_lock(), self._connect() as connection:
            latest = None
            if job_id:
                latest = (
                    connection.execute(
                        select(WorkspaceReportVersion.__table__)
                        .where(WorkspaceReportVersion.project_id == project_id, WorkspaceReportVersion.job_id == job_id)
                        .order_by(WorkspaceReportVersion.version_number.desc())
                        .limit(1)
                    )
                    .mappings()
                    .one_or_none()
                )
            if latest and latest["report_json"] == report_json:
                return self._version_row(latest)
            project = (
                connection.execute(select(WorkspaceProject.__table__).where(WorkspaceProject.project_id == project_id))
                .mappings()
                .one_or_none()
            )
            if not project:
                raise KeyError("project")
            number = connection.execute(
                select(func.coalesce(func.max(WorkspaceReportVersion.version_number), 0) + 1).where(
                    WorkspaceReportVersion.project_id == project_id
                )
            ).scalar_one()
            parent = latest["report_version_id"] if latest else project["active_report_version_id"]
            corpus = [p.get("paper_id") for p in report.get("papers", [])]
            connection.execute(
                pg_insert(WorkspaceReportVersion).values(
                    report_version_id=version_id,
                    project_id=project_id,
                    job_id=job_id,
                    parent_report_version_id=parent,
                    version_number=number,
                    corpus_hash=content_hash(corpus),
                    report_json=report_json,
                    change_reason=reason,
                    created_by=actor_id,
                    created_at=now,
                )
            )
            connection.execute(
                WorkspaceProject.__table__.update()
                .where(WorkspaceProject.project_id == project_id)
                .values(active_report_version_id=version_id, updated_at=now)
            )
            connection.execute(
                WorkspaceActionProposal.__table__.update()
                .where(
                    WorkspaceActionProposal.project_id == project_id,
                    WorkspaceActionProposal.status == "proposed",
                    WorkspaceActionProposal.base_report_version_id.is_not(None),
                    WorkspaceActionProposal.base_report_version_id != version_id,
                )
                .values(status="stale")
            )
            connection.execute(
                WorkspaceMemory.__table__.update()
                .where(
                    WorkspaceMemory.project_id == project_id,
                    WorkspaceMemory.status == "active",
                    WorkspaceMemory.report_version_id.is_not(None),
                    WorkspaceMemory.report_version_id != version_id,
                    WorkspaceMemory.memory_type.in_(["conversation_summary", "reviewer_feedback"]),
                )
                .values(status="stale")
            )
        self.audit(
            project_id,
            actor_id,
            "report.version_created",
            "report_version",
            version_id,
            parent,
            version_id,
            {"version_number": number, "change_reason": reason},
        )
        self.event(
            project_id,
            "report.version_created",
            version_id,
            {"version_number": number, "parent_report_version_id": parent},
        )
        self.record_counter_search_evidence(project_id, version_id, report, job_id=job_id)
        return self.get_report_version(project_id, version_id) or {}

    def _version_row(self, row: Any) -> dict[str, Any]:
        value = dict(row)
        value["report"] = _loads(value.pop("report_json"), {})
        return value

    def get_report_version(self, project_id: str, version_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = (
                connection.execute(
                    select(WorkspaceReportVersion.__table__).where(
                        WorkspaceReportVersion.project_id == project_id,
                        WorkspaceReportVersion.report_version_id == version_id,
                    )
                )
                .mappings()
                .one_or_none()
            )
        return self._version_row(row) if row else None

    def list_report_versions(self, project_id: str) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = (
                connection.execute(
                    select(WorkspaceReportVersion.__table__)
                    .where(WorkspaceReportVersion.project_id == project_id)
                    .order_by(WorkspaceReportVersion.version_number.desc())
                )
                .mappings()
                .all()
            )
        return [self._version_row(row) for row in rows]

    def upsert_job_claims(
        self, project_id: str, job_id: str, report: dict[str, Any], version_id: str | None = None
    ) -> int:
        """Mirror report claims into first-class rows (G1.3).

        Append-only by claim_id: the row keeps the first durable observation,
        so repeated syncs and later snapshots never rewrite claim history.
        """
        claims = [claim for claim in report.get("claims", []) if claim.get("claim_id")]
        if not claims:
            return 0
        now = utc_now()
        with self._write_lock(), self._connect() as connection:
            for claim in claims:
                connection.execute(
                    pg_insert(ResearchClaim)
                    .values(
                        claim_id=str(claim["claim_id"]),
                        job_id=job_id,
                        project_id=project_id,
                        report_version_id=version_id,
                        claim_type=str(claim.get("claim_type") or "finding"),
                        text=str(claim.get("text") or ""),
                        validation_status=str(claim.get("validation_status") or "pending"),
                        supporting_paper_ids=list(claim.get("supporting_paper_ids") or []),
                        evidence_json=list(claim.get("evidence") or []),
                        created_at=now,
                    )
                    .on_conflict_do_nothing(index_elements=["claim_id"])
                )
        return len(claims)

    def record_counter_search_evidence(
        self,
        project_id: str,
        report_version_id: str,
        report: dict[str, Any],
        *,
        job_id: str | None = None,
    ) -> int:
        """Append Phase A/B evidence rows pinned to an immutable report version.

        Hashes make a retry idempotent inside one report version while allowing
        the same evidence to remain visible in later report-version snapshots.
        """
        entries = counter_search_evidence_entries(report)
        if not entries:
            return 0
        inserted = 0
        with self._write_lock(), self._connect() as connection:
            for entry in entries:
                evidence_hash = content_hash(entry)
                result = connection.execute(
                    pg_insert(ResearchEvidenceLedgerEntry)
                    .values(
                        evidence_entry_id=f"ev_{content_hash([report_version_id, evidence_hash])[:32]}",
                        project_id=project_id,
                        job_id=job_id,
                        report_version_id=report_version_id,
                        gap_id=entry["gap_id"],
                        paper_id=entry["paper_id"],
                        entry_type=entry["entry_type"],
                        verification_status=entry["verification_status"],
                        relation=entry["relation"],
                        evidence_quote=entry["evidence_quote"],
                        quote_validated=entry["quote_validated"],
                        evidence_hash=evidence_hash,
                        payload_json=entry["payload_json"],
                        created_at=utc_now(),
                    )
                    .on_conflict_do_nothing(index_elements=["report_version_id", "evidence_hash"])
                )
                inserted += max(0, result.rowcount or 0)
        return inserted

    def counter_search_evidence_for_version(self, project_id: str, report_version_id: str) -> list[dict[str, Any]]:
        """Return the evidence ledger for exactly one immutable report snapshot."""
        with self._connect() as connection:
            rows = (
                connection.execute(
                    select(ResearchEvidenceLedgerEntry.__table__)
                    .where(
                        ResearchEvidenceLedgerEntry.project_id == project_id,
                        ResearchEvidenceLedgerEntry.report_version_id == report_version_id,
                    )
                    .order_by(ResearchEvidenceLedgerEntry.evidence_entry_id)
                )
                .mappings()
                .all()
            )
        return [dict(row) for row in rows]

    def claims_for_project(self, project_id: str, *, valid_only: bool = True) -> list[dict[str, Any]]:
        """First-class claims of a project — the G1.3 cross-time query surface."""
        conditions = [ResearchClaim.project_id == project_id]
        if valid_only:
            conditions.append(ResearchClaim.validation_status == "valid")
        with self._connect() as connection:
            rows = connection.execute(select(ResearchClaim.__table__).where(*conditions)).mappings().all()
        return [dict(row) for row in rows]

    def conversation_context(
        self,
        project_id: str,
        actor_id: str,
        version_id: str | None,
    ) -> dict[str, Any] | None:
        """Execute conversation context."""

        report_exists = (
            literal(True)
            if version_id is None
            else select(1)
            .where(
                WorkspaceReportVersion.project_id == project_id,
                WorkspaceReportVersion.report_version_id == version_id,
            )
            .exists()
        )
        with self._connect() as connection:
            row = (
                connection.execute(
                    select(
                        WorkspaceProject.project_id,
                        WorkspaceProject.active_report_version_id,
                        WorkspaceMembership.project_role,
                        report_exists.label("report_exists"),
                    )
                    .select_from(
                        WorkspaceProject.__table__.outerjoin(
                            WorkspaceMembership.__table__,
                            and_(
                                WorkspaceMembership.project_id == WorkspaceProject.project_id,
                                WorkspaceMembership.actor_id == actor_id,
                            ),
                        )
                    )
                    .where(WorkspaceProject.project_id == project_id)
                )
                .mappings()
                .one_or_none()
            )
        return dict(row) if row else None

    def conversation_access(self, conversation_id: str, actor_id: str) -> dict[str, Any] | None:
        """Execute conversation access."""

        with self._connect() as connection:
            row = (
                connection.execute(
                    select(
                        WorkspaceConversation.__table__,
                        WorkspaceProject.active_report_version_id.label("project_active_report_version_id"),
                        WorkspaceMembership.project_role,
                    )
                    .select_from(
                        WorkspaceConversation.__table__.join(
                            WorkspaceProject.__table__, WorkspaceProject.project_id == WorkspaceConversation.project_id
                        ).outerjoin(
                            WorkspaceMembership.__table__,
                            and_(
                                WorkspaceMembership.project_id == WorkspaceConversation.project_id,
                                WorkspaceMembership.actor_id == actor_id,
                            ),
                        )
                    )
                    .where(WorkspaceConversation.conversation_id == conversation_id)
                )
                .mappings()
                .one_or_none()
            )
        return dict(row) if row else None

    def get_or_create_conversation(
        self,
        project_id: str,
        actor_id: str,
        version_id: str | None,
        force_new: bool = False,
    ) -> tuple[dict[str, Any], bool]:
        """Execute get or create conversation."""

        conversation_id, now = new_id("conv"), utc_now()
        lock_key = f"conversation:{project_id}:{actor_id}:{version_id or ''}"
        with self._write_lock(), self._connect() as connection:
            if self.is_postgres:
                connection.execute(select(func.pg_advisory_xact_lock(func.hashtextextended(lock_key, 0))))
            query = (
                select(WorkspaceConversation.__table__)
                .where(WorkspaceConversation.project_id == project_id, WorkspaceConversation.created_by == actor_id)
                .where(
                    WorkspaceConversation.active_report_version_id.is_(None)
                    if version_id is None
                    else WorkspaceConversation.active_report_version_id == version_id
                )
                .where(
                    ~select(1).where(WorkspaceMessage.conversation_id == WorkspaceConversation.conversation_id).exists()
                )
                .order_by(WorkspaceConversation.updated_at.desc(), WorkspaceConversation.created_at.desc())
                .limit(1)
            )
            existing = None if force_new else connection.execute(query).mappings().one_or_none()
            if existing:
                return dict(existing), True
            row = (
                connection.execute(
                    pg_insert(WorkspaceConversation)
                    .values(
                        conversation_id=conversation_id,
                        project_id=project_id,
                        created_by=actor_id,
                        active_report_version_id=version_id,
                        created_at=now,
                        updated_at=now,
                    )
                    .returning(*WorkspaceConversation.__table__.c)
                )
                .mappings()
                .one()
            )
        return dict(row), False

    def create_conversation(self, project_id: str, actor_id: str, version_id: str | None) -> dict[str, Any]:
        conversation, _ = self.get_or_create_conversation(project_id, actor_id, version_id)
        return conversation

    def list_conversations(self, project_id: str, actor_id: str) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = (
                connection.execute(
                    select(WorkspaceConversation.__table__)
                    .where(WorkspaceConversation.project_id == project_id, WorkspaceConversation.created_by == actor_id)
                    .order_by(WorkspaceConversation.updated_at.desc())
                )
                .mappings()
                .all()
            )
        return [dict(row) for row in rows]

    def delete_conversation(self, conversation_id: str, actor_id: str) -> bool:
        with self._write_lock(), self._connect() as connection:
            conversation = (
                connection.execute(
                    select(WorkspaceConversation.__table__).where(
                        WorkspaceConversation.conversation_id == conversation_id,
                        WorkspaceConversation.created_by == actor_id,
                    )
                )
                .mappings()
                .one_or_none()
            )
            if not conversation:
                return False
            connection.execute(
                delete(WorkspaceMessageCitation).where(
                    WorkspaceMessageCitation.message_id.in_(
                        select(WorkspaceMessage.message_id).where(WorkspaceMessage.conversation_id == conversation_id)
                    )
                )
            )
            connection.execute(
                delete(WorkspaceMessage.__table__).where(WorkspaceMessage.conversation_id == conversation_id)
            )
            connection.execute(
                delete(WorkspaceConversation.__table__).where(WorkspaceConversation.conversation_id == conversation_id)
            )
            return True

    def update_conversation_title(self, conversation_id: str, actor_id: str, title: str) -> dict[str, Any] | None:
        with self._write_lock(), self._connect() as connection:
            row = (
                connection.execute(
                    WorkspaceConversation.__table__.update()
                    .where(
                        WorkspaceConversation.conversation_id == conversation_id,
                        WorkspaceConversation.created_by == actor_id,
                    )
                    .values(title=title.strip(), updated_at=utc_now())
                    .returning(*WorkspaceConversation.__table__.c)
                )
                .mappings()
                .one_or_none()
            )
        return dict(row) if row else None

    def get_conversation(self, conversation_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = (
                connection.execute(
                    select(WorkspaceConversation.__table__).where(
                        WorkspaceConversation.conversation_id == conversation_id
                    )
                )
                .mappings()
                .one_or_none()
            )
        return dict(row) if row else None

    def _persist_message(
        self,
        connection: Any,
        conversation_id: str,
        *,
        message_id: str,
        role: str,
        message_type: str,
        text: str,
        now: str,
        client_message_id: str | None = None,
        report_version_id: str | None = None,
        content_scope: str | None = None,
        limitations: list[dict[str, Any]] | None = None,
        context_artifact_ids: list[str] | None = None,
        memory_ids_used: list[str] | None = None,
        meta: dict[str, Any] | None = None,
        active_report_version_id: str | None = None,
    ) -> str:
        """Single write path for ws_messages.

        Allocates the per-conversation ``seq``, inserts the projection row, and
        appends the matching ``message/*`` event to the ws_events spine in the
        same transaction. Everything ``_fold_message_rows`` needs to rebuild
        the row travels in the event payload — the message table is derived
        state, never the source of truth.
        """
        seq = connection.execute(
            select(func.coalesce(func.max(WorkspaceMessage.seq), 0) + 1).where(
                WorkspaceMessage.conversation_id == conversation_id
            )
        ).scalar_one()
        limitations = limitations or []
        context_artifact_ids = context_artifact_ids or []
        memory_ids_used = memory_ids_used or []
        meta = meta or {}
        connection.execute(
            pg_insert(WorkspaceMessage).values(
                message_id=message_id,
                conversation_id=conversation_id,
                client_message_id=client_message_id,
                role=role,
                message_type=message_type,
                text=text,
                report_version_id=report_version_id,
                content_scope=content_scope,
                limitations_json=canonical_json(limitations),
                context_artifact_ids_json=canonical_json(context_artifact_ids),
                memory_ids_used_json=canonical_json(memory_ids_used),
                seq=seq,
                surface=True,
                meta_json=canonical_json(meta),
                created_at=now,
            )
        )
        conversation_update: dict[str, Any] = {"updated_at": now}
        if active_report_version_id is not None:
            conversation_update["active_report_version_id"] = active_report_version_id
        connection.execute(
            WorkspaceConversation.__table__.update()
            .where(WorkspaceConversation.conversation_id == conversation_id)
            .values(**conversation_update)
        )
        project_id = connection.execute(
            select(WorkspaceConversation.project_id).where(WorkspaceConversation.conversation_id == conversation_id)
        ).scalar_one()
        event_sequence = connection.execute(
            select(func.coalesce(func.max(WorkspaceEvent.sequence), 0) + 1).where(
                WorkspaceEvent.project_id == project_id
            )
        ).scalar_one()
        connection.execute(
            pg_insert(WorkspaceEvent).values(
                event_id=new_id("evt"),
                sequence=event_sequence,
                project_id=project_id,
                conversation_id=conversation_id,
                event_type=f"message/{role}",
                entity_id=message_id,
                data_json=canonical_json(
                    {
                        "message_id": message_id,
                        "seq": seq,
                        "role": role,
                        "message_type": message_type,
                        "text": text,
                        "client_message_id": client_message_id,
                        "report_version_id": report_version_id,
                        "content_scope": content_scope,
                        "limitations": limitations,
                        "context_artifact_ids": context_artifact_ids,
                        "memory_ids_used": memory_ids_used,
                        "meta": meta,
                        "created_at": now,
                    }
                ),
                created_at=now,
            )
        )
        return message_id

    def _fold_message_rows(self, connection: Any, conversation_id: str) -> list[dict[str, Any]]:
        """Derive ws_messages rows from ``message/*`` events, in spine order."""
        rows = (
            connection.execute(
                select(WorkspaceEvent.__table__)
                .where(
                    WorkspaceEvent.conversation_id == conversation_id,
                    WorkspaceEvent.event_type.in_(("message/user", "message/assistant")),
                )
                .order_by(WorkspaceEvent.sequence)
            )
            .mappings()
            .all()
        )
        folded: list[dict[str, Any]] = []
        for row in rows:
            data = _loads(row["data_json"], {})
            folded.append(
                {
                    "message_id": data["message_id"],
                    "conversation_id": row["conversation_id"],
                    "client_message_id": data.get("client_message_id"),
                    "role": data["role"],
                    "message_type": data["message_type"],
                    "text": data["text"],
                    "report_version_id": data.get("report_version_id"),
                    "content_scope": data.get("content_scope"),
                    "limitations": data.get("limitations", []),
                    "context_artifact_ids": data.get("context_artifact_ids", []),
                    "memory_ids_used": data.get("memory_ids_used", []),
                    "seq": data["seq"],
                    "surface": True,
                    "shadowed_by": None,
                    "meta": data.get("meta", {}),
                    "created_at": data["created_at"],
                }
            )
        return folded

    def fold_messages(self, conversation_id: str) -> list[dict[str, Any]]:
        """Replay the spine and return the conversation's messages without writing."""
        with self._connect() as connection:
            return self._fold_message_rows(connection, conversation_id)

    def rebuild_message_projection(self, conversation_id: str) -> dict[str, Any]:
        """Delete and rebuild a conversation's ws_messages rows from the spine.

        Citations are projection-external rows keyed by message_id; they are
        snapshotted and restored so the rebuild stays lossless. Deleting the
        projection and folding the log again must always yield identical rows.
        """
        with self._write_lock(), self._connect() as connection:
            stale_ids = select(WorkspaceMessage.message_id).where(WorkspaceMessage.conversation_id == conversation_id)
            citations = (
                connection.execute(
                    select(WorkspaceMessageCitation.__table__).where(WorkspaceMessageCitation.message_id.in_(stale_ids))
                )
                .mappings()
                .all()
            )
            connection.execute(
                delete(WorkspaceMessageCitation).where(WorkspaceMessageCitation.message_id.in_(stale_ids))
            )
            connection.execute(delete(WorkspaceMessage).where(WorkspaceMessage.conversation_id == conversation_id))
            folded = self._fold_message_rows(connection, conversation_id)
            for item in folded:
                connection.execute(
                    pg_insert(WorkspaceMessage).values(
                        message_id=item["message_id"],
                        conversation_id=item["conversation_id"],
                        client_message_id=item["client_message_id"],
                        role=item["role"],
                        message_type=item["message_type"],
                        text=item["text"],
                        report_version_id=item["report_version_id"],
                        content_scope=item["content_scope"],
                        limitations_json=canonical_json(item["limitations"]),
                        context_artifact_ids_json=canonical_json(item["context_artifact_ids"]),
                        memory_ids_used_json=canonical_json(item["memory_ids_used"]),
                        seq=item["seq"],
                        surface=True,
                        meta_json=canonical_json(item["meta"]),
                        created_at=item["created_at"],
                    )
                )
            for citation in citations:
                connection.execute(pg_insert(WorkspaceMessageCitation).values(**dict(citation)))
        return {
            "conversation_id": conversation_id,
            "rebuilt_messages": len(folded),
            "restored_citations": len(citations),
        }

    def save_user_message(
        self,
        conversation_id: str,
        client_message_id: str,
        user_text: str,
        report_version_id: str | None = None,
    ) -> dict[str, Any]:
        """Execute save user message."""
        now = utc_now()
        with self._write_lock(), self._connect() as connection:
            duplicate = (
                connection.execute(
                    select(WorkspaceMessage.__table__).where(
                        WorkspaceMessage.conversation_id == conversation_id,
                        WorkspaceMessage.client_message_id == client_message_id,
                    )
                )
                .mappings()
                .one_or_none()
            )
            if duplicate:
                return self._message_row(duplicate, connection)
            message_id = new_id("msg")
            self._persist_message(
                connection,
                conversation_id,
                message_id=message_id,
                role="user",
                message_type="user_message",
                text=user_text,
                now=now,
                client_message_id=client_message_id,
                report_version_id=report_version_id,
            )
            row = (
                connection.execute(select(WorkspaceMessage.__table__).where(WorkspaceMessage.message_id == message_id))
                .mappings()
                .one()
            )
        return self._message_row(row, None, [])

    def save_turn(
        self,
        conversation_id: str,
        client_message_id: str,
        user_text: str,
        assistant: dict[str, Any],
    ) -> tuple[dict[str, Any], bool]:
        now = utc_now()
        with self._write_lock(), self._connect() as connection:
            duplicate = (
                connection.execute(
                    select(WorkspaceMessage.__table__).where(
                        WorkspaceMessage.conversation_id == conversation_id,
                        WorkspaceMessage.client_message_id == client_message_id,
                    )
                )
                .mappings()
                .one_or_none()
            )
            if duplicate:
                assistant_row = (
                    connection.execute(
                        select(WorkspaceMessage.__table__)
                        .where(
                            WorkspaceMessage.conversation_id == conversation_id,
                            WorkspaceMessage.role == "assistant",
                            WorkspaceMessage.created_at >= duplicate["created_at"],
                        )
                        .order_by(WorkspaceMessage.created_at)
                        .limit(1)
                    )
                    .mappings()
                    .one_or_none()
                )
                return self._message_row(assistant_row or duplicate, connection), True
            user_message_id = new_id("msg")
            self._persist_message(
                connection,
                conversation_id,
                message_id=user_message_id,
                role="user",
                message_type="user_message",
                text=user_text,
                now=now,
                client_message_id=client_message_id,
                report_version_id=assistant.get("report_version_id"),
            )
            assistant_id = new_id("msg")
            self._persist_message(
                connection,
                conversation_id,
                message_id=assistant_id,
                role="assistant",
                message_type=assistant["message_type"],
                text=assistant["text"],
                now=now,
                report_version_id=assistant.get("report_version_id"),
                content_scope=assistant.get("content_scope"),
                limitations=assistant.get("limitations", []),
                context_artifact_ids=assistant.get("context_artifact_ids", []),
                memory_ids_used=assistant.get("memory_ids_used", []),
            )
            for citation in assistant.get("citations", []):
                # A citation for an in-flight review (no ReportVersion exists
                # yet) has nothing to trace to in the citation audit table —
                # still returned to the caller for display, just not persisted.
                if not citation.get("report_version_id"):
                    continue
                connection.execute(
                    pg_insert(WorkspaceMessageCitation).values(
                        citation_id=new_id("cit"),
                        message_id=assistant_id,
                        project_id=citation["project_id"],
                        report_version_id=citation["report_version_id"],
                        paper_id=citation["paper_id"],
                        evidence_id=citation.get("evidence_id"),
                        quote=citation.get("quote", ""),
                        source_url=citation.get("source_url", ""),
                        valid=int(citation.get("valid", False)),
                        created_at=now,
                    )
                )
            row = (
                connection.execute(
                    select(WorkspaceMessage.__table__).where(WorkspaceMessage.message_id == assistant_id)
                )
                .mappings()
                .one()
            )
        return self._message_row(row, None, assistant.get("citations", [])), False

    def create_assistant_message(
        self,
        conversation_id: str,
        text: str,
        report_version_id: str | None = None,
        message_type: str = "final_report",
        client_message_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Execute create assistant message."""
        now = utc_now()
        with self._write_lock(), self._connect() as connection:
            identity_filters = (
                WorkspaceMessage.client_message_id == client_message_id
                if client_message_id
                else and_(
                    WorkspaceMessage.message_type == message_type,
                    WorkspaceMessage.report_version_id == report_version_id,
                )
            )
            existing = (
                connection.execute(
                    select(WorkspaceMessage.__table__)
                    .where(
                        WorkspaceMessage.conversation_id == conversation_id,
                        WorkspaceMessage.role == "assistant",
                        identity_filters,
                    )
                    .order_by(WorkspaceMessage.created_at.desc())
                    .limit(1)
                )
                .mappings()
                .one_or_none()
            )
            if existing:
                return self._message_row(existing, connection)
            message_id = new_id("msg")
            self._persist_message(
                connection,
                conversation_id,
                message_id=message_id,
                role="assistant",
                message_type=message_type,
                text=text,
                now=now,
                client_message_id=client_message_id,
                report_version_id=report_version_id,
                content_scope="report",
                active_report_version_id=report_version_id,
            )
            row = (
                connection.execute(select(WorkspaceMessage.__table__).where(WorkspaceMessage.message_id == message_id))
                .mappings()
                .one()
            )
        return self._message_row(row, None, [])

    def _message_row(
        self,
        row: Any,
        connection: Any | None = None,
        citations: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        value = dict(row)
        for field in ("limitations_json", "context_artifact_ids_json", "memory_ids_used_json"):
            value[field.removesuffix("_json")] = _loads(value.pop(field), [])
        if citations is None:
            owns = connection is None
            connection = connection or self._connect()
            rows = (
                connection.execute(
                    select(WorkspaceMessageCitation.__table__).where(
                        WorkspaceMessageCitation.message_id == value["message_id"]
                    )
                )
                .mappings()
                .all()
            )
            citations = [dict(item) for item in rows]
            if owns:
                connection.close()
        value["citations"] = citations
        return value

    def list_messages(self, conversation_id: str) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = (
                connection.execute(
                    select(WorkspaceMessage.__table__)
                    .where(WorkspaceMessage.conversation_id == conversation_id)
                    # seq is the spine order: created_at ties (a turn's user and
                    # assistant share one timestamp) must not shuffle rows.
                    .order_by(WorkspaceMessage.seq, WorkspaceMessage.message_id)
                )
                .mappings()
                .all()
            )
            return [self._message_row(row, connection) for row in rows]

    def create_memory(self, data: dict[str, Any]) -> dict[str, Any]:
        memory_id, now = new_id("mem"), utc_now()
        expires_at = None
        if data.get("ttl_seconds"):
            expires_at = (datetime.now(UTC) + timedelta(seconds=data["ttl_seconds"])).isoformat()
        dependency = content_hash({"evidence": data.get("evidence_ids", []), "version": data.get("report_version_id")})
        with self._write_lock(), self._connect() as connection:
            row = (
                connection.execute(
                    pg_insert(WorkspaceMemory)
                    .values(
                        memory_id=memory_id,
                        scope="session" if data.get("conversation_id") else "project",
                        project_id=data["project_id"],
                        conversation_id=data.get("conversation_id"),
                        memory_type=data["memory_type"],
                        content_json=canonical_json(data["content"]),
                        evidence_ids_json=canonical_json(data.get("evidence_ids", [])),
                        report_version_id=data.get("report_version_id"),
                        dependency_hash=dependency,
                        status="proposed",
                        created_by=data["created_by"],
                        confirmed_by=None,
                        supersedes_memory_id=None,
                        created_at=now,
                        expires_at=expires_at,
                        deleted_at=None,
                    )
                    .returning(*WorkspaceMemory.__table__.c)
                )
                .mappings()
                .one()
            )
        return self._memory_row(row)

    def _memory_row(self, row: Any) -> dict[str, Any]:
        value = dict(row)
        value["content"] = _loads(value.pop("content_json"), {})
        value["evidence_ids"] = _loads(value.pop("evidence_ids_json"), [])
        return value

    def get_memory(self, project_id: str, memory_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = (
                connection.execute(
                    select(WorkspaceMemory.__table__).where(
                        WorkspaceMemory.project_id == project_id,
                        WorkspaceMemory.memory_id == memory_id,
                    )
                )
                .mappings()
                .one_or_none()
            )
        return self._memory_row(row) if row else None

    def list_memories(self, project_id: str, include_inactive: bool = True) -> list[dict[str, Any]]:
        with self._write_lock(), self._connect() as connection:
            connection.execute(
                update(WorkspaceMemory)
                .where(
                    WorkspaceMemory.project_id == project_id,
                    WorkspaceMemory.status.in_(["proposed", "active"]),
                    WorkspaceMemory.expires_at.is_not(None),
                    WorkspaceMemory.expires_at <= utc_now(),
                )
                .values(status="expired")
            )
            query = select(WorkspaceMemory.__table__).where(
                WorkspaceMemory.project_id == project_id, WorkspaceMemory.deleted_at.is_(None)
            )
            if not include_inactive:
                query = query.where(WorkspaceMemory.status == "active")
            rows = connection.execute(query.order_by(WorkspaceMemory.created_at.desc())).mappings().all()
        return [self._memory_row(row) for row in rows]

    def confirm_memory(self, project_id: str, memory_id: str, actor_id: str) -> dict[str, Any] | None:
        with self._write_lock(), self._connect() as connection:
            connection.execute(
                update(WorkspaceMemory)
                .where(
                    WorkspaceMemory.project_id == project_id,
                    WorkspaceMemory.memory_id == memory_id,
                    WorkspaceMemory.status == "proposed",
                )
                .values(status="active", confirmed_by=actor_id)
            )
        return self.get_memory(project_id, memory_id)

    def supersede_memory(
        self, old: dict[str, Any], actor_id: str, content: dict[str, Any], evidence_ids: list[str]
    ) -> dict[str, Any]:
        with self._write_lock(), self._connect() as connection:
            connection.execute(
                update(WorkspaceMemory).where(WorkspaceMemory.memory_id == old["memory_id"]).values(status="superseded")
            )
        new_memory = self.create_memory(
            {
                "project_id": old["project_id"],
                "conversation_id": old["conversation_id"],
                "memory_type": old["memory_type"],
                "content": content,
                "evidence_ids": evidence_ids,
                "report_version_id": old["report_version_id"],
                "created_by": actor_id,
            }
        )
        with self._write_lock(), self._connect() as connection:
            connection.execute(
                update(WorkspaceMemory)
                .where(WorkspaceMemory.memory_id == new_memory["memory_id"])
                .values(supersedes_memory_id=old["memory_id"])
            )
        return self.get_memory(old["project_id"], new_memory["memory_id"]) or new_memory

    def delete_memory(self, project_id: str, memory_id: str) -> bool:
        with self._write_lock(), self._connect() as connection:
            result = connection.execute(
                update(WorkspaceMemory)
                .where(
                    WorkspaceMemory.project_id == project_id,
                    WorkspaceMemory.memory_id == memory_id,
                    WorkspaceMemory.deleted_at.is_(None),
                )
                .values(status="deleted", deleted_at=utc_now())
            )
        return result.rowcount > 0

    def create_research_plan(self, data: dict[str, Any]) -> dict[str, Any]:
        plan_id, now = new_id("plan"), utc_now()
        with self._write_lock(), self._connect() as connection:
            row = (
                connection.execute(
                    pg_insert(WorkspaceResearchPlan)
                    .values(
                        plan_id=plan_id,
                        project_id=data["project_id"],
                        conversation_id=data.get("conversation_id"),
                        prompt=data["prompt"],
                        normalized_question=data["normalized_question"],
                        sub_queries_json=canonical_json(data["sub_queries"]),
                        sources_json=canonical_json(data["sources"]),
                        selection_criteria_json=canonical_json(data.get("selection_criteria", [])),
                        status="proposed",
                        created_by=data["created_by"],
                        approved_by=None,
                        approved_at=None,
                        job_id=None,
                        created_at=now,
                    )
                    .returning(*WorkspaceResearchPlan.__table__.c)
                )
                .mappings()
                .one()
            )
        return self._research_plan_row(row)

    def _research_plan_row(self, row: Any) -> dict[str, Any]:
        value = dict(row)
        for field in ("sub_queries_json", "sources_json", "selection_criteria_json"):
            value[field.removesuffix("_json")] = _loads(value.pop(field), [])
        return value

    def get_research_plan(self, project_id: str, plan_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = (
                connection.execute(
                    select(WorkspaceResearchPlan.__table__).where(
                        WorkspaceResearchPlan.project_id == project_id,
                        WorkspaceResearchPlan.plan_id == plan_id,
                    )
                )
                .mappings()
                .one_or_none()
            )
        return self._research_plan_row(row) if row else None

    def approve_research_plan(
        self, project_id: str, plan_id: str, actor_id: str, sub_queries: list[str], sources: list[str]
    ) -> dict[str, Any] | None:
        with self._write_lock(), self._connect() as connection:
            row = (
                connection.execute(
                    select(WorkspaceResearchPlan.__table__)
                    .where(WorkspaceResearchPlan.project_id == project_id, WorkspaceResearchPlan.plan_id == plan_id)
                    .with_for_update()
                )
                .mappings()
                .one_or_none()
            )
            if not row or row["status"] != "proposed":
                return None
            connection.execute(
                update(WorkspaceResearchPlan)
                .where(WorkspaceResearchPlan.plan_id == plan_id)
                .values(
                    sub_queries_json=canonical_json(sub_queries),
                    sources_json=canonical_json(sources),
                    status="approved",
                    approved_by=actor_id,
                    approved_at=utc_now(),
                )
            )
        return self.get_research_plan(project_id, plan_id)

    def attach_research_plan_job(self, project_id: str, plan_id: str, job_id: str) -> None:
        with self._write_lock(), self._connect() as connection:
            connection.execute(
                update(WorkspaceResearchPlan)
                .where(WorkspaceResearchPlan.project_id == project_id, WorkspaceResearchPlan.plan_id == plan_id)
                .values(job_id=job_id)
            )

    def create_action(self, data: dict[str, Any]) -> dict[str, Any]:
        action_id, now = new_id("act"), utc_now()
        with self._write_lock(), self._connect() as connection:
            row = (
                connection.execute(
                    pg_insert(WorkspaceActionProposal)
                    .values(
                        action_id=action_id,
                        project_id=data["project_id"],
                        conversation_id=data.get("conversation_id"),
                        base_report_version_id=data.get("base_report_version_id"),
                        action_type=data["action_type"],
                        parameters_json=canonical_json(data["parameters"]),
                        reason=data["reason"],
                        source_feedback_id=data.get("source_feedback_id"),
                        acceptance_criteria_json=canonical_json(data.get("acceptance_criteria", [])),
                        estimated_impact_json=canonical_json(data["estimated_impact"]),
                        status="proposed",
                        proposed_by=data["proposed_by"],
                        approved_by=None,
                        approved_at=None,
                        idempotency_key=None,
                        approval_payload_hash=None,
                        executed_job_id=None,
                        result_report_version_id=None,
                        result_artifact_ids_json="[]",
                        failure_code=None,
                        created_at=now,
                        completed_at=None,
                    )
                    .returning(*WorkspaceActionProposal.__table__.c)
                )
                .mappings()
                .one()
            )
        return self._action_row(row)

    def _action_row(self, row: Any) -> dict[str, Any]:
        value = dict(row)
        for field in (
            "parameters_json",
            "acceptance_criteria_json",
            "estimated_impact_json",
            "result_artifact_ids_json",
        ):
            value[field.removesuffix("_json")] = _loads(
                value.pop(field), {} if field == "estimated_impact_json" else []
            )
        return value

    def get_action(self, action_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = (
                connection.execute(
                    select(WorkspaceActionProposal.__table__).where(WorkspaceActionProposal.action_id == action_id)
                )
                .mappings()
                .one_or_none()
            )
        return self._action_row(row) if row else None

    def decide_action(
        self, action_id: str, actor_id: str, decision: str, idempotency_key: str | None, payload: dict[str, Any]
    ) -> tuple[dict[str, Any] | None, str | None]:
        payload_hash = content_hash(payload)
        with self._write_lock(), self._connect() as connection:
            row = (
                connection.execute(
                    select(WorkspaceActionProposal.__table__).where(WorkspaceActionProposal.action_id == action_id)
                )
                .mappings()
                .one_or_none()
            )
            if not row:
                return None, "not_found"
            current = self._action_row(row)
            if current["status"] != "proposed":
                if decision == "approved" and current.get("idempotency_key") == idempotency_key:
                    if current.get("approval_payload_hash") == payload_hash:
                        return current, None
                    return current, "duplicate_key"
                return current, "invalid_transition"
            project = (
                connection.execute(
                    select(WorkspaceProject.active_report_version_id).where(
                        WorkspaceProject.project_id == current["project_id"]
                    )
                )
                .mappings()
                .one_or_none()
            )
            if (
                current["base_report_version_id"]
                and project
                and current["base_report_version_id"] != project["active_report_version_id"]
            ):
                connection.execute(
                    update(WorkspaceActionProposal)
                    .where(WorkspaceActionProposal.action_id == action_id)
                    .values(status="stale")
                )
                current["status"] = "stale"
                return current, "stale"
            if decision == "approved":
                connection.execute(
                    update(WorkspaceActionProposal)
                    .where(WorkspaceActionProposal.action_id == action_id)
                    .values(
                        status="approved",
                        approved_by=actor_id,
                        approved_at=utc_now(),
                        idempotency_key=idempotency_key,
                        approval_payload_hash=payload_hash,
                    )
                )
            else:
                connection.execute(
                    update(WorkspaceActionProposal)
                    .where(WorkspaceActionProposal.action_id == action_id)
                    .values(status=decision, failure_code=payload.get("reason"))
                )
        return self.get_action(action_id), None

    def update_action_result(
        self,
        action_id: str,
        status: str,
        job_id: str | None = None,
        version_id: str | None = None,
        failure: str | None = None,
    ) -> dict[str, Any] | None:
        with self._write_lock(), self._connect() as connection:
            connection.execute(
                update(WorkspaceActionProposal)
                .where(WorkspaceActionProposal.action_id == action_id)
                .values(
                    status=status,
                    executed_job_id=func.coalesce(literal(job_id), WorkspaceActionProposal.executed_job_id),
                    result_report_version_id=func.coalesce(
                        literal(version_id), WorkspaceActionProposal.result_report_version_id
                    ),
                    failure_code=failure,
                    completed_at=utc_now() if status in {"completed", "failed", "cancelled"} else None,
                )
            )
        return self.get_action(action_id)

    def upsert_gaps_from_report(self, project_id: str, version_id: str, report: dict[str, Any]) -> list[dict[str, Any]]:
        papers = report.get("papers", [])
        now = utc_now()
        with self._write_lock(), self._connect() as connection:
            for raw in report.get("potential_gaps", []):
                gap_id = raw.get("gap_id") or new_id("gap")
                coverage = raw.get("coverage", [])
                present = sum(1 for item in coverage if item.get("mentioned") is True)
                not_reported = sum(1 for item in coverage if item.get("mentioned") is False)
                unknown = max(0, len(papers) - len(coverage))
                connection.execute(
                    pg_insert(WorkspaceGap)
                    .values(
                        gap_id=gap_id,
                        project_id=project_id,
                        report_version_id=version_id,
                        gap_type="methodological",
                        scoped_statement=raw.get("scope_statement", raw.get("aspect", "")),
                        status="candidate",
                        corpus_size=len(papers),
                        present_count=present,
                        not_reported_count=not_reported,
                        unknown_count=unknown,
                        source_scope="openalex",
                        content_scope="abstract",
                        coverage_json=canonical_json(coverage),
                        counterevidence_paper_ids_json="[]",
                        created_at=now,
                    )
                    .on_conflict_do_nothing(index_elements=[WorkspaceGap.gap_id])
                )
        return self.list_gaps(project_id, version_id)

    def _gap_row(self, row: Any) -> dict[str, Any]:
        value = dict(row)
        value["coverage"] = _loads(value.pop("coverage_json"), [])
        value["counterevidence_paper_ids"] = _loads(value.pop("counterevidence_paper_ids_json"), [])
        return value

    def list_gaps(self, project_id: str, version_id: str | None = None) -> list[dict[str, Any]]:
        with self._connect() as connection:
            query = select(WorkspaceGap.__table__).where(WorkspaceGap.project_id == project_id)
            if version_id:
                query = query.where(WorkspaceGap.report_version_id == version_id)
            rows = connection.execute(query.order_by(WorkspaceGap.created_at)).mappings().all()
        return [self._gap_row(row) for row in rows]

    def get_gap(self, gap_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = (
                connection.execute(select(WorkspaceGap.__table__).where(WorkspaceGap.gap_id == gap_id))
                .mappings()
                .one_or_none()
            )
        return self._gap_row(row) if row else None

    def complete_gap_countersearch(
        self, gap_id: str, report_version_id: str, counterevidence_paper_ids: list[str]
    ) -> dict[str, Any] | None:
        status = "contradicted" if counterevidence_paper_ids else "partially_supported"
        with self._write_lock(), self._connect() as connection:
            connection.execute(
                update(WorkspaceGap)
                .where(WorkspaceGap.gap_id == gap_id)
                .values(
                    report_version_id=report_version_id,
                    status=status,
                    counterevidence_paper_ids_json=canonical_json(counterevidence_paper_ids),
                )
            )
        return self.get_gap(gap_id)

    def save_gap_review(self, gap: dict[str, Any], actor_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        decision_id, feedback_id, memory_id, now = new_id("gdec"), new_id("fb"), new_id("mem"), utc_now()
        status_map = {
            "approve": "reviewer_approved",
            "narrow": "reviewer_narrowed",
            "reject": "reviewer_rejected",
            "request_more_evidence": "insufficient_coverage",
        }
        requested = "countersearch" if payload["verdict"] == "request_more_evidence" else "none"
        with self._write_lock(), self._connect() as connection:
            connection.execute(
                pg_insert(WorkspaceGapDecision).values(
                    decision_id=decision_id,
                    gap_id=gap["gap_id"],
                    project_id=gap["project_id"],
                    report_version_id=gap["report_version_id"],
                    reviewer_id=actor_id,
                    verdict=payload["verdict"],
                    revised_statement=payload.get("revised_statement"),
                    note=payload.get("note", ""),
                    reviewed_at=now,
                )
            )
            connection.execute(
                update(WorkspaceGap)
                .where(WorkspaceGap.gap_id == gap["gap_id"])
                .values(
                    status=status_map[payload["verdict"]],
                    scoped_statement=func.coalesce(payload.get("revised_statement"), WorkspaceGap.scoped_statement),
                )
            )
            connection.execute(
                pg_insert(WorkspaceReviewerFeedback).values(
                    feedback_id=feedback_id,
                    project_id=gap["project_id"],
                    report_version_id=gap["report_version_id"],
                    source_decision_id=decision_id,
                    target_type="gap",
                    target_id=gap["gap_id"],
                    verdict=payload["verdict"],
                    note=payload.get("note", ""),
                    revised_text=payload.get("revised_statement"),
                    requested_action=requested,
                    status="received",
                    action_id=None,
                    memory_id=memory_id,
                    created_at=now,
                    acknowledged_at=None,
                )
            )
            connection.execute(
                pg_insert(WorkspaceMemory).values(
                    memory_id=memory_id,
                    scope="project",
                    project_id=gap["project_id"],
                    conversation_id=None,
                    memory_type="reviewer_feedback",
                    content_json=canonical_json(
                        {
                            "feedback_id": feedback_id,
                            "gap_id": gap["gap_id"],
                            "verdict": payload["verdict"],
                            "note": payload.get("note", ""),
                        }
                    ),
                    evidence_ids_json=canonical_json([gap["gap_id"]]),
                    report_version_id=gap["report_version_id"],
                    dependency_hash=None,
                    status="proposed",
                    created_by=actor_id,
                    confirmed_by=None,
                    supersedes_memory_id=None,
                    created_at=now,
                    expires_at=None,
                    deleted_at=None,
                )
            )
        return {
            "decision_id": decision_id,
            "feedback_id": feedback_id,
            "memory_id": memory_id,
            "gap": self.get_gap(gap["gap_id"]),
        }

    def list_feedback(self, project_id: str) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = (
                connection.execute(
                    select(WorkspaceReviewerFeedback.__table__)
                    .where(WorkspaceReviewerFeedback.project_id == project_id)
                    .order_by(WorkspaceReviewerFeedback.created_at.desc())
                )
                .mappings()
                .all()
            )
        return [dict(row) for row in rows]

    def create_reviewer_feedback(
        self,
        project_id: str,
        report_version_id: str,
        actor_id: str,
        target_type: str,
        target_id: str,
        verdict: str,
        note: str,
        requested_action: str,
    ) -> dict[str, Any]:
        feedback_id, memory_id, now = new_id("fb"), new_id("mem"), utc_now()
        source_decision_id = new_id("decision")
        with self._write_lock(), self._connect() as connection:
            connection.execute(
                pg_insert(WorkspaceReviewerFeedback).values(
                    feedback_id=feedback_id,
                    project_id=project_id,
                    report_version_id=report_version_id,
                    source_decision_id=source_decision_id,
                    target_type=target_type,
                    target_id=target_id,
                    verdict=verdict,
                    note=note,
                    revised_text=None,
                    requested_action=requested_action,
                    status="received",
                    action_id=None,
                    memory_id=memory_id,
                    created_at=now,
                    acknowledged_at=None,
                )
            )
            connection.execute(
                pg_insert(WorkspaceMemory).values(
                    memory_id=memory_id,
                    scope="project",
                    project_id=project_id,
                    conversation_id=None,
                    memory_type="reviewer_feedback",
                    content_json=canonical_json(
                        {
                            "feedback_id": feedback_id,
                            "target_type": target_type,
                            "target_id": target_id,
                            "verdict": verdict,
                            "note": note,
                            "requested_action": requested_action,
                        }
                    ),
                    evidence_ids_json=canonical_json([target_id]),
                    report_version_id=report_version_id,
                    dependency_hash=None,
                    status="proposed",
                    created_by=actor_id,
                    confirmed_by=None,
                    supersedes_memory_id=None,
                    created_at=now,
                    expires_at=None,
                    deleted_at=None,
                )
            )
        return {
            "feedback_id": feedback_id,
            "memory_id": memory_id,
            "source_decision_id": source_decision_id,
            "project_id": project_id,
            "report_version_id": report_version_id,
            "target_type": target_type,
            "target_id": target_id,
            "verdict": verdict,
            "requested_action": requested_action,
            "status": "received",
        }

    def audit(
        self,
        project_id: str,
        actor_id: str,
        event_type: str,
        entity_type: str,
        entity_id: str,
        base_version_id: str | None = None,
        result_version_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        with self._write_lock(), self._connect() as connection:
            connection.execute(
                pg_insert(WorkspaceAuditEvent).values(
                    audit_id=new_id("audit"),
                    project_id=project_id,
                    actor_id=actor_id,
                    event_type=event_type,
                    entity_type=entity_type,
                    entity_id=entity_id,
                    base_version_id=base_version_id,
                    result_version_id=result_version_id,
                    correlation_id=new_id("corr"),
                    metadata_json=canonical_json(metadata or {}),
                    created_at=utc_now(),
                )
            )

    def event(
        self,
        project_id: str,
        event_type: str,
        entity_id: str | None,
        data: dict[str, Any],
        conversation_id: str | None = None,
    ) -> dict[str, Any]:
        with self._write_lock(), self._connect() as connection:
            sequence = connection.execute(
                select(func.coalesce(func.max(WorkspaceEvent.sequence), 0) + 1).where(
                    WorkspaceEvent.project_id == project_id
                )
            ).scalar_one()
            event = {
                "event_id": new_id("evt"),
                "sequence": sequence,
                "project_id": project_id,
                "conversation_id": conversation_id,
                "event_type": event_type,
                "entity_id": entity_id,
                "data": data,
                "created_at": utc_now(),
            }
            connection.execute(
                pg_insert(WorkspaceEvent).values(
                    event_id=event["event_id"],
                    sequence=sequence,
                    project_id=project_id,
                    conversation_id=conversation_id,
                    event_type=event_type,
                    entity_id=entity_id,
                    data_json=canonical_json(data),
                    created_at=event["created_at"],
                )
            )
        return event

    def list_events(self, conversation_id: str, after_sequence: int = 0) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = (
                connection.execute(
                    select(WorkspaceEvent.__table__)
                    .where(WorkspaceEvent.conversation_id == conversation_id, WorkspaceEvent.sequence > after_sequence)
                    .order_by(WorkspaceEvent.sequence)
                )
                .mappings()
                .all()
            )
        values = []
        for row in rows:
            value = dict(row)
            value["data"] = _loads(value.pop("data_json"), {})
            values.append(value)
        return values

    def metrics(self) -> dict[str, Any]:
        with self._connect() as connection:
            factual = connection.execute(
                select(func.count())
                .select_from(WorkspaceMessage)
                .where(WorkspaceMessage.message_type == "grounded_answer")
            ).scalar_one()
            cited = connection.execute(
                select(func.count(func.distinct(WorkspaceMessage.message_id)))
                .select_from(WorkspaceMessage)
                .join(WorkspaceMessageCitation, WorkspaceMessage.message_id == WorkspaceMessageCitation.message_id)
                .where(WorkspaceMessage.message_type == "grounded_answer", WorkspaceMessageCitation.valid == 1)
            ).scalar_one()
            invalid_citations = connection.execute(
                select(func.count()).select_from(WorkspaceMessageCitation).where(WorkspaceMessageCitation.valid == 0)
            ).scalar_one()
            unconfirmed = connection.execute(
                select(func.count())
                .select_from(WorkspaceActionProposal)
                .where(
                    WorkspaceActionProposal.status.in_(["queued", "running", "completed"]),
                    WorkspaceActionProposal.approved_by.is_(None),
                )
            ).scalar_one()
            stale_applied = connection.execute(
                select(func.count())
                .select_from(WorkspaceActionProposal)
                .where(
                    WorkspaceActionProposal.status == "completed",
                    WorkspaceActionProposal.failure_code == "ACTION_STALE",
                )
            ).scalar_one()
            active_facts = connection.execute(
                select(func.count())
                .select_from(WorkspaceMemory)
                .where(
                    WorkspaceMemory.memory_type.in_(["decision", "research_scope", "reviewer_feedback"]),
                    WorkspaceMemory.status == "active",
                )
            ).scalar_one()
            invalid_facts = connection.execute(
                select(func.count())
                .select_from(WorkspaceMemory)
                .where(
                    WorkspaceMemory.memory_type.in_(["decision", "research_scope", "reviewer_feedback"]),
                    WorkspaceMemory.status == "active",
                    (WorkspaceMemory.report_version_id.is_(None) | (WorkspaceMemory.evidence_ids_json == "[]")),
                )
            ).scalar_one()
            gaps_reviewed = connection.execute(select(func.count()).select_from(WorkspaceGapDecision)).scalar_one()
            full_coverage = connection.execute(
                select(func.count())
                .select_from(WorkspaceGap)
                .where(
                    WorkspaceGap.status.in_(["reviewer_approved", "reviewer_narrowed"]),
                    WorkspaceGap.unknown_count == 0,
                    WorkspaceGap.corpus_size == (WorkspaceGap.present_count + WorkspaceGap.not_reported_count),
                )
            ).scalar_one()
        coverage = cited / factual if factual else 0.0
        return {
            "factual_answers": factual,
            "cited_factual_answers": cited,
            "factual_answer_citation_coverage": coverage,
            "invalid_citations": invalid_citations,
            "unconfirmed_mutations": unconfirmed,
            "stale_actions_applied": stale_applied,
            "active_fact_memories": active_facts,
            "invalid_fact_memories": invalid_facts,
            "gaps_reviewed": gaps_reviewed,
            "approved_gaps_with_full_coverage": full_coverage,
            "workspace_policy_passed": bool(
                factual
                and coverage == 1.0
                and invalid_citations == 0
                and unconfirmed == 0
                and stale_applied == 0
                and invalid_facts == 0
            ),
        }
