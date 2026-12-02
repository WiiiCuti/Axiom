"""Atomic candidate state transitions and reproducible validation records."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select

from src.db.discovery_models import (
    ScientificCandidate,
    ScientificCandidateStatusHistory,
    ScientificDiscoveryRun,
    ScientificValidationRun,
)
from src.db.session import session_scope
from src.services.repositories.research_corpus import canonical_json, new_id, sha256

TRANSITIONS: dict[str, frozenset[str]] = {
    "generated": frozenset({"validating_novelty", "uncertain", "stale"}),
    "validating_novelty": frozenset({"existing_work_found", "validating_compatibility", "uncertain", "stale"}),
    "validating_compatibility": frozenset({"validating_counterevidence", "rejected", "uncertain", "stale"}),
    "validating_counterevidence": frozenset({"validating_scientific_value", "rejected", "uncertain", "stale"}),
    "validating_scientific_value": frozenset({"validating_feasibility", "rejected", "uncertain", "stale"}),
    "validating_feasibility": frozenset({"validated_candidate", "rejected", "uncertain", "stale"}),
    "validated_candidate": frozenset({"reviewer_approved", "reviewer_rejected", "stale"}),
    "uncertain": frozenset({"validating_novelty", "reviewer_approved", "reviewer_rejected", "stale"}),
    "reviewer_approved": frozenset({"stale"}),
    "existing_work_found": frozenset({"stale"}),
    "rejected": frozenset({"stale"}),
    "reviewer_rejected": frozenset({"stale"}),
    "stale": frozenset(),
}


class DiscoveryRepository:
    def __init__(self, database_url: str) -> None:
        self.database_url = database_url

    def create_run(
        self,
        *,
        project_id: str,
        graph_version_id: str,
        shared_graph_version_id: str | None,
        discovery_scope: str,
        strategy_version: str,
        workflow_job_id: str,
        actor_id: str,
    ) -> dict[str, Any]:
        run = ScientificDiscoveryRun(
            discovery_run_id=new_id("discovery"),
            project_id=project_id,
            graph_version_id=graph_version_id,
            shared_graph_version_id=shared_graph_version_id,
            discovery_scope=discovery_scope,
            strategy_version=strategy_version,
            status="queued",
            workflow_job_id=workflow_job_id,
            created_by=actor_id,
        )
        with session_scope(self.database_url) as session:
            session.add(run)
            session.flush()
            return self._row(run)

    def set_run_status(self, *, project_id: str, run_id: str, status: str) -> None:
        with session_scope(self.database_url) as session:
            run = session.get(ScientificDiscoveryRun, run_id)
            if run is None or run.project_id != project_id:
                raise ValueError("Discovery run was not found in project")
            run.status = status
            if status in {"completed", "failed"}:
                run.completed_at = datetime.now(UTC)

    def run(self, *, project_id: str, run_id: str) -> dict[str, Any] | None:
        with session_scope(self.database_url) as session:
            row = session.get(ScientificDiscoveryRun, run_id)
            return self._row(row) if row is not None and row.project_id == project_id else None

    def run_for_workflow(self, *, project_id: str, workflow_job_id: str) -> dict[str, Any] | None:
        with session_scope(self.database_url) as session:
            row = session.execute(
                select(ScientificDiscoveryRun).where(
                    ScientificDiscoveryRun.project_id == project_id,
                    ScientificDiscoveryRun.workflow_job_id == workflow_job_id,
                )
            ).scalar_one_or_none()
            return self._row(row) if row is not None else None

    def run_for_identity(
        self,
        *,
        project_id: str,
        graph_version_id: str,
        shared_graph_version_id: str | None,
        discovery_scope: str,
    ) -> dict[str, Any] | None:
        """Return the latest durable run for an immutable graph-version pin."""
        with session_scope(self.database_url) as session:
            statement = select(ScientificDiscoveryRun).where(
                ScientificDiscoveryRun.project_id == project_id,
                ScientificDiscoveryRun.graph_version_id == graph_version_id,
                ScientificDiscoveryRun.discovery_scope == discovery_scope,
            )
            if shared_graph_version_id is None:
                statement = statement.where(ScientificDiscoveryRun.shared_graph_version_id.is_(None))
            else:
                statement = statement.where(ScientificDiscoveryRun.shared_graph_version_id == shared_graph_version_id)
            row = session.execute(
                statement.order_by(
                    ScientificDiscoveryRun.created_at.desc(),
                    ScientificDiscoveryRun.discovery_run_id.desc(),
                ).limit(1)
            ).scalar_one_or_none()
            return self._row(row) if row is not None else None

    def add_candidate(
        self,
        *,
        run: dict[str, Any],
        components: dict[str, Any],
        scoped_statement: str,
        uncertainty: str,
    ) -> dict[str, Any]:
        digest = sha256(canonical_json(components))
        with session_scope(self.database_url) as session:
            existing = session.execute(
                select(ScientificCandidate).where(
                    ScientificCandidate.discovery_run_id == run["discovery_run_id"],
                    ScientificCandidate.candidate_hash == digest,
                )
            ).scalar_one_or_none()
            if existing:
                return self._row(existing)
            candidate = ScientificCandidate(
                candidate_id=new_id("candidate"),
                discovery_run_id=run["discovery_run_id"],
                project_id=run["project_id"],
                graph_version_id=run["graph_version_id"],
                shared_graph_version_id=run["shared_graph_version_id"],
                candidate_type="MODEL_DATASET_TASK",
                components_json=components,
                candidate_hash=digest,
                status="generated",
                scores_json={},
                scoped_statement=scoped_statement,
                uncertainty=uncertainty,
            )
            session.add(candidate)
            session.flush()
            session.add(
                ScientificCandidateStatusHistory(
                    id=new_id("candidate_history"),
                    candidate_id=candidate.candidate_id,
                    from_status="generated",
                    to_status="generated",
                    transition_reason="deterministic candidate generation",
                    triggered_by_job=run["workflow_job_id"],
                )
            )
            return self._row(candidate)

    def transition(
        self,
        *,
        project_id: str,
        candidate_id: str,
        expected_from_status: str,
        to_status: str,
        reason: str,
        triggered_by_job: str | None = None,
    ) -> dict[str, Any]:
        if to_status not in TRANSITIONS.get(expected_from_status, frozenset()):
            raise ValueError(f"Illegal candidate transition: {expected_from_status} -> {to_status}")
        with session_scope(self.database_url) as session:
            candidate = session.execute(
                select(ScientificCandidate)
                .where(
                    ScientificCandidate.project_id == project_id,
                    ScientificCandidate.candidate_id == candidate_id,
                )
                .with_for_update()
            ).scalar_one_or_none()
            if candidate is None:
                raise ValueError("Candidate was not found in project")
            if candidate.status != expected_from_status:
                raise ValueError(f"Candidate status changed: expected {expected_from_status}, found {candidate.status}")
            candidate.status = to_status
            candidate.updated_at = datetime.now(UTC)
            session.add(
                ScientificCandidateStatusHistory(
                    id=new_id("candidate_history"),
                    candidate_id=candidate_id,
                    from_status=expected_from_status,
                    to_status=to_status,
                    transition_reason=reason,
                    triggered_by_job=triggered_by_job,
                )
            )
            return self._row(candidate)

    def add_validation(
        self,
        *,
        candidate_id: str,
        validator_type: str,
        input_payload: dict[str, Any],
        status: str,
        result: dict[str, Any],
        search_query: str | None = None,
        search_source: str | None = None,
        evidence_paper_ids: list[str] | None = None,
        evidence_chunk_ids: list[str] | None = None,
        evidence_hashes: list[str] | None = None,
    ) -> dict[str, Any]:
        digest = sha256(canonical_json(input_payload))
        with session_scope(self.database_url) as session:
            existing = session.execute(
                select(ScientificValidationRun).where(
                    ScientificValidationRun.candidate_id == candidate_id,
                    ScientificValidationRun.validator_type == validator_type,
                    ScientificValidationRun.input_hash == digest,
                )
            ).scalar_one_or_none()
            if existing:
                return self._row(existing)
            row = ScientificValidationRun(
                validation_run_id=new_id("validation"),
                candidate_id=candidate_id,
                validator_type=validator_type,
                input_hash=digest,
                status=status,
                result_json=result,
                search_query_text=search_query,
                search_source=search_source,
                search_result_hash=sha256(canonical_json(result)) if search_query else None,
                evidence_paper_ids=evidence_paper_ids or [],
                evidence_chunk_ids=evidence_chunk_ids or [],
                evidence_hashes=evidence_hashes or [],
                input_context_hash=sha256(canonical_json(input_payload)),
                completed_at=datetime.now(UTC),
            )
            session.add(row)
            session.flush()
            return self._row(row)

    def list_candidates(self, *, project_id: str) -> list[dict[str, Any]]:
        with session_scope(self.database_url) as session:
            rows = (
                session.execute(
                    select(ScientificCandidate)
                    .where(ScientificCandidate.project_id == project_id)
                    .order_by(ScientificCandidate.created_at.desc())
                )
                .scalars()
                .all()
            )
            return [self._row(row) for row in rows]

    def candidate(self, *, project_id: str, candidate_id: str) -> dict[str, Any] | None:
        with session_scope(self.database_url) as session:
            candidate = session.execute(
                select(ScientificCandidate).where(
                    ScientificCandidate.project_id == project_id,
                    ScientificCandidate.candidate_id == candidate_id,
                )
            ).scalar_one_or_none()
            if candidate is None:
                return None
            result = self._row(candidate)
            result["status_history"] = [
                self._row(row)
                for row in session.execute(
                    select(ScientificCandidateStatusHistory)
                    .where(ScientificCandidateStatusHistory.candidate_id == candidate_id)
                    .order_by(ScientificCandidateStatusHistory.changed_at)
                )
                .scalars()
                .all()
            ]
            result["validation_runs"] = [
                self._row(row)
                for row in session.execute(
                    select(ScientificValidationRun)
                    .where(ScientificValidationRun.candidate_id == candidate_id)
                    .order_by(ScientificValidationRun.started_at)
                )
                .scalars()
                .all()
            ]
            return result

    @staticmethod
    def _row(row: Any) -> dict[str, Any]:
        return {column.name: getattr(row, column.name) for column in row.__table__.columns}
