"""Real service adapters; no fixture gaps, direct route calls or synthetic data."""

import logging

from sqlalchemy import select

from src.config import get_settings
from src.db.models import WorkspaceReportVersion
from src.db.session import session_scope
from src.research_programs.literature_outcome import classify_failure, classify_literature_category
from src.research_programs.models import ResearchDataset
from src.services.dataset_aliases import derive_literature_domain_terms
from src.services.repositories.reviews import JobRepository
from src.services.repositories.workspace import WorkspaceRepository
from src.services.research_review_submission import submit_project_review

logger = logging.getLogger(__name__)


class LiteratureAdapter:
    def __init__(self, database_url, execution_database_url=None):
        self.database_url = database_url
        self.projects = WorkspaceRepository(database_url)
        self.jobs = JobRepository(execution_database_url or database_url)

    def dataset_metadata(self, program):
        """Name and provenance only; never loads train/validation/test rows."""
        mission = program.get("mission") or {}
        query = select(
            ResearchDataset.dataset_id,
            ResearchDataset.data_json["name"].astext,
            ResearchDataset.data_json["provenance"].astext,
        ).where(ResearchDataset.project_id == program["project_id"])
        if mission.get("baseline_dataset_id"):
            query = query.where(ResearchDataset.dataset_id == mission["baseline_dataset_id"])
        with session_scope(self.database_url) as session:
            rows = session.execute(query).all()
        return [{"dataset_id": r[0], "name": r[1], "provenance": r[2]} for r in rows]

    def derive_domain_terms(self, program, cycle):
        mission = program.get("mission") or {}
        enabled = mission.get("literature_derive_dataset_aliases")
        if enabled is None:
            enabled = get_settings().literature_derive_dataset_aliases
        lit_ctx = cycle.get("literature_context")
        if not enabled or lit_ctx is None or "domain_terms_provenance" in lit_ctx:
            return
        try:
            datasets = self.dataset_metadata(program)
        except Exception as exc:
            logger.warning("Dataset alias derivation skipped: catalog unavailable: %s", exc)
            return
        terms, provenance = derive_literature_domain_terms(lit_ctx.get("domain_terms") or [], datasets)
        lit_ctx["domain_terms"] = terms
        lit_ctx["domain_terms_provenance"] = provenance

    def submit(self, program, cycle):
        self.derive_domain_terms(program, cycle)
        return submit_project_review(
            projects=self.projects,
            jobs=self.jobs,
            project_id=program["project_id"],
            actor_id=program["requested_by"],
            job_id=cycle["review_job_id"],
            topic=cycle["question"],
            execution_mode="autonomous",
            literature_context=cycle.get("literature_context"),
        )

    def result(self, program, cycle):
        job_id = cycle["review_job_id"]
        status = self.jobs.get_status(job_id)
        if status is None:
            raise ValueError("Literature child job is missing")
        if status["status"] in {"queued", "running", "resuming"}:
            return None
        if status["status"] in {"pending", "pending_review", "awaiting_review", "hitl_waiting"}:
            return {"blocked": "literature_requires_review"}
        if status["status"] not in {"approved", "completed"}:
            category, reason = classify_literature_category(status=status, blocked="literature_did_not_complete")
            return {
                "blocked": "literature_did_not_complete",
                "outcome": classify_failure(status),
                "category": category,
                "reason": reason,
                "job_status": status["status"],
                "diagnostics": status.get("screening_diagnostics", {}),
                # Premise-search evidence is independent of the main review outcome.
                "premise_evidence": status.get("premise_evidence"),
            }
        report = self.jobs.get_result(job_id)
        if not report:
            return {
                "blocked": "literature_failed_without_report",
                "category": "search_source_or_infrastructure",
                "reason": "Report missing from completed job",
            }
        gaps = report.get("potential_gaps") or []
        if not report.get("premise_evidence") and status.get("premise_evidence"):
            report = {**report, "premise_evidence": status["premise_evidence"]}
        if not any(g.get("verification_status") == "not_refuted_by_counter_search" for g in gaps):
            health = status.get("search_health") or report.get("search_health") or []
            latest = max((h.get("attempt", 0) for h in health), default=0)
            if any(h.get("failed_sources") for h in health if h.get("attempt", 0) == latest):
                category, reason = classify_literature_category(
                    status={**status, "search_health": health}, blocked="literature_search_incomplete"
                )
                return {
                    "blocked": "literature_search_incomplete",
                    "outcome": classify_failure({**status, "search_health": health}),
                    "category": category,
                    "reason": reason,
                    "diagnostics": status.get("screening_diagnostics", {}),
                }
            if any(
                g.get("verification_status") in {"counter_search_failed", "counter_search_incomplete"} for g in gaps
            ):
                return {
                    "blocked": "literature_countersearch_incomplete",
                    "outcome": "retryable_failure",
                    "category": "search_source_or_infrastructure",
                    "reason": "Literature counter-search was incomplete or failed.",
                    "diagnostics": status.get("screening_diagnostics", {}),
                }
        with session_scope(self.database_url) as session:
            version = session.execute(
                select(WorkspaceReportVersion)
                .where(
                    WorkspaceReportVersion.project_id == program["project_id"], WorkspaceReportVersion.job_id == job_id
                )
                .order_by(WorkspaceReportVersion.version_number.desc())
                .limit(1)
            ).scalar_one_or_none()
            if version:
                import json

                return {
                    "report_version_id": version.report_version_id,
                    "report": json.loads(version.report_json),
                    "diagnostics": status.get("screening_diagnostics", {}),
                }
        version = self.projects.create_report_version(
            program["project_id"], report, program["requested_by"], "research_program_literature", job_id=job_id
        )
        return {
            "report_version_id": version["report_version_id"],
            "report": report,
            "diagnostics": status.get("screening_diagnostics", {}),
        }
