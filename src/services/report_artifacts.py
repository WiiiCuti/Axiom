"""Axiom report artifacts module."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from time import monotonic
from typing import Any, Literal

from sqlalchemy import select, text

from src.db.models import WorkspaceReportVersion
from src.db.research_models import ResearchReportArtifact, ResearchWorkflowJob
from src.db.session import session_scope
from src.services.observability import bind_log_context, log_trace
from src.services.repositories.research_corpus import canonical_json, new_id, sha256

ArtifactType = Literal["quick_overview", "themes", "literature_review", "gap_positioning", "gap_critique"]
ARTIFACT_TYPES = frozenset({"quick_overview", "themes", "literature_review", "gap_positioning", "gap_critique"})


class ReportArtifactService:
    def __init__(self, database_url: str) -> None:
        self.database_url = database_url

    @staticmethod
    def _row(row: ResearchReportArtifact) -> dict[str, Any]:
        return {
            "artifact_id": row.artifact_id,
            "project_id": row.project_id,
            "report_version_id": row.report_version_id,
            "workflow_job_id": row.workflow_job_id,
            "artifact_type": row.artifact_type,
            "target_id": row.target_id or None,
            "input_hash": row.input_hash,
            "status": row.status,
            "payload": dict(row.payload_json or {}),
            "error_code": row.error_code,
            "error_detail": row.error_detail,
            "requested_by": row.requested_by,
            "created_at": row.created_at.isoformat() if row.created_at else None,
            "completed_at": row.completed_at.isoformat() if row.completed_at else None,
        }

    @staticmethod
    def _trace_fields(artifact: ResearchReportArtifact) -> dict[str, Any]:
        """Safe, stable identifiers for artifact lifecycle events.

        Do not add titles, queries, prompts, paper metadata, evidence quotes,
        or generated prose here. Those belong to the immutable report or
        artifact payload, not operational logs.
        """

        return {
            "artifact_id": artifact.artifact_id,
            "artifact_type": artifact.artifact_type,
            "target_id": artifact.target_id or None,
        }

    def enqueue(
        self,
        *,
        project_id: str,
        report_version_id: str,
        requested_by: str,
        artifact_type: ArtifactType,
        target_id: str | None = None,
    ) -> dict[str, Any]:
        if artifact_type not in ARTIFACT_TYPES:
            raise ValueError("Unsupported report artifact type")
        target = (target_id or "").strip()
        if artifact_type in {"gap_positioning", "gap_critique"} and not target:
            raise ValueError(f"{artifact_type} requires a gap target")
        if artifact_type not in {"gap_positioning", "gap_critique"} and target:
            raise ValueError(f"{artifact_type} does not accept a target")

        with bind_log_context(project_id=project_id, report_version_id=report_version_id):
            with session_scope(self.database_url) as session:
                version = session.execute(
                    select(WorkspaceReportVersion).where(
                        WorkspaceReportVersion.project_id == project_id,
                        WorkspaceReportVersion.report_version_id == report_version_id,
                    )
                ).scalar_one_or_none()
                if version is None:
                    raise KeyError("report_version")
                report = json.loads(version.report_json)
                if target and not any(item.get("gap_id") == target for item in report.get("potential_gaps") or []):
                    raise ValueError("Gap target is not part of the pinned report version")
                # The unique constraint is the final guard, while this scoped
                # advisory lock turns simultaneous identical requests into one
                # idempotent response instead of surfacing an IntegrityError.
                session.execute(
                    text("SELECT pg_advisory_xact_lock(hashtext(:scope))"),
                    {"scope": f"artifact:{report_version_id}:{artifact_type}:{target}"},
                )
                source_hash = sha256(canonical_json(report))
                input_hash = sha256(
                    canonical_json(
                        {
                            "report_version_id": report_version_id,
                            "artifact_type": artifact_type,
                            "target_id": target,
                            "source_hash": source_hash,
                        }
                    )
                )
                existing = session.execute(
                    select(ResearchReportArtifact).where(
                        ResearchReportArtifact.report_version_id == report_version_id,
                        ResearchReportArtifact.artifact_type == artifact_type,
                        ResearchReportArtifact.target_id == target,
                        ResearchReportArtifact.input_hash == input_hash,
                    )
                ).scalar_one_or_none()
                if existing is not None:
                    log_trace("report_artifact", "request_reused", **self._trace_fields(existing))
                    return self._row(existing)

                artifact_id = new_id("rart")
                workflow_job_id = new_id("rjob")
                artifact = ResearchReportArtifact(
                    artifact_id=artifact_id,
                    project_id=project_id,
                    report_version_id=report_version_id,
                    workflow_job_id=workflow_job_id,
                    artifact_type=artifact_type,
                    target_id=target,
                    input_hash=input_hash,
                    status="queued",
                    payload_json={},
                    requested_by=requested_by,
                )
                workflow = ResearchWorkflowJob(
                    job_id=workflow_job_id,
                    project_id=project_id,
                    requested_by=requested_by,
                    job_type="artifact_generation",
                    dedupe_key=artifact_id,
                    input_json={"artifact_id": artifact_id},
                    input_hash=sha256(canonical_json({"artifact_id": artifact_id})),
                    status="queued",
                    checkpoint_thread_id=f"report-artifact:{artifact_id}",
                    max_attempts=2,
                )
                # There is deliberately no ORM relationship between the two
                # models: the job payload also references the artifact and adding
                # a bidirectional relationship would obscure that lifecycle.
                # Flush the FK target first so PostgreSQL always sees a valid job
                # before inserting its dependent artifact.
                session.add(workflow)
                session.flush()
                session.add(artifact)
                session.flush()
                log_trace("report_artifact", "request_queued", **self._trace_fields(artifact))
                return self._row(artifact)

    def get(self, *, project_id: str, artifact_id: str) -> dict[str, Any] | None:
        with session_scope(self.database_url) as session:
            artifact = session.execute(
                select(ResearchReportArtifact).where(
                    ResearchReportArtifact.project_id == project_id,
                    ResearchReportArtifact.artifact_id == artifact_id,
                )
            ).scalar_one_or_none()
            return self._row(artifact) if artifact is not None else None

    def list_for_version(self, *, project_id: str, report_version_id: str) -> list[dict[str, Any]]:
        with session_scope(self.database_url) as session:
            rows = session.execute(
                select(ResearchReportArtifact)
                .where(
                    ResearchReportArtifact.project_id == project_id,
                    ResearchReportArtifact.report_version_id == report_version_id,
                )
                .order_by(ResearchReportArtifact.created_at.desc())
            ).scalars()
            return [self._row(row) for row in rows]

    def _load(self, project_id: str, job_id: str) -> tuple[ResearchReportArtifact, dict[str, Any]]:
        with session_scope(self.database_url) as session:
            artifact = session.execute(
                select(ResearchReportArtifact).where(
                    ResearchReportArtifact.project_id == project_id,
                    ResearchReportArtifact.workflow_job_id == job_id,
                )
            ).scalar_one_or_none()
            if artifact is None:
                raise ValueError("Artifact workflow has no artifact row")
            version = session.execute(
                select(WorkspaceReportVersion).where(
                    WorkspaceReportVersion.project_id == project_id,
                    WorkspaceReportVersion.report_version_id == artifact.report_version_id,
                )
            ).scalar_one_or_none()
            if version is None:
                raise ValueError("Artifact report version no longer exists")
            artifact.status = "running"
            artifact.error_code = None
            artifact.error_detail = None
            return artifact, json.loads(version.report_json)

    def _complete(self, artifact_id: str, payload: dict[str, Any]) -> None:
        with session_scope(self.database_url) as session:
            artifact = session.get(ResearchReportArtifact, artifact_id)
            if artifact is None:
                return
            artifact.status = "ready"
            artifact.payload_json = payload
            artifact.error_code = None
            artifact.error_detail = None
            artifact.completed_at = datetime.now(UTC)
            workflow = session.get(ResearchWorkflowJob, artifact.workflow_job_id)
            if workflow is not None:
                workflow.status = "completed"
                workflow.result_resource_type = "report_artifact"
                workflow.result_resource_id = artifact_id
                workflow.completed_at = datetime.now(UTC)

    def _fail(self, artifact_id: str, code: str, detail: str) -> bool:
        with session_scope(self.database_url) as session:
            artifact = session.get(ResearchReportArtifact, artifact_id)
            if artifact is None:
                return False
            workflow = session.get(ResearchWorkflowJob, artifact.workflow_job_id)
            retry = workflow is not None and workflow.attempt < workflow.max_attempts
            artifact.status = "queued" if retry else "failed"
            artifact.error_code = code
            artifact.error_detail = detail[:1000]
            artifact.completed_at = datetime.now(UTC) if not retry else None
            if workflow is not None:
                workflow.error_code = code
                workflow.error_detail = detail[:1000]
                workflow.status = "queued" if retry else "failed"
                workflow.lease_owner = None
                workflow.lease_expires_at = None
                workflow.completed_at = datetime.now(UTC) if not retry else None
            return retry

    async def run_job(self, *, job_id: str, project_id: str) -> None:
        artifact, report = self._load(project_id, job_id)
        started_at = monotonic()
        with bind_log_context(
            job_id=job_id,
            project_id=project_id,
            report_version_id=artifact.report_version_id,
        ):
            fields = self._trace_fields(artifact)
            log_trace("report_artifact", "started", status="running", **fields)
            try:
                payload = await self._generate(artifact, report)
            except Exception as exc:
                retry = self._fail(artifact.artifact_id, type(exc).__name__, str(exc))
                log_trace(
                    "report_artifact",
                    "requeued" if retry else "failed",
                    status="retrying" if retry else "error",
                    latency_ms=(monotonic() - started_at) * 1000,
                    error_type=type(exc).__name__,
                    **fields,
                )
                raise
            self._complete(artifact.artifact_id, payload)
            log_trace(
                "report_artifact",
                "completed",
                latency_ms=(monotonic() - started_at) * 1000,
                output_keys=",".join(sorted(payload)),
                **fields,
            )

    async def _generate(self, artifact: ResearchReportArtifact, report: dict[str, Any]) -> dict[str, Any]:
        # Import here to keep the worker dependency direction acyclic.
        from src.agents.nodes.axiom import (
            _critique_gap_cards,
            _position_not_refuted_gaps,
            compose_literature_review_node,
            quick_overview_node,
        )

        state: dict[str, Any] = {
            "job_id": artifact.workflow_job_id,
            "thread_id": artifact.workflow_job_id,
            "original_topic": report.get("original_topic") or report.get("topic") or "",
            "response_language": report.get("response_language"),
            "papers": list(report.get("papers") or []),
            "claims": list(report.get("claims") or []),
            "themes": list(report.get("themes") or []),
            "scope_disclaimer": report.get("scope_disclaimer") or "",
            "source_warnings": [],
        }
        if artifact.artifact_type == "quick_overview":
            result = await quick_overview_node(state)
            overview = result.get("quick_overview")
            if overview is None:
                raise ValueError("Quick overview generation did not produce output")
            return {"quick_overview": overview}
        if artifact.artifact_type == "themes":
            return {"themes": await self._generate_themes(state)}
        if artifact.artifact_type == "literature_review":
            # A report created after the core/artifact split intentionally has
            # no themes in its evidence snapshot. Reuse a ready theme artifact
            # for this exact version when present; otherwise generate themes
            # transiently and retain them in this derivative payload.
            themes = await self._ready_themes(artifact)
            if not themes:
                themes = await self._generate_themes(state)
                log_trace(
                    "report_artifact", "themes_generated", theme_count=len(themes), **self._trace_fields(artifact)
                )
            else:
                log_trace("report_artifact", "themes_reused", theme_count=len(themes), **self._trace_fields(artifact))
            state["themes"] = themes
            result = await compose_literature_review_node(state)
            review = result.get("literature_review")
            if review is None:
                raise ValueError("Literature review generation did not produce output")
            return {
                "literature_review": review,
                "themes": themes,
                "warnings": result.get("source_warnings", []),
            }

        gap = next(
            (item for item in report.get("potential_gaps") or [] if item.get("gap_id") == artifact.target_id), None
        )
        if gap is None:
            raise ValueError("Gap target is not part of the pinned report version")
        topic = str(state["original_topic"])
        mutable_gap = dict(gap)
        if artifact.artifact_type == "gap_positioning":
            await _position_not_refuted_gaps(state, [mutable_gap], topic)
            statement = mutable_gap.get("positioning_statement")
            if not statement:
                raise ValueError("Gap is not eligible for positioning")
            return {"gap_id": artifact.target_id, "positioning_statement": statement}
        if artifact.artifact_type == "gap_critique":
            await _critique_gap_cards(state, [mutable_gap], topic)
            critique = mutable_gap.get("card_critique")
            if not critique:
                raise ValueError("Gap is not eligible for card critique")
            return {"gap_id": artifact.target_id, "card_critique": critique}
        raise ValueError("Unsupported report artifact type")

    async def _ready_themes(self, artifact: ResearchReportArtifact) -> list[dict[str, Any]]:
        with session_scope(self.database_url) as session:
            row = session.execute(
                select(ResearchReportArtifact)
                .where(
                    ResearchReportArtifact.report_version_id == artifact.report_version_id,
                    ResearchReportArtifact.artifact_type == "themes",
                    ResearchReportArtifact.target_id == "",
                    ResearchReportArtifact.status == "ready",
                )
                .order_by(ResearchReportArtifact.completed_at.desc())
                .limit(1)
            ).scalar_one_or_none()
            return list((row.payload_json or {}).get("themes") or []) if row is not None else []

    async def _generate_themes(self, state: dict[str, Any]) -> list[dict[str, Any]]:
        from src.agents.nodes.axiom import _StructuredLLMInvoker
        from src.agents.prompts.theme_artifact import ThemeArtifactResult, get_theme_artifact_prompt

        claims = [claim for claim in state.get("claims", []) if claim.get("validation_status") == "valid"]
        paper_ids = {str(paper.get("paper_id")) for paper in state.get("papers", [])}
        if not claims or len(paper_ids) < 2:
            return []
        evidence_by_paper = {
            (str(evidence.get("paper_id")), str(evidence.get("quote")))
            for claim in claims
            for evidence in claim.get("evidence", [])
            if evidence.get("paper_id") and evidence.get("quote")
        }
        claims_text = "\n".join(
            "ID: {claim_id} | Type: {claim_type} | Text: {text} | Evidence: {evidence}".format(
                claim_id=claim["claim_id"],
                claim_type=claim.get("claim_type", "finding"),
                text=claim.get("text", ""),
                evidence="; ".join(
                    f"[{item.get('paper_id')}] {item.get('quote')}" for item in claim.get("evidence", [])
                ),
            )
            for claim in claims
        )
        invoker = _StructuredLLMInvoker(
            get_theme_artifact_prompt(),
            ThemeArtifactResult,
            "theme artifact",
            job_id=state.get("job_id") or state.get("thread_id"),
            node_name="artifact_themes",
        )
        result = await invoker.ainvoke(
            {
                "topic": state.get("original_topic") or "",
                "response_language": state.get("response_language") or "English",
                "claims_text": claims_text,
            }
        )
        themes: list[dict[str, Any]] = []
        for item in result.themes[:5]:
            supporting = list(
                dict.fromkeys(str(paper_id) for paper_id in item.supporting_paper_ids if paper_id in paper_ids)
            )
            evidence = [
                {"paper_id": evidence.paper_id, "quote": evidence.quote}
                for evidence in item.evidence
                if (evidence.paper_id, evidence.quote) in evidence_by_paper
            ]
            evidence_papers = {item["paper_id"] for item in evidence}
            if len(supporting) < 2 or not set(supporting).issubset(evidence_papers):
                continue
            themes.append(
                {
                    "theme_id": new_id("theme"),
                    "title": item.title.strip(),
                    "summary": item.summary.strip(),
                    "supporting_paper_ids": supporting,
                    "evidence": evidence,
                }
            )
        return themes
