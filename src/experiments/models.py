"""Experiment state is separate from immutable literature reports."""

from typing import Any

from sqlalchemy import ForeignKey, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from src.db.models import Base


class ExperimentRun(Base):
    __tablename__ = "research_experiment_runs"

    job_id: Mapped[str] = mapped_column(Text, ForeignKey("research_workflow_jobs.job_id"), primary_key=True)
    project_id: Mapped[str] = mapped_column(Text, ForeignKey("ws_projects.project_id"), nullable=False, index=True)
    report_version_id: Mapped[str | None] = mapped_column(
        Text, ForeignKey("ws_report_versions.report_version_id"), nullable=True
    )
    gap_id: Mapped[str | None] = mapped_column(Text, nullable=True)
    source_kind: Mapped[str] = mapped_column(Text, nullable=False, server_default="gap_backed")
    program_id: Mapped[str | None] = mapped_column(Text, nullable=True, index=True)
    plan_identity: Mapped[str | None] = mapped_column(Text, nullable=True)
    novelty_status: Mapped[str] = mapped_column(Text, nullable=False, server_default="unverified")
    spec_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    source_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    state_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
