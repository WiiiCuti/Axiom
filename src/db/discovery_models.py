"""ORM mappings for reproducible discovery and candidate validation."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import DateTime, ForeignKey, Text
from sqlalchemy import text as sa_text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from src.db.models import Base


class ScientificDiscoveryRun(Base):
    __tablename__ = "scientific_discovery_runs"
    discovery_run_id: Mapped[str] = mapped_column(Text, primary_key=True)
    project_id: Mapped[str] = mapped_column(Text, ForeignKey("ws_projects.project_id"), nullable=False)
    graph_version_id: Mapped[str] = mapped_column(
        Text, ForeignKey("scientific_graph_versions.graph_version_id"), nullable=False
    )
    shared_graph_version_id: Mapped[str | None] = mapped_column(
        Text, ForeignKey("shared_scientific_graph_versions.shared_graph_version_id")
    )
    discovery_scope: Mapped[str] = mapped_column(Text, nullable=False)
    strategy_version: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False)
    workflow_job_id: Mapped[str] = mapped_column(
        Text, ForeignKey("research_workflow_jobs.job_id"), nullable=False, unique=True
    )
    created_by: Mapped[str] = mapped_column(Text, ForeignKey("ws_actors.actor_id"), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=sa_text("now()"))
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class ScientificCandidate(Base):
    __tablename__ = "scientific_candidates"
    candidate_id: Mapped[str] = mapped_column(Text, primary_key=True)
    discovery_run_id: Mapped[str] = mapped_column(
        Text, ForeignKey("scientific_discovery_runs.discovery_run_id"), nullable=False
    )
    project_id: Mapped[str] = mapped_column(Text, ForeignKey("ws_projects.project_id"), nullable=False)
    graph_version_id: Mapped[str] = mapped_column(
        Text, ForeignKey("scientific_graph_versions.graph_version_id"), nullable=False
    )
    shared_graph_version_id: Mapped[str | None] = mapped_column(
        Text, ForeignKey("shared_scientific_graph_versions.shared_graph_version_id")
    )
    candidate_type: Mapped[str] = mapped_column(Text, nullable=False)
    components_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    candidate_hash: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False)
    scores_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, server_default=sa_text("'{}'::jsonb"))
    scoped_statement: Mapped[str] = mapped_column(Text, nullable=False)
    uncertainty: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=sa_text("now()"))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=sa_text("now()"))


class ScientificCandidateStatusHistory(Base):
    __tablename__ = "scientific_candidate_status_history"
    id: Mapped[str] = mapped_column(Text, primary_key=True)
    candidate_id: Mapped[str] = mapped_column(Text, ForeignKey("scientific_candidates.candidate_id"), nullable=False)
    from_status: Mapped[str] = mapped_column(Text, nullable=False)
    to_status: Mapped[str] = mapped_column(Text, nullable=False)
    transition_reason: Mapped[str | None] = mapped_column(Text)
    triggered_by_job: Mapped[str | None] = mapped_column(Text, ForeignKey("research_workflow_jobs.job_id"))
    changed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=sa_text("now()"))


class ScientificValidationRun(Base):
    __tablename__ = "scientific_validation_runs"
    validation_run_id: Mapped[str] = mapped_column(Text, primary_key=True)
    candidate_id: Mapped[str] = mapped_column(Text, ForeignKey("scientific_candidates.candidate_id"), nullable=False)
    validator_type: Mapped[str] = mapped_column(Text, nullable=False)
    input_hash: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False)
    result_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, server_default=sa_text("'{}'::jsonb"))
    model_name: Mapped[str | None] = mapped_column(Text)
    prompt_version: Mapped[str | None] = mapped_column(Text)
    search_query_text: Mapped[str | None] = mapped_column(Text)
    search_source: Mapped[str | None] = mapped_column(Text)
    search_result_hash: Mapped[str | None] = mapped_column(Text)
    evidence_paper_ids: Mapped[list[str]] = mapped_column(JSONB, nullable=False, server_default=sa_text("'[]'::jsonb"))
    evidence_chunk_ids: Mapped[list[str]] = mapped_column(JSONB, nullable=False, server_default=sa_text("'[]'::jsonb"))
    evidence_hashes: Mapped[list[str]] = mapped_column(JSONB, nullable=False, server_default=sa_text("'[]'::jsonb"))
    input_context_hash: Mapped[str | None] = mapped_column(Text)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=sa_text("now()"))
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
