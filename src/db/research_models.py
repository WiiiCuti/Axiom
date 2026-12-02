"""Axiom research models module."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    Text,
    UniqueConstraint,
)
from sqlalchemy import text as sa_text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from src.db.models import Base


class ResearchWorkflowJob(Base):
    __tablename__ = "research_workflow_jobs"

    job_id: Mapped[str] = mapped_column(Text, primary_key=True)
    project_id: Mapped[str] = mapped_column(Text, ForeignKey("ws_projects.project_id"), nullable=False)
    job_type: Mapped[str] = mapped_column(Text, nullable=False)
    dedupe_key: Mapped[str] = mapped_column(Text, nullable=False)
    input_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    input_hash: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False)
    checkpoint_thread_id: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    progress_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, server_default=sa_text("'{}'::jsonb"))
    result_resource_type: Mapped[str | None] = mapped_column(Text)
    result_resource_id: Mapped[str | None] = mapped_column(Text)
    requested_by: Mapped[str] = mapped_column(Text, ForeignKey("ws_actors.actor_id"), nullable=False)
    idempotency_key: Mapped[str | None] = mapped_column(Text)
    lease_owner: Mapped[str | None] = mapped_column(Text)
    lease_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    attempt: Mapped[int] = mapped_column(Integer, nullable=False, server_default=sa_text("0"))
    max_attempts: Mapped[int] = mapped_column(Integer, nullable=False, server_default=sa_text("2"))
    error_code: Mapped[str | None] = mapped_column(Text)
    error_detail: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=sa_text("now()")
    )
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    __table_args__ = (
        CheckConstraint(
            "job_type IN ('corpus_import', 'corpus_curation', 'graph_build', 'knowledge_promotion', 'discovery', 'artifact_generation', 'experiment')",
            name="ck_research_workflow_job_type",
        ),
        CheckConstraint(
            "status IN ('queued', 'running', 'hitl_waiting', 'resuming', 'completed', 'failed', 'cancelled')",
            name="ck_research_workflow_status",
        ),
        CheckConstraint("attempt >= 0", name="ck_research_workflow_attempt"),
        CheckConstraint("max_attempts > 0", name="ck_research_workflow_max_attempts"),
        Index(
            "uq_research_workflow_idempotency",
            "project_id",
            "idempotency_key",
            unique=True,
            postgresql_where=sa_text("idempotency_key IS NOT NULL"),
        ),
        Index(
            "uq_research_active_workflow",
            "project_id",
            "job_type",
            "dedupe_key",
            unique=True,
            postgresql_where=sa_text("status IN ('queued', 'running', 'hitl_waiting', 'resuming')"),
        ),
    )


class ResearchReportArtifact(Base):
    """A derivative LLM artifact pinned to one immutable report version.

    Artifact payloads are intentionally kept outside ``WorkspaceReportVersion``:
    generating prose or reviewer aids must never mutate the evidence snapshot
    that the artifact was derived from.
    """

    __tablename__ = "research_report_artifacts"

    artifact_id: Mapped[str] = mapped_column(Text, primary_key=True)
    project_id: Mapped[str] = mapped_column(Text, ForeignKey("ws_projects.project_id"), nullable=False)
    report_version_id: Mapped[str] = mapped_column(
        Text, ForeignKey("ws_report_versions.report_version_id"), nullable=False
    )
    workflow_job_id: Mapped[str | None] = mapped_column(Text, ForeignKey("research_workflow_jobs.job_id"))
    artifact_type: Mapped[str] = mapped_column(Text, nullable=False)
    target_id: Mapped[str] = mapped_column(Text, nullable=False, server_default=sa_text("''"))
    input_hash: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False)
    payload_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, server_default=sa_text("'{}'::jsonb"))
    error_code: Mapped[str | None] = mapped_column(Text)
    error_detail: Mapped[str | None] = mapped_column(Text)
    requested_by: Mapped[str] = mapped_column(Text, ForeignKey("ws_actors.actor_id"), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=sa_text("now()")
    )
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    __table_args__ = (
        CheckConstraint(
            "artifact_type IN ('quick_overview', 'themes', 'literature_review', 'gap_positioning', 'gap_critique')",
            name="ck_research_report_artifact_type",
        ),
        CheckConstraint(
            "status IN ('queued', 'running', 'ready', 'failed')",
            name="ck_research_report_artifact_status",
        ),
        UniqueConstraint(
            "report_version_id",
            "artifact_type",
            "target_id",
            "input_hash",
            name="uq_research_report_artifact_input",
        ),
        Index("ix_research_report_artifact_version", "report_version_id", "created_at"),
    )


class ScientificPaper(Base):
    __tablename__ = "scientific_papers"

    paper_id: Mapped[str] = mapped_column(Text, primary_key=True)
    openalex_id: Mapped[str | None] = mapped_column(Text, unique=True)
    doi_normalized: Mapped[str | None] = mapped_column(Text)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    title_normalized: Mapped[str] = mapped_column(Text, nullable=False)
    abstract: Mapped[str | None] = mapped_column(Text)
    abstract_hash: Mapped[str | None] = mapped_column(Text)
    authors_json: Mapped[list[Any]] = mapped_column(JSONB, nullable=False, server_default=sa_text("'[]'::jsonb"))
    publication_year: Mapped[int | None] = mapped_column(Integer)
    language: Mapped[str | None] = mapped_column(Text)
    source_url: Mapped[str] = mapped_column(Text, nullable=False)
    source_name: Mapped[str] = mapped_column(Text, nullable=False)
    is_open_access: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=sa_text("false"))
    publication_status: Mapped[str] = mapped_column(Text, nullable=False, server_default=sa_text("'unknown'"))
    evidence_quality: Mapped[str] = mapped_column(Text, nullable=False, server_default=sa_text("'normal'"))
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, server_default=sa_text("'{}'::jsonb"))
    metadata_hash: Mapped[str] = mapped_column(Text, nullable=False)
    first_seen_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=sa_text("now()")
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=sa_text("now()")
    )

    __table_args__ = (
        Index(
            "uq_scientific_papers_doi",
            "doi_normalized",
            unique=True,
            postgresql_where=sa_text("doi_normalized IS NOT NULL"),
        ),
    )


class ResearchPaperProjectAnnotation(Base):
    __tablename__ = "research_paper_project_annotations"

    paper_id: Mapped[str] = mapped_column(Text, ForeignKey("scientific_papers.paper_id"), primary_key=True)
    project_id: Mapped[str] = mapped_column(Text, ForeignKey("ws_projects.project_id"), primary_key=True)
    discovered_via: Mapped[str] = mapped_column(Text, nullable=False)
    first_seen_in_job: Mapped[str | None] = mapped_column(Text, ForeignKey("research_workflow_jobs.job_id"))
    private_notes_json: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, server_default=sa_text("'{}'::jsonb")
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=sa_text("now()")
    )

    __table_args__ = (
        CheckConstraint(
            "discovered_via IN ('openalex_search', 'shared_library', 'direct_import', 'bootstrap_import')",
            name="ck_research_annotation_discovered_via",
        ),
    )


class ScientificPaperContent(Base):
    __tablename__ = "scientific_paper_contents"

    content_id: Mapped[str] = mapped_column(Text, primary_key=True)
    paper_id: Mapped[str] = mapped_column(Text, ForeignKey("scientific_papers.paper_id"), nullable=False)
    origin_project_id: Mapped[str | None] = mapped_column(Text, ForeignKey("ws_projects.project_id"))
    content_scope: Mapped[str] = mapped_column(Text, nullable=False)
    source_url: Mapped[str] = mapped_column(Text, nullable=False)
    source_type: Mapped[str] = mapped_column(Text, nullable=False)
    normalized_text: Mapped[str] = mapped_column(Text, nullable=False)
    content_hash: Mapped[str] = mapped_column(Text, nullable=False)
    license_metadata_json: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, server_default=sa_text("'{}'::jsonb")
    )
    parser_name: Mapped[str | None] = mapped_column(Text)
    parser_version: Mapped[str | None] = mapped_column(Text)
    fetched_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_by: Mapped[str | None] = mapped_column(Text, ForeignKey("ws_actors.actor_id"))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=sa_text("now()")
    )
    finalized_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=sa_text("now()")
    )

    __table_args__ = (
        CheckConstraint("content_scope IN ('abstract', 'full_text')", name="ck_scientific_content_scope"),
        CheckConstraint(
            "source_type IN ('openalex_abstract', 'oa_pdf', 'oa_html', 'oa_xml', 'stored')",
            name="ck_scientific_content_source_type",
        ),
        UniqueConstraint("paper_id", "content_scope", "content_hash", name="uq_scientific_content_hash"),
        UniqueConstraint("paper_id", "content_id", name="uq_scientific_paper_content_identity"),
    )


class ScientificContentPolicy(Base):
    __tablename__ = "scientific_content_policies"

    content_policy_id: Mapped[str] = mapped_column(Text, primary_key=True)
    content_id: Mapped[str] = mapped_column(Text, ForeignKey("scientific_paper_contents.content_id"), nullable=False)
    parent_content_policy_id: Mapped[str | None] = mapped_column(Text)
    owner_project_id: Mapped[str | None] = mapped_column(Text, ForeignKey("ws_projects.project_id"))
    knowledge_scope: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False)
    sharing_policy_hash: Mapped[str] = mapped_column(Text, nullable=False)
    policy_snapshot_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    approved_for_reuse_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_by: Mapped[str] = mapped_column(Text, ForeignKey("ws_actors.actor_id"), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=sa_text("now()")
    )
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    __table_args__ = (
        UniqueConstraint("content_id", "content_policy_id", name="uq_scientific_content_policy_identity"),
        ForeignKeyConstraint(
            ["content_id", "parent_content_policy_id"],
            ["scientific_content_policies.content_id", "scientific_content_policies.content_policy_id"],
            name="fk_scientific_content_policy_parent",
        ),
        CheckConstraint(
            "knowledge_scope IN ('private', 'project', 'shared')", name="ck_scientific_content_policy_scope"
        ),
        CheckConstraint("status IN ('active', 'revoked')", name="ck_scientific_content_policy_status"),
        CheckConstraint(
            "parent_content_policy_id IS NULL OR parent_content_policy_id <> content_policy_id",
            name="ck_scientific_content_policy_parent",
        ),
        CheckConstraint(
            "knowledge_scope = 'shared' OR owner_project_id IS NOT NULL", name="ck_scientific_content_policy_owner"
        ),
        CheckConstraint(
            "knowledge_scope <> 'shared' OR approved_for_reuse_at IS NOT NULL",
            name="ck_scientific_content_policy_shared_approval",
        ),
        CheckConstraint(
            "(status = 'revoked') = (revoked_at IS NOT NULL)", name="ck_scientific_content_policy_revocation"
        ),
        Index(
            "uq_active_shared_content_policy",
            "content_id",
            unique=True,
            postgresql_where=sa_text("knowledge_scope = 'shared' AND status = 'active'"),
        ),
        Index(
            "uq_active_project_content_policy",
            "content_id",
            "owner_project_id",
            "knowledge_scope",
            unique=True,
            postgresql_where=sa_text("knowledge_scope IN ('private', 'project') AND status = 'active'"),
        ),
    )


class ScientificContentAccessGrant(Base):
    __tablename__ = "scientific_content_access_grants"

    content_access_grant_id: Mapped[str] = mapped_column(Text, primary_key=True)
    content_policy_id: Mapped[str] = mapped_column(
        Text, ForeignKey("scientific_content_policies.content_policy_id"), nullable=False
    )
    grantee_project_id: Mapped[str | None] = mapped_column(Text, ForeignKey("ws_projects.project_id"))
    grantee_actor_id: Mapped[str | None] = mapped_column(Text, ForeignKey("ws_actors.actor_id"))
    grant_type: Mapped[str] = mapped_column(Text, nullable=False)
    granted_by: Mapped[str] = mapped_column(Text, ForeignKey("ws_actors.actor_id"), nullable=False)
    policy_snapshot_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    granted_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=sa_text("now()")
    )
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    __table_args__ = (
        CheckConstraint("grant_type IN ('read', 'reuse')", name="ck_scientific_content_grant_type"),
        CheckConstraint(
            "(grantee_project_id IS NULL) <> (grantee_actor_id IS NULL)", name="ck_scientific_content_grant_grantee"
        ),
        Index(
            "uq_active_project_content_access_grant",
            "content_policy_id",
            "grantee_project_id",
            "grant_type",
            unique=True,
            postgresql_where=sa_text("revoked_at IS NULL AND grantee_project_id IS NOT NULL"),
        ),
        Index(
            "uq_active_actor_content_access_grant",
            "content_policy_id",
            "grantee_actor_id",
            "grant_type",
            unique=True,
            postgresql_where=sa_text("revoked_at IS NULL AND grantee_actor_id IS NOT NULL"),
        ),
    )


class ScientificPaperChunk(Base):
    __tablename__ = "scientific_paper_chunks"

    chunk_id: Mapped[str] = mapped_column(Text, primary_key=True)
    content_id: Mapped[str] = mapped_column(Text, ForeignKey("scientific_paper_contents.content_id"), nullable=False)
    paper_id: Mapped[str] = mapped_column(Text, ForeignKey("scientific_papers.paper_id"), nullable=False)
    section_name: Mapped[str | None] = mapped_column(Text)
    page_start: Mapped[int | None] = mapped_column(Integer)
    page_end: Mapped[int | None] = mapped_column(Integer)
    char_start: Mapped[int] = mapped_column(Integer, nullable=False)
    char_end: Mapped[int] = mapped_column(Integer, nullable=False)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    chunk_text: Mapped[str] = mapped_column(Text, nullable=False)
    chunk_hash: Mapped[str] = mapped_column(Text, nullable=False)
    chunker_version: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=sa_text("now()")
    )

    __table_args__ = (
        CheckConstraint("char_start >= 0", name="ck_scientific_chunk_char_start"),
        CheckConstraint("char_end > char_start", name="ck_scientific_chunk_char_end"),
        CheckConstraint("chunk_index >= 0", name="ck_scientific_chunk_index"),
        UniqueConstraint("content_id", "chunk_index", "chunker_version", name="uq_scientific_chunk_order"),
        UniqueConstraint("paper_id", "content_id", "chunk_id", name="uq_scientific_chunk_paper_content"),
        UniqueConstraint("content_id", "chunk_id", name="uq_scientific_chunk_content"),
        ForeignKeyConstraint(
            ["paper_id", "content_id"],
            ["scientific_paper_contents.paper_id", "scientific_paper_contents.content_id"],
            name="fk_scientific_chunk_content",
        ),
    )


class ResearchProtocolVersion(Base):
    __tablename__ = "research_protocol_versions"

    protocol_version_id: Mapped[str] = mapped_column(Text, primary_key=True)
    project_id: Mapped[str] = mapped_column(Text, ForeignKey("ws_projects.project_id"), nullable=False)
    parent_protocol_version_id: Mapped[str | None] = mapped_column(
        Text, ForeignKey("research_protocol_versions.protocol_version_id")
    )
    version_number: Mapped[int] = mapped_column(Integer, nullable=False)
    research_question: Mapped[str] = mapped_column(Text, nullable=False)
    search_queries_json: Mapped[list[Any]] = mapped_column(JSONB, nullable=False)
    inclusion_criteria_json: Mapped[list[Any]] = mapped_column(JSONB, nullable=False)
    exclusion_criteria_json: Mapped[list[Any]] = mapped_column(JSONB, nullable=False)
    year_from: Mapped[int | None] = mapped_column(Integer)
    year_to: Mapped[int | None] = mapped_column(Integer)
    languages_json: Mapped[list[Any]] = mapped_column(JSONB, nullable=False)
    source_names_json: Mapped[list[Any]] = mapped_column(JSONB, nullable=False)
    review_mode: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False)
    content_hash: Mapped[str] = mapped_column(Text, nullable=False)
    created_by: Mapped[str] = mapped_column(Text, ForeignKey("ws_actors.actor_id"), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=sa_text("now()")
    )

    __table_args__ = (UniqueConstraint("project_id", "version_number"), UniqueConstraint("project_id", "content_hash"))


class ResearchScreeningDecision(Base):
    __tablename__ = "research_screening_decisions"

    screening_decision_id: Mapped[str] = mapped_column(Text, primary_key=True)
    project_id: Mapped[str] = mapped_column(Text, ForeignKey("ws_projects.project_id"), nullable=False)
    protocol_version_id: Mapped[str] = mapped_column(
        Text, ForeignKey("research_protocol_versions.protocol_version_id"), nullable=False
    )
    paper_id: Mapped[str] = mapped_column(Text, ForeignKey("scientific_papers.paper_id"), nullable=False)
    stage: Mapped[str] = mapped_column(Text, nullable=False)
    decision: Mapped[str] = mapped_column(Text, nullable=False)
    reason_codes_json: Mapped[list[Any]] = mapped_column(JSONB, nullable=False, server_default=sa_text("'[]'::jsonb"))
    criterion_results_json: Mapped[list[Any]] = mapped_column(
        JSONB, nullable=False, server_default=sa_text("'[]'::jsonb")
    )
    evidence_quote: Mapped[str | None] = mapped_column(Text)
    decision_source: Mapped[str] = mapped_column(Text, nullable=False)
    model_name: Mapped[str | None] = mapped_column(Text)
    prompt_version: Mapped[str | None] = mapped_column(Text)
    confidence: Mapped[float | None] = mapped_column(Float)
    supersedes_decision_id: Mapped[str | None] = mapped_column(Text)
    created_by: Mapped[str] = mapped_column(Text, ForeignKey("ws_actors.actor_id"), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=sa_text("now()"))

    __table_args__ = (
        UniqueConstraint(
            "project_id",
            "protocol_version_id",
            "paper_id",
            "stage",
            "screening_decision_id",
            name="uq_research_screening_decision_scope",
        ),
        ForeignKeyConstraint(
            ["project_id", "protocol_version_id", "paper_id", "stage", "supersedes_decision_id"],
            [
                "research_screening_decisions.project_id",
                "research_screening_decisions.protocol_version_id",
                "research_screening_decisions.paper_id",
                "research_screening_decisions.stage",
                "research_screening_decisions.screening_decision_id",
            ],
            name="fk_research_screening_supersedes",
        ),
    )


class ResearchCurrentScreeningDecision(Base):
    __tablename__ = "research_current_screening_decisions"

    project_id: Mapped[str] = mapped_column(Text, ForeignKey("ws_projects.project_id"), primary_key=True)
    protocol_version_id: Mapped[str] = mapped_column(
        Text, ForeignKey("research_protocol_versions.protocol_version_id"), primary_key=True
    )
    paper_id: Mapped[str] = mapped_column(Text, ForeignKey("scientific_papers.paper_id"), primary_key=True)
    stage: Mapped[str] = mapped_column(Text, primary_key=True)
    screening_decision_id: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=sa_text("now()"))

    __table_args__ = (
        ForeignKeyConstraint(
            ["project_id", "protocol_version_id", "paper_id", "stage", "screening_decision_id"],
            [
                "research_screening_decisions.project_id",
                "research_screening_decisions.protocol_version_id",
                "research_screening_decisions.paper_id",
                "research_screening_decisions.stage",
                "research_screening_decisions.screening_decision_id",
            ],
            name="fk_research_current_screening_decision",
        ),
    )


class ResearchCorpusVersion(Base):
    __tablename__ = "research_corpus_versions"

    corpus_version_id: Mapped[str] = mapped_column(Text, primary_key=True)
    project_id: Mapped[str] = mapped_column(Text, ForeignKey("ws_projects.project_id"), nullable=False)
    protocol_version_id: Mapped[str | None] = mapped_column(
        Text, ForeignKey("research_protocol_versions.protocol_version_id")
    )
    source_report_version_id: Mapped[str | None] = mapped_column(
        Text, ForeignKey("ws_report_versions.report_version_id")
    )
    parent_corpus_version_id: Mapped[str | None] = mapped_column(
        Text, ForeignKey("research_corpus_versions.corpus_version_id")
    )
    version_number: Mapped[int] = mapped_column(Integer, nullable=False)
    origin: Mapped[str] = mapped_column(Text, nullable=False)
    content_scope: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False)
    included_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default=sa_text("0"))
    corpus_hash: Mapped[str | None] = mapped_column(Text)
    flow_counts_json: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, server_default=sa_text("'{}'::jsonb")
    )
    queryable: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=sa_text("false"))
    invalidated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    invalidation_reason: Mapped[str | None] = mapped_column(Text)
    created_by_job_id: Mapped[str] = mapped_column(Text, ForeignKey("research_workflow_jobs.job_id"), nullable=False)
    created_by: Mapped[str] = mapped_column(Text, ForeignKey("ws_actors.actor_id"), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=sa_text("now()")
    )

    __table_args__ = (UniqueConstraint("project_id", "version_number"),)


class ResearchCorpusPaper(Base):
    __tablename__ = "research_corpus_papers"

    corpus_version_id: Mapped[str] = mapped_column(
        Text, ForeignKey("research_corpus_versions.corpus_version_id"), primary_key=True
    )
    paper_id: Mapped[str] = mapped_column(Text, ForeignKey("scientific_papers.paper_id"), primary_key=True)
    content_id: Mapped[str] = mapped_column(Text, nullable=False)
    content_policy_id: Mapped[str] = mapped_column(Text, nullable=False)
    screening_decision_id: Mapped[str | None] = mapped_column(Text)
    review_status: Mapped[str] = mapped_column(Text, nullable=False)
    content_scope: Mapped[str] = mapped_column(Text, nullable=False)
    content_hash: Mapped[str] = mapped_column(Text, nullable=False)

    __table_args__ = (
        UniqueConstraint("corpus_version_id", "paper_id", "content_id"),
        ForeignKeyConstraint(
            ["paper_id", "content_id"], ["scientific_paper_contents.paper_id", "scientific_paper_contents.content_id"]
        ),
        ForeignKeyConstraint(
            ["content_id", "content_policy_id"],
            ["scientific_content_policies.content_id", "scientific_content_policies.content_policy_id"],
        ),
    )


class ResearchSearchRun(Base):
    __tablename__ = "research_search_runs"

    search_run_id: Mapped[str] = mapped_column(Text, primary_key=True)
    corpus_curation_job_id: Mapped[str] = mapped_column(
        Text, ForeignKey("research_workflow_jobs.job_id"), nullable=False
    )
    protocol_version_id: Mapped[str] = mapped_column(
        Text, ForeignKey("research_protocol_versions.protocol_version_id"), nullable=False
    )
    source_name: Mapped[str] = mapped_column(Text, nullable=False)
    query_text: Mapped[str] = mapped_column(Text, nullable=False)
    query_hash: Mapped[str] = mapped_column(Text, nullable=False)
    params_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, server_default=sa_text("'{}'::jsonb"))
    raw_result_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default=sa_text("0"))
    status: Mapped[str] = mapped_column(Text, nullable=False)
    error_detail: Mapped[str | None] = mapped_column(Text)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=sa_text("now()"))
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class ResearchSearchRunResult(Base):
    __tablename__ = "research_search_run_results"

    search_result_id: Mapped[str] = mapped_column(Text, primary_key=True)
    search_run_id: Mapped[str] = mapped_column(Text, ForeignKey("research_search_runs.search_run_id"), nullable=False)
    source_record_id: Mapped[str] = mapped_column(Text, nullable=False)
    source_record_hash: Mapped[str] = mapped_column(Text, nullable=False)
    raw_metadata_json: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, server_default=sa_text("'{}'::jsonb")
    )
    rank_in_result: Mapped[int] = mapped_column(Integer, nullable=False)
    raw_score: Mapped[float | None] = mapped_column(Float)
    resolved_paper_id: Mapped[str | None] = mapped_column(Text, ForeignKey("scientific_papers.paper_id"))
    normalization_status: Mapped[str] = mapped_column(Text, nullable=False)
    dedup_action: Mapped[str | None] = mapped_column(Text)
    normalization_reason: Mapped[str | None] = mapped_column(Text)

    __table_args__ = (
        UniqueConstraint("search_run_id", "source_record_id"),
        UniqueConstraint("search_run_id", "rank_in_result"),
    )


class ResearchClaim(Base):
    """First-class claim row mirrored from report snapshots (G1.3).

    Report claims otherwise live only inside result_json/report_json blobs;
    this table makes cross-project, longitudinal claim queries plain SQL.
    Append-only by claim_id: a claim reappearing in a later snapshot is kept
    as-is, so the row records the first durable observation.
    """

    __tablename__ = "research_claims"

    claim_id: Mapped[str] = mapped_column(Text, primary_key=True)
    job_id: Mapped[str] = mapped_column(Text, nullable=False)
    project_id: Mapped[str] = mapped_column(Text, nullable=False)
    report_version_id: Mapped[str | None] = mapped_column(Text)
    claim_type: Mapped[str] = mapped_column(Text, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    validation_status: Mapped[str] = mapped_column(Text, nullable=False)
    supporting_paper_ids: Mapped[list] = mapped_column(JSON, nullable=False)
    evidence_json: Mapped[list] = mapped_column(JSON, nullable=False)
    created_at: Mapped[str] = mapped_column(Text, nullable=False)

    __table_args__ = (
        CheckConstraint(
            "validation_status IN ('valid', 'invalid', 'rejected', 'pending')",
            name="ck_research_claims_validation_status",
        ),
    )


class ResearchEvidenceLedgerEntry(Base):
    """Immutable counter-search evidence pinned to one report version.

    Candidate papers are deliberately not foreign-keyed to ``scientific_papers``:
    recording a counter-search result must never imply corpus ingestion.
    """

    __tablename__ = "research_evidence_ledger_entries"

    evidence_entry_id: Mapped[str] = mapped_column(Text, primary_key=True)
    project_id: Mapped[str] = mapped_column(Text, ForeignKey("ws_projects.project_id"), nullable=False)
    job_id: Mapped[str | None] = mapped_column(Text)
    report_version_id: Mapped[str] = mapped_column(
        Text, ForeignKey("ws_report_versions.report_version_id"), nullable=False
    )
    gap_id: Mapped[str | None] = mapped_column(Text)
    paper_id: Mapped[str | None] = mapped_column(Text)
    entry_type: Mapped[str] = mapped_column(Text, nullable=False)
    verification_status: Mapped[str | None] = mapped_column(Text)
    relation: Mapped[str | None] = mapped_column(Text)
    evidence_quote: Mapped[str | None] = mapped_column(Text)
    quote_validated: Mapped[bool | None] = mapped_column(Boolean)
    evidence_hash: Mapped[str] = mapped_column(Text, nullable=False)
    payload_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, server_default=sa_text("'{}'::jsonb"))
    created_at: Mapped[str] = mapped_column(Text, nullable=False)

    __table_args__ = (
        CheckConstraint(
            "entry_type IN ('counter_search_attempt', 'counter_evidence_candidate', "
            "'internal_consistency_conflict', 'abstract_adjudication')",
            name="ck_research_evidence_ledger_entry_type",
        ),
        UniqueConstraint("report_version_id", "evidence_hash", name="uq_research_evidence_ledger_version_hash"),
        Index("ix_research_evidence_ledger_project_gap", "project_id", "gap_id"),
        Index("ix_research_evidence_ledger_version", "report_version_id"),
    )
