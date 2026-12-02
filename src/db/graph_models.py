"""ORM mappings for project-scoped scientific graph artifacts."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, Text
from sqlalchemy import text as sa_text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from src.db.models import Base


class ScientificEntity(Base):
    __tablename__ = "scientific_entities"

    entity_id: Mapped[str] = mapped_column(Text, primary_key=True)
    origin_project_id: Mapped[str | None] = mapped_column(Text, ForeignKey("ws_projects.project_id"))
    knowledge_scope: Mapped[str] = mapped_column(Text, nullable=False)
    entity_type: Mapped[str] = mapped_column(Text, nullable=False)
    canonical_name: Mapped[str] = mapped_column(Text, nullable=False)
    normalized_name: Mapped[str] = mapped_column(Text, nullable=False)
    properties_json: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, server_default=sa_text("'{}'::jsonb")
    )
    status: Mapped[str] = mapped_column(Text, nullable=False)
    merged_into_entity_id: Mapped[str | None] = mapped_column(Text, ForeignKey("scientific_entities.entity_id"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=sa_text("now()"))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=sa_text("now()"))


class ScientificGraphVersion(Base):
    __tablename__ = "scientific_graph_versions"

    graph_version_id: Mapped[str] = mapped_column(Text, primary_key=True)
    project_id: Mapped[str] = mapped_column(Text, ForeignKey("ws_projects.project_id"), nullable=False)
    corpus_version_id: Mapped[str] = mapped_column(
        Text, ForeignKey("research_corpus_versions.corpus_version_id"), nullable=False
    )
    parent_graph_version_id: Mapped[str | None] = mapped_column(
        Text, ForeignKey("scientific_graph_versions.graph_version_id")
    )
    version_number: Mapped[int] = mapped_column(Integer, nullable=False)
    graph_hash: Mapped[str | None] = mapped_column(Text)
    extraction_schema_version: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False)
    entity_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default=sa_text("0"))
    edge_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default=sa_text("0"))
    queryable: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=sa_text("false"))
    invalidated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    invalidation_reason: Mapped[str | None] = mapped_column(Text)
    created_by_job_id: Mapped[str] = mapped_column(Text, ForeignKey("research_workflow_jobs.job_id"), nullable=False)
    created_by: Mapped[str] = mapped_column(Text, ForeignKey("ws_actors.actor_id"), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=sa_text("now()"))
    published_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class ScientificPaperEntity(Base):
    __tablename__ = "scientific_paper_entities"

    paper_id: Mapped[str] = mapped_column(Text, ForeignKey("scientific_papers.paper_id"), primary_key=True)
    entity_id: Mapped[str] = mapped_column(
        Text, ForeignKey("scientific_entities.entity_id"), nullable=False, unique=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=sa_text("now()"))


class ScientificEdgeAssertion(Base):
    __tablename__ = "scientific_edge_assertions"

    edge_assertion_id: Mapped[str] = mapped_column(Text, primary_key=True)
    project_id: Mapped[str] = mapped_column(Text, ForeignKey("ws_projects.project_id"), nullable=False)
    source_entity_id: Mapped[str] = mapped_column(Text, ForeignKey("scientific_entities.entity_id"), nullable=False)
    relation_type: Mapped[str] = mapped_column(Text, nullable=False)
    target_entity_id: Mapped[str] = mapped_column(Text, ForeignKey("scientific_entities.entity_id"), nullable=False)
    assertion_hash: Mapped[str] = mapped_column(Text, nullable=False)
    # connection inferred from any entity mention in the paper.
    asserted_by_paper_id: Mapped[str | None] = mapped_column(Text, ForeignKey("scientific_papers.paper_id"))
    assertion_scope: Mapped[str] = mapped_column(Text, nullable=False, server_default=sa_text("'uncertain'"))
    relation_role: Mapped[str] = mapped_column(Text, nullable=False, server_default=sa_text("'mention'"))
    dataset_role: Mapped[str | None] = mapped_column(Text)
    polarity: Mapped[str | None] = mapped_column(Text)
    assertion_attributes_json: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False,
        server_default=sa_text("'{}'::jsonb"),
    )
    discovery_eligible: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=sa_text("false"))
    answer_eligible: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=sa_text("true"))
    knowledge_scope: Mapped[str] = mapped_column(Text, nullable=False, server_default=sa_text("'project'"))
    sharing_eligible: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=sa_text("false"))
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False)
    extraction_run_id: Mapped[str] = mapped_column(Text, ForeignKey("research_workflow_jobs.job_id"), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=sa_text("now()"))


class ScientificEdgeEvidence(Base):
    __tablename__ = "scientific_edge_evidence"

    edge_evidence_id: Mapped[str] = mapped_column(Text, primary_key=True)
    edge_assertion_id: Mapped[str] = mapped_column(
        Text, ForeignKey("scientific_edge_assertions.edge_assertion_id"), nullable=False
    )
    corpus_version_id: Mapped[str] = mapped_column(
        Text, ForeignKey("research_corpus_versions.corpus_version_id"), nullable=False
    )
    paper_id: Mapped[str] = mapped_column(Text, ForeignKey("scientific_papers.paper_id"), nullable=False)
    content_id: Mapped[str] = mapped_column(Text, ForeignKey("scientific_paper_contents.content_id"), nullable=False)
    chunk_id: Mapped[str] = mapped_column(Text, nullable=False)
    quote: Mapped[str] = mapped_column(Text, nullable=False)
    quote_char_start: Mapped[int] = mapped_column(Integer, nullable=False)
    quote_char_end: Mapped[int] = mapped_column(Integer, nullable=False)
    evidence_type: Mapped[str] = mapped_column(Text, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    exact_match_valid: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=sa_text("false"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=sa_text("now()"))


class ScientificExperimentGroup(Base):
    __tablename__ = "scientific_experiment_groups"

    experiment_group_id: Mapped[str] = mapped_column(Text, primary_key=True)
    project_id: Mapped[str] = mapped_column(Text, ForeignKey("ws_projects.project_id"), nullable=False)
    paper_id: Mapped[str] = mapped_column(Text, ForeignKey("scientific_papers.paper_id"), nullable=False)
    corpus_version_id: Mapped[str] = mapped_column(
        Text,
        ForeignKey("research_corpus_versions.corpus_version_id"),
        nullable=False,
    )
    label: Mapped[str | None] = mapped_column(Text)
    section_name: Mapped[str] = mapped_column(Text, nullable=False, server_default=sa_text("'unknown'"))
    task_entity_id: Mapped[str | None] = mapped_column(Text, ForeignKey("scientific_entities.entity_id"))
    setup_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, server_default=sa_text("'{}'::jsonb"))
    source_confidence: Mapped[float] = mapped_column(Float, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False)
    created_by_job_id: Mapped[str] = mapped_column(Text, ForeignKey("research_workflow_jobs.job_id"), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=sa_text("now()"))


class ScientificExperimentGroupAssertion(Base):
    __tablename__ = "scientific_experiment_group_assertions"

    experiment_group_id: Mapped[str] = mapped_column(
        Text,
        ForeignKey("scientific_experiment_groups.experiment_group_id"),
        primary_key=True,
    )
    edge_assertion_id: Mapped[str] = mapped_column(
        Text,
        ForeignKey("scientific_edge_assertions.edge_assertion_id"),
        primary_key=True,
    )
    member_role: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=sa_text("now()"))


class ScientificGraphEntitySnapshot(Base):
    __tablename__ = "scientific_graph_version_entity_snapshots"

    graph_version_id: Mapped[str] = mapped_column(
        Text, ForeignKey("scientific_graph_versions.graph_version_id"), primary_key=True
    )
    entity_id: Mapped[str] = mapped_column(Text, ForeignKey("scientific_entities.entity_id"), primary_key=True)
    snapshot_entity_type: Mapped[str] = mapped_column(Text, nullable=False)
    snapshot_canonical_name: Mapped[str] = mapped_column(Text, nullable=False)
    snapshot_normalized_name: Mapped[str] = mapped_column(Text, nullable=False)
    snapshot_properties_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    snapshot_knowledge_scope: Mapped[str] = mapped_column(Text, nullable=False)
    snapshot_status: Mapped[str] = mapped_column(Text, nullable=False)
    snapshot_merged_into_id: Mapped[str | None] = mapped_column(Text)
    snapshot_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=sa_text("now()"))


class ScientificGraphEdgeSnapshot(Base):
    __tablename__ = "scientific_graph_version_edge_snapshots"

    graph_version_id: Mapped[str] = mapped_column(
        Text, ForeignKey("scientific_graph_versions.graph_version_id"), primary_key=True
    )
    edge_assertion_id: Mapped[str] = mapped_column(
        Text, ForeignKey("scientific_edge_assertions.edge_assertion_id"), primary_key=True
    )
    snapshot_source_entity_id: Mapped[str] = mapped_column(Text, nullable=False)
    snapshot_relation_type: Mapped[str] = mapped_column(Text, nullable=False)
    snapshot_target_entity_id: Mapped[str] = mapped_column(Text, nullable=False)
    snapshot_assertion_hash: Mapped[str] = mapped_column(Text, nullable=False)
    snapshot_asserted_by_paper_id: Mapped[str | None] = mapped_column(Text)
    snapshot_assertion_scope: Mapped[str] = mapped_column(Text, nullable=False, server_default=sa_text("'uncertain'"))
    snapshot_relation_role: Mapped[str] = mapped_column(Text, nullable=False, server_default=sa_text("'mention'"))
    snapshot_dataset_role: Mapped[str | None] = mapped_column(Text)
    snapshot_polarity: Mapped[str | None] = mapped_column(Text)
    snapshot_assertion_attributes_json: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False,
        server_default=sa_text("'{}'::jsonb"),
    )
    snapshot_discovery_eligible: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=sa_text("false"))
    snapshot_answer_eligible: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=sa_text("true"))
    snapshot_content_scope: Mapped[str] = mapped_column(Text, nullable=False, server_default=sa_text("'unknown'"))
    snapshot_publication_status: Mapped[str] = mapped_column(Text, nullable=False, server_default=sa_text("'unknown'"))
    snapshot_evidence_quality: Mapped[str] = mapped_column(Text, nullable=False, server_default=sa_text("'normal'"))
    snapshot_status: Mapped[str] = mapped_column(Text, nullable=False)
    snapshot_confidence: Mapped[float] = mapped_column(Float, nullable=False)
    snapshot_knowledge_scope: Mapped[str] = mapped_column(Text, nullable=False)
    snapshot_evidence_json: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, nullable=False)
    snapshot_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=sa_text("now()"))


class ScientificGraphExperimentGroupSnapshot(Base):
    __tablename__ = "scientific_graph_version_experiment_group_snapshots"

    graph_version_id: Mapped[str] = mapped_column(
        Text,
        ForeignKey("scientific_graph_versions.graph_version_id"),
        primary_key=True,
    )
    experiment_group_id: Mapped[str] = mapped_column(Text, primary_key=True)
    paper_id: Mapped[str] = mapped_column(Text, nullable=False)
    section_name: Mapped[str] = mapped_column(Text, nullable=False)
    task_entity_id: Mapped[str | None] = mapped_column(Text)
    setup_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    snapshot_status: Mapped[str] = mapped_column(Text, nullable=False)
    snapshot_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=sa_text("now()"))


class ScientificGraphExperimentGroupAssertionSnapshot(Base):
    __tablename__ = "scientific_graph_version_experiment_group_assertion_snapshots"

    graph_version_id: Mapped[str] = mapped_column(
        Text,
        ForeignKey("scientific_graph_versions.graph_version_id"),
        primary_key=True,
    )
    experiment_group_id: Mapped[str] = mapped_column(Text, primary_key=True)
    edge_assertion_id: Mapped[str] = mapped_column(Text, primary_key=True)
    member_role: Mapped[str] = mapped_column(Text, nullable=False)
    snapshot_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=sa_text("now()"))
