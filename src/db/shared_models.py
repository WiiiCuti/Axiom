"""ORM mappings for reviewed shared-knowledge artifacts."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import Boolean, DateTime, ForeignKey, Integer, Text
from sqlalchemy import text as sa_text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from src.db.models import Base


class ScientificEntityPromotion(Base):
    __tablename__ = "scientific_entity_promotions"
    entity_promotion_id: Mapped[str] = mapped_column(Text, primary_key=True)
    source_project_id: Mapped[str] = mapped_column(Text, ForeignKey("ws_projects.project_id"), nullable=False)
    source_entity_id: Mapped[str] = mapped_column(Text, ForeignKey("scientific_entities.entity_id"), nullable=False)
    shared_entity_id: Mapped[str] = mapped_column(Text, ForeignKey("scientific_entities.entity_id"), nullable=False)
    promotion_hash: Mapped[str] = mapped_column(Text, nullable=False)
    resolution_method: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False)
    reviewed_by: Mapped[str] = mapped_column(Text, ForeignKey("ws_actors.actor_id"), nullable=False)
    review_snapshot_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=sa_text("now()"))
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class ScientificEdgePromotion(Base):
    __tablename__ = "scientific_edge_promotions"
    promotion_id: Mapped[str] = mapped_column(Text, primary_key=True)
    source_project_id: Mapped[str] = mapped_column(Text, ForeignKey("ws_projects.project_id"), nullable=False)
    source_edge_assertion_id: Mapped[str] = mapped_column(
        Text, ForeignKey("scientific_edge_assertions.edge_assertion_id"), nullable=False
    )
    shared_source_entity_id: Mapped[str] = mapped_column(
        Text, ForeignKey("scientific_entities.entity_id"), nullable=False
    )
    shared_target_entity_id: Mapped[str] = mapped_column(
        Text, ForeignKey("scientific_entities.entity_id"), nullable=False
    )
    relation_type: Mapped[str] = mapped_column(Text, nullable=False)
    promotion_hash: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False)
    promotion_snapshot_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    policy_result_json: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, server_default=sa_text("'{}'::jsonb")
    )
    promotion_job_id: Mapped[str] = mapped_column(Text, ForeignKey("research_workflow_jobs.job_id"), nullable=False)
    requested_by: Mapped[str] = mapped_column(Text, ForeignKey("ws_actors.actor_id"), nullable=False)
    reviewed_by: Mapped[str | None] = mapped_column(Text, ForeignKey("ws_actors.actor_id"))
    requested_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=sa_text("now()"))
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class ScientificEdgePromotionEvidence(Base):
    __tablename__ = "scientific_edge_promotion_evidence"
    id: Mapped[str] = mapped_column(Text, primary_key=True)
    promotion_id: Mapped[str] = mapped_column(
        Text, ForeignKey("scientific_edge_promotions.promotion_id"), nullable=False
    )
    edge_evidence_id: Mapped[str] = mapped_column(Text, nullable=False)
    content_id: Mapped[str] = mapped_column(Text, nullable=False)
    chunk_id: Mapped[str] = mapped_column(Text, nullable=False)
    content_policy_id: Mapped[str] = mapped_column(Text, nullable=False)
    chunk_hash_snapshot: Mapped[str] = mapped_column(Text, nullable=False)
    quote_snapshot: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=sa_text("now()"))


class SharedScientificGraphVersion(Base):
    __tablename__ = "shared_scientific_graph_versions"
    shared_graph_version_id: Mapped[str] = mapped_column(Text, primary_key=True)
    parent_shared_graph_version_id: Mapped[str | None] = mapped_column(
        Text, ForeignKey("shared_scientific_graph_versions.shared_graph_version_id")
    )
    version_number: Mapped[int] = mapped_column(Integer, nullable=False, unique=True)
    graph_hash: Mapped[str | None] = mapped_column(Text)
    status: Mapped[str] = mapped_column(Text, nullable=False)
    promotion_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default=sa_text("0"))
    queryable: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=sa_text("false"))
    contains_revoked_promotion: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=sa_text("false"))
    invalidated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    invalidation_reason: Mapped[str | None] = mapped_column(Text)
    created_by_job_id: Mapped[str] = mapped_column(Text, ForeignKey("research_workflow_jobs.job_id"), nullable=False)
    created_by: Mapped[str] = mapped_column(Text, ForeignKey("ws_actors.actor_id"), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=sa_text("now()"))
    published_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class SharedGraphVersionPromotion(Base):
    __tablename__ = "shared_graph_version_promotions"
    shared_graph_version_id: Mapped[str] = mapped_column(
        Text, ForeignKey("shared_scientific_graph_versions.shared_graph_version_id"), primary_key=True
    )
    promotion_id: Mapped[str] = mapped_column(
        Text, ForeignKey("scientific_edge_promotions.promotion_id"), primary_key=True
    )


class SharedGraphEntitySnapshot(Base):
    __tablename__ = "shared_graph_version_entity_snapshots"
    shared_graph_version_id: Mapped[str] = mapped_column(
        Text, ForeignKey("shared_scientific_graph_versions.shared_graph_version_id"), primary_key=True
    )
    entity_id: Mapped[str] = mapped_column(Text, ForeignKey("scientific_entities.entity_id"), primary_key=True)
    snapshot_entity_type: Mapped[str] = mapped_column(Text, nullable=False)
    snapshot_canonical_name: Mapped[str] = mapped_column(Text, nullable=False)
    snapshot_normalized_name: Mapped[str] = mapped_column(Text, nullable=False)
    snapshot_properties_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    snapshot_status: Mapped[str] = mapped_column(Text, nullable=False)
    snapshot_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=sa_text("now()"))


class SharedGraphEdgeSnapshot(Base):
    __tablename__ = "shared_graph_version_edge_snapshots"
    shared_graph_version_id: Mapped[str] = mapped_column(
        Text, ForeignKey("shared_scientific_graph_versions.shared_graph_version_id"), primary_key=True
    )
    promotion_id: Mapped[str] = mapped_column(
        Text, ForeignKey("scientific_edge_promotions.promotion_id"), primary_key=True
    )
    snapshot_source_entity_id: Mapped[str] = mapped_column(Text, nullable=False)
    snapshot_relation_type: Mapped[str] = mapped_column(Text, nullable=False)
    snapshot_target_entity_id: Mapped[str] = mapped_column(Text, nullable=False)
    snapshot_promotion_hash: Mapped[str] = mapped_column(Text, nullable=False)
    snapshot_evidence_json: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, nullable=False)
    snapshot_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=sa_text("now()"))


class SharedGraphVersionRevocationEvent(Base):
    __tablename__ = "shared_graph_version_revocation_events"
    event_id: Mapped[str] = mapped_column(Text, primary_key=True)
    shared_graph_version_id: Mapped[str] = mapped_column(
        Text, ForeignKey("shared_scientific_graph_versions.shared_graph_version_id"), nullable=False
    )
    promotion_id: Mapped[str] = mapped_column(
        Text, ForeignKey("scientific_edge_promotions.promotion_id"), nullable=False
    )
    revoked_by: Mapped[str] = mapped_column(Text, ForeignKey("ws_actors.actor_id"), nullable=False)
    revocation_reason: Mapped[str | None] = mapped_column(Text)
    new_version_id: Mapped[str | None] = mapped_column(
        Text, ForeignKey("shared_scientific_graph_versions.shared_graph_version_id")
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=sa_text("now()"))
