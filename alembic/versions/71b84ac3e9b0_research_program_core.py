"""add research program tables

Revision ID: 71b84ac3e9b0
Revises: "60a739b2d8af"
Create Date: 2026-12-01 00:29:00.000000
"""

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

from alembic import op

revision = "71b84ac3e9b0"
down_revision = "60a739b2d8af"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "research_programs",
        sa.Column("program_id", sa.Text(), primary_key=True),
        sa.Column("project_id", sa.Text(), sa.ForeignKey("ws_projects.project_id", ondelete="CASCADE"), nullable=False),
        sa.Column("requested_by", sa.Text(), sa.ForeignKey("ws_actors.actor_id"), nullable=False),
        sa.Column("idempotency_key", sa.Text(), nullable=False),
        sa.Column("input_hash", sa.Text(), nullable=False),
        sa.Column("mission_json", JSONB(), nullable=False),
        sa.Column("state_json", JSONB(), nullable=False),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column("lease_token", sa.Text()),
        sa.Column("lease_until", sa.DateTime(timezone=True)),
        sa.Column("next_tick", sa.DateTime(timezone=True), nullable=False),
        sa.Column("deadline", sa.DateTime(timezone=True), nullable=False),
        sa.Column("revision", sa.Integer(), nullable=False, server_default="0"),
        sa.UniqueConstraint("project_id", "idempotency_key", name="uq_program_idempotency"),
    )
    op.create_index("ix_research_programs_project_id", "research_programs", ["project_id"])
    op.create_index("ix_research_programs_status", "research_programs", ["status"])
    op.create_table(
        "research_program_datasets",
        sa.Column("dataset_id", sa.Text(), primary_key=True),
        sa.Column("project_id", sa.Text(), sa.ForeignKey("ws_projects.project_id", ondelete="CASCADE"), nullable=False),
        sa.Column("data_json", JSONB(), nullable=False),
        sa.Column("data_hash", sa.Text(), nullable=False),
        sa.Column("holdout_hash", sa.Text(), nullable=False),
        sa.Column("holdout_used_by", sa.Text()),
        sa.Column("development_exposed", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.UniqueConstraint("project_id", "holdout_hash", name="uq_program_dataset_holdout"),
    )
    op.create_index("ix_research_program_datasets_project_id", "research_program_datasets", ["project_id"])


def downgrade():
    op.drop_table("research_program_datasets")
    op.drop_table("research_programs")
