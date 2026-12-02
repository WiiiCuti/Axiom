"""add provider models and keys

Revision ID: d3f582b7e19a
Revises: "c91e63a5d40b"
Create Date: 2026-12-01 00:04:00.000000
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "d3f582b7e19a"
down_revision = "c91e63a5d40b"
branch_labels = None
depends_on = None


def upgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    if not inspector.has_table("models"):
        op.create_table(
            "models",
            sa.Column("id", sa.Text(), primary_key=True),
            sa.Column("name", sa.Text(), nullable=False),
            sa.Column("provider", sa.Text(), nullable=False),
            sa.Column("type", sa.Text(), nullable=False),
            sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.text("true")),
            sa.Column("priority", sa.Integer(), nullable=False, server_default=sa.text("100")),
            sa.Column("created_at", sa.Text(), nullable=False),
            sa.Column("updated_at", sa.Text(), nullable=False),
            sa.CheckConstraint("type IN ('llm', 'embedding')", name="ck_models_type"),
            sa.CheckConstraint("priority >= 0", name="ck_models_priority"),
            sa.UniqueConstraint("provider", "name", "type", name="uq_models_provider_name_type"),
        )
        op.create_index("ix_models_type_active_priority", "models", ["type", "is_active", "priority"])

    inspector = sa.inspect(op.get_bind())
    if not inspector.has_table("api_keys"):
        op.create_table(
            "api_keys",
            sa.Column("id", sa.Text(), primary_key=True),
            sa.Column("model_id", sa.Text(), sa.ForeignKey("models.id", ondelete="CASCADE"), nullable=False),
            sa.Column("key_value", sa.Text(), nullable=False),
            sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.text("true")),
            sa.Column("last_used_at", sa.Text()),
            sa.Column("error_count", sa.Integer(), nullable=False, server_default=sa.text("0")),
            sa.Column("created_at", sa.Text(), nullable=False),
            sa.Column("updated_at", sa.Text(), nullable=False),
            sa.CheckConstraint("error_count >= 0", name="ck_api_keys_error_count"),
            sa.UniqueConstraint("model_id", "key_value", name="uq_api_keys_model_key"),
        )
        op.create_index("ix_api_keys_model_active_created", "api_keys", ["model_id", "is_active", "created_at"])


def downgrade() -> None:
    op.drop_index("ix_api_keys_model_active_created", table_name="api_keys")
    op.drop_table("api_keys")
    op.drop_index("ix_models_type_active_priority", table_name="models")
    op.drop_table("models")
