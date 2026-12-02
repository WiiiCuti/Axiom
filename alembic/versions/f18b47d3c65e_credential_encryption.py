"""harden credential storage

Revision ID: f18b47d3c65e
Revises: "d3f582b7e19a"
Create Date: 2026-12-01 00:06:00.000000
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "f18b47d3c65e"
down_revision = "d3f582b7e19a"
branch_labels = None
depends_on = None


def upgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    if not inspector.has_table("api_keys"):
        return
    columns = {column["name"] for column in inspector.get_columns("api_keys")}
    if "key_fingerprint" not in columns:
        op.add_column("api_keys", sa.Column("key_fingerprint", sa.Text()))
    if "cooldown_until" not in columns:
        op.add_column("api_keys", sa.Column("cooldown_until", sa.Text()))

    indexes = {index["name"] for index in inspector.get_indexes("api_keys")}
    constraints = {constraint["name"] for constraint in inspector.get_unique_constraints("api_keys")}
    if "uq_api_keys_model_fingerprint" not in indexes | constraints:
        op.create_index(
            "uq_api_keys_model_fingerprint",
            "api_keys",
            ["model_id", "key_fingerprint"],
            unique=True,
        )
    if "ix_api_keys_model_active_cooldown" not in indexes:
        op.create_index(
            "ix_api_keys_model_active_cooldown",
            "api_keys",
            ["model_id", "is_active", "cooldown_until"],
        )


def downgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    indexes = {index["name"] for index in inspector.get_indexes("api_keys")}
    constraints = {constraint["name"] for constraint in inspector.get_unique_constraints("api_keys")}
    if "ix_api_keys_model_active_cooldown" in indexes:
        op.drop_index("ix_api_keys_model_active_cooldown", table_name="api_keys")
    if "uq_api_keys_model_fingerprint" in constraints:
        op.drop_constraint("uq_api_keys_model_fingerprint", "api_keys", type_="unique")
    elif "uq_api_keys_model_fingerprint" in indexes:
        op.drop_index("uq_api_keys_model_fingerprint", table_name="api_keys")
    op.drop_column("api_keys", "cooldown_until")
    op.drop_column("api_keys", "key_fingerprint")
