"""add structured output metrics

Revision ID: 3cd406e9a57c
Revises: "2bc195d8f46b"
Create Date: 2026-12-01 00:25:00.000000
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "3cd406e9a57c"
down_revision = "2bc195d8f46b"
branch_labels = None
depends_on = None

_TABLE = "ai_interaction_logs"

_NEW_COLUMNS = (
    sa.Column("structured_output_mode", sa.Text(), nullable=True),
    sa.Column("parse_success", sa.Boolean(), nullable=True),
    sa.Column("validation_success", sa.Boolean(), nullable=True),
    sa.Column("retry_count", sa.Integer(), nullable=True),
)


def upgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    columns = {column["name"] for column in inspector.get_columns(_TABLE)}

    for column in _NEW_COLUMNS:
        if column.name not in columns:
            op.add_column(_TABLE, column)


def downgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    columns = {column["name"] for column in inspector.get_columns(_TABLE)}

    for name in ("retry_count", "validation_success", "parse_success", "structured_output_mode"):
        if name in columns:
            op.drop_column(_TABLE, name)
