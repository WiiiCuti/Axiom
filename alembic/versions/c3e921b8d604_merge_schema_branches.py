"""merge runtime and graph branches

Revision ID: c3e921b8d604
Revises: ("b0f367a4e591", "3a8c52d1f947")
Create Date: 2026-12-01 00:18:00.000000
"""

from __future__ import annotations

revision = "c3e921b8d604"
down_revision = ("b0f367a4e591", "3a8c52d1f947")
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Join independent schema branches without altering their tables."""


def downgrade() -> None:
    """A merge revision has no schema change to reverse."""
