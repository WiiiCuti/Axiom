"""add pending citation check state

Revision ID: 2e4f71b9c830
Revises: "f18b47d3c65e"
Create Date: 2026-12-01 00:08:00.000000
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "2e4f71b9c830"
down_revision = "f18b47d3c65e"
branch_labels = None
depends_on = None


def _replace_constraint(expression: str) -> None:
    inspector = sa.inspect(op.get_bind())
    constraints = {constraint["name"] for constraint in inspector.get_check_constraints("reference_checks")}
    if "ck_reference_checks_verdict" in constraints:
        op.drop_constraint("ck_reference_checks_verdict", "reference_checks", type_="check")
    op.create_check_constraint("ck_reference_checks_verdict", "reference_checks", expression)


def upgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    if inspector.has_table("reference_checks"):
        _replace_constraint("verdict IN ('pending', 'valid', 'invalid')")


def downgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    if inspector.has_table("reference_checks"):
        op.execute("DELETE FROM reference_checks WHERE verdict = 'pending'")
        _replace_constraint("verdict IN ('valid', 'invalid')")
