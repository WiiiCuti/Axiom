"""add research evidence ledger

Revision ID: 4de517f0b68d
Revises: "3cd406e9a57c"
Create Date: 2026-12-01 00:26:00.000000
"""

from __future__ import annotations

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

from alembic import op

revision = "4de517f0b68d"
down_revision = "3cd406e9a57c"
branch_labels = None
depends_on = None

_TABLE = "research_evidence_ledger_entries"


def upgrade() -> None:
    if sa.inspect(op.get_bind()).has_table(_TABLE):
        return
    op.create_table(
        _TABLE,
        sa.Column("evidence_entry_id", sa.Text(), primary_key=True),
        sa.Column("project_id", sa.Text(), sa.ForeignKey("ws_projects.project_id"), nullable=False),
        sa.Column("job_id", sa.Text()),
        sa.Column(
            "report_version_id", sa.Text(), sa.ForeignKey("ws_report_versions.report_version_id"), nullable=False
        ),
        sa.Column("gap_id", sa.Text()),
        sa.Column("paper_id", sa.Text()),
        sa.Column("entry_type", sa.Text(), nullable=False),
        sa.Column("verification_status", sa.Text()),
        sa.Column("relation", sa.Text()),
        sa.Column("evidence_quote", sa.Text()),
        sa.Column("quote_validated", sa.Boolean()),
        sa.Column("evidence_hash", sa.Text(), nullable=False),
        sa.Column("payload_json", JSONB(), nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column("created_at", sa.Text(), nullable=False),
        sa.CheckConstraint(
            "entry_type IN ('counter_search_attempt', 'counter_evidence_candidate', "
            "'internal_consistency_conflict', 'abstract_adjudication')",
            name="ck_research_evidence_ledger_entry_type",
        ),
        sa.UniqueConstraint("report_version_id", "evidence_hash", name="uq_research_evidence_ledger_version_hash"),
    )
    op.create_index("ix_research_evidence_ledger_project_gap", _TABLE, ["project_id", "gap_id"])
    op.create_index("ix_research_evidence_ledger_version", _TABLE, ["report_version_id"])


def downgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    if not inspector.has_table(_TABLE):
        return
    op.drop_index("ix_research_evidence_ledger_version", table_name=_TABLE)
    op.drop_index("ix_research_evidence_ledger_project_gap", table_name=_TABLE)
    op.drop_table(_TABLE)
