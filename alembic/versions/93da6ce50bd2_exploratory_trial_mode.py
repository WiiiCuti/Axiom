"""add exploratory experiment mode

Revision ID: 93da6ce50bd2
Revises: "82c95bd4fac1"
Create Date: 2026-12-01 00:31:00.000000
"""

import sqlalchemy as sa

from alembic import op

revision = "93da6ce50bd2"
down_revision = "82c95bd4fac1"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # 1. Allow report_version_id and gap_id to be nullable for exploratory runs
    op.alter_column("research_experiment_runs", "report_version_id", nullable=True)
    op.alter_column("research_experiment_runs", "gap_id", nullable=True)

    # 2. Add source_kind ('gap_backed' | 'exploratory')
    op.add_column(
        "research_experiment_runs",
        sa.Column("source_kind", sa.Text(), nullable=False, server_default="gap_backed"),
    )

    # 3. Add program_id (project-scoped reference, validated at application layer)
    op.add_column(
        "research_experiment_runs",
        sa.Column(
            "program_id",
            sa.Text(),
            nullable=True,
        ),
    )
    op.create_index("ix_research_experiment_runs_program_id", "research_experiment_runs", ["program_id"])

    # 4. Add plan_identity
    op.add_column(
        "research_experiment_runs",
        sa.Column("plan_identity", sa.Text(), nullable=True),
    )

    # 5. Add novelty_status ('unverified' | 'candidate' | 'refuted' | 'confirmed')
    op.add_column(
        "research_experiment_runs",
        sa.Column("novelty_status", sa.Text(), nullable=False, server_default="unverified"),
    )


def downgrade() -> None:
    op.drop_index("ix_research_experiment_runs_program_id", table_name="research_experiment_runs")
    op.drop_column("research_experiment_runs", "novelty_status")
    op.drop_column("research_experiment_runs", "plan_identity")
    op.drop_column("research_experiment_runs", "program_id")
    op.drop_column("research_experiment_runs", "source_kind")
    op.alter_column("research_experiment_runs", "gap_id", nullable=False)
    op.alter_column("research_experiment_runs", "report_version_id", nullable=False)
