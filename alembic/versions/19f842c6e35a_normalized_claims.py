"""add normalized claims table

Revision ID: 19f842c6e35a
Revises: "08d534a7b249"
Create Date: 2026-12-01 00:23:00.000000
"""

import sqlalchemy as sa

from alembic import op

revision = "19f842c6e35a"
down_revision = "08d534a7b249"
branch_labels = None
depends_on = None


def upgrade() -> None:
    if sa.inspect(op.get_bind()).has_table("research_claims"):
        return
    op.create_table(
        "research_claims",
        sa.Column("claim_id", sa.Text(), primary_key=True),
        sa.Column("job_id", sa.Text(), nullable=False),
        sa.Column("project_id", sa.Text(), nullable=False),
        sa.Column("report_version_id", sa.Text()),
        sa.Column("claim_type", sa.Text(), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("validation_status", sa.Text(), nullable=False),
        sa.Column("supporting_paper_ids", sa.JSON(), nullable=False),
        sa.Column("evidence_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.Text(), nullable=False),
        sa.CheckConstraint(
            "validation_status IN ('valid', 'invalid', 'rejected', 'pending')",
            name="ck_research_claims_validation_status",
        ),
    )
    op.create_index("ix_research_claims_project", "research_claims", ["project_id"])
    op.create_index("ix_research_claims_job", "research_claims", ["job_id"])
    op.create_index(
        "ix_research_claims_project_status",
        "research_claims",
        ["project_id", "validation_status"],
    )


def downgrade() -> None:
    op.drop_index("ix_research_claims_project_status", table_name="research_claims")
    op.drop_index("ix_research_claims_job", table_name="research_claims")
    op.drop_index("ix_research_claims_project", table_name="research_claims")
    op.drop_table("research_claims")
