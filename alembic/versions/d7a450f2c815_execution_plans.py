"""add research execution plans

Revision ID: d7a450f2c815
Revises: "c3e921b8d604"
Create Date: 2026-12-01 00:19:00.000000
"""

import sqlalchemy as sa

from alembic import op

revision = "d7a450f2c815"
down_revision = "c3e921b8d604"
branch_labels = None
depends_on = None


def upgrade() -> None:
    if sa.inspect(op.get_bind()).has_table("ws_research_plans"):
        return
    op.create_table(
        "ws_research_plans",
        sa.Column("plan_id", sa.Text(), primary_key=True),
        sa.Column("project_id", sa.Text(), sa.ForeignKey("ws_projects.project_id"), nullable=False),
        sa.Column("conversation_id", sa.Text(), sa.ForeignKey("ws_conversations.conversation_id")),
        sa.Column("prompt", sa.Text(), nullable=False),
        sa.Column("normalized_question", sa.Text(), nullable=False),
        sa.Column("sub_queries_json", sa.Text(), nullable=False),
        sa.Column("sources_json", sa.Text(), nullable=False),
        sa.Column("selection_criteria_json", sa.Text(), nullable=False),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column("created_by", sa.Text(), sa.ForeignKey("ws_actors.actor_id"), nullable=False),
        sa.Column("approved_by", sa.Text(), sa.ForeignKey("ws_actors.actor_id")),
        sa.Column("approved_at", sa.Text()),
        sa.Column("job_id", sa.Text(), sa.ForeignKey("ws_project_review_jobs.job_id")),
        sa.Column("created_at", sa.Text(), nullable=False),
        sa.CheckConstraint(
            "status IN ('proposed', 'approved', 'cancelled')",
            name="ck_ws_research_plans_status",
        ),
    )
    op.create_index(
        "ix_ws_research_plans_project_status",
        "ws_research_plans",
        ["project_id", "status"],
    )


def downgrade() -> None:
    op.drop_index("ix_ws_research_plans_project_status", table_name="ws_research_plans")
    op.drop_table("ws_research_plans")
