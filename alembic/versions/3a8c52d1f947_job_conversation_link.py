"""link jobs to conversations

Revision ID: 3a8c52d1f947
Revises: "1c9d35e8a704"
Create Date: 2026-12-01 00:09:00.000000
"""

import sqlalchemy as sa

from alembic import op

revision = "3a8c52d1f947"
down_revision = "1c9d35e8a704"
branch_labels = None
depends_on = None


def upgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    columns = {column["name"] for column in inspector.get_columns("ws_project_review_jobs")}
    if "conversation_id" not in columns:
        op.add_column("ws_project_review_jobs", sa.Column("conversation_id", sa.Text(), nullable=True))
    op.create_foreign_key(
        "fk_review_jobs_conversation",
        "ws_project_review_jobs",
        "ws_conversations",
        ["conversation_id"],
        ["conversation_id"],
        ondelete="SET NULL",
    )
    op.create_index("ix_review_jobs_conversation", "ws_project_review_jobs", ["conversation_id"])


def downgrade() -> None:
    op.drop_index("ix_review_jobs_conversation", table_name="ws_project_review_jobs")
    op.drop_constraint("fk_review_jobs_conversation", "ws_project_review_jobs", type_="foreignkey")
    op.drop_column("ws_project_review_jobs", "conversation_id")
