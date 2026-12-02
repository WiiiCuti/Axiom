"""configure job and version keys

Revision ID: b7d204f9a1c8
Revises: "a4c8e19b30f2"
Create Date: 2026-12-01 00:02:00.000000
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "b7d204f9a1c8"
down_revision = "a4c8e19b30f2"
branch_labels = None
depends_on = None


def upgrade() -> None:

    # already carry the post-0002 key shape. The primary-key swap must then be
    # skipped: DROP CONSTRAINT fails when dependents (ws_research_plans FK)
    # exist, and re-adding an identical key is a no-op anyway.
    inspector = sa.inspect(op.get_bind())
    pk = inspector.get_pk_constraint("ws_project_review_jobs")
    if pk.get("constrained_columns") != ["job_id"]:
        op.execute("ALTER TABLE ws_project_review_jobs DROP CONSTRAINT IF EXISTS uq_ws_project_review_jobs_project_job")
        op.execute("ALTER TABLE ws_project_review_jobs DROP CONSTRAINT IF EXISTS ws_project_review_jobs_pkey")
        op.execute("ALTER TABLE ws_project_review_jobs ADD PRIMARY KEY (job_id)")

    op.execute("ALTER TABLE ws_report_versions DROP CONSTRAINT IF EXISTS uq_ws_report_versions_project_job")


def downgrade() -> None:
    op.execute(
        "ALTER TABLE ws_report_versions ADD CONSTRAINT uq_ws_report_versions_project_job UNIQUE (project_id, job_id)"
    )
    op.execute("ALTER TABLE ws_project_review_jobs DROP CONSTRAINT IF EXISTS ws_project_review_jobs_pkey")
    op.execute("ALTER TABLE ws_project_review_jobs ADD PRIMARY KEY (project_id)")
    op.execute(
        "ALTER TABLE ws_project_review_jobs ADD CONSTRAINT uq_ws_project_review_jobs_project_job UNIQUE (project_id, job_id)"
    )
