"""add report artifact store

Revision ID: 5ef628a1c79e
Revises: "4de517f0b68d"
Create Date: 2026-12-01 00:27:00.000000
"""

from __future__ import annotations

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

from alembic import op

revision = "5ef628a1c79e"
down_revision = "4de517f0b68d"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    if not sa.inspect(bind).has_table("research_report_artifacts"):
        op.create_table(
            "research_report_artifacts",
            sa.Column("artifact_id", sa.Text(), primary_key=True),
            sa.Column("project_id", sa.Text(), sa.ForeignKey("ws_projects.project_id"), nullable=False),
            sa.Column(
                "report_version_id", sa.Text(), sa.ForeignKey("ws_report_versions.report_version_id"), nullable=False
            ),
            sa.Column("workflow_job_id", sa.Text(), sa.ForeignKey("research_workflow_jobs.job_id")),
            sa.Column("artifact_type", sa.Text(), nullable=False),
            sa.Column("target_id", sa.Text(), nullable=False, server_default=sa.text("''")),
            sa.Column("input_hash", sa.Text(), nullable=False),
            sa.Column("status", sa.Text(), nullable=False),
            sa.Column("payload_json", JSONB(), nullable=False, server_default=sa.text("'{}'::jsonb")),
            sa.Column("error_code", sa.Text()),
            sa.Column("error_detail", sa.Text()),
            sa.Column("requested_by", sa.Text(), sa.ForeignKey("ws_actors.actor_id"), nullable=False),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
            sa.Column("completed_at", sa.DateTime(timezone=True)),
            sa.CheckConstraint(
                "artifact_type IN ('quick_overview', 'themes', 'literature_review', 'gap_positioning', 'gap_critique')",
                name="ck_research_report_artifact_type",
            ),
            sa.CheckConstraint(
                "status IN ('queued', 'running', 'ready', 'failed')",
                name="ck_research_report_artifact_status",
            ),
            sa.UniqueConstraint(
                "report_version_id",
                "artifact_type",
                "target_id",
                "input_hash",
                name="uq_research_report_artifact_input",
            ),
        )
        op.create_index(
            "ix_research_report_artifact_version",
            "research_report_artifacts",
            ["report_version_id", "created_at"],
        )
    # Revision 0007 created this inline CHECK in raw SQL, so PostgreSQL chose
    # its name. Later ORM metadata calls it ``ck_research_workflow_job_type``.
    # Locate the actual constraint by definition before replacing it.
    op.execute(
        """
        DO $$
        DECLARE constraint_name text;
        BEGIN
            SELECT conname INTO constraint_name
            FROM pg_constraint
            WHERE conrelid = 'research_workflow_jobs'::regclass
              AND contype = 'c'
              AND pg_get_constraintdef(oid) LIKE '%job_type%';
            IF constraint_name IS NOT NULL THEN
                EXECUTE format('ALTER TABLE research_workflow_jobs DROP CONSTRAINT %I', constraint_name);
            END IF;
        END $$;
        """
    )
    op.create_check_constraint(
        "ck_research_workflow_job_type",
        "research_workflow_jobs",
        "job_type IN ('corpus_import', 'corpus_curation', 'graph_build', 'knowledge_promotion', 'discovery', 'artifact_generation')",
    )


def downgrade() -> None:
    op.drop_constraint("ck_research_workflow_job_type", "research_workflow_jobs", type_="check")
    op.create_check_constraint(
        "ck_research_workflow_job_type",
        "research_workflow_jobs",
        "job_type IN ('corpus_import', 'corpus_curation', 'graph_build', 'knowledge_promotion', 'discovery')",
    )
    if sa.inspect(op.get_bind()).has_table("research_report_artifacts"):
        op.drop_index("ix_research_report_artifact_version", table_name="research_report_artifacts")
        op.drop_table("research_report_artifacts")
