"""add experiment execution tables

Revision ID: 60a739b2d8af
Revises: "5ef628a1c79e"
Create Date: 2026-12-01 00:28:00.000000
"""

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

from alembic import op

revision = "60a739b2d8af"
down_revision = "5ef628a1c79e"
branch_labels = None
depends_on = None

OLD_TYPES = (
    "'corpus_import', 'corpus_curation', 'graph_build', 'knowledge_promotion', 'discovery', 'artifact_generation'"
)


def upgrade() -> None:
    if not sa.inspect(op.get_bind()).has_table("research_experiment_runs"):
        op.create_table(
            "research_experiment_runs",
            sa.Column("job_id", sa.Text(), sa.ForeignKey("research_workflow_jobs.job_id"), primary_key=True),
            sa.Column("project_id", sa.Text(), sa.ForeignKey("ws_projects.project_id"), nullable=False),
            sa.Column(
                "report_version_id", sa.Text(), sa.ForeignKey("ws_report_versions.report_version_id"), nullable=False
            ),
            sa.Column("gap_id", sa.Text(), nullable=False),
            sa.Column("spec_json", JSONB(), nullable=False),
            sa.Column("source_json", JSONB(), nullable=False),
            sa.Column("state_json", JSONB(), nullable=False),
        )
        op.create_index("ix_research_experiment_runs_project_id", "research_experiment_runs", ["project_id"])
    op.drop_constraint("ck_research_workflow_job_type", "research_workflow_jobs", type_="check")
    op.create_check_constraint(
        "ck_research_workflow_job_type", "research_workflow_jobs", f"job_type IN ({OLD_TYPES}, 'experiment')"
    )


def downgrade() -> None:
    # Refuse to drop experiment history silently. Operators must archive it first.
    bind = op.get_bind()
    if bind.execute(
        sa.text("SELECT EXISTS (SELECT 1 FROM research_workflow_jobs WHERE job_type='experiment')")
    ).scalar():
        raise RuntimeError("Archive and remove experiment jobs before downgrading")
    op.drop_table("research_experiment_runs")
    op.drop_constraint("ck_research_workflow_job_type", "research_workflow_jobs", type_="check")
    op.create_check_constraint("ck_research_workflow_job_type", "research_workflow_jobs", f"job_type IN ({OLD_TYPES})")
