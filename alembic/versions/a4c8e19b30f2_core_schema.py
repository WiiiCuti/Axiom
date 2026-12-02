"""initialize core schema

Revision ID: a4c8e19b30f2
Revises: None
Create Date: 2026-12-01 00:01:00.000000
"""

from __future__ import annotations

from alembic import op
from src.db.models import Base

revision = "a4c8e19b30f2"
down_revision = None
branch_labels = None
depends_on = None


#: Tables owned by later revisions, created there via op.create_table. They must
#: stay out of 0001 so replaying those revisions on a fresh database does not
#: hit "already exists" (or, for ws_research_plans, block 0002's primary-key
#: swap with a dependent foreign key).
_LATER_REVISION_TABLES = frozenset(
    {
        "ai_interaction_logs",
        "models",
        "api_keys",
        "ws_research_plans",
        "ws_conversation_compactions",
    }
)


def _initial_tables():
    """Keep revision 0001 stable as later model modules are registered."""
    return [
        table
        for name, table in Base.metadata.tables.items()
        if not name.startswith(("research_", "scientific_", "shared_")) and name not in _LATER_REVISION_TABLES
    ]


def upgrade() -> None:
    bind = op.get_bind()
    Base.metadata.create_all(bind=bind, tables=_initial_tables())
    op.execute(
        """
        create or replace function prevent_parallel_project_research()
        returns trigger
        language plpgsql
        as $$
        begin
            perform pg_advisory_xact_lock(hashtextextended(new.project_id, 0));

            if new.status in ('queued', 'running', 'resuming') and exists (
                select 1
                from ws_project_review_jobs
                where project_id = new.project_id
                  and job_id <> new.job_id
                  and status in ('queued', 'running', 'resuming')
            ) then
                raise exception 'PROJECT_RESEARCH_BUSY'
                    using errcode = '23505',
                          constraint = 'ws_project_review_jobs_one_active_agent';
            end if;

            return new;
        end;
        $$;

        drop trigger if exists ws_project_review_jobs_one_active_agent
        on ws_project_review_jobs;

        create trigger ws_project_review_jobs_one_active_agent
        before insert or update of status on ws_project_review_jobs
        for each row execute function prevent_parallel_project_research();
        """
    )


def downgrade() -> None:
    bind = op.get_bind()
    op.execute(
        """
        drop trigger if exists ws_project_review_jobs_one_active_agent
        on ws_project_review_jobs;

        drop function if exists prevent_parallel_project_research();
        """
    )
    Base.metadata.drop_all(bind=bind, tables=_initial_tables())
