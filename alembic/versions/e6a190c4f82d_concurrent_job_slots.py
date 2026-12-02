"""allow concurrent project jobs

Revision ID: e6a190c4f82d
Revises: "c91e63a5d40b"
Create Date: 2026-12-01 00:05:00.000000
"""

from __future__ import annotations

from alembic import op

revision = "e6a190c4f82d"
down_revision = "c91e63a5d40b"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        create or replace function prevent_parallel_project_research()
        returns trigger
        language plpgsql
        as $$
        begin
            perform pg_advisory_xact_lock(hashtextextended(new.project_id, 0));

            if new.status in ('running', 'resuming') and (
                select count(*)
                from ws_project_review_jobs
                where project_id = new.project_id
                  and job_id <> new.job_id
                  and status in ('running', 'resuming')
            ) >= 2 then
                raise exception 'PROJECT_RESEARCH_QUEUE_LIMIT'
                    using errcode = '23505',
                          constraint = 'ws_project_review_jobs_two_active_limit';
            end if;

            return new;
        end;
        $$;
        """
    )


def downgrade() -> None:
    op.execute(
        """
        create or replace function prevent_parallel_project_research()
        returns trigger
        language plpgsql
        as $$
        begin
            perform pg_advisory_xact_lock(hashtextextended(new.project_id, 0));
            if new.status in ('queued', 'running', 'resuming') and exists (
                select 1 from ws_project_review_jobs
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
        """
    )
