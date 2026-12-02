"""order report version lineage

Revision ID: 08d534a7b249
Revises: "f4b273e0c138"
Create Date: 2026-12-01 00:22:00.000000
"""

from datetime import UTC, datetime

from sqlalchemy import text

from alembic import op

revision = "08d534a7b249"
down_revision = "f4b273e0c138"
branch_labels = None
depends_on = None

# Offsets renumbering past the (project_id, version_number) unique constraint.
_RENUMBER_OFFSET = 1_000_000


def upgrade() -> None:
    bind = op.get_bind()
    rows = bind.execute(
        text(
            """
            select v.report_version_id, v.project_id, v.version_number, v.created_at,
                   j.completed_at
            from ws_report_versions v
            left join review_jobs j on j.id = v.job_id
            """
        )
    ).fetchall()
    projects: dict[str, list[dict]] = {}
    for row in rows:
        projects.setdefault(row.project_id, []).append(dict(row._mapping))

    for project_id, versions in projects.items():
        chronological = sorted(versions, key=lambda v: (v["completed_at"] or v["created_at"], v["created_at"]))
        current_order = sorted(versions, key=lambda v: v["version_number"])
        if [v["report_version_id"] for v in chronological] == [v["report_version_id"] for v in current_order]:
            continue
        for index, version in enumerate(chronological):
            bind.execute(
                text("update ws_report_versions set version_number = :number where report_version_id = :version_id"),
                {"number": _RENUMBER_OFFSET + index, "version_id": version["report_version_id"]},
            )
        previous_id = None
        for index, version in enumerate(chronological, start=1):
            bind.execute(
                text(
                    "update ws_report_versions set version_number = :number, "
                    "parent_report_version_id = :parent where report_version_id = :version_id"
                ),
                {"number": index, "parent": previous_id, "version_id": version["report_version_id"]},
            )
            previous_id = version["report_version_id"]
        bind.execute(
            text(
                "update ws_projects set active_report_version_id = :active, updated_at = :now "
                "where project_id = :project_id"
            ),
            {"active": previous_id, "now": datetime.now(UTC).isoformat(), "project_id": project_id},
        )


def downgrade() -> None:
    # The previous ordering is not recoverable from the healed rows; the
    # pre-migration order was itself wrong, so downgrade is a no-op.
    pass
