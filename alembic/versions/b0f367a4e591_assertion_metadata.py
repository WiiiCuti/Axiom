"""add assertion attributes

Revision ID: b0f367a4e591
Revises: "a5d812c9f483"
Create Date: 2026-12-01 00:17:00.000000
"""

from alembic import op

revision = "b0f367a4e591"
down_revision = "a5d812c9f483"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
    ALTER TABLE scientific_edge_assertions
      ADD COLUMN assertion_attributes_json jsonb NOT NULL DEFAULT '{}'::jsonb;
    ALTER TABLE scientific_graph_version_edge_snapshots
      ADD COLUMN snapshot_assertion_attributes_json jsonb NOT NULL DEFAULT '{}'::jsonb;
    """)


def downgrade() -> None:
    op.execute("""
    ALTER TABLE scientific_graph_version_edge_snapshots
      DROP COLUMN IF EXISTS snapshot_assertion_attributes_json;
    ALTER TABLE scientific_edge_assertions
      DROP COLUMN IF EXISTS assertion_attributes_json;
    """)
