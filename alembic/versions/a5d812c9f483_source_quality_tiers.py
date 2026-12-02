"""add source quality tiers

Revision ID: a5d812c9f483
Revises: "92b548e1d370"
Create Date: 2026-12-01 00:16:00.000000
"""

from alembic import op

revision = "a5d812c9f483"
down_revision = "92b548e1d370"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
    ALTER TABLE scientific_graph_version_edge_snapshots
      ADD COLUMN snapshot_content_scope text NOT NULL DEFAULT 'unknown',
      ADD COLUMN snapshot_publication_status text NOT NULL DEFAULT 'unknown',
      ADD COLUMN snapshot_evidence_quality text NOT NULL DEFAULT 'normal',
      ADD CONSTRAINT ck_graph_edge_snapshot_content_scope
        CHECK (snapshot_content_scope IN ('abstract','full_text','unknown')),
      ADD CONSTRAINT ck_graph_edge_snapshot_publication_status
        CHECK (snapshot_publication_status IN ('published','preprint','retracted','unknown')),
      ADD CONSTRAINT ck_graph_edge_snapshot_evidence_quality
        CHECK (snapshot_evidence_quality IN ('normal','caution','blocked'));
    """)


def downgrade() -> None:
    op.execute("""
    ALTER TABLE scientific_graph_version_edge_snapshots
      DROP CONSTRAINT IF EXISTS ck_graph_edge_snapshot_evidence_quality,
      DROP CONSTRAINT IF EXISTS ck_graph_edge_snapshot_publication_status,
      DROP CONSTRAINT IF EXISTS ck_graph_edge_snapshot_content_scope,
      DROP COLUMN IF EXISTS snapshot_evidence_quality,
      DROP COLUMN IF EXISTS snapshot_publication_status,
      DROP COLUMN IF EXISTS snapshot_content_scope;
    """)
