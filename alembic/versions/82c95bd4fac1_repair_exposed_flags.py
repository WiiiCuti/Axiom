"""repair exposed development flags

Revision ID: 82c95bd4fac1
Revises: "71b84ac3e9b0"
Create Date: 2026-12-01 00:30:00.000000
"""

from alembic import op

revision = "82c95bd4fac1"
down_revision = "71b84ac3e9b0"
branch_labels = None
depends_on = None


def upgrade():
    op.execute(
        "ALTER TABLE research_program_datasets ADD COLUMN IF NOT EXISTS "
        "development_exposed BOOLEAN NOT NULL DEFAULT FALSE"
    )


def downgrade():
    # The column belongs to 0026. Reverting this repair must not remove a column
    # required by the target revision or erase its exposure history.
    pass
