"""expand graph relation vocabulary

Revision ID: e1c689d5a926
Revises: "d7a450f2c815"
Create Date: 2026-12-01 00:20:00.000000
"""

from alembic import op

revision = "e1c689d5a926"
down_revision = "d7a450f2c815"
branch_labels = None
depends_on = None


_OLD_TYPES = "'USES','EVALUATES_ON','ADDRESSES','REPORTS_FINDING','HAS_LIMITATION','MEASURED_BY','SUPPORTS_TASK'"
_NEW_TYPES = f"{_OLD_TYPES},'COMPARES_WITH','IMPROVES_OVER'"


def _replace_constraint(table: str, relation_types: str) -> None:
    constraint = f"{table}_relation_type_check"
    op.execute(f"""
    ALTER TABLE {table} DROP CONSTRAINT {constraint};
    ALTER TABLE {table} ADD CONSTRAINT {constraint}
      CHECK (relation_type IN ({relation_types}));
    """)


def upgrade() -> None:
    _replace_constraint("scientific_edge_assertions", _NEW_TYPES)
    _replace_constraint("scientific_edge_promotions", _NEW_TYPES)


def downgrade() -> None:
    _replace_constraint("scientific_edge_promotions", _OLD_TYPES)
    _replace_constraint("scientific_edge_assertions", _OLD_TYPES)
