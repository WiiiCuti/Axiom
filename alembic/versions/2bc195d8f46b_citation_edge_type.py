"""enable citation edge relation

Revision ID: 2bc195d8f46b
Revises: "19f842c6e35a"
Create Date: 2026-12-01 00:24:00.000000
"""

from alembic import op

revision = "2bc195d8f46b"
down_revision = "19f842c6e35a"
branch_labels = None
depends_on = None


_WITHOUT_CITES = (
    "'USES','EVALUATES_ON','ADDRESSES','REPORTS_FINDING',"
    "'HAS_LIMITATION','MEASURED_BY','SUPPORTS_TASK',"
    "'COMPARES_WITH','IMPROVES_OVER'"
)
_WITH_CITES = f"{_WITHOUT_CITES},'CITES'"


def _replace_constraint(table: str, relation_types: str) -> None:
    constraint = f"{table}_relation_type_check"
    op.execute(f"""
    ALTER TABLE {table} DROP CONSTRAINT {constraint};
    ALTER TABLE {table} ADD CONSTRAINT {constraint}
      CHECK (relation_type IN ({relation_types}));
    """)


def upgrade() -> None:
    _replace_constraint("scientific_edge_assertions", _WITH_CITES)
    _replace_constraint("scientific_edge_promotions", _WITH_CITES)
    # Citation edges cite PROVIDER METADATA, not text quotes — a dedicated
    # evidence type keeps them honest and queryable.
    op.execute("""
    ALTER TABLE scientific_edge_evidence DROP CONSTRAINT scientific_edge_evidence_evidence_type_check;
    ALTER TABLE scientific_edge_evidence ADD CONSTRAINT scientific_edge_evidence_evidence_type_check
      CHECK (evidence_type IN ('support','counterevidence','existing_work','metadata'));
    """)


def downgrade() -> None:
    _replace_constraint("scientific_edge_promotions", _WITHOUT_CITES)
    _replace_constraint("scientific_edge_assertions", _WITHOUT_CITES)
    op.execute("""
    ALTER TABLE scientific_edge_evidence DROP CONSTRAINT scientific_edge_evidence_evidence_type_check;
    ALTER TABLE scientific_edge_evidence ADD CONSTRAINT scientific_edge_evidence_evidence_type_check
      CHECK (evidence_type IN ('support','counterevidence','existing_work'));
    """)
