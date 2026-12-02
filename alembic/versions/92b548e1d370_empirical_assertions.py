"""add empirical assertion fields

Revision ID: 92b548e1d370
Revises: "89a703f4c162"
Create Date: 2026-12-01 00:15:00.000000
"""

from alembic import op

revision = "92b548e1d370"
down_revision = "89a703f4c162"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
    ALTER TABLE scientific_papers
      ADD COLUMN publication_status text NOT NULL DEFAULT 'unknown',
      ADD COLUMN evidence_quality text NOT NULL DEFAULT 'normal',
      ADD CONSTRAINT ck_scientific_paper_publication_status
        CHECK (publication_status IN ('published','preprint','retracted','unknown')),
      ADD CONSTRAINT ck_scientific_paper_evidence_quality
        CHECK (evidence_quality IN ('normal','caution','blocked'));

    ALTER TABLE scientific_edge_assertions
      ADD COLUMN asserted_by_paper_id text REFERENCES scientific_papers(paper_id),
      ADD COLUMN assertion_scope text NOT NULL DEFAULT 'uncertain',
      ADD COLUMN relation_role text NOT NULL DEFAULT 'mention',
      ADD COLUMN dataset_role text,
      ADD COLUMN polarity text,
      ADD COLUMN discovery_eligible boolean NOT NULL DEFAULT false,
      ADD COLUMN answer_eligible boolean NOT NULL DEFAULT true,
      ADD CONSTRAINT ck_scientific_edge_assertion_scope
        CHECK (assertion_scope IN ('author_study','baseline_evaluation','related_work','background','negated','uncertain')),
      ADD CONSTRAINT ck_scientific_edge_relation_role
        CHECK (relation_role IN ('proposed_method','component','comparator','ablation','training','validation','test','benchmark','task_definition','result','limitation','mention')),
      ADD CONSTRAINT ck_scientific_edge_dataset_role
        CHECK (dataset_role IS NULL OR dataset_role IN ('training','validation','test','benchmark','external_evaluation','unknown')),
      ADD CONSTRAINT ck_scientific_edge_polarity
        CHECK (polarity IS NULL OR polarity IN ('improves','degrades','no_significant_difference','mixed','failure','not_applicable','unknown')),
      ADD CONSTRAINT ck_scientific_edge_discovery_scope
        CHECK (NOT discovery_eligible OR (
          asserted_by_paper_id IS NOT NULL
          AND assertion_scope IN ('author_study','baseline_evaluation')
        ));
    CREATE INDEX ix_scientific_edge_discovery_eligible
      ON scientific_edge_assertions(project_id, asserted_by_paper_id)
      WHERE discovery_eligible;

    CREATE TABLE scientific_experiment_groups (
      experiment_group_id text PRIMARY KEY,
      project_id text NOT NULL REFERENCES ws_projects(project_id),
      paper_id text NOT NULL REFERENCES scientific_papers(paper_id),
      corpus_version_id text NOT NULL REFERENCES research_corpus_versions(corpus_version_id),
      label text,
      section_name text NOT NULL DEFAULT 'unknown',
      task_entity_id text REFERENCES scientific_entities(entity_id),
      setup_json jsonb NOT NULL DEFAULT '{}'::jsonb,
      source_confidence double precision NOT NULL CHECK (source_confidence BETWEEN 0 AND 1),
      status text NOT NULL CHECK (status IN ('draft','validated','reviewer_approved','rejected')),
      created_by_job_id text NOT NULL REFERENCES research_workflow_jobs(job_id),
      created_at timestamptz NOT NULL DEFAULT now()
    );
    CREATE INDEX ix_scientific_experiment_groups_project_corpus
      ON scientific_experiment_groups(project_id, corpus_version_id, paper_id);

    CREATE TABLE scientific_experiment_group_assertions (
      experiment_group_id text NOT NULL REFERENCES scientific_experiment_groups(experiment_group_id),
      edge_assertion_id text NOT NULL REFERENCES scientific_edge_assertions(edge_assertion_id),
      member_role text NOT NULL,
      created_at timestamptz NOT NULL DEFAULT now(),
      PRIMARY KEY (experiment_group_id, edge_assertion_id)
    );

    ALTER TABLE scientific_graph_version_edge_snapshots
      ADD COLUMN snapshot_asserted_by_paper_id text,
      ADD COLUMN snapshot_assertion_scope text NOT NULL DEFAULT 'uncertain',
      ADD COLUMN snapshot_relation_role text NOT NULL DEFAULT 'mention',
      ADD COLUMN snapshot_dataset_role text,
      ADD COLUMN snapshot_polarity text,
      ADD COLUMN snapshot_discovery_eligible boolean NOT NULL DEFAULT false,
      ADD COLUMN snapshot_answer_eligible boolean NOT NULL DEFAULT true;

    CREATE TABLE scientific_graph_version_experiment_group_snapshots (
      graph_version_id text NOT NULL REFERENCES scientific_graph_versions(graph_version_id),
      experiment_group_id text NOT NULL,
      paper_id text NOT NULL,
      section_name text NOT NULL,
      task_entity_id text,
      setup_json jsonb NOT NULL,
      snapshot_status text NOT NULL CHECK (snapshot_status IN ('validated','reviewer_approved')),
      snapshot_at timestamptz NOT NULL DEFAULT now(),
      PRIMARY KEY (graph_version_id, experiment_group_id)
    );
    CREATE TABLE scientific_graph_version_experiment_group_assertion_snapshots (
      graph_version_id text NOT NULL,
      experiment_group_id text NOT NULL,
      edge_assertion_id text NOT NULL,
      member_role text NOT NULL,
      snapshot_at timestamptz NOT NULL DEFAULT now(),
      PRIMARY KEY (graph_version_id, experiment_group_id, edge_assertion_id),
      FOREIGN KEY (graph_version_id, experiment_group_id)
        REFERENCES scientific_graph_version_experiment_group_snapshots(graph_version_id, experiment_group_id),
      FOREIGN KEY (graph_version_id, edge_assertion_id)
        REFERENCES scientific_graph_version_edge_snapshots(graph_version_id, edge_assertion_id)
    );
    CREATE INDEX ix_graph_experiment_group_snapshot_paper
      ON scientific_graph_version_experiment_group_snapshots(graph_version_id, paper_id);

    CREATE TRIGGER trg_seal_graph_experiment_groups
      BEFORE INSERT OR UPDATE OR DELETE ON scientific_graph_version_experiment_group_snapshots
      FOR EACH ROW EXECUTE FUNCTION prevent_published_graph_snapshot_mutation();
    CREATE TRIGGER trg_seal_graph_experiment_group_assertions
      BEFORE INSERT OR UPDATE OR DELETE ON scientific_graph_version_experiment_group_assertion_snapshots
      FOR EACH ROW EXECUTE FUNCTION prevent_published_graph_snapshot_mutation();
    """)


def downgrade() -> None:
    op.execute("""
    DROP TRIGGER IF EXISTS trg_seal_graph_experiment_group_assertions ON scientific_graph_version_experiment_group_assertion_snapshots;
    DROP TRIGGER IF EXISTS trg_seal_graph_experiment_groups ON scientific_graph_version_experiment_group_snapshots;
    DROP TABLE IF EXISTS scientific_graph_version_experiment_group_assertion_snapshots;
    DROP TABLE IF EXISTS scientific_graph_version_experiment_group_snapshots;
    ALTER TABLE scientific_graph_version_edge_snapshots
      DROP COLUMN IF EXISTS snapshot_answer_eligible,
      DROP COLUMN IF EXISTS snapshot_discovery_eligible,
      DROP COLUMN IF EXISTS snapshot_polarity,
      DROP COLUMN IF EXISTS snapshot_dataset_role,
      DROP COLUMN IF EXISTS snapshot_relation_role,
      DROP COLUMN IF EXISTS snapshot_assertion_scope,
      DROP COLUMN IF EXISTS snapshot_asserted_by_paper_id;
    DROP TABLE IF EXISTS scientific_experiment_group_assertions;
    DROP TABLE IF EXISTS scientific_experiment_groups;
    DROP INDEX IF EXISTS ix_scientific_edge_discovery_eligible;
    ALTER TABLE scientific_edge_assertions
      DROP CONSTRAINT IF EXISTS ck_scientific_edge_discovery_scope,
      DROP CONSTRAINT IF EXISTS ck_scientific_edge_polarity,
      DROP CONSTRAINT IF EXISTS ck_scientific_edge_dataset_role,
      DROP CONSTRAINT IF EXISTS ck_scientific_edge_relation_role,
      DROP CONSTRAINT IF EXISTS ck_scientific_edge_assertion_scope,
      DROP COLUMN IF EXISTS answer_eligible,
      DROP COLUMN IF EXISTS discovery_eligible,
      DROP COLUMN IF EXISTS polarity,
      DROP COLUMN IF EXISTS dataset_role,
      DROP COLUMN IF EXISTS relation_role,
      DROP COLUMN IF EXISTS assertion_scope,
      DROP COLUMN IF EXISTS asserted_by_paper_id;
    ALTER TABLE scientific_papers
      DROP CONSTRAINT IF EXISTS ck_scientific_paper_evidence_quality,
      DROP CONSTRAINT IF EXISTS ck_scientific_paper_publication_status,
      DROP COLUMN IF EXISTS evidence_quality,
      DROP COLUMN IF EXISTS publication_status;
    """)
