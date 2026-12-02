"""add knowledge graph tables

Revision ID: 6f3c29b5a041
Revises: "5d1a84c7e629"
Create Date: 2026-12-01 00:12:00.000000
"""

from alembic import op

revision = "6f3c29b5a041"
down_revision = "5d1a84c7e629"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
    CREATE TABLE scientific_entities (
      entity_id text primary key, origin_project_id text references ws_projects(project_id),
      knowledge_scope text not null check (knowledge_scope in ('private','project','shared')),
      entity_type text not null check (entity_type in ('PAPER','MODEL','METHOD','DATASET','TASK','FINDING','LIMITATION','METRIC')),
      canonical_name text not null, normalized_name text not null, properties_json jsonb not null default '{}'::jsonb,
      status text not null check (status in ('active','merged','deprecated')),
      merged_into_entity_id text references scientific_entities(entity_id), created_at timestamptz not null default now(), updated_at timestamptz not null default now(),
      check (knowledge_scope = 'shared' or origin_project_id is not null),
      check (entity_type <> 'PAPER' or (knowledge_scope = 'shared' and origin_project_id is null))
    );
    CREATE UNIQUE INDEX uq_shared_scientific_entity_name ON scientific_entities(entity_type, normalized_name) WHERE status='active' and knowledge_scope='shared' and entity_type <> 'PAPER';
    CREATE UNIQUE INDEX uq_project_scientific_entity_name ON scientific_entities(origin_project_id, entity_type, normalized_name) WHERE status='active' and knowledge_scope in ('private','project') and entity_type <> 'PAPER';
    CREATE TABLE scientific_paper_entities (
      paper_id text primary key references scientific_papers(paper_id),
      entity_id text not null unique references scientific_entities(entity_id),
      created_at timestamptz not null default now()
    );
    CREATE TABLE scientific_entity_aliases (
      alias_id text primary key, entity_id text not null references scientific_entities(entity_id), alias text not null,
      normalized_alias text not null, resolution_method text not null check(resolution_method in ('exact','dictionary','embedding','llm','reviewer')),
      confidence double precision not null check(confidence between 0 and 1), created_at timestamptz not null default now(),
      unique(entity_id, normalized_alias)
    );
    CREATE TABLE scientific_graph_versions (
      graph_version_id text primary key, project_id text not null references ws_projects(project_id), corpus_version_id text not null references research_corpus_versions(corpus_version_id),
      parent_graph_version_id text references scientific_graph_versions(graph_version_id), version_number integer not null, graph_hash text,
      extraction_schema_version text not null, status text not null check (status in ('building','reviewing','published','superseded','failed')),
      entity_count integer not null default 0, edge_count integer not null default 0, queryable boolean not null default false,
      invalidated_at timestamptz, invalidation_reason text, created_by_job_id text not null references research_workflow_jobs(job_id), created_by text not null references ws_actors(actor_id), created_at timestamptz not null default now(), published_at timestamptz,
      unique(project_id, version_number), check(status not in ('published','superseded') or (graph_hash is not null and published_at is not null)),
      check(not queryable or (status='published' and graph_hash is not null and published_at is not null)), check(invalidated_at is null or not queryable)
    );
    CREATE UNIQUE INDEX uq_published_scientific_graph_hash ON scientific_graph_versions(project_id, graph_hash) WHERE graph_hash is not null;
    CREATE TABLE scientific_edge_assertions (
      edge_assertion_id text primary key, project_id text not null references ws_projects(project_id), source_entity_id text not null references scientific_entities(entity_id),
      relation_type text not null check (relation_type in ('USES','EVALUATES_ON','ADDRESSES','REPORTS_FINDING','HAS_LIMITATION','MEASURED_BY','SUPPORTS_TASK')),
      target_entity_id text not null references scientific_entities(entity_id), assertion_hash text not null, knowledge_scope text not null default 'project' check (knowledge_scope in ('private','project')),
      sharing_eligible boolean not null default false, confidence double precision not null check (confidence between 0 and 1), status text not null check(status in ('draft','evidence_validated','reviewer_approved','rejected','superseded')),
      extraction_run_id text not null references research_workflow_jobs(job_id), created_at timestamptz not null default now(), check(source_entity_id <> target_entity_id)
    );
    CREATE TABLE scientific_edge_evidence (
      edge_evidence_id text primary key, edge_assertion_id text not null references scientific_edge_assertions(edge_assertion_id), corpus_version_id text not null references research_corpus_versions(corpus_version_id), paper_id text not null references scientific_papers(paper_id), content_id text not null references scientific_paper_contents(content_id), chunk_id text not null,
      quote text not null, quote_char_start integer not null, quote_char_end integer not null, evidence_type text not null check(evidence_type in ('support','counterevidence','existing_work')), confidence double precision not null check(confidence between 0 and 1), exact_match_valid boolean not null default false, created_at timestamptz not null default now(),
      foreign key(corpus_version_id,paper_id,content_id) references research_corpus_papers(corpus_version_id,paper_id,content_id), foreign key(paper_id,content_id,chunk_id) references scientific_paper_chunks(paper_id,content_id,chunk_id)
    );
    CREATE TABLE scientific_graph_version_edges (
      graph_version_id text not null references scientific_graph_versions(graph_version_id),
      edge_assertion_id text not null references scientific_edge_assertions(edge_assertion_id),
      primary key(graph_version_id, edge_assertion_id)
    );
    CREATE TABLE scientific_graph_version_entity_snapshots (
      graph_version_id text not null references scientific_graph_versions(graph_version_id), entity_id text not null references scientific_entities(entity_id), snapshot_entity_type text not null, snapshot_canonical_name text not null, snapshot_normalized_name text not null, snapshot_properties_json jsonb not null, snapshot_knowledge_scope text not null, snapshot_status text not null check(snapshot_status='active'), snapshot_merged_into_id text, snapshot_at timestamptz not null default now(), primary key(graph_version_id,entity_id)
    );
    CREATE TABLE scientific_graph_version_edge_snapshots (
      graph_version_id text not null references scientific_graph_versions(graph_version_id), edge_assertion_id text not null references scientific_edge_assertions(edge_assertion_id), snapshot_source_entity_id text not null, snapshot_relation_type text not null, snapshot_target_entity_id text not null, snapshot_assertion_hash text not null, snapshot_status text not null check(snapshot_status in ('evidence_validated','reviewer_approved')), snapshot_confidence double precision not null, snapshot_knowledge_scope text not null, snapshot_evidence_json jsonb not null, snapshot_at timestamptz not null default now(), primary key(graph_version_id,edge_assertion_id), foreign key(graph_version_id,snapshot_source_entity_id) references scientific_graph_version_entity_snapshots(graph_version_id,entity_id), foreign key(graph_version_id,snapshot_target_entity_id) references scientific_graph_version_entity_snapshots(graph_version_id,entity_id), check(snapshot_source_entity_id <> snapshot_target_entity_id)
    );

    CREATE FUNCTION prevent_published_graph_snapshot_mutation()
    RETURNS trigger LANGUAGE plpgsql AS $$
    DECLARE sealed_status text;
    BEGIN
      SELECT status INTO sealed_status FROM scientific_graph_versions
      WHERE graph_version_id = CASE WHEN TG_OP='DELETE' THEN OLD.graph_version_id ELSE NEW.graph_version_id END;
      IF sealed_status IN ('published','superseded') THEN
        RAISE EXCEPTION 'published graph snapshot is immutable';
      END IF;
      IF TG_OP='DELETE' THEN RETURN OLD; END IF;
      RETURN NEW;
    END; $$;
    CREATE TRIGGER trg_seal_graph_entities BEFORE INSERT OR UPDATE OR DELETE ON scientific_graph_version_entity_snapshots
      FOR EACH ROW EXECUTE FUNCTION prevent_published_graph_snapshot_mutation();
    CREATE TRIGGER trg_seal_graph_edges BEFORE INSERT OR UPDATE OR DELETE ON scientific_graph_version_edge_snapshots
      FOR EACH ROW EXECUTE FUNCTION prevent_published_graph_snapshot_mutation();
    CREATE TRIGGER trg_seal_graph_membership BEFORE INSERT OR UPDATE OR DELETE ON scientific_graph_version_edges
      FOR EACH ROW EXECUTE FUNCTION prevent_published_graph_snapshot_mutation();

    CREATE FUNCTION prevent_published_graph_core_mutation()
    RETURNS trigger LANGUAGE plpgsql AS $$
    BEGIN
      IF OLD.status IN ('published','superseded') AND (
        NEW.project_id IS DISTINCT FROM OLD.project_id OR NEW.corpus_version_id IS DISTINCT FROM OLD.corpus_version_id OR
        NEW.graph_hash IS DISTINCT FROM OLD.graph_hash OR NEW.extraction_schema_version IS DISTINCT FROM OLD.extraction_schema_version OR
        NEW.entity_count IS DISTINCT FROM OLD.entity_count OR NEW.edge_count IS DISTINCT FROM OLD.edge_count OR
        NEW.published_at IS DISTINCT FROM OLD.published_at
      ) THEN RAISE EXCEPTION 'published graph core is immutable'; END IF;
      RETURN NEW;
    END; $$;
    CREATE TRIGGER trg_seal_graph_core BEFORE UPDATE ON scientific_graph_versions
      FOR EACH ROW EXECUTE FUNCTION prevent_published_graph_core_mutation();
    """)


def downgrade() -> None:
    op.execute(
        "DROP TRIGGER IF EXISTS trg_seal_graph_core ON scientific_graph_versions; DROP FUNCTION IF EXISTS prevent_published_graph_core_mutation(); DROP TRIGGER IF EXISTS trg_seal_graph_membership ON scientific_graph_version_edges; DROP TRIGGER IF EXISTS trg_seal_graph_edges ON scientific_graph_version_edge_snapshots; DROP TRIGGER IF EXISTS trg_seal_graph_entities ON scientific_graph_version_entity_snapshots; DROP FUNCTION IF EXISTS prevent_published_graph_snapshot_mutation(); DROP TABLE IF EXISTS scientific_graph_version_edge_snapshots; DROP TABLE IF EXISTS scientific_graph_version_entity_snapshots; DROP TABLE IF EXISTS scientific_graph_version_edges; DROP TABLE IF EXISTS scientific_edge_evidence; DROP TABLE IF EXISTS scientific_edge_assertions; DROP TABLE IF EXISTS scientific_graph_versions; DROP TABLE IF EXISTS scientific_entity_aliases; DROP TABLE IF EXISTS scientific_paper_entities; DROP TABLE IF EXISTS scientific_entities;"
    )
