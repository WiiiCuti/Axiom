"""add shared graph layer

Revision ID: 78e416d2b953
Revises: "6f3c29b5a041"
Create Date: 2026-12-01 00:13:00.000000
"""

from alembic import op

revision = "78e416d2b953"
down_revision = "6f3c29b5a041"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
    ALTER TABLE scientific_edge_evidence ADD CONSTRAINT uq_edge_evidence_content_chunk
      UNIQUE(edge_evidence_id, content_id, chunk_id);
    CREATE TABLE scientific_entity_promotions (
      entity_promotion_id text primary key, source_project_id text not null references ws_projects(project_id),
      source_entity_id text not null references scientific_entities(entity_id), shared_entity_id text not null references scientific_entities(entity_id),
      promotion_hash text not null, resolution_method text not null check(resolution_method in ('exact_shared','reviewer_merge','reviewer_create')),
      status text not null check(status in ('approved','rejected','revoked')), reviewed_by text not null references ws_actors(actor_id),
      review_snapshot_json jsonb not null, created_at timestamptz not null default now(), revoked_at timestamptz,
      unique(source_entity_id, shared_entity_id, promotion_hash)
    );
    CREATE UNIQUE INDEX uq_active_entity_promotion ON scientific_entity_promotions(source_entity_id) WHERE status='approved';
    CREATE TABLE scientific_edge_promotions (
      promotion_id text primary key, source_project_id text not null references ws_projects(project_id),
      source_edge_assertion_id text not null references scientific_edge_assertions(edge_assertion_id),
      shared_source_entity_id text not null references scientific_entities(entity_id), shared_target_entity_id text not null references scientific_entities(entity_id),
      relation_type text not null check(relation_type in ('USES','EVALUATES_ON','ADDRESSES','REPORTS_FINDING','HAS_LIMITATION','MEASURED_BY','SUPPORTS_TASK')),
      promotion_hash text not null, status text not null check(status in ('proposed','policy_review','reviewer_review','approved','rejected','revoked')),
      promotion_snapshot_json jsonb not null, policy_result_json jsonb not null default '{}'::jsonb,
      promotion_job_id text not null references research_workflow_jobs(job_id), requested_by text not null references ws_actors(actor_id),
      reviewed_by text references ws_actors(actor_id), requested_at timestamptz not null default now(), reviewed_at timestamptz, revoked_at timestamptz,
      unique(source_edge_assertion_id, promotion_hash)
    );
    CREATE UNIQUE INDEX uq_active_edge_promotion ON scientific_edge_promotions(source_edge_assertion_id)
      WHERE status in ('proposed','policy_review','reviewer_review','approved');
    CREATE TABLE scientific_edge_promotion_evidence (
      id text primary key, promotion_id text not null references scientific_edge_promotions(promotion_id),
      edge_evidence_id text not null, content_id text not null, chunk_id text not null,
      content_policy_id text not null, chunk_hash_snapshot text not null, quote_snapshot text not null,
      created_at timestamptz not null default now(), unique(promotion_id,edge_evidence_id),
      foreign key(edge_evidence_id,content_id,chunk_id) references scientific_edge_evidence(edge_evidence_id,content_id,chunk_id),
      foreign key(content_id,content_policy_id) references scientific_content_policies(content_id,content_policy_id)
    );
    CREATE TABLE shared_scientific_graph_versions (
      shared_graph_version_id text primary key, parent_shared_graph_version_id text references shared_scientific_graph_versions(shared_graph_version_id),
      version_number integer not null unique, graph_hash text, status text not null check(status in ('building','published','superseded','failed')),
      promotion_count integer not null default 0, queryable boolean not null default false,
      contains_revoked_promotion boolean not null default false, invalidated_at timestamptz, invalidation_reason text,
      created_by_job_id text not null references research_workflow_jobs(job_id), created_by text not null references ws_actors(actor_id),
      created_at timestamptz not null default now(), published_at timestamptz,
      check(status not in ('published','superseded') or (graph_hash is not null and published_at is not null)),
      check(not queryable or (status='published' and graph_hash is not null and not contains_revoked_promotion)),
      check(not contains_revoked_promotion or not queryable), check(invalidated_at is null or not queryable)
    );
    CREATE UNIQUE INDEX uq_published_shared_graph_hash ON shared_scientific_graph_versions(graph_hash) WHERE graph_hash is not null;
    CREATE TABLE shared_graph_version_promotions (
      shared_graph_version_id text not null references shared_scientific_graph_versions(shared_graph_version_id),
      promotion_id text not null references scientific_edge_promotions(promotion_id), primary key(shared_graph_version_id,promotion_id)
    );
    CREATE TABLE shared_graph_version_entity_snapshots (
      shared_graph_version_id text not null references shared_scientific_graph_versions(shared_graph_version_id),
      entity_id text not null references scientific_entities(entity_id), snapshot_entity_type text not null,
      snapshot_canonical_name text not null, snapshot_normalized_name text not null,
      snapshot_properties_json jsonb not null, snapshot_status text not null check(snapshot_status='active'),
      snapshot_at timestamptz not null default now(), primary key(shared_graph_version_id,entity_id)
    );
    CREATE TABLE shared_graph_version_edge_snapshots (
      shared_graph_version_id text not null references shared_scientific_graph_versions(shared_graph_version_id),
      promotion_id text not null references scientific_edge_promotions(promotion_id), snapshot_source_entity_id text not null,
      snapshot_relation_type text not null, snapshot_target_entity_id text not null, snapshot_promotion_hash text not null,
      snapshot_evidence_json jsonb not null, snapshot_at timestamptz not null default now(), primary key(shared_graph_version_id,promotion_id),
      foreign key(shared_graph_version_id,snapshot_source_entity_id) references shared_graph_version_entity_snapshots(shared_graph_version_id,entity_id),
      foreign key(shared_graph_version_id,snapshot_target_entity_id) references shared_graph_version_entity_snapshots(shared_graph_version_id,entity_id),
      check(snapshot_source_entity_id <> snapshot_target_entity_id)
    );
    CREATE TABLE shared_graph_version_revocation_events (
      event_id text primary key, shared_graph_version_id text not null references shared_scientific_graph_versions(shared_graph_version_id),
      promotion_id text not null references scientific_edge_promotions(promotion_id), revoked_by text not null references ws_actors(actor_id),
      revocation_reason text, new_version_id text references shared_scientific_graph_versions(shared_graph_version_id),
      created_at timestamptz not null default now()
    );
    CREATE FUNCTION prevent_published_shared_snapshot_mutation() RETURNS trigger LANGUAGE plpgsql AS $$
    DECLARE state text; version_id text;
    BEGIN
      version_id := CASE WHEN TG_OP='DELETE' THEN OLD.shared_graph_version_id ELSE NEW.shared_graph_version_id END;
      SELECT status INTO state FROM shared_scientific_graph_versions WHERE shared_graph_version_id=version_id;
      IF state IN ('published','superseded') THEN RAISE EXCEPTION 'published shared graph snapshot is immutable'; END IF;
      IF TG_OP='DELETE' THEN RETURN OLD; END IF; RETURN NEW;
    END; $$;
    CREATE TRIGGER trg_seal_shared_entities BEFORE INSERT OR UPDATE OR DELETE ON shared_graph_version_entity_snapshots
      FOR EACH ROW EXECUTE FUNCTION prevent_published_shared_snapshot_mutation();
    CREATE TRIGGER trg_seal_shared_edges BEFORE INSERT OR UPDATE OR DELETE ON shared_graph_version_edge_snapshots
      FOR EACH ROW EXECUTE FUNCTION prevent_published_shared_snapshot_mutation();
    CREATE TRIGGER trg_seal_shared_membership BEFORE INSERT OR UPDATE OR DELETE ON shared_graph_version_promotions
      FOR EACH ROW EXECUTE FUNCTION prevent_published_shared_snapshot_mutation();
    """)


def downgrade() -> None:
    op.execute("""
    DROP TRIGGER IF EXISTS trg_seal_shared_membership ON shared_graph_version_promotions;
    DROP TRIGGER IF EXISTS trg_seal_shared_edges ON shared_graph_version_edge_snapshots;
    DROP TRIGGER IF EXISTS trg_seal_shared_entities ON shared_graph_version_entity_snapshots;
    DROP FUNCTION IF EXISTS prevent_published_shared_snapshot_mutation();
    DROP TABLE IF EXISTS shared_graph_version_revocation_events; DROP TABLE IF EXISTS shared_graph_version_edge_snapshots;
    DROP TABLE IF EXISTS shared_graph_version_entity_snapshots; DROP TABLE IF EXISTS shared_graph_version_promotions;
    DROP TABLE IF EXISTS shared_scientific_graph_versions; DROP TABLE IF EXISTS scientific_edge_promotion_evidence;
    DROP TABLE IF EXISTS scientific_edge_promotions; DROP TABLE IF EXISTS scientific_entity_promotions;
    ALTER TABLE scientific_edge_evidence DROP CONSTRAINT IF EXISTS uq_edge_evidence_content_chunk;
    """)
