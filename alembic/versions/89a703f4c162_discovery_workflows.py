"""add discovery workflow schema

Revision ID: 89a703f4c162
Revises: "78e416d2b953"
Create Date: 2026-12-01 00:14:00.000000
"""

from alembic import op

revision = "89a703f4c162"
down_revision = "78e416d2b953"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
    CREATE TABLE scientific_discovery_runs (
      discovery_run_id text primary key, project_id text not null references ws_projects(project_id),
      graph_version_id text not null references scientific_graph_versions(graph_version_id),
      shared_graph_version_id text references shared_scientific_graph_versions(shared_graph_version_id),
      discovery_scope text not null check(discovery_scope in ('project_only','project_plus_shared')),
      strategy_version text not null, status text not null check(status in ('queued','running','completed','failed')),
      workflow_job_id text not null unique references research_workflow_jobs(job_id),
      created_by text not null references ws_actors(actor_id), created_at timestamptz not null default now(),
      completed_at timestamptz,
      check((discovery_scope='project_only' and shared_graph_version_id is null) or
            (discovery_scope='project_plus_shared' and shared_graph_version_id is not null))
    );
    CREATE TABLE scientific_candidates (
      candidate_id text primary key, discovery_run_id text not null references scientific_discovery_runs(discovery_run_id),
      project_id text not null references ws_projects(project_id),
      graph_version_id text not null references scientific_graph_versions(graph_version_id),
      shared_graph_version_id text references shared_scientific_graph_versions(shared_graph_version_id),
      candidate_type text not null check(candidate_type='MODEL_DATASET_TASK'), components_json jsonb not null,
      candidate_hash text not null, status text not null check(status in (
        'generated','validating_novelty','existing_work_found','validating_compatibility',
        'validating_counterevidence','validating_scientific_value','validating_feasibility',
        'validated_candidate','uncertain','rejected','reviewer_approved','reviewer_rejected','stale')),
      scores_json jsonb not null default '{}'::jsonb, scoped_statement text not null, uncertainty text not null,
      created_at timestamptz not null default now(), updated_at timestamptz not null default now(),
      unique(discovery_run_id,candidate_hash)
    );
    CREATE TABLE scientific_candidate_status_history (
      id text primary key, candidate_id text not null references scientific_candidates(candidate_id),
      from_status text not null, to_status text not null, transition_reason text,
      triggered_by_job text references research_workflow_jobs(job_id), changed_at timestamptz not null default now(),
      check(from_status in ('generated','validating_novelty','existing_work_found','validating_compatibility',
        'validating_counterevidence','validating_scientific_value','validating_feasibility','validated_candidate',
        'uncertain','rejected','reviewer_approved','reviewer_rejected','stale')),
      check(to_status in ('generated','validating_novelty','existing_work_found','validating_compatibility',
        'validating_counterevidence','validating_scientific_value','validating_feasibility','validated_candidate',
        'uncertain','rejected','reviewer_approved','reviewer_rejected','stale'))
    );
    CREATE TABLE scientific_validation_runs (
      validation_run_id text primary key, candidate_id text not null references scientific_candidates(candidate_id),
      validator_type text not null check(validator_type in ('novelty','compatibility','counterevidence','scientific_value','feasibility')),
      input_hash text not null, status text not null check(status in ('running','passed','failed','uncertain','error')),
      result_json jsonb not null default '{}'::jsonb, model_name text, prompt_version text,
      search_query_text text, search_source text, search_result_hash text,
      evidence_paper_ids jsonb not null default '[]'::jsonb,
      evidence_chunk_ids jsonb not null default '[]'::jsonb,
      evidence_hashes jsonb not null default '[]'::jsonb, input_context_hash text,
      started_at timestamptz not null default now(), completed_at timestamptz,
      unique(candidate_id,validator_type,input_hash)
    );

    CREATE FUNCTION prevent_screening_decision_mutation() RETURNS trigger LANGUAGE plpgsql AS $$
    BEGIN RAISE EXCEPTION 'screening decisions are append-only'; END; $$;
    CREATE TRIGGER trg_screening_decisions_append_only BEFORE UPDATE OR DELETE ON research_screening_decisions
      FOR EACH ROW EXECUTE FUNCTION prevent_screening_decision_mutation();

    CREATE FUNCTION prevent_locked_protocol_core_mutation() RETURNS trigger LANGUAGE plpgsql AS $$
    BEGIN
      IF OLD.status in ('locked','superseded') AND (
        NEW.project_id is distinct from OLD.project_id OR NEW.parent_protocol_version_id is distinct from OLD.parent_protocol_version_id OR
        NEW.version_number is distinct from OLD.version_number OR NEW.research_question is distinct from OLD.research_question OR
        NEW.search_queries_json is distinct from OLD.search_queries_json OR NEW.inclusion_criteria_json is distinct from OLD.inclusion_criteria_json OR
        NEW.exclusion_criteria_json is distinct from OLD.exclusion_criteria_json OR NEW.year_from is distinct from OLD.year_from OR
        NEW.year_to is distinct from OLD.year_to OR NEW.languages_json is distinct from OLD.languages_json OR
        NEW.source_names_json is distinct from OLD.source_names_json OR NEW.review_mode is distinct from OLD.review_mode OR
        NEW.content_hash is distinct from OLD.content_hash OR NEW.created_by is distinct from OLD.created_by
      ) THEN RAISE EXCEPTION 'locked protocol core is immutable'; END IF;
      RETURN NEW;
    END; $$;
    CREATE TRIGGER trg_seal_locked_protocol BEFORE UPDATE ON research_protocol_versions
      FOR EACH ROW EXECUTE FUNCTION prevent_locked_protocol_core_mutation();

    CREATE FUNCTION prevent_ready_corpus_core_mutation() RETURNS trigger LANGUAGE plpgsql AS $$
    BEGIN
      IF OLD.status in ('ready','superseded') AND (
        NEW.project_id is distinct from OLD.project_id OR NEW.protocol_version_id is distinct from OLD.protocol_version_id OR
        NEW.source_report_version_id is distinct from OLD.source_report_version_id OR NEW.parent_corpus_version_id is distinct from OLD.parent_corpus_version_id OR
        NEW.version_number is distinct from OLD.version_number OR NEW.origin is distinct from OLD.origin OR
        NEW.content_scope is distinct from OLD.content_scope OR NEW.included_count is distinct from OLD.included_count OR
        NEW.corpus_hash is distinct from OLD.corpus_hash OR NEW.flow_counts_json is distinct from OLD.flow_counts_json OR
        NEW.created_by_job_id is distinct from OLD.created_by_job_id OR NEW.created_by is distinct from OLD.created_by
      ) THEN RAISE EXCEPTION 'ready corpus core is immutable'; END IF;
      RETURN NEW;
    END; $$;
    CREATE TRIGGER trg_seal_ready_corpus_core BEFORE UPDATE ON research_corpus_versions
      FOR EACH ROW EXECUTE FUNCTION prevent_ready_corpus_core_mutation();

    CREATE FUNCTION prevent_published_shared_core_mutation() RETURNS trigger LANGUAGE plpgsql AS $$
    BEGIN
      IF OLD.status in ('published','superseded') AND (
        NEW.parent_shared_graph_version_id is distinct from OLD.parent_shared_graph_version_id OR
        NEW.version_number is distinct from OLD.version_number OR NEW.graph_hash is distinct from OLD.graph_hash OR
        NEW.promotion_count is distinct from OLD.promotion_count OR NEW.created_by_job_id is distinct from OLD.created_by_job_id OR
        NEW.created_by is distinct from OLD.created_by OR NEW.published_at is distinct from OLD.published_at
      ) THEN RAISE EXCEPTION 'published shared graph core is immutable'; END IF;
      RETURN NEW;
    END; $$;
    CREATE TRIGGER trg_seal_shared_core BEFORE UPDATE ON shared_scientific_graph_versions
      FOR EACH ROW EXECUTE FUNCTION prevent_published_shared_core_mutation();

    CREATE FUNCTION prevent_published_promotion_evidence_mutation() RETURNS trigger LANGUAGE plpgsql AS $$
    DECLARE target_promotion text;
    BEGIN
      target_promotion := CASE WHEN TG_OP='DELETE' THEN OLD.promotion_id ELSE NEW.promotion_id END;
      IF EXISTS (SELECT 1 FROM shared_graph_version_promotions m JOIN shared_scientific_graph_versions v
                 ON v.shared_graph_version_id=m.shared_graph_version_id
                 WHERE m.promotion_id=target_promotion AND v.status in ('published','superseded'))
      THEN RAISE EXCEPTION 'published promotion evidence is immutable'; END IF;
      IF TG_OP='DELETE' THEN RETURN OLD; END IF; RETURN NEW;
    END; $$;
    CREATE TRIGGER trg_seal_promotion_evidence BEFORE INSERT OR UPDATE OR DELETE ON scientific_edge_promotion_evidence
      FOR EACH ROW EXECUTE FUNCTION prevent_published_promotion_evidence_mutation();

    CREATE FUNCTION prevent_candidate_history_mutation() RETURNS trigger LANGUAGE plpgsql AS $$
    BEGIN RAISE EXCEPTION 'candidate status history is append-only'; END; $$;
    CREATE TRIGGER trg_candidate_history_append_only BEFORE UPDATE OR DELETE ON scientific_candidate_status_history
      FOR EACH ROW EXECUTE FUNCTION prevent_candidate_history_mutation();
    """)


def downgrade() -> None:
    op.execute("""
    DROP TRIGGER IF EXISTS trg_candidate_history_append_only ON scientific_candidate_status_history;
    DROP FUNCTION IF EXISTS prevent_candidate_history_mutation();
    DROP TRIGGER IF EXISTS trg_seal_promotion_evidence ON scientific_edge_promotion_evidence;
    DROP FUNCTION IF EXISTS prevent_published_promotion_evidence_mutation();
    DROP TRIGGER IF EXISTS trg_seal_shared_core ON shared_scientific_graph_versions;
    DROP FUNCTION IF EXISTS prevent_published_shared_core_mutation();
    DROP TRIGGER IF EXISTS trg_seal_ready_corpus_core ON research_corpus_versions;
    DROP FUNCTION IF EXISTS prevent_ready_corpus_core_mutation();
    DROP TRIGGER IF EXISTS trg_seal_locked_protocol ON research_protocol_versions;
    DROP FUNCTION IF EXISTS prevent_locked_protocol_core_mutation();
    DROP TRIGGER IF EXISTS trg_screening_decisions_append_only ON research_screening_decisions;
    DROP FUNCTION IF EXISTS prevent_screening_decision_mutation();
    DROP TABLE IF EXISTS scientific_validation_runs;
    DROP TABLE IF EXISTS scientific_candidate_status_history;
    DROP TABLE IF EXISTS scientific_candidates;
    DROP TABLE IF EXISTS scientific_discovery_runs;
    """)
