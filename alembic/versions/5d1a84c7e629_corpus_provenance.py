"""add corpus provenance tables

Revision ID: 5d1a84c7e629
Revises: "4b6e90a3d218"
Create Date: 2026-12-01 00:11:00.000000
"""

from alembic import op

revision = "5d1a84c7e629"
down_revision = "4b6e90a3d218"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE research_protocol_versions (
            protocol_version_id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL REFERENCES ws_projects(project_id),
            parent_protocol_version_id TEXT REFERENCES research_protocol_versions(protocol_version_id),
            version_number INTEGER NOT NULL,
            research_question TEXT NOT NULL,
            search_queries_json JSONB NOT NULL,
            inclusion_criteria_json JSONB NOT NULL,
            exclusion_criteria_json JSONB NOT NULL,
            year_from INTEGER,
            year_to INTEGER,
            languages_json JSONB NOT NULL,
            source_names_json JSONB NOT NULL,
            review_mode TEXT NOT NULL CHECK (review_mode IN ('exploratory', 'systematic_assisted')),
            status TEXT NOT NULL CHECK (status IN ('draft', 'locked', 'superseded')),
            content_hash TEXT NOT NULL,
            created_by TEXT NOT NULL REFERENCES ws_actors(actor_id),
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            UNIQUE (project_id, version_number),
            UNIQUE (project_id, content_hash)
        );

        CREATE TABLE research_screening_decisions (
            screening_decision_id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL REFERENCES ws_projects(project_id),
            protocol_version_id TEXT NOT NULL REFERENCES research_protocol_versions(protocol_version_id),
            paper_id TEXT NOT NULL REFERENCES scientific_papers(paper_id),
            stage TEXT NOT NULL CHECK (stage IN ('title', 'abstract', 'full_text')),
            decision TEXT NOT NULL CHECK (decision IN ('include', 'exclude', 'maybe')),
            reason_codes_json JSONB NOT NULL DEFAULT '[]'::jsonb,
            criterion_results_json JSONB NOT NULL DEFAULT '[]'::jsonb,
            evidence_quote TEXT,
            decision_source TEXT NOT NULL CHECK (decision_source IN ('rule', 'llm', 'reviewer')),
            model_name TEXT,
            prompt_version TEXT,
            confidence DOUBLE PRECISION CHECK (confidence BETWEEN 0 AND 1),
            supersedes_decision_id TEXT,
            created_by TEXT NOT NULL REFERENCES ws_actors(actor_id),
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            UNIQUE (project_id, protocol_version_id, paper_id, stage, screening_decision_id),
            FOREIGN KEY (project_id, protocol_version_id, paper_id, stage, supersedes_decision_id)
                REFERENCES research_screening_decisions(project_id, protocol_version_id, paper_id, stage, screening_decision_id),
            CHECK (supersedes_decision_id IS NULL OR supersedes_decision_id <> screening_decision_id)
        );

        CREATE TABLE research_current_screening_decisions (
            project_id TEXT NOT NULL REFERENCES ws_projects(project_id),
            protocol_version_id TEXT NOT NULL REFERENCES research_protocol_versions(protocol_version_id),
            paper_id TEXT NOT NULL REFERENCES scientific_papers(paper_id),
            stage TEXT NOT NULL CHECK (stage IN ('title', 'abstract', 'full_text')),
            screening_decision_id TEXT NOT NULL UNIQUE,
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            PRIMARY KEY (project_id, protocol_version_id, paper_id, stage),
            FOREIGN KEY (project_id, protocol_version_id, paper_id, stage, screening_decision_id)
                REFERENCES research_screening_decisions(project_id, protocol_version_id, paper_id, stage, screening_decision_id)
        );

        CREATE TABLE research_corpus_versions (
            corpus_version_id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL REFERENCES ws_projects(project_id),
            protocol_version_id TEXT REFERENCES research_protocol_versions(protocol_version_id),
            source_report_version_id TEXT REFERENCES ws_report_versions(report_version_id),
            parent_corpus_version_id TEXT REFERENCES research_corpus_versions(corpus_version_id),
            version_number INTEGER NOT NULL,
            origin TEXT NOT NULL CHECK (origin IN ('curated', 'exploratory_import')),
            content_scope TEXT NOT NULL CHECK (content_scope IN ('abstract', 'mixed', 'full_text')),
            status TEXT NOT NULL CHECK (status IN ('building', 'ready', 'superseded', 'failed')),
            included_count INTEGER NOT NULL DEFAULT 0 CHECK (included_count >= 0),
            corpus_hash TEXT,
            flow_counts_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            queryable BOOLEAN NOT NULL DEFAULT false,
            invalidated_at TIMESTAMPTZ,
            invalidation_reason TEXT,
            created_by_job_id TEXT NOT NULL REFERENCES research_workflow_jobs(job_id),
            created_by TEXT NOT NULL REFERENCES ws_actors(actor_id),
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            UNIQUE (project_id, version_number),
            CHECK (status NOT IN ('ready', 'superseded') OR corpus_hash IS NOT NULL),
            CHECK (NOT queryable OR (status = 'ready' AND corpus_hash IS NOT NULL)),
            CHECK (invalidated_at IS NULL OR NOT queryable)
        );
        CREATE UNIQUE INDEX uq_ready_research_corpus_hash
            ON research_corpus_versions(project_id, corpus_hash) WHERE corpus_hash IS NOT NULL;

        CREATE TABLE research_corpus_papers (
            corpus_version_id TEXT NOT NULL REFERENCES research_corpus_versions(corpus_version_id),
            paper_id TEXT NOT NULL REFERENCES scientific_papers(paper_id),
            content_id TEXT NOT NULL,
            content_policy_id TEXT NOT NULL,
            screening_decision_id TEXT REFERENCES research_screening_decisions(screening_decision_id),
            review_status TEXT NOT NULL CHECK (review_status IN ('pending', 'valid', 'invalid')),
            content_scope TEXT NOT NULL CHECK (content_scope IN ('abstract', 'full_text')),
            content_hash TEXT NOT NULL,
            PRIMARY KEY (corpus_version_id, paper_id),
            UNIQUE (corpus_version_id, paper_id, content_id),
            FOREIGN KEY (paper_id, content_id) REFERENCES scientific_paper_contents(paper_id, content_id),
            FOREIGN KEY (content_id, content_policy_id)
                REFERENCES scientific_content_policies(content_id, content_policy_id)
        );

        CREATE TABLE research_search_runs (
            search_run_id TEXT PRIMARY KEY,
            corpus_curation_job_id TEXT NOT NULL REFERENCES research_workflow_jobs(job_id),
            protocol_version_id TEXT NOT NULL REFERENCES research_protocol_versions(protocol_version_id),
            source_name TEXT NOT NULL,
            query_text TEXT NOT NULL,
            query_hash TEXT NOT NULL,
            params_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            raw_result_count INTEGER NOT NULL DEFAULT 0 CHECK (raw_result_count >= 0),
            status TEXT NOT NULL CHECK (status IN ('running', 'completed', 'failed')),
            error_detail TEXT,
            started_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            completed_at TIMESTAMPTZ
        );

        CREATE TABLE research_search_run_results (
            search_result_id TEXT PRIMARY KEY,
            search_run_id TEXT NOT NULL REFERENCES research_search_runs(search_run_id),
            source_record_id TEXT NOT NULL,
            source_record_hash TEXT NOT NULL,
            raw_metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            rank_in_result INTEGER NOT NULL CHECK (rank_in_result >= 0),
            raw_score DOUBLE PRECISION,
            resolved_paper_id TEXT REFERENCES scientific_papers(paper_id),
            normalization_status TEXT NOT NULL CHECK (normalization_status IN ('pending', 'resolved', 'rejected', 'error')),
            dedup_action TEXT CHECK (dedup_action IN ('new', 'merged_existing', 'duplicate_skipped')),
            normalization_reason TEXT,
            UNIQUE (search_run_id, source_record_id),
            UNIQUE (search_run_id, rank_in_result),
            CHECK ((normalization_status = 'resolved' AND resolved_paper_id IS NOT NULL AND dedup_action IS NOT NULL)
                OR normalization_status <> 'resolved')
        );

        CREATE FUNCTION prevent_sealed_corpus_membership_mutation()
        RETURNS trigger LANGUAGE plpgsql AS $$
        DECLARE current_status TEXT;
        BEGIN
            SELECT status INTO current_status FROM research_corpus_versions
            WHERE corpus_version_id = COALESCE(NEW.corpus_version_id, OLD.corpus_version_id);
            IF current_status IN ('ready', 'superseded') THEN
                RAISE EXCEPTION 'sealed corpus membership is immutable';
            END IF;
            IF TG_OP = 'DELETE' THEN
                RETURN OLD;
            END IF;
            RETURN NEW;
        END;
        $$;
        CREATE TRIGGER trg_prevent_sealed_corpus_membership_mutation
        BEFORE INSERT OR UPDATE OR DELETE ON research_corpus_papers
        FOR EACH ROW EXECUTE FUNCTION prevent_sealed_corpus_membership_mutation();
        """
    )


def downgrade() -> None:
    op.execute(
        """
        DROP TRIGGER IF EXISTS trg_prevent_sealed_corpus_membership_mutation ON research_corpus_papers;
        DROP FUNCTION IF EXISTS prevent_sealed_corpus_membership_mutation();
        DROP TABLE IF EXISTS research_search_run_results;
        DROP TABLE IF EXISTS research_search_runs;
        DROP TABLE IF EXISTS research_corpus_papers;
        DROP TABLE IF EXISTS research_corpus_versions;
        DROP TABLE IF EXISTS research_current_screening_decisions;
        DROP TABLE IF EXISTS research_screening_decisions;
        DROP TABLE IF EXISTS research_protocol_versions;
        """
    )
