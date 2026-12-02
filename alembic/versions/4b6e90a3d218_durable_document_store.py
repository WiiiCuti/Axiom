"""add durable document store

Revision ID: 4b6e90a3d218
Revises: "2e4f71b9c830"
Create Date: 2026-12-01 00:10:00.000000
"""

from alembic import op

revision = "4b6e90a3d218"
down_revision = "2e4f71b9c830"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE research_workflow_jobs (
            job_id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL REFERENCES ws_projects(project_id),
            job_type TEXT NOT NULL CHECK (job_type IN (
                'corpus_import', 'corpus_curation', 'graph_build',
                'knowledge_promotion', 'discovery'
            )),
            dedupe_key TEXT NOT NULL,
            input_json JSONB NOT NULL,
            input_hash TEXT NOT NULL,
            status TEXT NOT NULL CHECK (status IN (
                'queued', 'running', 'hitl_waiting', 'resuming',
                'completed', 'failed', 'cancelled'
            )),
            checkpoint_thread_id TEXT NOT NULL UNIQUE,
            progress_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            result_resource_type TEXT,
            result_resource_id TEXT,
            requested_by TEXT NOT NULL REFERENCES ws_actors(actor_id),
            idempotency_key TEXT,
            lease_owner TEXT,
            lease_expires_at TIMESTAMPTZ,
            attempt INTEGER NOT NULL DEFAULT 0 CHECK (attempt >= 0),
            max_attempts INTEGER NOT NULL DEFAULT 2 CHECK (max_attempts > 0),
            error_code TEXT,
            error_detail TEXT,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            started_at TIMESTAMPTZ,
            completed_at TIMESTAMPTZ
        );

        CREATE UNIQUE INDEX uq_research_workflow_idempotency
            ON research_workflow_jobs(project_id, idempotency_key)
            WHERE idempotency_key IS NOT NULL;
        CREATE UNIQUE INDEX uq_research_active_workflow
            ON research_workflow_jobs(project_id, job_type, dedupe_key)
            WHERE status IN ('queued', 'running', 'hitl_waiting', 'resuming');

        CREATE TABLE scientific_papers (
            paper_id TEXT PRIMARY KEY,
            openalex_id TEXT UNIQUE,
            doi_normalized TEXT,
            title TEXT NOT NULL,
            title_normalized TEXT NOT NULL,
            abstract TEXT,
            abstract_hash TEXT,
            authors_json JSONB NOT NULL DEFAULT '[]'::jsonb,
            publication_year INTEGER,
            language TEXT,
            source_url TEXT NOT NULL,
            source_name TEXT NOT NULL,
            is_open_access BOOLEAN NOT NULL DEFAULT false,
            metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            metadata_hash TEXT NOT NULL,
            first_seen_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
        );
        CREATE UNIQUE INDEX uq_scientific_papers_doi
            ON scientific_papers(doi_normalized) WHERE doi_normalized IS NOT NULL;

        CREATE TABLE research_paper_project_annotations (
            paper_id TEXT NOT NULL REFERENCES scientific_papers(paper_id),
            project_id TEXT NOT NULL REFERENCES ws_projects(project_id),
            discovered_via TEXT NOT NULL CHECK (discovered_via IN (
                'openalex_search', 'shared_library', 'direct_import', 'bootstrap_import'
            )),
            first_seen_in_job TEXT REFERENCES research_workflow_jobs(job_id),
            private_notes_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            PRIMARY KEY (paper_id, project_id)
        );

        CREATE TABLE scientific_paper_contents (
            content_id TEXT PRIMARY KEY,
            paper_id TEXT NOT NULL REFERENCES scientific_papers(paper_id),
            origin_project_id TEXT REFERENCES ws_projects(project_id),
            content_scope TEXT NOT NULL CHECK (content_scope IN ('abstract', 'full_text')),
            source_url TEXT NOT NULL,
            source_type TEXT NOT NULL CHECK (source_type IN (
                'openalex_abstract', 'oa_pdf', 'oa_html', 'oa_xml', 'stored'
            )),
            normalized_text TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            license_metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            parser_name TEXT,
            parser_version TEXT,
            fetched_at TIMESTAMPTZ,
            created_by TEXT REFERENCES ws_actors(actor_id),
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            finalized_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            UNIQUE (paper_id, content_scope, content_hash),
            UNIQUE (paper_id, content_id)
        );

        CREATE TABLE scientific_content_policies (
            content_policy_id TEXT PRIMARY KEY,
            content_id TEXT NOT NULL REFERENCES scientific_paper_contents(content_id),
            parent_content_policy_id TEXT,
            owner_project_id TEXT REFERENCES ws_projects(project_id),
            knowledge_scope TEXT NOT NULL CHECK (knowledge_scope IN ('private', 'project', 'shared')),
            status TEXT NOT NULL CHECK (status IN ('active', 'revoked')),
            sharing_policy_hash TEXT NOT NULL,
            policy_snapshot_json JSONB NOT NULL,
            approved_for_reuse_at TIMESTAMPTZ,
            created_by TEXT NOT NULL REFERENCES ws_actors(actor_id),
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            revoked_at TIMESTAMPTZ,
            UNIQUE (content_id, content_policy_id),
            FOREIGN KEY (content_id, parent_content_policy_id)
                REFERENCES scientific_content_policies(content_id, content_policy_id),
            CHECK (parent_content_policy_id IS NULL OR parent_content_policy_id <> content_policy_id),
            CHECK (knowledge_scope = 'shared' OR owner_project_id IS NOT NULL),
            CHECK (knowledge_scope <> 'shared' OR approved_for_reuse_at IS NOT NULL),
            CHECK ((status = 'revoked') = (revoked_at IS NOT NULL))
        );
        CREATE UNIQUE INDEX uq_active_shared_content_policy
            ON scientific_content_policies(content_id)
            WHERE knowledge_scope = 'shared' AND status = 'active';
        CREATE UNIQUE INDEX uq_active_project_content_policy
            ON scientific_content_policies(content_id, owner_project_id, knowledge_scope)
            WHERE knowledge_scope IN ('private', 'project') AND status = 'active';

        CREATE TABLE scientific_content_access_grants (
            content_access_grant_id TEXT PRIMARY KEY,
            content_policy_id TEXT NOT NULL REFERENCES scientific_content_policies(content_policy_id),
            grantee_project_id TEXT REFERENCES ws_projects(project_id),
            grantee_actor_id TEXT REFERENCES ws_actors(actor_id),
            grant_type TEXT NOT NULL CHECK (grant_type IN ('read', 'reuse')),
            granted_by TEXT NOT NULL REFERENCES ws_actors(actor_id),
            policy_snapshot_json JSONB NOT NULL,
            granted_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            revoked_at TIMESTAMPTZ,
            CHECK ((grantee_project_id IS NULL) <> (grantee_actor_id IS NULL))
        );
        CREATE UNIQUE INDEX uq_active_project_content_access_grant
            ON scientific_content_access_grants(content_policy_id, grantee_project_id, grant_type)
            WHERE revoked_at IS NULL AND grantee_project_id IS NOT NULL;
        CREATE UNIQUE INDEX uq_active_actor_content_access_grant
            ON scientific_content_access_grants(content_policy_id, grantee_actor_id, grant_type)
            WHERE revoked_at IS NULL AND grantee_actor_id IS NOT NULL;

        CREATE TABLE scientific_paper_chunks (
            chunk_id TEXT PRIMARY KEY,
            content_id TEXT NOT NULL REFERENCES scientific_paper_contents(content_id),
            paper_id TEXT NOT NULL REFERENCES scientific_papers(paper_id),
            section_name TEXT,
            page_start INTEGER,
            page_end INTEGER,
            char_start INTEGER NOT NULL CHECK (char_start >= 0),
            char_end INTEGER NOT NULL CHECK (char_end > char_start),
            chunk_index INTEGER NOT NULL CHECK (chunk_index >= 0),
            chunk_text TEXT NOT NULL,
            chunk_hash TEXT NOT NULL,
            chunker_version TEXT NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            UNIQUE (content_id, chunk_index, chunker_version),
            UNIQUE (paper_id, content_id, chunk_id),
            UNIQUE (content_id, chunk_id),
            FOREIGN KEY (paper_id, content_id)
                REFERENCES scientific_paper_contents(paper_id, content_id)
        );

        CREATE FUNCTION prevent_finalized_scientific_content_mutation()
        RETURNS trigger LANGUAGE plpgsql AS $$
        BEGIN
            IF OLD.finalized_at IS NOT NULL AND (
                NEW.paper_id IS DISTINCT FROM OLD.paper_id OR
                NEW.content_scope IS DISTINCT FROM OLD.content_scope OR
                NEW.source_url IS DISTINCT FROM OLD.source_url OR
                NEW.source_type IS DISTINCT FROM OLD.source_type OR
                NEW.normalized_text IS DISTINCT FROM OLD.normalized_text OR
                NEW.content_hash IS DISTINCT FROM OLD.content_hash OR
                NEW.license_metadata_json IS DISTINCT FROM OLD.license_metadata_json OR
                NEW.parser_name IS DISTINCT FROM OLD.parser_name OR
                NEW.parser_version IS DISTINCT FROM OLD.parser_version OR
                NEW.fetched_at IS DISTINCT FROM OLD.fetched_at
            ) THEN
                RAISE EXCEPTION 'finalized scientific content is immutable';
            END IF;
            RETURN NEW;
        END;
        $$;

        CREATE TRIGGER trg_prevent_finalized_scientific_content_mutation
        BEFORE UPDATE ON scientific_paper_contents
        FOR EACH ROW EXECUTE FUNCTION prevent_finalized_scientific_content_mutation();
        """
    )


def downgrade() -> None:
    op.execute(
        """
        DROP TRIGGER IF EXISTS trg_prevent_finalized_scientific_content_mutation ON scientific_paper_contents;
        DROP FUNCTION IF EXISTS prevent_finalized_scientific_content_mutation();
        DROP TABLE IF EXISTS scientific_paper_chunks;
        DROP TABLE IF EXISTS scientific_content_access_grants;
        DROP TABLE IF EXISTS scientific_content_policies;
        DROP TABLE IF EXISTS scientific_paper_contents;
        DROP TABLE IF EXISTS research_paper_project_annotations;
        DROP TABLE IF EXISTS scientific_papers;
        DROP TABLE IF EXISTS research_workflow_jobs;
        """
    )
