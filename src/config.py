from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Axiom"
    app_env: Literal["development", "production", "test"] = "development"
    app_port: int = Field(default=8000, ge=1, le=65535)
    app_host: str = "0.0.0.0"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    cors_origins: str = "http://localhost:3000"

    worker_mode: Literal["embedded", "external"] = "embedded"
    runtime_role: Literal["api", "worker"] = "api"
    worker_poll_seconds: float = Field(default=1.0, ge=0.1, le=60.0)
    worker_max_concurrent_jobs: int = Field(default=2, ge=1, le=20)

    redis_enabled: bool = False
    redis_url: str = "redis://localhost:6379/0"
    redis_job_stream: str = "axiom:jobs"
    redis_job_consumer_group: str = "axiom-workers"
    redis_stream_block_ms: int = Field(default=1000, ge=100, le=60_000)
    worker_lease_seconds: int = Field(default=45, ge=10, le=300)
    worker_heartbeat_seconds: int = Field(default=10, ge=1, le=60)
    redis_status_ttl_seconds: int = Field(default=30, ge=1, le=3600)
    ws_bootstrap_tokens: str = ""

    clerk_issuer: str = ""
    clerk_jwks_url: str = ""
    clerk_authorized_parties: str = "http://localhost:3000"
    clerk_webhook_signing_secret: str = ""
    # Comma-separated Clerk user IDs that retain server-side admin access even
    # when a custom JWT role claim is unavailable during local bootstrap.
    admin_actor_ids: str = ""

    llm_provider: Literal["openai", "google", "ollama", "opencode", "openrouter", "xkiro", "auto"] = "auto"
    llm_model: str = "gemini-2.5-flash"
    llm_api_key: str = ""

    openai_api_key: str = ""
    google_api_key: str = ""
    ollama_api_key: str = ""
    opencode_api_key: str = ""
    openrouter_api_key: str = ""
    xkiro_api_key: str = ""

    openai_api_keys: str = ""
    google_api_keys: str = ""
    ollama_api_keys: str = ""
    opencode_api_keys: str = ""
    openrouter_api_keys: str = ""
    xkiro_api_keys: str = ""

    openai_model: str = "gpt-4o"
    google_model: str = "gemini-2.5-flash"
    ollama_model: str = "gemma4:31b-cloud"
    opencode_model: str = "deepseek-v4-flash-free"
    openrouter_model: str = "openrouter/auto"
    xkiro_model: str = "qwen/qwen3.8-max"
    ollama_host: str = "https://ollama.com"
    opencode_host: str = "https://opencode.ai/zen/v1"
    openrouter_host: str = "https://openrouter.ai/api/v1"
    xkiro_host: str = "https://api.xkiro.com/v1"
    openrouter_site_url: str = ""
    openrouter_app_name: str = "Axiom"

    # Controls switching *providers*, never rotation between projects/keys of
    # the selected provider. Each configured key remains schedulable.
    llm_failover_enabled: bool = True
    llm_fallback_order: str = "google,opencode,ollama,openai,openrouter,xkiro"

    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    llm_batch_size: int = Field(default=8, ge=1, le=20)
    # Retries are executed by the key scheduler.  Keeping SDK retries at zero
    # guarantees a retry is leased to a different configured API key.
    llm_max_retries: int = Field(default=0, ge=0, le=10)
    llm_timeout: float = Field(default=60.0, ge=10.0, le=300.0)

    # LLM key scheduler. A key is leased for one provider request, selected by
    # the fewest attempts in the current window, and never reused in-flight.
    llm_scheduler_lease_ttl_seconds: int = Field(default=90, ge=30, le=300)
    llm_scheduler_window_seconds: int = Field(default=60, ge=10, le=3600)
    llm_cooldown_rate_limit_seconds: int = Field(default=60, ge=30, le=3600)
    llm_cooldown_timeout_seconds: int = Field(default=30, ge=5, le=300)
    llm_cooldown_connection_seconds: int = Field(default=10, ge=5, le=60)

    # JSON Mode and Markdown tiers stay disabled until their rollout gates
    # behavior is Native JSON Schema → Prompted JSON, exactly as today.
    structured_output_capability_ttl_seconds: int = Field(default=900, ge=30, le=86_400)
    structured_output_json_mode_enabled: bool = False
    structured_output_markdown_enabled: bool = False
    structured_output_max_repair_retries: int = Field(default=2, ge=0, le=3)
    structured_output_markdown_canary_schemas: str = "AssertionVerification"

    # Cost accounting. Format: "model:usd_per_1m_input:usd_per_1m_output" joined
    # by commas, e.g. "gemini-2.5-flash:0.30:2.50". Deliberately unset by
    # default: a price baked into the code silently goes stale, whereas a
    # missing one is reported loudly by BudgetGuard on every check.
    llm_price_table: str = ""

    # Spend ceilings for one autonomous run. All four apply; the dollar ones
    # need llm_price_table to be populated, the other two always hold.
    budget_daily_usd: float = Field(default=10.0, ge=0.0)
    budget_per_run_usd: float = Field(default=2.0, ge=0.0)
    budget_max_remedy_rounds: int = Field(default=3, ge=0, le=50)
    budget_max_angle_shifts: int = Field(default=2, ge=0, le=5)
    critic_no_progress_rounds: int = Field(default=2, ge=1, le=10)
    budget_max_wall_clock_seconds: int = Field(default=1800, ge=60, le=86_400)

    # Quality bar the critic enforces before a run may finish. The ten-paper
    # floor matches the threshold the pipeline already relies on in
    # assess_sources_node and in the potential_gap grounding rule.
    critic_min_papers: int = Field(default=10, ge=1, le=200)
    critic_min_valid_claims: int = Field(default=3, ge=1, le=100)
    critic_min_grounding_rate: float = Field(default=0.6, ge=0.0, le=1.0)
    critic_max_singleton_share: float = Field(default=0.5, ge=0.0, le=1.0)
    critic_min_year_span: int = Field(default=3, ge=0, le=50)
    critic_min_verified_gaps: int = Field(default=0, ge=0, le=20)

    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_base_url: str = "https://cloud.langfuse.com"
    langfuse_tracing_environment: str = "development"

    # LLM payload diagnostics. Even when enabled, only prompt/response lengths
    # and SHA-256 fingerprints are logged — never content, never credentials.
    log_llm_payloads: bool = False

    database_url: str = "postgresql://postgres:postgres@localhost:15432/axiom"
    product_database_url: str = ""
    # Fernet key used to encrypt Admin-managed provider credentials at rest.
    # Required outside tests before writing or consuming database API keys.
    api_key_encryption_key: str = ""
    api_key_rate_limit_cooldown_seconds: int = Field(default=300, ge=1, le=86_400)
    api_key_invalid_cooldown_seconds: int = Field(default=3600, ge=1, le=604_800)
    invitation_base_url: str = "http://localhost:3000/"

    resend_api_key: str = ""
    resend_from_email: str = ""
    resend_reply_to: str = ""
    resend_timeout_seconds: float = Field(default=10.0, ge=3.0, le=30.0)
    resend_min_interval_seconds: int = Field(default=60, ge=10, le=3600)

    academic_request_timeout: float = Field(default=20.0, ge=3.0, le=60.0)
    openalex_email: str = ""
    openalex_api_key: str = ""
    semantic_scholar_api_key: str = ""
    max_ranked_papers: int = Field(default=20, ge=5, le=50)
    full_text_download_timeout: float = Field(default=60.0, ge=10.0, le=180.0)
    full_text_max_download_bytes: int = Field(default=25_000_000, ge=1_000_000, le=100_000_000)

    # Phase E status: metadata-only web discovery is implemented but ships
    # dark. Enabling it adds Crossref metadata to counter-search only; it never
    # downloads PDF/HTML, ingests a corpus, or changes a candidate into a
    # refutation without the existing Phase B abstract adjudication.
    web_discovery_metadata_enabled: bool = False

    # Metadata-first literature retrieval (owner policy 2026-10-02). OFF keeps
    # the PDF-gated search. ON searches metadata/abstracts, verifies downloads
    # only for papers the relevance judge kept, and tags each kept paper with
    # evidence_basis ("full_text" | "abstract_only"); abstract-only papers are
    # never fetched downstream and may be direct only with a verbatim quote.
    literature_metadata_first: bool = False

    # Max papers per relevance-judge call. gemini-3.1-flash-lite drops IDs or
    # fails at >=15 papers per call (audit/screening_variants_20261003), so
    # larger selections are judged in chunks. Override per job with
    # literature_context.judge_batch_size.
    literature_judge_batch_size: int = 10

    # Derive provenance aliases (dataset name, source project/database names)
    # from the program dataset's public OpenML metadata and suggest them as
    # literature domain terms. User-supplied terms always win; fails soft.
    literature_derive_dataset_aliases: bool = False

    # Co-occurrence retrieval: in addition to the normal sub-queries, query
    # OpenAlex with ``title_and_abstract.search:<dataset>,title_and_abstract.search:<alias>``
    # for (first domain term, other domain term) pairs, capped at 3 pairs.
    # Metadata-only when literature_metadata_first is on. Results are merged,
    # deduplicated and tagged retrieval_strategy="cooccurrence".
    literature_cooccurrence_search: bool = False

    # Snowball / citation-graph expansion. Bounded to control cost; tune up
    # when benchmarked recall on your corpus justifies the extra provider calls.
    snowball_max_expansion_papers: int = Field(default=5, ge=0, le=50)

    qdrant_enabled: bool = False
    qdrant_url: str = "http://localhost:16333"
    qdrant_api_key: str = ""
    # Collection name changes when the embedding model changes — vectors from
    # different models are not comparable and must be stored separately.
    qdrant_collection: str = "axiom_papers_nemotron_1b_v1"
    # Gemini embedding (legacy fallback when openrouter_embedding_model is not set)
    gemini_embedding_model: str = "gemini-embedding-2"
    gemini_embedding_dimensions: int = Field(default=768, ge=128, le=3072)
    gemini_embedding_batch_size: int = Field(default=20, ge=1, le=100)
    gemini_embedding_chunk_chars: int = Field(default=6000, ge=500, le=24000)
    gemini_embedding_chunk_overlap_chars: int = Field(default=600, ge=0, le=6000)
    # OpenRouter embedding (takes precedence over Gemini when set)
    openrouter_embedding_model: str = ""  # e.g. "text-embedding-3-small"
    openrouter_embedding_dimensions: int = Field(default=4096, ge=128, le=16384)
    openrouter_embedding_batch_size: int = Field(default=20, ge=1, le=100)
    # NVIDIA embedding (takes precedence over OpenRouter and Gemini when set)
    nvidia_embedding_model: str = "nvidia/nemotron-3-embed-1b"
    nvidia_embedding_dimensions: int = Field(default=2048, ge=128, le=16384)
    nvidia_embedding_batch_size: int = Field(default=8, ge=1, le=50)
    nvidia_embedding_timeout: float = Field(default=90.0, ge=20.0, le=300.0)
    nvidia_host: str = "https://integrate.api.nvidia.com/v1"
    nvidia_api_key: str = ""
    nvidia_api_keys: str = ""
    qdrant_timeout: float = Field(default=20.0, ge=3.0, le=60.0)
    qdrant_embedding_candidate_limit: int = Field(default=30, ge=5, le=100)
    qdrant_fallback_enabled: bool = True
    qdrant_fallback_collection: str = "axiom_papers_fastembed"
    # Local directory used to cache downloaded PDFs before embedding
    paper_storage_dir: str = "/tmp/axiom-papers"

    # Provider-agnostic aliases for text chunking (same values, cleaner call sites)
    @property
    def embedding_chunk_chars(self) -> int:
        return self.gemini_embedding_chunk_chars

    @property
    def embedding_chunk_overlap_chars(self) -> int:
        return self.gemini_embedding_chunk_overlap_chars

    # Research-layer rollout is additive and disabled by default.  These flags
    # introduced and measured.
    research_graph_enabled: bool = False
    research_corpus_curation_enabled: bool = False
    research_vector_enabled: bool = False
    research_graphrag_enabled: bool = False
    research_shared_knowledge_enabled: bool = False
    research_discovery_enabled: bool = False
    research_experiment_assertions_enabled: bool = False
    research_experiments_enabled: bool = False
    research_programs_enabled: bool = False
    experiment_docker_image: str = "python:3.12-slim"
    research_qdrant_collection: str = "research_chunks_openrouter_nemotron_v1"
    research_shared_qdrant_collection: str = "shared_research_openrouter_nemotron_v1"
    research_embedding_schema_version: str = "research_embedding_v1"
    research_context_max_chars: int = Field(default=24_000, ge=2_000, le=100_000)
    research_graphrag_max_traversed_edges: int = Field(default=200, ge=1, le=2_000)
    research_graph_review_confidence_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    # Upper bound for GraphRAG LLM work. Runtime concurrency is capped by the
    # number of active endpoint keys, with one in-flight request per key.
    research_graph_llm_concurrency: int = Field(default=32, ge=1, le=32)
    # Providers GraphRAG batch work may use, e.g. "xkiro,google". Independent of
    # LLM_PROVIDER on purpose: a graph build issues one call per chunk and one
    # per relation, so it wants every key it can get, while interactive routes
    # stay pinned to a single provider. Empty keeps the LLM_PROVIDER route.
    research_graphrag_providers: str = ""
    # Embedding batches sent concurrently. Keep it modest: unlike the LLM pool
    # there is usually a single embedding key, so this only hides round-trip
    # latency rather than adding provider capacity.
    embedding_batch_concurrency: int = Field(default=4, ge=1, le=16)
    research_worker_enabled: bool = True
    research_worker_poll_seconds: float = Field(default=2.0, ge=0.2, le=60.0)
    research_workflow_lease_seconds: int = Field(default=900, ge=60, le=3600)


@lru_cache
def get_settings() -> Settings:
    return Settings()
