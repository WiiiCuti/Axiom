"""Gemini Embedding 2 backed Qdrant retrieval for literature-review papers.

PostgreSQL remains the source of truth for reports and embedding audit metadata.
Qdrant is a rebuildable index with two explicit tiers:
``candidate`` for title + abstract and ``accepted_fulltext`` for full-text chunks.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import NAMESPACE_URL, uuid5

import httpx

try:
    from qdrant_client import QdrantClient, models
except ImportError:  # pragma: no cover - dependency is required in production.
    QdrantClient = None
    models = None

from src.agents.state import Paper
from src.config import get_settings
from src.services.llm import LLMClientCandidate, LLMEndpoint, get_llm_lease_pool
from src.services.llm_scheduler import ErrorAction, candidate_key_id, classify_error
from src.services.repositories.model_configuration import get_model_configuration_repository

logger = logging.getLogger(__name__)


class VectorStoreError(RuntimeError):
    """Raised when Gemini embeddings or Qdrant indexing cannot be completed."""


class _EmbeddingHTTPError(RuntimeError):
    """Preserve an embedding response for the shared key-error policy."""

    def __init__(self, response: httpx.Response) -> None:
        self.response = response
        self.status_code = response.status_code
        super().__init__(f"Embedding API returned HTTP {response.status_code}")


@dataclass(frozen=True)
class EmbeddingRoute:
    provider: str
    model: str
    api_key: str = field(repr=False)
    key_id: str | None = None
    host: str | None = None


class EmbeddingClient:
    """Async embedding client supporting NVIDIA, Gemini, and OpenRouter as ENV-configured providers."""

    def __init__(self, client: httpx.AsyncClient | None = None) -> None:
        settings = get_settings()
        # NVIDIA embedding takes highest precedence when explicitly configured.
        if settings.nvidia_embedding_model:
            self._env_provider = "nvidia"
            self.model = settings.nvidia_embedding_model
            self.last_model = self.model
            self.dimensions = settings.nvidia_embedding_dimensions
            self.batch_size = settings.nvidia_embedding_batch_size
            self._nvidia_keys = self._configured_api_keys(settings.nvidia_api_key, settings.nvidia_api_keys, "")
            self._nvidia_host = settings.nvidia_host
            self._openrouter_keys: list[str] = []
            self._openrouter_host = settings.openrouter_host
            self.api_keys: list[str] = []
            # NVIDIA models are larger — use a dedicated, longer timeout
            self.embedding_timeout: float = settings.nvidia_embedding_timeout
        # OpenRouter embedding takes precedence over Gemini when explicitly configured.
        elif settings.openrouter_embedding_model:
            self._env_provider = "openrouter"
            self.model = settings.openrouter_embedding_model
            self.last_model = self.model
            self.dimensions = settings.openrouter_embedding_dimensions
            self.batch_size = settings.openrouter_embedding_batch_size
            self._openrouter_keys = self._configured_api_keys(
                settings.openrouter_api_key, settings.openrouter_api_keys, ""
            )
            self._openrouter_host = settings.openrouter_host
            self._nvidia_keys: list[str] = []
            self._nvidia_host = settings.nvidia_host
            self.api_keys: list[str] = []
            self.embedding_timeout = settings.qdrant_timeout
        else:
            self._env_provider = "google"
            self.model = settings.gemini_embedding_model
            self.last_model = self.model
            self.dimensions = settings.gemini_embedding_dimensions
            self.batch_size = settings.gemini_embedding_batch_size
            self.api_keys = self._configured_api_keys(
                settings.google_api_key, settings.google_api_keys, settings.llm_api_key
            )
            self._openrouter_keys: list[str] = []
            self._openrouter_host = settings.openrouter_host
            self._nvidia_keys: list[str] = []
            self._nvidia_host = settings.nvidia_host
            self.embedding_timeout = settings.qdrant_timeout
        self._managed_routes, self._has_managed_routes = (
            ([], False) if client is not None else self._database_routes(settings)
        )
        self.timeout = settings.qdrant_timeout
        self._client = client

    @staticmethod
    def _database_routes(settings: Any) -> tuple[list[EmbeddingRoute], bool]:
        try:
            repository = get_model_configuration_repository()
            routes = repository.active_routes("embedding")
            has_managed_routes = repository.has_active_routes("embedding")
        except Exception as exc:
            logger.warning("Admin embedding routing is unavailable; using environment configuration: %s", exc)
            return [], False
        hosts = {
            "openai": "https://api.openai.com/v1",
            "ollama": settings.ollama_host,
            "opencode": settings.opencode_host,
            "openrouter": settings.openrouter_host,
            "nvidia": settings.nvidia_host,
        }
        return [
            EmbeddingRoute(
                provider=route.provider,
                model=route.name,
                api_key=route.key_value,
                key_id=route.key_id,
                host=hosts.get(route.provider),
            )
            for route in routes
            if route.provider in {"google", "openai", "ollama", "opencode", "openrouter", "nvidia"}
        ], has_managed_routes

    def _routes(self) -> list[EmbeddingRoute]:
        # Build ENV fallback routes based on the active embedding provider.
        if self._env_provider == "nvidia":
            env_routes = [
                EmbeddingRoute(
                    provider="nvidia",
                    model=self.model,
                    api_key=key,
                    host=self._nvidia_host,
                )
                for key in self._nvidia_keys
            ]
        elif self._env_provider == "openrouter":
            env_routes = [
                EmbeddingRoute(
                    provider="openrouter",
                    model=self.model,
                    api_key=key,
                    host=self._openrouter_host,
                )
                for key in self._openrouter_keys
            ]
        else:
            env_routes = [EmbeddingRoute(provider="google", model=self.model, api_key=key) for key in self.api_keys]
        # Admin-managed routes take precedence. ENV routes remain a last-resort
        # recovery path when an admin model was misconfigured or all its keys are exhausted.
        routes = [*self._managed_routes, *env_routes]
        return list(dict.fromkeys(routes))

    @staticmethod
    def _configured_api_keys(primary: str, pool: str, fallback: str) -> list[str]:
        """Return a stable, duplicate-free key ring without exposing secrets."""

        keys = [primary.strip(), *(value.strip() for value in pool.split(",")), fallback.strip()]
        return list(dict.fromkeys(key for key in keys if key))

    async def embed(self, texts: Sequence[str], input_type: str = "passage") -> list[list[float]]:
        if not texts:
            return []
        if not self._routes():
            if self._has_managed_routes:
                raise VectorStoreError("All active Admin-managed embedding routes are temporarily cooling down")
            if self._env_provider == "nvidia":
                raise VectorStoreError("NVIDIA_API_KEYS is required for NVIDIA embeddings")
            if self._env_provider == "openrouter":
                raise VectorStoreError("OPENROUTER_API_KEYS is required for OpenRouter embeddings")
            raise VectorStoreError("GOOGLE_API_KEY or GOOGLE_API_KEYS is required for Gemini embeddings")

        batches = [texts[offset : offset + self.batch_size] for offset in range(0, len(texts), self.batch_size)]
        vectors: list[list[float]] = []
        try:
            # Indexing a corpus produces dozens of batches; overlapping them keeps the
            # provider's round-trip latency off the critical path. Ordering is preserved
            # because gather returns results in argument order.
            limiter = asyncio.Semaphore(get_settings().embedding_batch_concurrency)

            async def _embed_one(batch: Sequence[str]) -> list[list[float]]:
                async with limiter:
                    return await self._embed_batch(batch, input_type=input_type)

            for batch_vectors in await asyncio.gather(*(_embed_one(batch) for batch in batches)):
                vectors.extend(batch_vectors)
        except VectorStoreError:
            raise
        except httpx.HTTPStatusError as exc:
            raise VectorStoreError(f"Embedding API HTTP error {exc.response.status_code}: {exc}") from exc
        except (httpx.ConnectError, httpx.TimeoutException, httpx.NetworkError) as exc:
            raise VectorStoreError(f"Embedding API network/SSL error: {exc}") from exc
        except httpx.HTTPError as exc:
            raise VectorStoreError(f"Embedding API request failed: {exc}") from exc
        except (TypeError, ValueError) as exc:
            raise VectorStoreError("Embedding response was invalid") from exc
        except Exception as exc:
            raise VectorStoreError(f"Embedding unexpected error ({type(exc).__name__}): {exc}") from exc

        if len(vectors) != len(texts) or any(len(vector) != self.dimensions for vector in vectors):
            raise VectorStoreError("Embedding returned an unexpected count or dimensionality")
        return [[float(value) for value in vector] for vector in vectors]

    async def _embed_batch(self, texts: Sequence[str], input_type: str = "passage") -> list[list[float]]:
        """Send one embedding request under the same project lease as LLM calls.

        Gemini keys can serve both text generation and embeddings.  A separate
        embedding key ring would therefore race the LLM scheduler and exceed a
        project's shared quota.  Reusing its lease scheduler means this request
        counts as one project call too, and failures rotate only to an untried
        project.
        """

        routes = self._routes()
        candidates = [
            LLMClientCandidate(
                endpoint=LLMEndpoint(
                    provider=route.provider,
                    model=route.model,
                    api_key=route.api_key,
                    host=route.host,
                    key_id=route.key_id,
                ),
                client=None,
                native_schema_supported=False,
            )
            for route in routes
        ]
        pool = get_llm_lease_pool(candidates)
        candidates = list(pool.candidates)
        used_key_ids: set[str] = set()
        last_exc: Exception | None = None
        for attempt in range(1, len(candidates) + 1):
            candidate = None
            route = None
            try:
                async with pool.lease(excluded_key_ids=used_key_ids) as candidate:
                    used_key_ids.add(candidate_key_id(candidate))
                    endpoint = candidate.endpoint
                    route = EmbeddingRoute(
                        provider=endpoint.provider,
                        model=endpoint.model,
                        api_key=endpoint.api_key,
                        key_id=endpoint.key_id,
                        host=endpoint.host,
                    )
                    url, request, headers = self._request(route, texts, input_type=input_type)
                    response = await self._post(url, headers, request)
                    if response.is_error:
                        raise _EmbeddingHTTPError(response)
                    self.last_model = route.model
                    self._record_used(route)
                    payload = response.json()
                    if route.provider == "google":
                        return [item.get("values", []) for item in payload.get("embeddings", [])]
                    return [
                        item.get("embedding", [])
                        for item in sorted(payload.get("data", []), key=lambda item: item["index"])
                    ]
            except Exception as exc:
                last_exc = exc
                if candidate is None or route is None:
                    raise
                policy = classify_error(exc)
                if policy.action is not ErrorAction.NO_PENALTY:
                    self._record_error(route, exc)
                # A 400/404 is usually a route/model compatibility problem,
                # not an unhealthy credential, but another configured project
                # may still carry a compatible model.  Every other rotation is
                # limited to scheduler-recognised transport/provider errors.
                may_rotate = policy.action is not ErrorAction.NO_PENALTY or policy.status_code in {400, 404}
                if may_rotate and attempt < len(candidates):
                    logger.warning(
                        "Embedding request rotating project after attempt=%s key_id=%s provider=%s model=%s error=%s",
                        attempt,
                        candidate_key_id(candidate),
                        route.provider,
                        route.model,
                        type(exc).__name__,
                    )
                    continue
                logger.warning(
                    "Embedding request failed on final eligible project key_id=%s provider=%s model=%s error=%s",
                    candidate_key_id(candidate),
                    route.provider,
                    route.model,
                    type(exc).__name__,
                )
        if last_exc is not None:
            raise VectorStoreError(
                f"All {len(candidates)} configured embedding projects failed (last error: {last_exc})"
            ) from last_exc
        raise VectorStoreError(f"All {len(candidates)} configured embedding projects failed or exhausted their quota")

    def _request(
        self,
        route: EmbeddingRoute,
        texts: Sequence[str],
        input_type: str = "passage",
    ) -> tuple[str, dict[str, Any], dict[str, str]]:
        if route.provider == "google":
            return (
                f"https://generativelanguage.googleapis.com/v1beta/models/{route.model}:batchEmbedContents",
                {
                    "requests": [
                        {
                            "model": f"models/{route.model}",
                            "content": {"parts": [{"text": text}]},
                            "output_dimensionality": self.dimensions,
                        }
                        for text in texts
                    ]
                },
                {"x-goog-api-key": route.api_key},
            )
        if route.provider == "nvidia":
            # NVIDIA uses OpenAI-compatible format.
            # input_type must be "query" for search queries, "passage" for indexed documents.
            base_url = (route.host or "https://integrate.api.nvidia.com/v1").rstrip("/")
            if base_url.endswith("/embeddings"):
                base_url = base_url.rsplit("/embeddings", 1)[0]
            if not base_url.endswith("/v1"):
                base_url = f"{base_url}/v1"
            return (
                f"{base_url}/embeddings",
                {"model": route.model, "input": list(texts), "input_type": input_type},
                {"Authorization": f"Bearer {route.api_key}"},
            )
        base_url = (route.host or "").rstrip("/")
        if not base_url.endswith("/v1"):
            base_url = f"{base_url}/v1"
        return (
            f"{base_url}/embeddings",
            {"model": route.model, "input": list(texts), "dimensions": self.dimensions},
            {"Authorization": f"Bearer {route.api_key}"},
        )

    @staticmethod
    def _record_used(route: EmbeddingRoute) -> None:
        if not route.key_id:
            return
        try:
            get_model_configuration_repository().mark_used(route.key_id)
        except Exception as exc:  # pragma: no cover - audit failure must not break embedding
            logger.warning("Could not update embedding key usage metadata: %s", exc)

    @staticmethod
    def _record_error(route: EmbeddingRoute, error: Exception) -> None:
        if not route.key_id:
            return
        policy = classify_error(error)
        settings = get_settings()
        if policy.action is ErrorAction.RATE_LIMIT:
            cooldown_seconds = max(settings.llm_cooldown_rate_limit_seconds, policy.retry_after_seconds or 0)
        elif policy.action is ErrorAction.MEDIUM_COOLDOWN:
            cooldown_seconds = settings.llm_cooldown_timeout_seconds
        elif policy.action is ErrorAction.SHORT_COOLDOWN:
            cooldown_seconds = settings.llm_cooldown_connection_seconds
        elif policy.action is ErrorAction.PROGRESSIVE_COOLDOWN:
            cooldown_seconds = 5
        else:
            cooldown_seconds = settings.api_key_invalid_cooldown_seconds
        try:
            get_model_configuration_repository().mark_error(
                route.key_id,
                policy.status_code,
                cooldown_seconds=int(cooldown_seconds),
            )
        except Exception as exc:  # pragma: no cover - audit failure must not break embedding
            logger.warning("Could not update embedding key error metadata: %s", exc)

    async def _post(self, url: str, headers: dict[str, str], request: dict[str, Any]) -> httpx.Response:
        if self._client is not None:
            return await self._client.post(url, headers=headers, json=request)
        # Use the provider-specific embedding timeout (nvidia gets a longer one)
        async with httpx.AsyncClient(timeout=self.embedding_timeout) as client:
            return await client.post(url, headers=headers, json=request)


_local_embedder_cache: dict[str, Any] = {}


class LocalEmbeddingClient:
    """Fallback embedding client using local FastEmbed."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", dimensions: int = 384) -> None:
        try:
            from fastembed import TextEmbedding
        except ImportError:
            raise VectorStoreError("fastembed is not installed. Install with qdrant-client[fastembed]")

        self.model = model_name
        self.dimensions = dimensions
        self.last_model = model_name
        if model_name not in _local_embedder_cache:
            for attempt in range(3):
                try:
                    _local_embedder_cache[model_name] = TextEmbedding(model_name)
                    break
                except Exception:
                    if attempt == 2:
                        raise
                    import time

                    time.sleep(1.0)
        self._embedder = _local_embedder_cache[model_name]

    async def embed(self, texts: Sequence[str], input_type: str = "passage") -> list[list[float]]:
        if not texts:
            return []
        # fastembed runs synchronously, so we offload it to a thread
        # input_type is accepted for interface compatibility but ignored (fastembed handles it internally)
        vectors = await asyncio.to_thread(lambda: list(self._embedder.embed(list(texts))))
        return [v.tolist() for v in vectors]


class QdrantVectorStore:
    """Store candidate abstracts and accepted-paper chunks in one job-scoped index."""

    def __init__(
        self,
        client: Any | None = None,
        embedder: EmbeddingClient | None = None,
        *,
        backend: Literal["primary", "fallback"] = "primary",
    ) -> None:
        settings = get_settings()
        self.backend = backend
        if backend == "fallback":
            self.collection = getattr(settings, "qdrant_fallback_collection", settings.qdrant_collection)
            active_embedder = embedder or LocalEmbeddingClient()
        else:
            self.collection = settings.qdrant_collection
            # Read model metadata from the active embedder so the same config path
            # applies regardless of which provider (Gemini, OpenRouter, …) is active.
            active_embedder = embedder or EmbeddingClient()

        # An injected embedder only has to expose ``embed``; model metadata is
        # provenance for the payload, so read it defensively the same way the
        # per-call refresh below already does.
        self.embedding_model = getattr(active_embedder, "model", "unknown")
        self.embedding_dimensions = getattr(active_embedder, "dimensions", 0)
        self.chunk_size = settings.embedding_chunk_chars
        self.chunk_overlap = settings.embedding_chunk_overlap_chars
        self.timeout = settings.qdrant_timeout
        self.embedder = active_embedder
        if client is not None:
            self.client = client
            return
        if QdrantClient is None or models is None:
            raise VectorStoreError("qdrant-client is not installed")
        self.client = QdrantClient(
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key or None,
            timeout=self.timeout,
        )

    async def index_and_rank(self, papers: list[Paper], query: str, job_id: str, limit: int) -> list[Paper]:
        """Index title + abstract only for candidate papers, then rank candidates."""

        if not papers:
            return []
        await self.index_candidate_papers(papers, job_id, replace_existing=True)
        return await self.query_candidate_papers(query, job_id, limit)

    async def index_candidate_papers(self, papers: list[Paper], job_id: str, replace_existing: bool = True) -> int:
        """Create one title + abstract embedding per not-yet-accepted paper."""

        from src.services.observability import log_external, log_trace

        if not papers:
            return 0
        started = time.monotonic()
        texts = [self._document_text(paper["title"], self._paper_text(paper)) for paper in papers]
        log_trace(
            "vector_index",
            "embedding_started",
            job_id=job_id,
            paper_count=len(papers),
            embedding_backend=self.backend,
            embedding_model=self.embedding_model,
        )
        try:
            vectors = await self.embedder.embed(texts)
        except Exception as exc:
            log_trace(
                "vector_index",
                "embedding_failed",
                status="error",
                latency_ms=(time.monotonic() - started) * 1000,
                job_id=job_id,
                paper_count=len(papers),
                embedding_backend=self.backend,
                embedding_model=self.embedding_model,
                error_type=type(exc).__name__,
                level=logging.WARNING,
            )
            raise
        log_trace(
            "vector_index",
            "embedding_completed",
            latency_ms=(time.monotonic() - started) * 1000,
            job_id=job_id,
            paper_count=len(papers),
            embedding_backend=self.backend,
            embedding_model=getattr(self.embedder, "last_model", self.embedding_model),
        )
        self.embedding_model = getattr(self.embedder, "last_model", self.embedding_model)
        payloads = [
            self._candidate_payload(paper, job_id, indexed_text)
            for paper, indexed_text in zip(papers, texts, strict=True)
        ]
        ids = [self._point_id(job_id, paper["paper_id"], "candidate", 0) for paper in papers]
        try:
            await asyncio.to_thread(
                self._replace_and_upload,
                vectors,
                payloads,
                ids,
                job_id,
                "candidate",
                None,
                replace_existing,
            )
        except VectorStoreError as exc:
            log_external(
                "qdrant",
                "index_candidates",
                status="error",
                latency_ms=(time.monotonic() - started) * 1000,
                job_id=job_id,
                points=len(papers),
                error=str(exc)[:200],
                level=logging.WARNING,
            )
            raise
        except Exception as exc:
            log_external(
                "qdrant",
                "index_candidates",
                status="error",
                latency_ms=(time.monotonic() - started) * 1000,
                job_id=job_id,
                points=len(papers),
                error_type=type(exc).__name__,
                level=logging.WARNING,
            )
            raise VectorStoreError(f"Qdrant upload failed for candidate papers: {exc}") from exc
        log_external(
            "qdrant",
            "index_candidates",
            status="ok",
            latency_ms=(time.monotonic() - started) * 1000,
            job_id=job_id,
            points=len(papers),
        )
        return len(papers)

    async def index_selected_papers(
        self, papers: list[Paper], job_id: str, replace_existing: bool = True, **kwargs: Any
    ) -> int:
        """Compatibility alias: selected papers without full-text stay candidates."""

        return await self.index_candidate_papers(papers, job_id, replace_existing)

    async def index_accepted_paper(self, paper: Paper, full_text: str, job_id: str) -> int:
        """Replace one accepted paper's full-text chunks, preserving candidate points."""

        chunks = self.chunk_full_text(full_text, self.chunk_size, self.chunk_overlap)
        if not chunks:
            raise VectorStoreError("Accepted paper full_text is empty after normalization")
        texts = [self._document_text(paper["title"], chunk) for chunk in chunks]
        vectors = await self.embedder.embed(texts)
        self.embedding_model = getattr(self.embedder, "last_model", self.embedding_model)
        payloads = [
            self._accepted_payload(paper, job_id, chunk, indexed_text, index, len(chunks))
            for index, (chunk, indexed_text) in enumerate(zip(chunks, texts, strict=True))
        ]
        ids = [self._point_id(job_id, paper["paper_id"], "accepted_fulltext", index) for index in range(len(chunks))]
        try:
            await asyncio.to_thread(
                self._replace_and_upload,
                vectors,
                payloads,
                ids,
                job_id,
                "accepted_fulltext",
                paper["paper_id"],
                True,
            )
        except VectorStoreError:
            raise
        except Exception as exc:
            raise VectorStoreError(f"Qdrant upload failed for accepted paper {paper['paper_id']}: {exc}") from exc
        return len(chunks)

    async def query_candidate_papers(self, query: str, job_id: str, limit: int) -> list[Paper]:
        return await self._query_papers(query, job_id, limit, "candidate")

    async def query_selected_papers(self, query: str, job_id: str, limit: int) -> list[Paper]:
        """Prefer accepted chunks, with candidate retrieval for legacy callers."""

        accepted = await self._query_papers(query, job_id, limit, "accepted_fulltext")
        return accepted or await self._query_papers(query, job_id, limit, "candidate")

    async def _query_papers(self, query: str, job_id: str, limit: int, tier: str) -> list[Paper]:
        from src.services.observability import log_external

        started = time.monotonic()
        query_vector = (await self.embedder.embed([self._query_text(query)], input_type="query"))[0]
        try:
            papers = await asyncio.to_thread(self._query_papers_sync, query_vector, job_id, limit, tier)
        except Exception as exc:
            log_external(
                "qdrant",
                "query",
                status="error",
                latency_ms=(time.monotonic() - started) * 1000,
                job_id=job_id,
                tier=tier,
                error_type=type(exc).__name__,
                level=logging.WARNING,
            )
            if isinstance(exc, VectorStoreError):
                raise
            raise VectorStoreError(f"Qdrant semantic retrieval failed: {exc}") from exc
        log_external(
            "qdrant",
            "query",
            status="ok",
            latency_ms=(time.monotonic() - started) * 1000,
            job_id=job_id,
            tier=tier,
            results=len(papers),
        )
        return papers

    def _replace_and_upload(
        self,
        vectors: list[list[float]],
        payloads: list[dict[str, Any]],
        ids: list[str],
        job_id: str,
        tier: str,
        paper_id: str | None,
        replace_existing: bool,
    ) -> None:
        if models is None:
            raise VectorStoreError("qdrant-client is not installed")
        self._ensure_collection()
        if replace_existing:
            self.client.delete(
                collection_name=self.collection,
                points_selector=self._filter(job_id, tier, paper_id),
                wait=True,
            )
        self.client.upload_collection(
            collection_name=self.collection,
            vectors=vectors,
            payload=payloads,
            ids=ids,
            wait=True,
        )

    def _query_papers_sync(self, query_vector: list[float], job_id: str, limit: int, tier: str) -> list[Paper]:
        if models is None:
            raise VectorStoreError("qdrant-client is not installed")
        if not self.client.collection_exists(self.collection):
            return []
        response = self.client.query_points(
            collection_name=self.collection,
            query=query_vector,
            query_filter=self._filter(job_id, tier),
            # Multiple top chunks may belong to one paper. Fetch a bounded
            # surplus so deduplication can still return up to ``limit`` papers.
            limit=limit * 8,
            with_payload=True,
            with_vectors=False,
            timeout=int(self.timeout),
        )
        ranked: list[Paper] = []
        seen_paper_ids: set[str] = set()
        for point in response.points:
            payload = point.payload or {}
            paper = self._paper_from_payload(payload)
            if paper is None or paper["paper_id"] in seen_paper_ids:
                continue
            seen_paper_ids.add(paper["paper_id"])
            ranked.append({**paper, "relevance_score": round(float(point.score), 4), "rank": len(ranked) + 1})
            if len(ranked) == limit:
                break
        return ranked

    async def retrieve_claim_evidence(
        self,
        claim_text: str,
        job_id: str,
        paper_ids: list[str] | None = None,
        limit: int = 8,
    ) -> list[dict[str, Any]]:
        """Execute retrieve claim evidence."""
        try:
            query_vector = (await self.embedder.embed([claim_text]))[0]
            return await asyncio.to_thread(self._retrieve_claim_evidence_sync, query_vector, job_id, paper_ids, limit)
        except Exception as exc:
            raise VectorStoreError(f"Qdrant claim-evidence retrieval failed: {exc}") from exc

    def _retrieve_claim_evidence_sync(
        self,
        query_vector: list[float],
        job_id: str,
        paper_ids: list[str] | None,
        limit: int,
    ) -> list[dict[str, Any]]:
        if models is None or not self.client.collection_exists(self.collection):
            return []
        response = self.client.query_points(
            collection_name=self.collection,
            query=query_vector,
            query_filter=models.Filter(
                must=[models.FieldCondition(key="job_id", match=models.MatchValue(value=job_id))]
            ),
            limit=max(limit * 3, limit),
            with_payload=True,
            with_vectors=False,
            timeout=int(self.timeout),
        )
        allowed = set(paper_ids or [])
        results: list[dict[str, Any]] = []
        for point in response.points:
            payload = point.payload or {}
            paper_id = str(payload.get("paper_id", "")).strip()
            chunk = str(payload.get("chunk", "")).strip()
            if not paper_id or not chunk or (allowed and paper_id not in allowed):
                continue
            chunk_index = int(payload.get("chunk_index") or 0)
            results.append(
                {
                    "paper_id": paper_id,
                    "quote": chunk,
                    "section": "full_text" if payload.get("has_full_text") else "abstract",
                    "source_level": "full_text" if payload.get("has_full_text") else "abstract",
                    "document_id": f"{paper_id}:chunk:{chunk_index}",
                    "start_char": 0,
                    "end_char": len(chunk),
                    "retrieval_score": round(float(point.score), 4),
                }
            )
            if len(results) >= limit:
                break
        return results

    async def delete_job_vectors(self, job_id: str) -> None:
        """Execute delete job vectors."""
        try:
            await asyncio.to_thread(self._delete_job_vectors_sync, job_id)
        except Exception as exc:
            raise VectorStoreError(f"Qdrant cleanup failed: {exc}") from exc

    def _delete_job_vectors_sync(self, job_id: str) -> None:
        if models is None or not self.client.collection_exists(self.collection):
            return
        self.client.delete(
            collection_name=self.collection,
            points_selector=models.Filter(
                must=[models.FieldCondition(key="job_id", match=models.MatchValue(value=job_id))]
            ),
            wait=True,
        )

    def _ensure_collection(self) -> None:
        """Create collection if it doesn't exist; recreate it if dimensions have changed."""
        if self.client.collection_exists(self.collection):
            try:
                info = self.client.get_collection(self.collection)
                stored_dims: int | None = None
                # Qdrant client version differences: try different attribute paths
                params = getattr(info, "config", None)
                if params is not None:
                    vp = getattr(getattr(params, "params", None), "vectors", None)
                    if vp is not None:
                        stored_dims = getattr(vp, "size", None)
                if stored_dims is not None and stored_dims != self.embedding_dimensions:
                    logger.warning(
                        "Collection '%s' has %d dims but embedder expects %d — deleting and recreating.",
                        self.collection,
                        stored_dims,
                        self.embedding_dimensions,
                    )
                    self.client.delete_collection(self.collection)
                    # fall through to create_collection below
                else:
                    return
            except Exception as exc:
                logger.warning(
                    "Could not inspect collection '%s': %s — will attempt to use as-is.", self.collection, exc
                )
                return
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config=models.VectorParams(size=self.embedding_dimensions, distance=models.Distance.COSINE),
        )

    def _filter(self, job_id: str, tier: str, paper_id: str | None = None) -> Any:
        must = [
            models.FieldCondition(key="job_id", match=models.MatchValue(value=job_id)),
            models.FieldCondition(key="embedding_tier", match=models.MatchValue(value=tier)),
        ]
        if paper_id:
            must.append(models.FieldCondition(key="paper_id", match=models.MatchValue(value=paper_id)))
        return models.Filter(must=must)

    @staticmethod
    def chunk_full_text(text: str, chunk_size: int, overlap: int) -> list[str]:
        normalized = " ".join(text.split())
        if not normalized:
            return []
        chunks: list[str] = []
        start = 0
        while start < len(normalized):
            end = min(start + chunk_size, len(normalized))
            if end < len(normalized) and not normalized[end].isspace():
                boundary = max(normalized.rfind(". ", start, end), normalized.rfind(" ", start, end))
                if boundary > start:
                    end = boundary + 1
            chunks.append(normalized[start:end].strip())
            if end >= len(normalized):
                break
            overlap_start = max(end - overlap, start + 1)
            word_boundary = normalized.rfind(" ", start, overlap_start)
            start = word_boundary + 1 if word_boundary > start else overlap_start
        return chunks

    @staticmethod
    def _point_id(job_id: str, paper_id: str, tier: str, chunk_index: int) -> str:
        return str(uuid5(NAMESPACE_URL, f"axiom:{job_id}:{paper_id}:{tier}:{chunk_index}"))

    @staticmethod
    def _paper_text(paper: Paper) -> str:
        title = " ".join(paper["title"].split())
        abstract = " ".join(paper["abstract"].split())
        return f"Title: {title}\n\nAbstract: {abstract}".strip()

    @staticmethod
    def _document_text(title: str, text: str) -> str:
        return f"title: {' '.join(title.split()) or 'none'} | text: {text}"

    @staticmethod
    def _query_text(query: str) -> str:
        return f"task: search result | query: {' '.join(query.split())}"

    def _candidate_payload(self, paper: Paper, job_id: str, indexed_text: str) -> dict[str, Any]:
        return self._payload(paper, job_id, indexed_text, "candidate", "title_abstract", 0, 1)

    def _accepted_payload(
        self,
        paper: Paper,
        job_id: str,
        chunk: str,
        indexed_text: str,
        chunk_index: int,
        chunk_count: int,
    ) -> dict[str, Any]:
        payload = self._payload(paper, job_id, indexed_text, "accepted_fulltext", "full_text", chunk_index, chunk_count)
        payload["chunk_text"] = chunk
        payload["chunk_sha256"] = hashlib.sha256(chunk.encode("utf-8")).hexdigest()
        return payload

    def _payload(
        self,
        paper: Paper,
        job_id: str,
        indexed_text: str,
        tier: str,
        content_scope: str,
        chunk_index: int,
        chunk_count: int,
    ) -> dict[str, Any]:
        return {
            "job_id": job_id,
            "paper_id": paper["paper_id"],
            "title": paper["title"],
            "abstract": paper["abstract"],
            "indexed_text": indexed_text,
            "embedding_tier": tier,
            "content_scope": content_scope,
            "embedding_model": self.embedding_model,
            "embedding_dimensions": self.embedding_dimensions,
            "chunk_index": chunk_index,
            "chunk_count": chunk_count,
            "year": paper["year"],
            "doi": paper["doi"],
            "url": paper["url"],
            "authors": paper["authors"],
            "cited_by_count": paper["cited_by_count"],
            "is_open_access": paper["is_open_access"],
            # Ranking rebuilds Paper dicts from this payload, so anything missing
            # here is lost for the rest of the run. Without pdf_url every accepted
            # paper falls back to its abstract and the full-text path never runs.
            "pdf_url": paper.get("pdf_url") or None,
            "source": paper.get("source") or None,
            "indexed_at": datetime.now(UTC).isoformat(),
        }

    @staticmethod
    def _paper_from_payload(payload: dict[str, Any]) -> Paper | None:
        paper_id = str(payload.get("paper_id", "")).strip()
        title = str(payload.get("title", "")).strip()
        abstract = str(payload.get("abstract", "")).strip()
        url = str(payload.get("url", "")).strip()
        authors = payload.get("authors", [])
        if not paper_id or not title or not abstract or not isinstance(authors, list):
            return None
        return {
            "paper_id": paper_id,
            "title": title,
            "authors": [str(author).strip() for author in authors if str(author).strip()],
            "year": payload.get("year"),
            "doi": payload.get("doi"),
            "url": url,
            "abstract": abstract,
            "cited_by_count": int(payload.get("cited_by_count") or 0),
            "is_open_access": bool(payload.get("is_open_access", True)),
            "pdf_url": payload.get("pdf_url") or None,
            "source": payload.get("source") or None,
        }
