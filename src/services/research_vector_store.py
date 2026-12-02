"""Rebuildable project and shared evidence indexes backed by PostgreSQL."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any
from uuid import NAMESPACE_URL, uuid5

from src.config import get_settings
from src.services.repositories.research_corpus import ResearchContentRepository
from src.services.vector_store import EmbeddingClient, VectorStoreError, models

try:
    from qdrant_client import QdrantClient
except ImportError:  # pragma: no cover - production dependency.
    QdrantClient = None


class ResearchVectorStore:
    """Indexes immutable chunks; Qdrant is never the authorization source."""

    def __init__(
        self,
        client: Any | None = None,
        embedder: EmbeddingClient | None = None,
        database_url: str | None = None,
    ) -> None:
        settings = get_settings()
        self.collection = settings.research_qdrant_collection
        self.shared_collection = settings.research_shared_qdrant_collection
        # Read model metadata from the active embedder so the same config path
        # applies regardless of which provider (Gemini, OpenRouter, …) is active.
        active_embedder = embedder or EmbeddingClient()
        self.embedding_model = active_embedder.model
        self.embedding_dimensions = active_embedder.dimensions
        self.embedding_schema_version = settings.research_embedding_schema_version
        self.timeout = settings.qdrant_timeout
        self.embedder = active_embedder
        self.database_url = database_url or settings.product_database_url or settings.database_url
        if client is not None:
            self.client = client
        elif QdrantClient is None or models is None:
            raise VectorStoreError("qdrant-client is not installed")
        else:
            self.client = QdrantClient(
                url=settings.qdrant_url,
                api_key=settings.qdrant_api_key or None,
                timeout=self.timeout,
            )

    async def index_content(self, *, project_id: str, chunks: list[dict[str, Any]]) -> int:
        """Compatibility index used before a content artifact joins a corpus."""
        if not chunks:
            return 0
        return await self._index_project_chunks(
            project_id=project_id,
            corpus_version_id=f"content:{chunks[0]['content_id']}",
            chunks=chunks,
            replace_filter=self._project_filter(project_id, content_id=str(chunks[0]["content_id"])),
        )

    async def index_corpus_chunks(
        self,
        *,
        project_id: str,
        corpus_version_id: str,
        chunks: list[dict[str, Any]],
        replace_existing: bool = True,
    ) -> int:
        if not chunks:
            if replace_existing:
                await self.delete_corpus_index(project_id=project_id, corpus_version_id=corpus_version_id)
            return 0
        replace_filter = (
            self._project_filter(project_id, corpus_version_id=corpus_version_id) if replace_existing else None
        )
        return await self._index_project_chunks(
            project_id=project_id,
            corpus_version_id=corpus_version_id,
            chunks=chunks,
            replace_filter=replace_filter,
        )

    async def query_evidence(
        self,
        *,
        project_id: str,
        query: str,
        limit: int = 10,
        corpus_version_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Query Qdrant, then authorize and hydrate each point from PostgreSQL."""
        self._validate_limit(limit)
        if not corpus_version_id:
            raise ValueError("Project evidence queries require a pinned corpus version")
        allowed = ResearchContentRepository(self.database_url).corpus_chunks(
            project_id=project_id,
            corpus_version_id=corpus_version_id,
        )
        allowed_by_key = {
            (row["content_policy_id"], row["chunk_id"]): row
            for row in allowed
            if row.get("publication_status") != "retracted" and row.get("evidence_quality") != "blocked"
        }
        vector = (await self.embedder.embed([self._query_text(query)]))[0]
        results = await asyncio.to_thread(
            self._query,
            self.collection,
            vector,
            self._project_filter(project_id, corpus_version_id=corpus_version_id),
            min(limit * 3, 50),
        )
        authorized: list[dict[str, Any]] = []
        seen: set[str] = set()
        for row in results:
            key = (row.get("content_policy_id"), row.get("chunk_id"))
            chunk_id = str(row.get("chunk_id") or "")
            authoritative = allowed_by_key.get(key)
            if authoritative is None or chunk_id in seen:
                continue
            authorized.append({**authoritative, "score": float(row.get("score", 0.0))})
            seen.add(chunk_id)
            if len(authorized) == limit:
                break
        return authorized

    async def query_shared_evidence(
        self,
        *,
        destination_project_id: str,
        shared_graph_version_id: str,
        query: str,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """Query Qdrant, then re-authorize every returned point from PostgreSQL."""
        del destination_project_id  # audit is performed by the API/repository layer
        self._validate_limit(limit)
        allowed = ResearchContentRepository(self.database_url).shared_graph_chunks(
            shared_graph_version_id=shared_graph_version_id
        )
        allowed_by_key = {
            (row["promotion_id"], row["chunk_id"], row["content_policy_id"]): row
            for row in allowed
            if row.get("publication_status") != "retracted" and row.get("evidence_quality") != "blocked"
        }
        vector = (await self.embedder.embed([self._query_text(query)]))[0]
        results = await asyncio.to_thread(
            self._query,
            self.shared_collection,
            vector,
            self._shared_filter(shared_graph_version_id),
            min(limit * 3, 50),
        )
        authorized: list[dict[str, Any]] = []
        seen: set[str] = set()
        for row in results:
            key = (row.get("promotion_id"), row.get("chunk_id"), row.get("content_policy_id"))
            chunk_id = str(row.get("chunk_id") or "")
            authoritative = allowed_by_key.get(key)
            if authoritative is None or chunk_id in seen:
                continue
            authorized.append({**authoritative, "score": float(row.get("score", 0.0))})
            seen.add(chunk_id)
            if len(authorized) == limit:
                break
        return authorized

    async def promote_shared_chunks(
        self,
        *,
        shared_graph_version_id: str,
        promotion_id: str,
        chunks: list[dict[str, Any]],
    ) -> int:
        if not chunks:
            return 0
        texts = [self._embedding_text(chunk) for chunk in chunks]
        vectors = await self.embedder.embed(texts)
        self.embedding_model = getattr(self.embedder, "last_model", self.embedding_model)
        payloads = [self._shared_payload(shared_graph_version_id, promotion_id, chunk) for chunk in chunks]
        ids = [self._shared_point_id(shared_graph_version_id, promotion_id, str(chunk["chunk_id"])) for chunk in chunks]
        await asyncio.to_thread(
            self._upload,
            self.shared_collection,
            vectors,
            payloads,
            ids,
            None,
        )
        return len(chunks)

    async def delete_corpus_index(self, *, project_id: str, corpus_version_id: str) -> None:
        await asyncio.to_thread(
            self._delete_if_present,
            self.collection,
            self._project_filter(project_id, corpus_version_id=corpus_version_id),
        )

    async def rebuild_corpus_index(self, *, project_id: str, corpus_version_id: str) -> int:
        chunks = ResearchContentRepository(self.database_url).corpus_chunks(
            project_id=project_id, corpus_version_id=corpus_version_id
        )
        return await self.index_corpus_chunks(
            project_id=project_id,
            corpus_version_id=corpus_version_id,
            chunks=chunks,
            replace_existing=True,
        )

    async def rebuild_shared_index(self, *, shared_graph_version_id: str) -> int:
        chunks = ResearchContentRepository(self.database_url).shared_graph_chunks(
            shared_graph_version_id=shared_graph_version_id
        )
        await asyncio.to_thread(
            self._delete_if_present,
            self.shared_collection,
            self._shared_filter(shared_graph_version_id),
        )
        count = 0
        by_promotion: dict[str, list[dict[str, Any]]] = {}
        for chunk in chunks:
            by_promotion.setdefault(str(chunk["promotion_id"]), []).append(chunk)
        for promotion_id, promotion_chunks in by_promotion.items():
            count += await self.promote_shared_chunks(
                shared_graph_version_id=shared_graph_version_id,
                promotion_id=promotion_id,
                chunks=promotion_chunks,
            )
        return count

    async def _index_project_chunks(
        self,
        *,
        project_id: str,
        corpus_version_id: str,
        chunks: list[dict[str, Any]],
        replace_filter: Any | None,
    ) -> int:
        texts = [self._embedding_text(chunk) for chunk in chunks]
        vectors = await self.embedder.embed(texts)
        self.embedding_model = getattr(self.embedder, "last_model", self.embedding_model)
        payloads = [
            self._project_payload(project_id, corpus_version_id, chunk, indexed_text)
            for chunk, indexed_text in zip(chunks, texts, strict=True)
        ]
        ids = [self._project_point_id(project_id, corpus_version_id, str(chunk["chunk_id"])) for chunk in chunks]
        await asyncio.to_thread(
            self._upload,
            self.collection,
            vectors,
            payloads,
            ids,
            replace_filter,
        )
        return len(chunks)

    def _upload(
        self,
        collection: str,
        vectors: list[list[float]],
        payloads: list[dict[str, Any]],
        ids: list[str],
        replace_filter: Any | None,
    ) -> None:
        if models is None:
            raise VectorStoreError("qdrant-client is not installed")
        self._ensure_collection(collection)
        if replace_filter is not None:
            self.client.delete(collection_name=collection, points_selector=replace_filter, wait=True)
        self.client.upload_collection(
            collection_name=collection,
            vectors=vectors,
            payload=payloads,
            ids=ids,
            wait=True,
        )

    def _query(self, collection: str, vector: list[float], query_filter: Any, limit: int) -> list[dict[str, Any]]:
        if not self.client.collection_exists(collection):
            return []
        result = self.client.query_points(
            collection_name=collection,
            query=vector,
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
            with_vectors=False,
            timeout=int(self.timeout),
        )
        return [{**dict(point.payload or {}), "score": float(point.score)} for point in result.points if point.payload]

    def _delete_if_present(self, collection: str, query_filter: Any) -> None:
        if self.client.collection_exists(collection):
            self.client.delete(collection_name=collection, points_selector=query_filter, wait=True)

    def _ensure_collection(self, collection: str) -> None:
        if self.client.collection_exists(collection):
            return
        self.client.create_collection(
            collection_name=collection,
            vectors_config=models.VectorParams(size=self.embedding_dimensions, distance=models.Distance.COSINE),
        )

    def _project_point_id(self, project_id: str, corpus_version_id: str, chunk_id: str) -> str:
        return str(
            uuid5(
                NAMESPACE_URL,
                f"research:{project_id}:{corpus_version_id}:{chunk_id}:{self.embedding_model}:{self.embedding_schema_version}",
            )
        )

    def _shared_point_id(self, shared_graph_version_id: str, promotion_id: str, chunk_id: str) -> str:
        return str(
            uuid5(
                NAMESPACE_URL,
                f"shared-research:{shared_graph_version_id}:{promotion_id}:{chunk_id}:"
                f"{self.embedding_model}:{self.embedding_schema_version}",
            )
        )

    @staticmethod
    def _embedding_text(chunk: dict[str, Any]) -> str:
        return f"title: {' '.join(str(chunk['title']).split())} | text: {chunk['chunk_text']}"

    @staticmethod
    def _query_text(query: str) -> str:
        return f"task: research evidence | query: {' '.join(query.split())}"

    def _project_payload(
        self,
        project_id: str,
        corpus_version_id: str,
        chunk: dict[str, Any],
        indexed_text: str,
    ) -> dict[str, Any]:
        return {
            "project_id": project_id,
            "corpus_version_id": corpus_version_id,
            "paper_id": chunk["paper_id"],
            "content_id": chunk["content_id"],
            "content_policy_id": chunk["content_policy_id"],
            "knowledge_scope": "project",
            "content_hash": chunk["content_hash"],
            "chunk_id": chunk["chunk_id"],
            "chunk_hash": chunk["chunk_hash"],
            "chunk_index": chunk["chunk_index"],
            "chunk_text": chunk["chunk_text"],
            "content_scope": chunk["content_scope"],
            "section_name": chunk.get("section_name") or "unknown",
            "page_start": chunk.get("page_start"),
            "page_end": chunk.get("page_end"),
            "title": chunk["title"],
            "year": chunk["publication_year"],
            "doi": chunk["doi_normalized"],
            "source_url": chunk["source_url"],
            "publication_status": chunk.get("publication_status", "unknown"),
            "evidence_quality": chunk.get("evidence_quality", "normal"),
            "embedding_model": self.embedding_model,
            "embedding_dimensions": self.embedding_dimensions,
            "embedding_schema_version": self.embedding_schema_version,
            "indexed_text": indexed_text,
            "indexed_at": datetime.now(UTC).isoformat(),
        }

    def _shared_payload(
        self,
        shared_graph_version_id: str,
        promotion_id: str,
        chunk: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "shared_graph_version_id": shared_graph_version_id,
            "promotion_id": promotion_id,
            "paper_id": chunk["paper_id"],
            "content_id": chunk["content_id"],
            "content_policy_id": chunk["content_policy_id"],
            "knowledge_scope": "shared",
            "content_scope": chunk["content_scope"],
            "chunk_id": chunk["chunk_id"],
            "chunk_hash": chunk["chunk_hash"],
            "chunk_text": chunk["chunk_text"],
            "section_name": chunk.get("section_name") or "unknown",
            "page_start": chunk.get("page_start"),
            "page_end": chunk.get("page_end"),
            "title": chunk["title"],
            "source_url": chunk["source_url"],
            "publication_status": chunk.get("publication_status", "unknown"),
            "evidence_quality": chunk.get("evidence_quality", "normal"),
            "embedding_model": self.embedding_model,
            "embedding_dimensions": self.embedding_dimensions,
            "embedding_schema_version": self.embedding_schema_version,
            "indexed_at": datetime.now(UTC).isoformat(),
        }

    @staticmethod
    def _validate_limit(limit: int) -> None:
        if limit < 1 or limit > 50:
            raise ValueError("limit must be between 1 and 50")

    @staticmethod
    def _project_filter(
        project_id: str,
        *,
        corpus_version_id: str | None = None,
        content_id: str | None = None,
    ) -> Any:
        if models is None:
            raise VectorStoreError("qdrant-client is not installed")
        must = [models.FieldCondition(key="project_id", match=models.MatchValue(value=project_id))]
        if corpus_version_id:
            must.append(
                models.FieldCondition(key="corpus_version_id", match=models.MatchValue(value=corpus_version_id))
            )
        if content_id:
            must.append(models.FieldCondition(key="content_id", match=models.MatchValue(value=content_id)))
        return models.Filter(must=must)

    @staticmethod
    def _shared_filter(shared_graph_version_id: str) -> Any:
        if models is None:
            raise VectorStoreError("qdrant-client is not installed")
        return models.Filter(
            must=[
                models.FieldCondition(
                    key="shared_graph_version_id", match=models.MatchValue(value=shared_graph_version_id)
                )
            ]
        )
