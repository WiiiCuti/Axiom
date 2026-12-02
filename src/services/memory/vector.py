"""Axiom vector module."""

from __future__ import annotations

import logging
from typing import Any
from uuid import NAMESPACE_URL, uuid5

from src.services.memory.contracts import RecalledMemory
from src.services.memory.naive import RecencyMemoryRecall

logger = logging.getLogger(__name__)

MEMORY_COLLECTION = "project_memories_v1"


def memory_point_id(memory_id: str, embedding_model: str) -> str:
    return str(uuid5(NAMESPACE_URL, f"memory:{memory_id}:{embedding_model}"))


def build_memory_recall(repository: Any) -> Any:
    """Select vector recall when enabled, otherwise avoid vector setup entirely."""

    from src.config import get_settings

    if not get_settings().qdrant_enabled:
        return RecencyMemoryRecall(repository)
    return VectorMemoryRecall(repository)


async def index_confirmed_memory(repository: Any, memory: dict[str, Any]) -> None:
    """Index an active memory only when the vector backend is enabled."""

    from src.config import get_settings

    if not get_settings().qdrant_enabled:
        return
    try:
        await VectorMemoryRecall(repository).index_confirmed_memory(memory)
    except Exception as exc:  # noqa: BLE001 - confirmation already committed; indexing is derived state
        logger.warning("Memory %s not indexed for vector recall: %s", memory.get("memory_id"), exc)


class VectorMemoryRecall:
    """Vector ranking with a recency safety net.

    Confirmed (active) memories are indexed at confirm time; recall embeds the
    query, searches the project-filtered collection, and fills any remaining
    slots with recency-ranked memories so unindexed ones are never invisible.
    """

    def __init__(self, repository: Any, client: Any | None = None, embedder: Any | None = None) -> None:
        from src.config import get_settings
        from src.services.vector_store import EmbeddingClient

        settings = get_settings()
        self._repository = repository
        self._fallback = RecencyMemoryRecall(repository)
        self._embedder = embedder or EmbeddingClient()
        self._client = client or _build_qdrant_client(settings)
        self._dimensions = getattr(self._embedder, "dimensions", 768)
        self._model = getattr(self._embedder, "model", "unknown")

    async def index_confirmed_memory(self, memory: dict[str, Any]) -> None:
        """Fail-soft indexing of one active memory; never blocks confirmation."""

        from src.services.vector_store import models as qdrant_models

        if qdrant_models is None or self._client is None or memory.get("status") != "active":
            return
        text = memory.get("content", {}).get("text") or str(memory.get("content", ""))
        if not text:
            return
        try:
            vectors = await self._embedder.embed([text], input_type="passage")
            self._ensure_collection()
            self._client.upload_collection(
                collection_name=MEMORY_COLLECTION,
                vectors=vectors,
                payload=[
                    {
                        "project_id": memory["project_id"],
                        "memory_id": memory["memory_id"],
                        "memory_type": memory.get("memory_type", ""),
                        "text": text,
                    }
                ],
                ids=[memory_point_id(memory["memory_id"], self._model)],
                wait=True,
            )
        except Exception as exc:  # noqa: BLE001 - indexing is an optimization, not a contract
            logger.warning("Memory %s not indexed for vector recall: %s", memory.get("memory_id"), exc)

    async def recall_async(self, project_id: str, query: str, k: int = 5) -> list[RecalledMemory]:
        """Vector-first recall; any infrastructure failure degrades to recency."""

        from src.services.vector_store import models as qdrant_models

        if self._client is None or qdrant_models is None or not query.strip():
            return self._fallback.recall(project_id, query, k)
        try:
            vector = (await self._embedder.embed([query], input_type="query"))[0]
            hits = self._query(project_id, vector, limit=k)
            active_by_id = {
                memory["memory_id"]: memory
                for memory in self._repository.list_memories(project_id, include_inactive=False)
                if memory.get("status") == "active"
            }
        except Exception as exc:  # noqa: BLE001 - recall must never kill the chat
            logger.info("Vector recall fallback to recency for project=%s: %s", project_id, exc)
            return self._fallback.recall(project_id, query, k)

        ranked = [
            RecalledMemory(
                memory_id=hit["memory_id"],
                memory_type=active_by_id[hit["memory_id"]].get("memory_type", ""),
                content=active_by_id[hit["memory_id"]].get("content", {}),
                score=float(hit.get("score", 0.0)),
            )
            for hit in hits
            if hit.get("memory_id") in active_by_id
        ]
        if len(ranked) < k:
            seen = {item.memory_id for item in ranked}
            for item in self._fallback.recall(project_id, query, k):
                if item.memory_id not in seen:
                    ranked.append(item)
                if len(ranked) >= k:
                    break
        return ranked[:k]

    def recall(self, project_id: str, query: str, k: int = 5) -> list[RecalledMemory]:
        """Sync facade for the MemoryRecall Protocol (vector path is async)."""

        import asyncio

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.recall_async(project_id, query, k))
        # Already inside an event loop (the copilot path): run the coroutine in a
        # worker thread's own loop — awaiting it here would deadlock the caller.
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, self.recall_async(project_id, query, k)).result()

    def _ensure_collection(self) -> None:
        from src.services.vector_store import models as qdrant_models

        if self._client.collection_exists(MEMORY_COLLECTION):
            return
        self._client.create_collection(
            collection_name=MEMORY_COLLECTION,
            vectors_config=qdrant_models.VectorParams(size=self._dimensions, distance=qdrant_models.Distance.COSINE),
        )

    def _query(self, project_id: str, vector: list[float], limit: int) -> list[dict[str, Any]]:
        from src.services.vector_store import models as qdrant_models

        if not self._client.collection_exists(MEMORY_COLLECTION):
            return []
        result = self._client.query_points(
            collection_name=MEMORY_COLLECTION,
            query=vector,
            query_filter=qdrant_models.Filter(
                must=[qdrant_models.FieldCondition(key="project_id", match=qdrant_models.MatchValue(value=project_id))]
            ),
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )
        return [{**dict(point.payload or {}), "score": float(point.score)} for point in result.points if point.payload]


def _build_qdrant_client(settings: Any) -> Any:
    if not getattr(settings, "qdrant_enabled", False):
        return None
    try:
        from qdrant_client import QdrantClient

        return QdrantClient(
            url=settings.qdrant_url, api_key=settings.qdrant_api_key or None, timeout=settings.qdrant_timeout
        )
    except Exception as exc:  # noqa: BLE001 - optional dependency
        logger.warning("Qdrant client unavailable for memory recall: %s", exc)
        return None
