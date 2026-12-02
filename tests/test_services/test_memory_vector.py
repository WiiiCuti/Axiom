from types import SimpleNamespace

from src.services.memory.naive import RecencyMemoryRecall
from src.services.memory.vector import VectorMemoryRecall, build_memory_recall


class _Embedder:
    dimensions = 3
    model = "test-model"

    async def embed(self, texts, input_type):
        return [[1.0, 0.0, 0.0] for _ in texts]


class _Repository:
    def __init__(self):
        self.active = [
            {
                "memory_id": "active",
                "memory_type": "task",
                "content": {"text": "canonical active content"},
                "status": "active",
            }
        ]

    def list_memories(self, project_id, include_inactive=False):
        return list(self.active)


async def test_vector_recall_filters_inactive_hits_and_uses_database_content(monkeypatch):
    from src.services import vector_store

    monkeypatch.setattr(vector_store, "models", SimpleNamespace())
    repository = _Repository()
    recall = VectorMemoryRecall(repository, client=object(), embedder=_Embedder())
    monkeypatch.setattr(
        recall,
        "_query",
        lambda project_id, vector, limit: [
            {"memory_id": "deleted", "memory_type": "task", "text": "stale", "score": 0.99},
            {"memory_id": "active", "memory_type": "task", "text": "stale copy", "score": 0.8},
        ],
    )

    items = await recall.recall_async("project", "active query", k=5)

    assert [item.memory_id for item in items] == ["active"]
    assert items[0].content == {"text": "canonical active content"}


def test_memory_recall_factory_avoids_vector_setup_when_disabled(monkeypatch):
    monkeypatch.setattr(
        "src.config.get_settings",
        lambda: SimpleNamespace(qdrant_enabled=False),
    )
    recall = build_memory_recall(_Repository())
    assert isinstance(recall, RecencyMemoryRecall)


def test_memory_recall_factory_selects_vector_when_enabled(monkeypatch):
    sentinel = object()
    monkeypatch.setattr(
        "src.config.get_settings",
        lambda: SimpleNamespace(qdrant_enabled=True),
    )
    monkeypatch.setattr("src.services.memory.vector.VectorMemoryRecall", lambda repository: sentinel)
    assert build_memory_recall(_Repository()) is sentinel
