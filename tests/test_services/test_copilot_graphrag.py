from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.api.routers import workspace as research_copilot
from src.models.schemas.workspace import CopilotGraphRAGRequest


class _FakeGraphRAGService:
    def __init__(self, _database_url: str) -> None:
        pass

    async def query(self, *, project_id: str, request):
        assert project_id == "prj_1"
        assert request.graph_version_id == "graph_1"
        return {
            "answer_status": "grounded_answer",
            "answer": "Method A uses Dataset B.",
            "project_id": project_id,
            "graph_version_id": "graph_1",
            "corpus_version_id": "corpus_1",
            "shared_graph_version_id": None,
            "content_scope": "project",
            "citations": [
                {
                    "context_id": "ctx_1",
                    "paper_id": "W1",
                    "chunk_id": "chk_1",
                    "quote": "Method A uses Dataset B.",
                    "source_url": "https://example.test/W1",
                }
            ],
            "limitations": ["Scoped to the pinned project graph version"],
        }


@pytest.mark.asyncio
async def test_copilot_graphrag_path_is_explicit_and_keeps_all_version_pins(monkeypatch):
    monkeypatch.setattr(research_copilot, "GraphRAGService", _FakeGraphRAGService)
    monkeypatch.setattr(
        research_copilot,
        "get_settings",
        lambda: SimpleNamespace(research_graphrag_enabled=True, product_database_url="", database_url="test"),
    )

    message = await research_copilot._graph_rag_assistant_message(
        project_id="prj_1",
        report_version_id="report_1",
        question="Which dataset?",
        request=CopilotGraphRAGRequest(graph_version_id="graph_1"),
    )

    assert message["message_type"] == "grounded_answer"
    assert message["citations"][0]["evidence_id"] == "chk_1"
    assert message["context_artifact_ids"] == ["graph_1", "corpus_1", "ctx_1"]
