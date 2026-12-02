from types import SimpleNamespace

import pytest

from src.models.schemas.scientific_graph import GroundedSynthesis
from src.retrieval import graph_rag


@pytest.mark.asyncio
async def test_llm_synthesizer_delegates_to_router_and_preserves_repair_payload(monkeypatch):
    calls = []

    async def scheduled_generate(prompt, schema, payload, **kwargs):
        calls.append((prompt, schema, payload, kwargs))
        return SimpleNamespace(value=GroundedSynthesis(answer="grounded", citation_context_ids=["ctx_1"]))

    monkeypatch.setattr(graph_rag, "generate_structured", scheduled_generate)

    result = await graph_rag.LLMSynthesizer().synthesize(
        question="What supports this?",
        contexts=[{"context_id": "ctx_1", "quote": "Evidence.", "source_url": "https://example.test"}],
        valid_context_ids=["ctx_1"],
        invalid_context_ids=["bad"],
    )

    assert result == GroundedSynthesis(answer="grounded", citation_context_ids=["ctx_1"])
    prompt, schema, payload, kwargs = calls[0]
    assert prompt is graph_rag._REPAIR_PROMPT
    assert schema is GroundedSynthesis
    assert payload["allowed_ids"] == "ctx_1"
    assert payload["invalid_ids"] == "bad"
    assert callable(kwargs["on_event"])
