from types import SimpleNamespace

import pytest

from src.extraction import assertion_verifier, scientific_extractor
from src.models.schemas.scientific_graph import AssertionVerification, ExtractedRelation, ScientificExtractionDraft


class _Router:
    def __init__(self, value):
        self.value = value
        self.calls = []

    async def generate(self, candidate, prompt, schema, inputs, **kwargs):
        self.calls.append((candidate, prompt, schema, inputs, kwargs))
        return SimpleNamespace(value=self.value)


@pytest.mark.asyncio
async def test_scientific_extractor_delegates_draft_to_router(monkeypatch):
    candidate = object()
    router = _Router(ScientificExtractionDraft(mentions=[], experiment_groups=[], relations=[]))
    monkeypatch.setattr(scientific_extractor, "get_structured_output_router", lambda: router)

    result = await scientific_extractor.ScientificExtractor().extract(
        chunk_id="chunk-1",
        title="Paper",
        chunk_text="Source text.",
        section_name="Methods",
        llm_candidate=candidate,
    )

    assert result.mentions == []
    assert result.relations == []
    assert router.calls[0][0] is candidate
    assert router.calls[0][2] is ScientificExtractionDraft
    assert callable(router.calls[0][4]["on_event"])


@pytest.mark.asyncio
async def test_assertion_verifier_delegates_to_router(monkeypatch):
    candidate = object()
    router = _Router(AssertionVerification(decision="approved", reason="quoted"))
    monkeypatch.setattr(assertion_verifier, "get_structured_output_router", lambda: router)
    relation = ExtractedRelation(
        relation_type="EVALUATES_ON",
        source_ref="CURRENT_PAPER",
        target_mention_id="dataset-b",
        assertion_scope="author_study",
        relation_role="benchmark",
        chunk_id="chunk-1",
        quote="Method A was evaluated on Dataset B.",
        confidence=0.9,
    )

    result = await assertion_verifier.LLMAssertionVerifier().verify(
        paper_title="Paper",
        section_name="Results",
        source_name="Method A",
        target_name="Dataset B",
        relation=relation,
        llm_candidate=candidate,
    )

    assert result.decision == "approved"
    assert router.calls[0][0] is candidate
    assert router.calls[0][2] is AssertionVerification
    assert callable(router.calls[0][4]["on_event"])
