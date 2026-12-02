"""Unit tests for Grounding Entailment with Paper Context (Audited Claims)."""

import pytest

from src.agents.nodes.axiom import validate_grounding_node
from src.agents.prompts.validation import EntailmentResult, get_entailment_prompt


@pytest.mark.asyncio
async def test_entailment_prompt_formats_paper_context():
    prompt = get_entailment_prompt()
    messages = prompt.format_messages(
        paper_context="Title: LDAC-Net: A Learnable Multi-Lag Differencing Attention-Convolution Network (2026)",
        evidence_quote="These results outperform the best comparison model with dataset-retuned FOTD preprocessing by 8.0 and 3.0 points.",
        claim_text="Learnable, sensor-aware preprocessing (LDAC-Net) outperforms fixed handcrafted differencing (FOTD).",
    )
    assert len(messages) == 2
    human_msg = messages[1].content
    assert "Title: LDAC-Net" in human_msg
    assert "evidence_passage" in human_msg
    assert "claim" in human_msg


@pytest.mark.asyncio
async def test_entailment_prompt_defaults_paper_context_when_omitted():
    prompt = get_entailment_prompt()
    messages = prompt.format_messages(
        evidence_quote="Sample quote.",
        claim_text="Sample claim.",
    )
    assert len(messages) == 2
    human_msg = messages[1].content
    assert "Not provided" in human_msg
    assert "Sample quote." in human_msg


@pytest.mark.asyncio
async def test_validate_grounding_passes_paper_context(monkeypatch):
    captured_inputs = []

    class MockInvoker:
        def __init__(self, *args, **kwargs):
            pass

        async def ainvoke(self, inputs):
            captured_inputs.append(inputs)
            return EntailmentResult(entails=True, reason="Entailed in paper context", verdict="supported")

    monkeypatch.setattr("src.agents.nodes.axiom._StructuredLLMInvoker", MockInvoker)

    paper = {
        "paper_id": "W7204445919",
        "title": "LDAC-Net: A Learnable Multi-Lag Differencing Attention-Convolution Network for Drift-Robust Recognition",
        "authors": ["Xin Zhang", "Liangxiu Han"],
        "year": 2026,
        "abstract": "We present LDAC-Net. Its learnable differential feature enhancement front-end outperforms fixed handcrafted differencing.",
        "url": "https://doi.org/10.48550/arxiv.2608.25646",
    }
    state = {
        "papers": [paper],
        "claim_candidates": [
            {
                "claim_id": "claim_test_1",
                "claim_type": "contribution",
                "text": "Learnable, sensor-aware preprocessing (LDAC-Net) outperforms fixed handcrafted differencing (FOTD).",
                "supporting_paper_ids": ["W7204445919"],
                "evidence": [
                    {
                        "paper_id": "W7204445919",
                        "quote": "Its learnable differential feature enhancement front-end outperforms fixed handcrafted differencing.",
                        "section": "abstract",
                        "source_level": "abstract",
                    }
                ],
            }
        ],
    }

    result = await validate_grounding_node(state)
    assert len(captured_inputs) == 1
    assert "Title: LDAC-Net" in captured_inputs[0]["paper_context"]
    assert "2026" in captured_inputs[0]["paper_context"]
    assert "claims" in result
    assert len(result["claims"]) == 1
    assert result["claims"][0]["validation_status"] == "valid"
