"""Integration tests for core gap synthesis.

Covers:
- Themes never enter the core path
- Gap coverage completeness validation
- Gap absolute wording rejection
"""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from src.agents.nodes.axiom import synthesize_claims_node, validate_grounding_node
from src.agents.prompts.gap_synthesis import GapSynthesisResult
from src.agents.prompts.synthesis import (
    GapCoverage as SynthGapCoverage,
)
from src.agents.prompts.synthesis import SynthesizedGap
from src.agents.state import AgentState


def _make_papers(n):
    return [
        {
            "paper_id": f"p{i}",
            "title": f"Paper {i}",
            "authors": [f"Author {i}"],
            "year": 2024,
            "doi": f"10.1234/{i}",
            "url": f"https://openalex.org/W{i}",
            "abstract": f"Abstract {i}",
            "cited_by_count": 10,
            "is_open_access": True,
        }
        for i in range(1, n + 1)
    ]


def _make_claims(papers):
    return [
        {
            "claim_id": f"claim_{i}",
            "claim_type": "contribution",
            "text": f"Claim text {i}",
            "supporting_paper_ids": [papers[i - 1]["paper_id"]],
            "evidence": [
                {
                    "paper_id": papers[i - 1]["paper_id"],
                    "quote": "evidence",
                    "section": "abstract",
                }
            ],
            "validation_status": "valid",
            "validation_errors": [],
        }
        for i in range(1, len(papers) + 1)
    ]


@pytest.fixture()
def base_state():
    papers = _make_papers(12)
    claims = _make_claims(papers)
    return {
        "topic": "test topic",
        "original_topic": "test topic",
        "papers": papers,
        "claims": claims,
    }


async def _run_synthesis(base_state, mock_result):
    """Run core synthesis without vector or LLM network access."""

    class _FakeInvoker:
        def __init__(self, *args, **kwargs):
            pass

        async def ainvoke(self, inputs):
            return mock_result

    with (
        patch("src.agents.nodes.axiom._StructuredLLMInvoker", _FakeInvoker),
        patch("src.agents.nodes.axiom.get_settings", return_value=SimpleNamespace(qdrant_enabled=False)),
    ):
        return await synthesize_claims_node(base_state)


class TestSynthesizeClaimsReturnsCoreOutputs:
    @pytest.mark.asyncio
    async def test_returns_claims_key(self, base_state):
        """Core synthesis must not create reader-theme claim candidates."""
        mock_result = GapSynthesisResult(potential_gaps=[])
        result = await _run_synthesis(base_state, mock_result)

        assert "claim_candidates" in result
        assert result["claim_candidates"] == []
        assert result["themes"] == []


class TestGapCoverageValidation:
    @pytest.mark.asyncio
    async def test_incomplete_coverage_rejected(self, base_state):
        """Execute test incomplete coverage rejected."""
        coverage = [
            SynthGapCoverage(paper_id="p1", mentioned=False, evidence_quote=""),
            SynthGapCoverage(paper_id="p2", mentioned=False, evidence_quote=""),
            SynthGapCoverage(paper_id="p3", mentioned=False, evidence_quote=""),
        ]
        gaps = [
            SynthesizedGap(
                aspect="scalability",
                scope_statement="Missing aspect",
                coverage=coverage,
            )
        ]
        mock_result = GapSynthesisResult(potential_gaps=gaps)
        result = await _run_synthesis(base_state, mock_result)

        assert len(result["potential_gaps"]) == 0

    @pytest.mark.asyncio
    async def test_absolute_wording_rejected(self, base_state):
        """Execute test absolute wording rejected."""
        papers = base_state["papers"]
        coverage = [SynthGapCoverage(paper_id=p["paper_id"], mentioned=False, evidence_quote="") for p in papers]
        gaps = [
            SynthesizedGap(
                aspect="scalability",
                scope_statement="No study has ever examined scalability.",
                coverage=coverage,
            )
        ]
        mock_result = GapSynthesisResult(potential_gaps=gaps)
        result = await _run_synthesis(base_state, mock_result)

        assert len(result["potential_gaps"]) == 0

    @pytest.mark.asyncio
    async def test_valid_gap_accepted(self, base_state):
        """Execute test valid gap accepted."""
        papers = base_state["papers"]
        coverage = [SynthGapCoverage(paper_id=p["paper_id"], mentioned=False, evidence_quote="") for p in papers]
        gaps = [
            SynthesizedGap(
                aspect="explainability",
                scope_statement="Limited coverage of explainability.",
                coverage=coverage,
            )
        ]
        mock_result = GapSynthesisResult(potential_gaps=gaps)
        result = await _run_synthesis(base_state, mock_result)

        assert len(result["potential_gaps"]) == 1
        gap = result["potential_gaps"][0]
        assert gap["papers_checked"] == 12
        assert len(gap["coverage"]) == 12
        assert "Trong 12 bài" in gap["scope_statement"]
        assert "explainability" in gap["scope_statement"]


@pytest.mark.asyncio
async def test_regression_dangling_themes_are_removed():
    state = AgentState(
        synthesis_completed=True,
        papers=[],
        claims=[
            {
                "claim_id": "valid_claim",
                "claim_type": "contribution",
                "text": "Valid text",
                "supporting_paper_ids": [],
                "evidence": [],
                "validation_status": "valid",
                "validation_errors": [],
            }
        ],
        claim_candidates=[
            {
                "claim_id": "invalid_theme_claim",
                "claim_type": "theme",
                "text": "Theme text",
                "supporting_paper_ids": [],
                "evidence": [],
            }
        ],
        themes=[
            {
                "theme_id": "theme_1",
                "title": "Invalid Theme",
                "summary_claim_id": "invalid_theme_claim",
                "supporting_paper_ids": [],
            }
        ],
    )
    new_state = await validate_grounding_node(state)
    assert len(new_state["themes"]) == 0
    assert len(new_state["claims"]) == 1


@pytest.mark.asyncio
async def test_regression_claim_revision_duplicates():
    state = AgentState(
        synthesis_completed=True,
        papers=[],
        claims=[
            {
                "claim_id": "claim_to_revise",
                "claim_type": "contribution",
                "text": "Old text",
                "supporting_paper_ids": [],
                "evidence": [],
                "validation_status": "valid",
                "validation_errors": [],
            }
        ],
        claim_candidates=[
            {
                "claim_id": "claim_to_revise",
                "claim_type": "contribution",
                "text": "New text",
                "supporting_paper_ids": [],
                "evidence": [],
            }
        ],
    )
    new_state = await validate_grounding_node(state)
    assert len(new_state["claims"]) == 0
    assert len(new_state["rejected_claims"]) == 1


@pytest.mark.asyncio
async def test_regression_theme_missing_evidence_rejected():
    state = AgentState(
        synthesis_completed=True,
        papers=[{"paper_id": "p1"}, {"paper_id": "p2"}],
        claims=[],
        claim_candidates=[
            {
                "claim_id": "theme_claim",
                "claim_type": "theme",
                "text": "Theme text",
                "supporting_paper_ids": ["p1", "p2"],
                "evidence": [{"paper_id": "p1", "quote": "Quote from p1", "section": "abstract"}],
            }
        ],
    )
    new_state = await validate_grounding_node(state)
    assert len(new_state["rejected_claims"]) == 1
    assert "Theme is missing evidence quotes" in new_state["rejected_claims"][0]["validation_errors"][0]


@pytest.mark.asyncio
async def test_regression_gap_fabricated_quote_rejected():
    state = AgentState(
        synthesis_completed=True,
        papers=[{"paper_id": f"p{i}", "abstract": "abstract text", "url": f"http://p{i}"} for i in range(10)],
        claims=[],
        potential_gaps=[
            {
                "gap_id": "gap_1",
                "claim_id": "gap_claim",
                "aspect": "test",
                "papers_checked": 10,
                "coverage": [
                    {"paper_id": f"p{i}", "mentioned": (i == 0), "evidence_quote": "FAKE QUOTE"} for i in range(10)
                ],
                "scope_statement": "statement",
            }
        ],
        claim_candidates=[
            {
                "claim_id": "gap_claim",
                "claim_type": "potential_gap",
                "text": "Gap text",
                "supporting_paper_ids": ["p0"],
                "evidence": [{"paper_id": "p0", "quote": "FAKE QUOTE", "section": "abstract"}],
            }
        ],
    )
    new_state = await validate_grounding_node(state)
    assert len(new_state["rejected_claims"]) == 1
    assert "không tìm thấy trong abstract" in new_state["rejected_claims"][0]["validation_errors"][0]
