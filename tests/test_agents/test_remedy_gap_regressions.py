"""Regression coverage for remedy identity, evidence and verification reuse."""

import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from src.agents.critic import CriticThresholds, RuleBasedCritic
from src.agents.nodes import axiom
from src.agents.prompts.gap_synthesis import GapCoverageResult, GapSynthesisResult
from src.agents.prompts.research_gap import AbstractCounterEvidenceResult, GapNarrationResult
from src.config import get_settings


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(get_settings(), "qdrant_enabled", False)
    monkeypatch.setattr(get_settings(), "research_graph_enabled", False)
    monkeypatch.setattr(axiom, "_attach_gap_cards", lambda *_: None)


@pytest.fixture
def state():
    papers = [
        {
            "paper_id": f"p{i}",
            "title": f"Paper {i}",
            "abstract": "We study related systems in a different domain.",
            "url": f"https://example.org/{i}",
            "year": 2020 + i % 5,
            "authors": [],
        }
        for i in range(10)
    ]
    coverage = [{"paper_id": p["paper_id"], "mentioned": False, "evidence_quote": None} for p in papers]
    gap = {
        "gap_id": "gap_old",
        "claim_id": "claim_old",
        "aspect": "Intrinsic verification",
        "papers_checked": 10,
        "coverage": coverage,
        "scope_statement": axiom._gap_scope_statement("reasoning", "Intrinsic verification", coverage),
        "verification_status": "not_refuted_by_counter_search",
        "counter_search_query": "intrinsic verification",
        "reviewer_rationale": "Corpus-scoped finding.",
        "checked_paper_fingerprints": {p["paper_id"]: axiom._gap_paper_fingerprint(p) for p in papers},
    }
    return {
        "original_topic": "reasoning",
        "response_language": "English",
        "papers": papers,
        "potential_gaps": [gap],
        "sub_queries": ["q1", "q2", "q3"],
        "synthesis_completed": True,
        "claims": [],
        "claim_candidates": [],
        "references": [],
        "decisions": [],
    }


def install_invoker(monkeypatch, invoke):
    monkeypatch.setattr(axiom, "_StructuredLLMInvoker", lambda *a, **kw: SimpleNamespace(ainvoke=invoke))


@pytest.mark.parametrize("failure", [False, True])
async def test_analysis_reentry_and_fallback_preserve_status(monkeypatch, state, failure):
    gap = state["potential_gaps"][0]
    gap.pop("counter_search_query")
    gap.pop("reviewer_rationale")
    invoke = (
        AsyncMock(side_effect=RuntimeError("offline"))
        if failure
        else AsyncMock(
            return_value=GapNarrationResult(
                narrations=[{"gap_id": "gap_old", "counter_search_query": "q", "reviewer_rationale": "r"}]
            )
        )
    )
    install_invoker(monkeypatch, invoke)
    first = await axiom.analyze_research_gaps_node(state)
    second = await axiom.analyze_research_gaps_node({**state, **first})
    assert second["potential_gaps"] == first["potential_gaps"]
    assert second["potential_gaps"][0]["verification_status"] == "not_refuted_by_counter_search"
    assert invoke.await_count == 1


async def test_under_sampled_can_be_analyzed_after_more_queries(monkeypatch, state):
    state["potential_gaps"][0]["verification_status"] = "under_sampled"
    result = await axiom.analyze_research_gaps_node(state)
    assert result["potential_gaps"][0]["verification_status"] == "needs_counter_search"


async def test_legacy_gap_is_checked_once_before_reuse(monkeypatch, state):
    state["potential_gaps"][0].pop("checked_paper_fingerprints")
    invoke = AsyncMock(
        return_value=GapCoverageResult(
            coverage=[{"paper_id": p["paper_id"], "mentioned": False, "evidence_quote": ""} for p in state["papers"]]
        )
    )
    install_invoker(monkeypatch, invoke)
    gaps, candidates = await axiom._merge_remedy_gaps(state, state["papers"], "reasoning", [], [])
    again, _ = await axiom._merge_remedy_gaps(
        {**state, "potential_gaps": gaps, "claim_candidates": candidates}, state["papers"], "reasoning", [], []
    )
    assert invoke.await_count == 1
    assert again == gaps


@pytest.mark.parametrize(
    "relation,quote_validated",
    [
        ("insufficient_abstract", False),
        ("insufficient_abstract", True),
        ("unresolved", False),
        ("related_but_not_decisive", False),
        ("unknown", True),
        ("directly_addresses_gap", True),
    ],
)
def test_critic_does_not_clear_incomplete_evidence(state, relation, quote_validated):
    gap = state["potential_gaps"][0]
    gap.update(
        verification_status="counter_evidence_candidate",
        counter_evidence_candidates=[{"paper_id": "candidate"}],
        counter_evidence_adjudications=[
            {"paper_id": "candidate", "relation": relation, "quote_validated": quote_validated}
        ],
    )
    verdict = RuleBasedCritic(CriticThresholds(min_verified_gaps=1)).assess(state)
    assert verdict.signals["not_refuted_gaps"] == 0
    assert "NO_VERIFIED_GAPS" in [d.code for d in verdict.blocking]


@pytest.mark.parametrize("ids", [["a"], ["a", "a"], ["a", "b", "extra"]])
def test_critic_requires_exact_candidate_adjudication_set(state, ids):
    state["potential_gaps"][0].update(
        verification_status="counter_evidence_candidate",
        counter_evidence_candidates=[{"paper_id": "a"}, {"paper_id": "b"}],
        counter_evidence_adjudications=[
            {"paper_id": pid, "relation": "explicitly_excludes_gap", "quote_validated": True} for pid in ids
        ],
    )
    assert RuleBasedCritic().assess(state).signals["not_refuted_gaps"] == 0


@pytest.mark.parametrize("changed_scope", [False, True])
async def test_matched_gap_keeps_candidate_link_and_invalidates_changed_scope(state, changed_scope):
    original = deepcopy(state)
    proposed = {**state["potential_gaps"][0], "gap_id": "new_gap", "claim_id": "new_claim"}
    if changed_scope:
        proposed["scope_statement"] = "Limited coverage in a narrower benchmark setting."
    gaps, candidates = await axiom._merge_remedy_gaps(state, state["papers"], "reasoning", [proposed], [])
    assert gaps[0]["claim_id"] == candidates[0]["claim_id"] == "claim_old"
    assert candidates[0]["text"] == gaps[0]["scope_statement"]
    grounded = await axiom.validate_grounding_node({**state, "potential_gaps": gaps, "claim_candidates": candidates})
    assert grounded["potential_gaps"][0]["gap_id"] == "gap_old"
    assert not grounded["rejected_claims"]
    if changed_scope:
        assert gaps[0]["verification_status"] == "needs_counter_search"
        assert gaps[0]["verification_history"][-1]["verification_status"] == "not_refuted_by_counter_search"
    else:
        assert gaps[0]["verification_status"] == "not_refuted_by_counter_search"
    assert state == original


@pytest.mark.parametrize("change", ["add", "replace", "remove", "content"])
async def test_retained_gap_checks_only_changed_papers(monkeypatch, state, change):
    papers = deepcopy(state["papers"])
    changed_id = "new"
    if change in {"add", "replace"}:
        if change == "replace":
            papers.pop(0)
        papers.append({"paper_id": "new", "title": "New source", "abstract": "We investigate intrinsic verification."})
    elif change == "remove":
        papers.pop(0)
    else:
        changed_id = "p0"
        papers[0]["abstract"] = "We investigate intrinsic verification."

    async def check(payload):
        inputs = json.loads(payload["papers_text"])
        assert [p["paper_id"] for p in inputs] == [changed_id]
        return GapCoverageResult(
            coverage=[
                {"paper_id": changed_id, "mentioned": True, "evidence_quote": "We investigate intrinsic verification."}
            ]
        )

    invoke = AsyncMock(side_effect=check)
    install_invoker(monkeypatch, invoke)
    gaps, candidates = await axiom._merge_remedy_gaps(state, papers, "reasoning", [], [])
    gap = gaps[0]
    assert {c["paper_id"] for c in gap["coverage"]} == {p["paper_id"] for p in papers}
    assert gap["papers_checked"] == len(papers)
    assert gap["verification_status"] == "needs_counter_search"
    assert invoke.await_count == (0 if change == "remove" else 1)
    if change != "remove":
        assert candidates[0]["supporting_paper_ids"] == [changed_id]
        assert next(c for c in gap["coverage"] if c["paper_id"] == changed_id)["mentioned"] is True


async def test_fulltext_evidence_survives_retention(state):
    quote = "The full text investigates intrinsic verification."
    state["potential_gaps"][0]["coverage"][0].update(mentioned=True, evidence_quote=quote)
    state["claims"] = [
        {
            "claim_id": "claim_old",
            "evidence": [{"paper_id": "p0", "quote": quote, "source_level": "full_text", "section": "Results"}],
        }
    ]
    gaps, candidates = await axiom._merge_remedy_gaps(state, state["papers"], "reasoning", [], [])
    assert candidates[0]["evidence"][0]["source_level"] == "full_text"
    assert candidates[0]["evidence"][0]["section"] == "Results"
    # No existing Claim is needed to validate the reconstructed candidate.
    result = await axiom.validate_grounding_node(
        {**state, "claims": [], "potential_gaps": gaps, "claim_candidates": candidates}
    )
    assert len(result["potential_gaps"]) == 1
    assert result["rejected_claims"] == []


async def test_new_papers_can_disprove_retained_absence(monkeypatch, state):
    quote = "We investigate intrinsic verification."
    papers = [
        *state["papers"],
        *[{"paper_id": f"new{i}", "abstract": quote, "url": f"https://example.org/new{i}"} for i in range(3)],
    ]
    install_invoker(
        monkeypatch,
        AsyncMock(
            return_value=GapCoverageResult(
                coverage=[{"paper_id": f"new{i}", "mentioned": True, "evidence_quote": quote} for i in range(3)]
            )
        ),
    )
    gaps, candidates = await axiom._merge_remedy_gaps(state, papers, "reasoning", [], [])
    result = await axiom.validate_grounding_node(
        {**state, "papers": papers, "potential_gaps": gaps, "claim_candidates": candidates}
    )
    assert result["potential_gaps"] == []
    assert result["rejected_claims"][0]["validation_errors"] == [
        "Too many papers mention this aspect for it to be a gap"
    ]


@pytest.mark.parametrize("invalid", ["missing", "duplicate", "quote", "provider"])
async def test_bad_delta_coverage_cannot_manufacture_absence(monkeypatch, state, invalid):
    papers = [*state["papers"], {"paper_id": "new", "abstract": "We investigate intrinsic verification."}]
    row = {"paper_id": "new", "mentioned": True, "evidence_quote": "Fabricated statement about something else."}
    invoke = (
        AsyncMock(side_effect=RuntimeError("provider unavailable"))
        if invalid == "provider"
        else AsyncMock(
            return_value=GapCoverageResult(
                coverage=[] if invalid == "missing" else [row, row] if invalid == "duplicate" else [row]
            )
        )
    )
    install_invoker(monkeypatch, invoke)
    original = deepcopy(state)
    with pytest.raises((ValueError, RuntimeError)):
        await axiom._merge_remedy_gaps(state, papers, "reasoning", [], [])
    assert state == original


async def test_adjudication_retry_reuses_candidates_then_stops(monkeypatch, state):
    gap = state["potential_gaps"][0]
    quote = "We study related systems in a different domain."
    gap.update(
        verification_status="counter_evidence_candidate",
        counter_evidence_adjudication_error="outage",
        counter_evidence_candidates=[{"paper_id": "candidate", "abstract": quote}],
    )
    search = AsyncMock(side_effect=AssertionError("Must reuse retained metadata"))
    invoke = AsyncMock(
        return_value=AbstractCounterEvidenceResult(
            decisions=[{"paper_id": "candidate", "relation": "related_but_not_decisive", "evidence_quote": quote}]
        )
    )
    monkeypatch.setattr(axiom, "run_counter_search", search)
    install_invoker(monkeypatch, invoke)
    first = await axiom.verify_gaps_node(state)
    second = await axiom.verify_gaps_node({**state, **first})
    assert invoke.await_count == 1
    search.assert_not_awaited()
    assert "counter_evidence_adjudication_error" not in second["potential_gaps"][0]
    assert second["_ledger"][-1]["detail"]["reused"] == 1


async def test_ten_rounds_preserve_grounded_gap_without_repeated_search(monkeypatch, state):
    state["potential_gaps"][0]["verification_status"] = "needs_counter_search"
    # One existing, validated claim makes the normal synthesis branch run.
    state["claims"] = [
        {
            "claim_id": "base",
            "claim_type": "contribution",
            "text": "Corpus finding",
            "validation_status": "valid",
            "supporting_paper_ids": ["p0", "p1"],
            "evidence": [],
        }
    ]
    search = AsyncMock(
        return_value={
            "verification_status": "not_refuted_by_counter_search",
            "counter_search_attempts": [{"query": "q", "error": None}],
        }
    )
    monkeypatch.setattr(axiom, "run_counter_search", search)
    synthesis = AsyncMock(return_value=GapSynthesisResult(potential_gaps=[]))
    install_invoker(monkeypatch, synthesis)
    for round_number in range(10):
        state["remedy_rounds"] = round_number
        state.update(await axiom.synthesize_claims_node(state))
        state.update(await axiom.validate_grounding_node(state))
        state.update(await axiom.analyze_research_gaps_node(state))
        state.update(await axiom.verify_gaps_node(state))
        assert state["potential_gaps"][0]["claim_id"] == "claim_old"
        assert RuleBasedCritic().assess(state).signals["not_refuted_gaps"] == 1
    assert search.await_count == 1
    assert synthesis.await_count == 10  # No narration, coverage or adjudication call.
    assert state["_ledger"][-1]["detail"]["searched"] == 0
    assert state["_ledger"][-1]["detail"]["reused"] == 1


async def test_production_graph_reaches_ten_remedies_and_reports_budget_stop(monkeypatch, state):
    from src.agents import graph
    from src.services import jobs
    from src.services.budget import BudgetGuard

    monkeypatch.setattr(get_settings(), "budget_max_remedy_rounds", 10)
    monkeypatch.setattr(get_settings(), "critic_min_verified_gaps", 1)
    monkeypatch.setattr(BudgetGuard, "_spend", staticmethod(lambda **kw: 0.0))
    monkeypatch.setattr(jobs, "langfuse_graph_config", lambda **kw: {})
    state.update(execution_mode="autonomous", intent="axiom", search_attempt=1)
    state["potential_gaps"][0]["verification_status"] = "needs_counter_search"
    base_claims = [
        {
            "claim_id": f"base{i}",
            "claim_type": "contribution",
            "text": "Corpus finding",
            "validation_status": "valid",
            "supporting_paper_ids": ["p0", "p1"],
            "evidence": [],
        }
        for i in range(3)
    ]

    async def passthrough(current):
        return {}

    async def refine(current):
        return {
            "synthesis_completed": False,
            "gap_analysis_completed": False,
            "gap_verification_completed": False,
            "search_attempt": current["search_attempt"] + 1,
        }

    async def extract(current):
        return {"claims": base_claims, "claim_candidates": []}

    async def ground(current):
        # Extraction is stubbed; synthesis candidates use the real validator.
        if not current.get("synthesis_completed"):
            return {"claims": base_claims}
        return await axiom.validate_grounding_node(current)

    for name in (
        "intent_guardrail",
        "plan_search",
        "review_subqueries",
        "search_academic_sources",
        "assess_sources",
        "screen_papers",
        "snowball_expand",
        "review_papers",
    ):
        monkeypatch.setattr(graph, f"{name}_node", passthrough)
    monkeypatch.setattr(graph, "refine_query_node", refine)
    monkeypatch.setattr(graph, "extract_evidence_node", extract)
    monkeypatch.setattr(graph, "validate_grounding_node", ground)
    install_invoker(monkeypatch, AsyncMock(return_value=GapSynthesisResult(potential_gaps=[])))

    async def incremental_countersearch(*_):
        # Every round finds genuinely new retained evidence, so the progress
        # guard permits work while the global budget remains the hard ceiling.
        return {
            "verification_status": "counter_evidence_candidate",
            "counter_search_attempts": [{"failed_sources": ["s2"], "error": None}],
            "counter_evidence_candidates": [{"paper_id": f"candidate_{search.await_count}", "abstract": ""}],
        }

    search = AsyncMock(side_effect=incremental_countersearch)
    monkeypatch.setattr(axiom, "run_counter_search", search)
    state["synthesis_completed"] = False
    result = await graph.build_graph().compile().ainvoke(state, config=jobs._graph_config("stress", "run"))
    assert result["remedy_rounds"] == 10
    assert result["current_node"] == "finalize"
    assert result["critic_verdict"]["passed"] is False
    assert result["budget_status"]["allowed"] is False
    assert jobs._result_from_state(result)["quality_status"] == "needs_remedy"
    assert result["potential_gaps"][0]["gap_id"] == "gap_old"
    assert search.await_count == 11
