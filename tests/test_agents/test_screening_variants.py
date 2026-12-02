"""Screening-selection variants and last-assessed carry-forward. No network, no LLM."""

from types import SimpleNamespace

import pytest

from src.agents.literature_policy import screening_policy, select_for_judge
from src.agents.nodes import axiom
from src.research_programs.literature_outcome import screening_evidence
from src.research_programs.service import ResearchProgramService
from tests.test_agents.test_program_literature_policy import program_state
from tests.test_agents.test_screening_top_k import candidates, install
from tests.test_services.test_exploratory_eligibility import assessed


def ranked(scores, cooc=()):
    return [
        {"paper_id": f"p{i}", "relevance_score": s, "retrieval_strategy": "cooccurrence" if i in cooc else None}
        for i, s in enumerate(scores)
    ]


def ids(papers):
    return [p["paper_id"] for p in papers]


def test_threshold_default_unchanged():
    assert screening_policy({"literature_context": {}}) == ("threshold", None)
    r = ranked([0.55, 0.41, 0.39, 0.3])
    assert ids(select_for_judge(r, "threshold", None, 0.4, 10)) == ["p0", "p1"]


def test_top_k_takes_k_highest_regardless_of_threshold():
    r = ranked([0.35 - i * 0.01 for i in range(20)])
    assert ids(select_for_judge(r, "top_k", 15, 0.4, 10)) == [f"p{i}" for i in range(15)]


def test_relative_uses_margin_floor_and_cap():
    r = ranked([0.55, 0.37, 0.36, 0.34, 0.2])
    assert ids(select_for_judge(r, "relative", None, 0.4, 10)) == ["p0", "p1", "p2"]
    low = ranked([0.3, 0.21, 0.19])  # floor 0.2 beats top - 0.2 = 0.1
    assert ids(select_for_judge(low, "relative", None, 0.4, 10)) == ["p0", "p1"]
    many = ranked([0.5] * 30)
    assert len(select_for_judge(many, "relative", None, 0.4, 10)) == 20
    assert select_for_judge([], "relative", None, 0.4, 10) == []


def test_strategy_aware_bypasses_threshold_only_for_cooccurrence_with_cap():
    r = ranked([0.5, 0.3, 0.29, 0.1], cooc={0, 2, 3})
    assert ids(select_for_judge(r, "strategy_aware", None, 0.4, 10)) == ["p0", "p2", "p3"]
    many = ranked([0.45] + [0.1] * 30, cooc=set(range(1, 31)))
    out = select_for_judge(many, "strategy_aware", None, 0.4, 10)
    assert len(out) == 1 + 15 and out[0]["paper_id"] == "p0"


@pytest.mark.parametrize("mode", ["relative", "strategy_aware"])
def test_new_modes_validate(mode):
    assert screening_policy({"literature_context": {"screening_mode": mode}}) == (mode, None)
    with pytest.raises(ValueError):
        screening_policy({"literature_context": {"screening_mode": mode, "screening_top_k": 3}})


@pytest.mark.asyncio
async def test_strategy_aware_node_sends_low_scoring_cooccurrence_paper(monkeypatch):
    calls = install(monkeypatch)
    papers = candidates()
    papers[1] = {**papers[1], "retrieval_strategy": "cooccurrence"}
    st = program_state(
        papers=papers,
        literature_context={"domain_terms": ["gas sensor"], "screening_mode": "strategy_aware"},
        search_attempt=2,
    )
    result = await axiom.screen_papers_node(st)
    diag = result["screening_diagnostics"]
    assert diag["judge_candidate_ids"] == [papers[1]["paper_id"]]
    assert any(c[0] == "judge" for c in calls)


def eligibility(diagnostics):
    stub = SimpleNamespace(_can_explore=lambda p, c: True)
    program = {"mission": {"allow_exploratory": True, "min_supporting_for_exploratory": 2}}
    return ResearchProgramService._exploratory_eligibility(
        stub, program, {"experiments": []}, {"diagnostics": diagnostics}
    )


@pytest.mark.asyncio
async def test_unassessed_final_pass_keeps_earlier_assessed_pass_for_eligibility(monkeypatch):
    install(monkeypatch)  # threshold mode, scores 0.3: nothing reaches the judge
    st = program_state(
        papers=candidates(),
        literature_context={"domain_terms": ["gas sensor"]},
        search_attempt=2,
        screening_diagnostics=assessed(direct=0, supporting=2),
    )
    result = await axiom.screen_papers_node(st)
    final = result["screening_diagnostics"]
    assert final["judge_submitted"] == 0 and not screening_evidence(final)["assessed"]
    assert final["last_assessed_screening"]["supporting"] == 2
    decision = eligibility(final)
    assert decision["eligible"] and decision["reason"] == "zero_direct_with_sufficient_supporting"
    # Carried forward again through a second unassessed pass.
    again = await axiom.screen_papers_node({**st, "screening_diagnostics": final})
    assert again["screening_diagnostics"]["last_assessed_screening"] == final["last_assessed_screening"]


@pytest.mark.asyncio
async def test_no_assessed_pass_is_not_eligible(monkeypatch):
    install(monkeypatch)
    st = program_state(papers=candidates(), literature_context={"domain_terms": ["gas sensor"]}, search_attempt=2)
    result = await axiom.screen_papers_node(st)
    final = result["screening_diagnostics"]
    assert final["last_assessed_screening"] is None
    decision = eligibility(final)
    assert not decision["eligible"] and decision["reason"] == "literature_not_assessed"
