"""Recovery must terminate real graph paths without weakening evidence gates."""

from copy import deepcopy
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, StateGraph

from src.agents import graph
from src.agents.critic import CriticThresholds, RuleBasedCritic, build_critic
from src.agents.nodes import axiom
from src.agents.prompts.angle_shift import AngleShiftResult
from src.agents.recovery import best_snapshot, observe_progress, select_recovery
from src.agents.state import AgentState
from src.config import get_settings
from src.models.schemas.reviews import AxiomResultResponse, PotentialGapResponse
from src.services.budget import BudgetStatus
from src.services.jobs import _result_from_state


@pytest.fixture
def state():
    return {
        "execution_mode": "autonomous",
        "job_id": "recovery_test",
        "original_topic": "LLM reasoning",
        "normalized_question": "LLM reasoning",
        "search_query": "LLM reasoning",
        "run_started_at": datetime.now(UTC).isoformat(),
        "remedy_rounds": 0,
        "search_attempt": 1,
        "papers": [
            {"paper_id": f"p{i}", "title": f"Paper {i}", "abstract": "Source text", "year": 2020 + i % 5}
            for i in range(10)
        ],
        "claims": [
            {"claim_id": f"c{i}", "validation_status": "valid", "supporting_paper_ids": ["p0", "p1"]} for i in range(3)
        ],
        "references": [],
        "decisions": [],
        "rejected_claims": [],
        "sub_queries": ["LLM reasoning", "LLM proof", "LLM verification"],
        "query_history": ["LLM reasoning", "LLM proof", "LLM verification"],
        "gap_analysis_completed": True,
        "gap_verification_completed": True,
        "potential_gaps": [
            {
                "gap_id": "g1",
                "claim_id": "cg1",
                "aspect": "Proof checking",
                "verification_status": "counter_search_failed",
            }
        ],
    }


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "critic_min_verified_gaps", 1)
    monkeypatch.setattr(settings, "critic_no_progress_rounds", 2)
    monkeypatch.setattr(settings, "budget_max_angle_shifts", 2)
    monkeypatch.setattr(settings, "research_graph_enabled", False)
    monkeypatch.setattr(settings, "qdrant_enabled", False)
    monkeypatch.setattr(axiom, "_attach_gap_cards", lambda *_: None)
    status = BudgetStatus(True, None, 0, 0, 0, 1)
    monkeypatch.setattr(axiom, "build_budget_guard", lambda _: SimpleNamespace(check=lambda **_: status))


def critic(state):
    return RuleBasedCritic(CriticThresholds(min_verified_gaps=1)).assess(state)


def candidate(*, failed_source=False):
    return {
        "verification_status": "counter_evidence_candidate",
        "counter_evidence_candidates": [{"paper_id": "x", "abstract": "We explicitly exclude proof checking."}],
        "counter_evidence_adjudications": [
            {
                "paper_id": "x",
                "relation": "explicitly_excludes_gap",
                "quote_validated": True,
                "evidence_quote": "We explicitly exclude proof checking.",
            }
        ],
        "recent_activity_papers": [{"paper_id": "x"}],
        "counter_search_attempts": [{"failed_sources": ["s2"] if failed_source else [], "error": None}],
    }


def test_recent_candidate_can_clear_but_partial_provider_cannot(state):
    state["potential_gaps"] = [candidate()]
    assert critic(state).passed
    state["potential_gaps"] = [candidate(failed_source=True)]
    assert not critic(state).passed
    assert critic(state).next_remedy == "verify_gaps"


@pytest.mark.parametrize(
    "status,remedy",
    [
        ("counter_search_failed", "verify_gaps"),
        ("counter_search_incomplete", "verify_gaps"),
        ("counter_evidence_candidate", "verify_gaps"),
        ("contested", "verify_gaps"),
        ("internal_consistency_conflict", "synthesize_claims"),
        ("under_sampled", "refine_query"),
        ("counter_evidence_confirmed_by_abstract", "angle_shift"),
    ],
)
def test_gap_remedy_matches_cause(state, status, remedy):
    state["potential_gaps"][0]["verification_status"] = status
    verdict = critic(state)
    assert not verdict.passed
    assert verdict.next_remedy == remedy


def test_no_gap_requirement_allows_review_to_finish(state):
    assert RuleBasedCritic().assess(state).passed
    assert build_critic(get_settings()).assess(state).next_remedy == "verify_gaps"


def test_actual_corpus_deficiency_has_priority_over_pivot(state):
    state["papers"] = []
    state["potential_gaps"][0]["verification_status"] = "counter_evidence_confirmed_by_abstract"
    assert critic(state).next_remedy == "refine_query"


def test_stalled_under_sampling_does_not_claim_exhausted_hypotheses(state):
    state["potential_gaps"][0]["verification_status"] = "under_sampled"
    state["consecutive_no_progress"] = 2
    assert select_recovery(state, critic(state), patience=2, max_angles=2) == ("accept", "no_research_progress")


def test_progress_is_once_per_round_and_ignores_rewording_and_uuid(state):
    baseline = observe_progress(state, critic(state))
    state.update(baseline)
    state["remedy_rounds"] = 1
    state["query_history"].append("A differently worded query")
    state["potential_gaps"][0].update(
        gap_id="random_new_id", counter_searched_at="later", aspect="Proof checking renamed"
    )
    observed = observe_progress(state, critic(state))
    assert observed["consecutive_no_progress"] == 1
    state.update(observed)
    assert observe_progress(state, critic(state)) == observed
    state["remedy_rounds"] = 2
    state.update(observe_progress(state, critic(state)))
    assert state["consecutive_no_progress"] == 2
    assert select_recovery(state, critic(state), patience=2, max_angles=2) == ("accept", "no_research_progress")


def test_new_refutation_is_progress_but_reused_evidence_is_not(state):
    state.update(observe_progress(state, critic(state)))
    state["remedy_rounds"] = 1
    state["potential_gaps"][0].update(candidate())
    state["potential_gaps"][0]["counter_evidence_adjudications"][0]["relation"] = "directly_addresses_gap"
    state["potential_gaps"][0]["verification_status"] = "counter_evidence_confirmed_by_abstract"
    state.update(observe_progress(state, critic(state)))
    assert state["consecutive_no_progress"] == 0
    assert state["research_progress"][-1]["improvements"] == ["new_counterevidence_or_adjudication"]
    state["remedy_rounds"] = 2
    state["potential_gaps"][0].update(gap_id="g2", aspect="Same evidence in another label")
    assert observe_progress(state, critic(state))["consecutive_no_progress"] == 1


def test_more_papers_and_claims_do_not_hide_stalled_gap_target(state):
    state.update(observe_progress(state, critic(state)))
    state["remedy_rounds"] = 1
    state["papers"].append({"paper_id": "extra", "abstract": "Irrelevant to the unresolved counter-search"})
    state["claims"].append({"validation_status": "valid", "supporting_paper_ids": ["p0", "p1"]})
    assert observe_progress(state, critic(state))["consecutive_no_progress"] == 1


def test_later_negative_evidence_replaces_best_snapshot_for_same_question(state):
    state["potential_gaps"] = [candidate()]
    state["best_research_snapshot"] = best_snapshot(state, critic(state))
    state["potential_gaps"][0]["verification_status"] = "counter_evidence_confirmed_by_abstract"
    snapshot = best_snapshot(state, critic(state))
    assert snapshot["critic_verdict"]["passed"] is False


async def test_legacy_contested_is_reverified_once_and_archived(state, monkeypatch):
    state["potential_gaps"][0]["verification_status"] = "contested"
    search = AsyncMock(
        return_value={
            "verification_status": "not_refuted_by_counter_search",
            "counter_evidence_candidates": [],
            "recent_activity_papers": [{"paper_id": "near"}],
        }
    )
    monkeypatch.setattr(axiom, "run_counter_search", search)
    state.update(await axiom.verify_gaps_node(state))
    state.update(await axiom.verify_gaps_node(state))
    assert search.await_count == 1
    gap = state["potential_gaps"][0]
    assert gap["verification_status"] == "not_refuted_by_counter_search"
    assert gap["activity_status"] == "active"
    assert gap["verification_history"][0]["verification_status"] == "contested"


async def test_partial_provider_candidate_retries_search(state, monkeypatch):
    state["potential_gaps"][0].update(candidate(failed_source=True))
    search = AsyncMock(return_value={"verification_status": "counter_search_incomplete"})
    monkeypatch.setattr(axiom, "run_counter_search", search)
    result = await axiom.verify_gaps_node(state)
    assert search.await_count == 1
    assert result["potential_gaps"][0]["verification_status"] == "counter_search_incomplete"


def proposal():
    return AngleShiftResult(
        suggested_angle="LLM reasoning with proof checking under distribution shift",
        suggested_queries=[
            "LLM proof checking distribution shift",
            "LLM proof verifier out of distribution",
            "LLM verification shifted reasoning tasks",
        ],
        differentiation="Test verifier reliability under a changed distribution; the earlier evidence covers only the original setting.",
        required_terms=["reasoning"],
    )


async def test_angle_shift_keeps_scope_budget_history_and_archives_evidence(state, monkeypatch):
    state.update(remedy_rounds=7, search_attempt=9, required_terms=["LLM"], excluded_terms=["clinical"])
    original = deepcopy(state)
    invoke = AsyncMock(return_value=proposal())
    monkeypatch.setattr(axiom, "_StructuredLLMInvoker", lambda *_, **__: SimpleNamespace(ainvoke=invoke))
    result = await axiom.angle_shift_node(state)
    merged = {**state, **result}
    assert merged["original_topic"] == original["original_topic"]
    assert merged["remedy_rounds"] == 7 and merged["search_attempt"] == 9
    assert merged["query_history"] == original["query_history"]
    assert merged["active_research_question"] == proposal().suggested_angle
    assert merged["required_terms"] == ["LLM", "reasoning"]
    assert merged["excluded_terms"] == ["clinical"]
    assert merged["potential_gaps"] == []
    assert merged["angle_shift_history"][0]["snapshot"]["potential_gaps"] == original["potential_gaps"]
    assert graph.after_angle_shift(merged) == "search_academic_sources"
    assert state == original
    assert "proof checking" in axiom._research_question(merged)


async def test_angle_budget_rechecked_on_resume(state, monkeypatch):
    denied = BudgetStatus(False, "wall_clock_exhausted", 0, 0, 1, 999)
    monkeypatch.setattr(axiom, "build_budget_guard", lambda _: SimpleNamespace(check=lambda **_: denied))
    invoke = AsyncMock()
    monkeypatch.setattr(axiom, "_StructuredLLMInvoker", lambda *_, **__: SimpleNamespace(ainvoke=invoke))
    result = await axiom.angle_shift_node(state)
    assert result["stop_reason"] == "wall_clock_exhausted"
    assert graph.after_angle_shift({**state, **result}) == "finalize"
    invoke.assert_not_awaited()


@pytest.mark.parametrize(
    "mode,reason",
    [
        ("cap", "angle_shift_limit"),
        ("error", "angle_shift_failed"),
        ("repeat", "angle_shift_no_new_question"),
    ],
)
async def test_angle_terminal_paths_reach_graph_end(state, monkeypatch, mode, reason):
    if mode == "cap":
        state["angle_shift_count"] = 2
    answer = proposal()
    if mode == "repeat":
        answer.suggested_angle = state["original_topic"]
    invoke = AsyncMock(side_effect=RuntimeError("offline")) if mode == "error" else AsyncMock(return_value=answer)
    monkeypatch.setattr(axiom, "_StructuredLLMInvoker", lambda *_, **__: SimpleNamespace(ainvoke=invoke))
    builder = StateGraph(AgentState)
    builder.add_node("angle_shift", axiom.angle_shift_node)
    builder.add_node("finalize", axiom.finalize_node)
    builder.add_node("fail", axiom.fail_node)

    def unexpected_search(_):
        raise AssertionError("terminal angle must not search")

    builder.add_node("search_academic_sources", unexpected_search)
    builder.set_entry_point("angle_shift")
    builder.add_conditional_edges("angle_shift", graph.after_angle_shift)
    for node in ("finalize", "fail", "search_academic_sources"):
        builder.add_edge(node, END)
    app = builder.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": mode}}
    result = await app.ainvoke(state, config)
    assert result["stop_reason"] == reason
    assert (await app.aget_state(config)).next == ()
    if mode == "cap":
        invoke.assert_not_awaited()


async def test_stalled_verification_stops_real_graph_and_survives_checkpoint(state, monkeypatch):
    search = AsyncMock(return_value={"verification_status": "counter_search_failed"})
    monkeypatch.setattr(axiom, "run_counter_search", search)
    builder = StateGraph(AgentState)
    builder.add_node("human_review", axiom.human_review_node)
    builder.add_node("verify_gaps", axiom.verify_gaps_node)
    builder.add_node("finalize", axiom.finalize_node)
    builder.set_entry_point("human_review")
    builder.add_conditional_edges(
        "human_review",
        graph.after_human_review,
        {
            "verify_gaps": "verify_gaps",
            "finalize": "finalize",
        },
    )
    builder.add_edge("verify_gaps", "human_review")
    builder.add_edge("finalize", END)
    app = builder.compile(checkpointer=InMemorySaver(), interrupt_before=["verify_gaps"])
    config = {"configurable": {"thread_id": "stalled"}}
    await app.ainvoke(state, config)
    assert (await app.aget_state(config)).next == ("verify_gaps",)
    await app.ainvoke(None, config)
    assert (await app.aget_state(config)).next == ("verify_gaps",)
    result = await app.ainvoke(None, config)
    assert (await app.aget_state(config)).next == ()
    assert result["remedy_rounds"] == 2
    assert len(result["research_progress"]) == 3
    assert result["stop_reason"] == "no_research_progress"
    assert not result["critic_verdict"]["passed"]
    assert _result_from_state(result)["quality_status"] == "needs_remedy"
    assert search.await_count == 2


async def test_failed_angle_restores_coherent_review(state):
    state["_markdown_cache"] = {"p0": "Original full text"}
    state["snowball_pairs"] = [{"source_paper_id": "p0", "target_paper_id": "p1"}]
    state["best_research_snapshot"] = best_snapshot(state, critic(state))
    original = deepcopy(state)
    state.update(
        papers=[],
        claims=[],
        references=[],
        potential_gaps=[],
        angle_shift_count=1,
        active_research_question="A failed narrower question",
        error="No matching papers",
    )
    result = await axiom.fail_node(state)
    assert result["stop_reason"] == "angle_pipeline_failed"
    assert result["papers"] == original["papers"]
    assert result["claims"] == original["claims"]
    assert result["potential_gaps"] == original["potential_gaps"]
    assert result["active_research_question"] == original["original_topic"]
    assert not result["critic_verdict"]["passed"]
    assert "earlier results were retained" in result["scope_disclaimer"]
    assert result["_markdown_cache"] == original["_markdown_cache"]
    assert result["snowball_pairs"] == original["snowball_pairs"]


def test_response_keeps_recovery_audit():
    persisted = _result_from_state(
        {
            "stop_reason": "no_research_progress",
            "active_research_question": "Reasoning",
            "research_progress": [{"round": 1}],
            "angle_shift_history": [{"attempt": 1, "snapshot": {"papers": []}}],
            "critic_verdict": {"passed": False},
        }
    )
    response = AxiomResultResponse(
        **persisted,
        job_id="audit",
        status="approved",
        topic="Reasoning",
        review_summary={"total_claims": 0, "reviewed_claims": 0, "supported_claims": 0, "unsupported_claims": 0},
    )
    assert response.stop_reason == "no_research_progress"
    assert response.quality_status == "needs_remedy"
    assert response.research_progress == [{"round": 1}]
    assert response.angle_shift_history[0]["snapshot"] == {"papers": []}
    gap = PotentialGapResponse(
        gap_id="g",
        claim_id="c",
        aspect="a",
        papers_checked=10,
        coverage=[],
        scope_statement="s",
        verification_status="not_refuted_by_counter_search",
        activity_status="active",
    )
    assert gap.activity_status == "active"


async def test_production_graph_pivots_twice_without_replanning_or_resetting_budget(state, monkeypatch):
    original_papers = deepcopy(state["papers"])
    original_claims = deepcopy(state["claims"])
    plan = AsyncMock(return_value={})
    monkeypatch.setattr(graph, "plan_search_node", plan)

    async def passthrough(_):
        return {}

    for name in (
        "intent_guardrail",
        "review_subqueries",
        "assess_sources",
        "screen_papers",
        "snowball_expand",
        "review_papers",
        "validate_grounding",
    ):
        monkeypatch.setattr(graph, f"{name}_node", passthrough)

    searched = []

    async def search(current):
        searched.append(current.get("active_research_question") or current["original_topic"])
        assert current["original_topic"] == "LLM reasoning"
        return {
            "papers": original_papers,
            "search_attempt": current["search_attempt"] + 1,
            "query_history": list(dict.fromkeys([*current["query_history"], *current["sub_queries"]])),
        }

    async def extract(_):
        return {"claims": original_claims}

    async def synthesize(_):
        return {
            "synthesis_completed": True,
            "potential_gaps": [
                {
                    "gap_id": "closed",
                    "claim_id": "closed_claim",
                    "aspect": "Proof checking",
                    "verification_status": "counter_evidence_confirmed_by_abstract",
                }
            ],
        }

    monkeypatch.setattr(graph, "search_academic_sources_node", search)
    monkeypatch.setattr(graph, "extract_evidence_node", extract)
    monkeypatch.setattr(graph, "synthesize_claims_node", synthesize)
    monkeypatch.setattr(graph, "analyze_research_gaps_node", passthrough)
    answers = [proposal(), proposal()]
    answers[1].suggested_angle = "LLM reasoning with calibrated proof verifier abstention"
    answers[1].suggested_queries = [
        "LLM proof verifier abstention",
        "LLM proof checking selective prediction",
        "LLM reasoning verifier calibration",
    ]
    invoke = AsyncMock(side_effect=answers)
    monkeypatch.setattr(axiom, "_StructuredLLMInvoker", lambda *_, **__: SimpleNamespace(ainvoke=invoke))
    app = graph.build_graph().compile(checkpointer=InMemorySaver(), interrupt_before=["angle_shift"])
    state.update(
        intent="axiom",
        synthesis_completed=False,
        gap_analysis_completed=False,
        gap_verification_completed=False,
        max_search_attempts=51,
        search_attempt=0,
    )
    config = {"configurable": {"thread_id": "two_pivots"}, "recursion_limit": 100}
    await app.ainvoke(state, config)
    assert (await app.aget_state(config)).next == ("angle_shift",)
    await app.ainvoke(None, config)
    assert (await app.aget_state(config)).next == ("angle_shift",)
    result = await app.ainvoke(None, config)
    assert (await app.aget_state(config)).next == ()
    assert result["angle_shift_count"] == 2
    assert result["remedy_rounds"] == 2
    assert result["search_attempt"] == 3
    assert result["stop_reason"] == "angle_shift_limit"
    assert not result["critic_verdict"]["passed"]
    assert len(result["angle_shift_history"]) == 2
    assert len(result["query_history"]) == 9
    assert searched == ["LLM reasoning", answers[0].suggested_angle, answers[1].suggested_angle]
    assert invoke.await_count == 2
    plan.assert_awaited_once()


async def test_search_keeps_executed_query_history_across_angles(state, monkeypatch):
    search = AsyncMock(return_value=[])
    monkeypatch.setattr(axiom, "search_academic_sources", SimpleNamespace(ainvoke=search))
    state["sub_queries"] = ["new angle query"]
    result = await axiom.search_academic_sources_node(state)
    assert result["query_history"] == [*state["query_history"], "new angle query"]
    assert result["search_attempt"] == state["search_attempt"] + 1


async def test_budget_stop_preempts_pivot_at_human_gate(state, monkeypatch):
    state["potential_gaps"][0]["verification_status"] = "counter_evidence_confirmed_by_abstract"
    denied = BudgetStatus(False, "remedy_rounds_exhausted", 0, 0, 3, 1)
    monkeypatch.setattr(axiom, "build_budget_guard", lambda _: SimpleNamespace(check=lambda **_: denied))
    result = await axiom.human_review_node(state)
    assert graph.after_human_review({**state, **result}) == "finalize"
    assert result["stop_reason"] == "remedy_rounds_exhausted"
    assert not result["critic_verdict"]["passed"]


async def test_synthesis_remedy_invalidates_downstream_completion_flags(state):
    state["potential_gaps"][0]["verification_status"] = "internal_consistency_conflict"
    result = await axiom.human_review_node(state)
    assert result["critic_verdict"]["next_remedy"] == "synthesize_claims"
    assert result["gap_analysis_completed"] is False
    assert result["gap_verification_completed"] is False


async def test_terminal_notice_is_localized_and_idempotent(state):
    state.update(
        stop_reason="no_research_progress", response_language="Vietnamese", scope_disclaimer="Giới hạn corpus."
    )
    result = await axiom.finalize_node(state)
    assert "không bổ sung bằng chứng hữu ích" in result["scope_disclaimer"]
    assert result["scope_disclaimer"].startswith("Giới hạn corpus.")
    again = await axiom.finalize_node({**state, **result})
    assert again["scope_disclaimer"] == result["scope_disclaimer"]
    assert again["source_warnings"] == result["source_warnings"]


async def test_fresh_direct_quoted_evidence_still_blocks_gap(state, monkeypatch):
    from src.agents.prompts.research_gap import AbstractCounterEvidenceResult

    quote = "We evaluate proof checking under distribution shift with a calibrated verifier."
    search = AsyncMock(
        return_value={
            "verification_status": "counter_evidence_candidate",
            "counter_evidence_candidates": [{"paper_id": "x", "title": "Proof checking", "abstract": quote}],
            "recent_activity_papers": [{"paper_id": "x"}],
        }
    )
    invoke = AsyncMock(
        return_value=AbstractCounterEvidenceResult(
            decisions=[
                {
                    "paper_id": "x",
                    "relation": "directly_addresses_gap",
                    "evidence_quote": quote,
                }
            ]
        )
    )
    monkeypatch.setattr(axiom, "run_counter_search", search)
    monkeypatch.setattr(axiom, "_StructuredLLMInvoker", lambda *_, **__: SimpleNamespace(ainvoke=invoke))
    result = await axiom.verify_gaps_node(state)
    gap = result["potential_gaps"][0]
    assert gap["verification_status"] == "counter_evidence_confirmed_by_abstract"
    assert gap["activity_status"] == "active"
    assert not critic({**state, **result}).passed


async def test_refinement_receives_gap_evidence_and_active_question(state, monkeypatch):
    import json

    from src.agents.prompts.query_refinement import QueryRefinementResult

    state["active_research_question"] = "LLM reasoning under distribution shift"
    state["potential_gaps"][0].update(candidate())
    invoke = AsyncMock(
        return_value=QueryRefinementResult(
            diagnosis="Need more coverage of shifted inputs",
            sub_queries=proposal().suggested_queries,
        )
    )

    def invoker(prompt, *_args, **_kwargs):
        assert "gap_evidence" in prompt.input_variables
        return SimpleNamespace(ainvoke=invoke)

    monkeypatch.setattr(axiom, "_StructuredLLMInvoker", invoker)
    await axiom.refine_query_node(state)
    payload = invoke.await_args.args[0]
    assert state["active_research_question"] in payload["topic"]
    assert (
        json.loads(payload["gap_evidence"])[0]["counter_evidence_adjudications"][0]["relation"]
        == "explicitly_excludes_gap"
    )
