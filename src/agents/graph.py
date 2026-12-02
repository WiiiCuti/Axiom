import logging

from langgraph.graph import END, StateGraph

from src.agents.literature_policy import can_repair_screening
from src.agents.nodes.axiom import (
    analyze_research_gaps_node,
    angle_shift_node,
    assess_sources_node,
    corpus_query_node,
    extract_evidence_node,
    fail_node,
    finalize_node,
    general_knowledge_node,
    human_review_node,
    intent_guardrail_node,
    out_of_scope_node,
    plan_search_node,
    refine_query_node,
    review_papers_node,
    review_subqueries_node,
    revise_claims_node,
    screen_papers_node,
    search_academic_sources_node,
    snowball_expand_node,
    synthesize_claims_node,
    validate_grounding_node,
    verify_gaps_node,
)
from src.agents.state import AgentState
from src.config import get_settings

logger = logging.getLogger(__name__)


def after_assess_sources(state: AgentState) -> str:
    if state.get("error"):
        return "fail"
    papers = state.get("papers", [])
    attempt = state.get("search_attempt", 1)
    max_attempts = state.get("max_search_attempts") or min(get_settings().budget_max_remedy_rounds + 1, 4)
    if len(papers) == 0 and attempt >= max_attempts:
        return "fail"
    if len(papers) < 10 and attempt < max_attempts:
        return "refine_query"
    return "screen_papers"


def after_screen_papers(state: AgentState) -> str:
    """Execute after screen papers."""
    if can_repair_screening(state):
        return "refine_query"
    if state.get("error"):
        return "fail"
    # G3.1: a screened corpus first grows through citation-graph snowballing
    # (backward references + forward citations) before human review.
    return "snowball_expand"


def after_refine_query(state: AgentState) -> str:
    return "fail" if state.get("error") else "search_academic_sources"


def after_intent_guardrail(state: AgentState) -> str:
    intent = state.get("intent")
    if intent == "axiom":
        return "plan_search"
    if intent == "chat_corpus":
        return "corpus_query"
    if intent == "general_knowledge":
        return "general_knowledge"
    return "out_of_scope"


def after_extract_evidence(state: AgentState) -> str:
    if state.get("error"):
        return "fail"
    return "validate_grounding"


def after_validate_grounding(state: AgentState) -> str:
    if state.get("error"):
        return "fail"
    claims = state.get("claims", [])
    rejected = state.get("rejected_claims", [])
    grounding_revision = state.get("grounding_revision_attempt", 0)
    valid = [c for c in claims if c.get("validation_status") == "valid"]
    if len(valid) == 0:
        return "fail"
    if len(rejected) > 0 and grounding_revision == 0:
        return "revise_claims"
    next_node = "synthesize_claims"
    if state.get("synthesis_completed"):
        if not state.get("gap_analysis_completed"):
            next_node = "analyze_research_gaps"
        else:
            next_node = "human_review"
    logger.info(
        "graph_route from=validate_grounding to=%s synthesis_completed=%s gap_analysis_completed=%s valid_claims=%s",
        next_node,
        state.get("synthesis_completed"),
        state.get("gap_analysis_completed"),
        len(valid),
    )
    return next_node


def after_synthesize_claims(state: AgentState) -> str:
    if state.get("error"):
        return "fail"
    return "validate_grounding"


def after_human_review(state: AgentState) -> str:
    if state.get("error"):
        return "fail"
    decision = state.get("hitl_decision")
    if decision == "remedy":
        # Autonomous critic loop: route to the verdict's chosen repair node.
        # An unknown target falls through to finalize instead of crashing the run.
        verdict = state.get("critic_verdict") or {}
        remedy = verdict.get("next_remedy")
        if state.get("stop_reason") or (state.get("budget_status") or {}).get("allowed") is False:
            return "finalize"
        next_node = (
            remedy
            if remedy
            in (
                "refine_query",
                "revise_claims",
                "synthesize_claims",
                "analyze_research_gaps",
                "verify_gaps",
                "angle_shift",
            )
            else "finalize"
        )
        logger.info("graph_route from=human_review to=%s decision=remedy remedy=%s", next_node, remedy)
        return next_node
    review_revision = state.get("review_revision_attempt", 0)
    if decision == "approve":
        logger.info("graph_route from=human_review to=finalize decision=approve")
        return "finalize"
    if decision == "request_changes" and review_revision < 1:
        logger.info(
            "graph_route from=human_review to=revise_claims decision=request_changes revision=%s", review_revision
        )
        return "revise_claims"
    logger.info("graph_route from=human_review to=finalize decision=%s", decision)
    return "finalize"


def after_revise_claims(state: AgentState) -> str:
    if state.get("error"):
        return "fail"
    return "validate_grounding"


def after_angle_shift(state: AgentState) -> str:
    if state.get("error"):
        return "fail"
    return "finalize" if state.get("stop_reason") else "search_academic_sources"


def build_graph() -> StateGraph:
    graph = StateGraph(AgentState)

    graph.add_node("intent_guardrail", intent_guardrail_node)
    graph.add_node("out_of_scope", out_of_scope_node)
    graph.add_node("general_knowledge", general_knowledge_node)
    graph.add_node("corpus_query", corpus_query_node)
    graph.add_node("plan_search", plan_search_node)
    graph.add_node("review_subqueries", review_subqueries_node)
    graph.add_node("search_academic_sources", search_academic_sources_node)
    graph.add_node("assess_sources", assess_sources_node)
    graph.add_node("refine_query", refine_query_node)
    graph.add_node("angle_shift", angle_shift_node)
    graph.add_node("screen_papers", screen_papers_node)
    graph.add_node("snowball_expand", snowball_expand_node)
    graph.add_node("review_papers", review_papers_node)
    graph.add_node("extract_evidence", extract_evidence_node)
    graph.add_node("synthesize_claims", synthesize_claims_node)
    graph.add_node("analyze_research_gaps", analyze_research_gaps_node)
    graph.add_node("verify_gaps", verify_gaps_node)
    graph.add_node("validate_grounding", validate_grounding_node)
    graph.add_node("revise_claims", revise_claims_node)
    graph.add_node("human_review", human_review_node)
    graph.add_node("finalize", finalize_node)
    graph.add_node("fail", fail_node)

    graph.set_entry_point("intent_guardrail")

    graph.add_conditional_edges("intent_guardrail", after_intent_guardrail)
    graph.add_edge("out_of_scope", END)
    graph.add_edge("general_knowledge", END)
    graph.add_edge("corpus_query", END)
    graph.add_edge("plan_search", "review_subqueries")
    graph.add_edge("review_subqueries", "search_academic_sources")
    graph.add_edge("search_academic_sources", "assess_sources")
    graph.add_conditional_edges("assess_sources", after_assess_sources)
    graph.add_conditional_edges("refine_query", after_refine_query)
    graph.add_conditional_edges("angle_shift", after_angle_shift)
    graph.add_conditional_edges("screen_papers", after_screen_papers)
    graph.add_edge("snowball_expand", "review_papers")
    graph.add_edge("review_papers", "extract_evidence")
    graph.add_conditional_edges("extract_evidence", after_extract_evidence)
    graph.add_conditional_edges("validate_grounding", after_validate_grounding)
    graph.add_conditional_edges("synthesize_claims", after_synthesize_claims)
    graph.add_edge("analyze_research_gaps", "verify_gaps")
    graph.add_edge("verify_gaps", "human_review")
    graph.add_conditional_edges("revise_claims", after_revise_claims)
    graph.add_conditional_edges("human_review", after_human_review)
    graph.add_edge("finalize", END)
    graph.add_edge("fail", END)

    return graph


uncompiled_graph = build_graph()
