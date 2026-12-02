"""Verification tests for the multi-query foundation gate (improvement plan G3.2).

Campaign 4's worst failure was an absence claim measured on a single-query
corpus: "0/10 papers mention X" described the query's blind spots, not the
field. These tests pin the contract that a gap hypothesis may only be narrated,
counter-searched, and presented when the corpus was built from at least three
distinct queries:

- < 3 distinct queries  -> every gap is born ``under_sampled`` (no LLM call);
- >= 3 distinct queries -> normal narration + counter-search path;
- under_sampled gaps are skipped by verify_gaps and never enter the dossier;
- the critic counts them separately instead of looping on them forever;
- the read model accepts the new status (write/read vocabulary drift, cf.
  c0fdd73).
"""

from __future__ import annotations

from src.agents.critic import RuleBasedCritic
from src.agents.graph import uncompiled_graph
from src.agents.nodes.axiom import MIN_CORPUS_QUERIES, analyze_research_gaps_node
from src.models.schemas.reviews import PotentialGapResponse

GAP = {
    "gap_id": "gap_a",
    "claim_id": "claim_a",
    "aspect": "3D volumetric evaluation",
    "papers_checked": 10,
    "coverage": [],
    "scope_statement": "Trong 10 bài… chưa thấy đề cập.",
}


class _NoLLM:
    """Sentinel: narration must not run for an under-sampled corpus."""

    def __init__(self, *args, **kwargs):  # pragma: no cover - assertion below
        raise AssertionError("LLM must not be invoked for an under-sampled corpus")

    async def ainvoke(self, payload):  # pragma: no cover
        raise AssertionError("LLM must not be invoked for an under-sampled corpus")


def test_corpus_query_count_counts_distinct_sub_queries():
    from src.agents.nodes.axiom import corpus_query_count

    assert corpus_query_count({"sub_queries": ["a", "b", "a ", "c"]}) == 3
    # Falls back to query_history for runs without an approved plan.
    assert corpus_query_count({"query_history": ["q1", "q2"]}) == 2
    assert corpus_query_count({}) == 0


def test_gate_threshold_matches_the_plan():
    assert MIN_CORPUS_QUERIES == 3


async def test_single_query_corpus_marks_every_gap_under_sampled(monkeypatch):
    monkeypatch.setattr("src.agents.nodes.axiom._StructuredLLMInvoker", _NoLLM)
    result = await analyze_research_gaps_node(
        {
            "original_topic": "vision transformers",
            "sub_queries": ["only one query"],
            "potential_gaps": [dict(GAP)],
            "decisions": [],
            "_ledger": [],
        }
    )
    gap = result["potential_gaps"][0]
    assert gap["verification_status"] == "under_sampled"
    assert result["gap_analysis_completed"] is True
    decision = result["decisions"][-1]
    assert decision["action"] == "skip_potential_gaps"
    assert "under_sampled" in decision["reason"]
    entry = next(e for e in result["_ledger"] if e["stage"] == "analyze_research_gaps")
    assert entry["detail"]["queries"] == 1
    assert entry["detail"]["status"] == "under_sampled"


async def test_three_query_corpus_takes_the_normal_narration_path(monkeypatch):
    from src.agents.prompts.research_gap import GapNarration, GapNarrationResult

    class FakeInvoker:
        def __init__(self, prompt, model, label, job_id=None, node_name=None):
            pass

        async def ainvoke(self, payload):
            return GapNarrationResult(
                narrations=[
                    GapNarration(
                        gap_id="gap_a",
                        counter_search_query='"3D volumetric evaluation"',
                        reviewer_rationale="Corpus-scoped hypothesis.",
                    )
                ]
            )

    monkeypatch.setattr("src.agents.nodes.axiom._StructuredLLMInvoker", FakeInvoker)
    result = await analyze_research_gaps_node(
        {
            "original_topic": "vision transformers",
            "sub_queries": ["vit classification", "transformer ct mri", "medical imaging transformers"],
            "potential_gaps": [dict(GAP)],
            "decisions": [],
        }
    )
    gap = result["potential_gaps"][0]
    assert gap["verification_status"] == "needs_counter_search"
    assert gap["counter_search_query"] == '"3D volumetric evaluation"'


async def test_verify_gaps_skips_under_sampled_gaps(monkeypatch):
    from src.agents.nodes.axiom import verify_gaps_node

    async def unexpected(gap, topic, corpus_ids, service=None):  # pragma: no cover
        raise AssertionError("under_sampled gaps must not be counter-searched")

    monkeypatch.setattr("src.agents.nodes.axiom.run_counter_search", unexpected)
    result = await verify_gaps_node(
        {
            "original_topic": "topic",
            "potential_gaps": [{**GAP, "verification_status": "under_sampled"}],
            "references": [],
            "decisions": [],
        }
    )
    assert result["potential_gaps"][0]["verification_status"] == "under_sampled"
    assert result["gap_verification_completed"] is True


def test_result_payload_excludes_under_sampled_gaps_from_dossier():
    from src.services.jobs import _result_from_state

    result = _result_from_state(
        {
            "potential_gaps": [
                {**GAP, "verification_status": "not_refuted_by_counter_search"},
                {**GAP, "gap_id": "gap_b", "claim_id": "claim_b", "verification_status": "under_sampled"},
            ],
        }
    )
    statuses = [g["verification_status"] for g in result["potential_gaps"]]
    assert statuses == ["not_refuted_by_counter_search"]


def test_critic_counts_under_sampled_separately_without_unverified_loop():
    verdict = RuleBasedCritic().assess(
        {
            "papers": [{"paper_id": f"p{i}", "year": 2024} for i in range(10)],
            "claims": [
                {"claim_id": f"c{i}", "validation_status": "valid", "supporting_paper_ids": ["p0", "p1"]}
                for i in range(5)
            ],
            "rejected_claims": [],
            "potential_gaps": [
                {"verification_status": "under_sampled"},
                {"verification_status": "needs_counter_search"},
            ],
            "validation_warnings": [],
        }
    )
    signals = verdict.signals
    assert signals["under_sampled_gaps"] == 1
    assert signals["unverified_gaps"] == 1  # needs_counter_search stays actionable
    codes = [d.code for d in verdict.deficiencies]
    assert "UNDER_SAMPLED_CORPUS" in codes
    assert "UNVERIFIED_GAPS" in codes
    # Advisory only — it can never block the run by itself.
    assert verdict.passed is True


def test_read_model_accepts_under_sampled_status():
    response = PotentialGapResponse(
        **{**GAP, "verification_status": "under_sampled"},
    )
    assert response.verification_status == "under_sampled"


def test_graph_still_routes_gaps_through_analyze_then_verify():
    edges = set(uncompiled_graph.edges)
    assert ("analyze_research_gaps", "verify_gaps") in edges
    assert ("verify_gaps", "human_review") in edges
