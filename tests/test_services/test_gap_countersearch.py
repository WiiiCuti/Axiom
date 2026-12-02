"""Verification tests for the gap counter-search gate (G2.1).

The campaign-4 audit showed gaps are corpus-coverage hypotheses that were
acted on unverified: 6/6 gaps stayed ``needs_counter_search`` and the best
"gap" of the campaign (ViT on 3D volumetric imaging) was refuted by its own
expansion child finding 10 papers. These tests pin the contract that a gap
only becomes actionable after its own counter-search runs:

- lexical NEW paper found   -> counter_evidence_candidate (not a refutation)
- >=2 complete queries, no hit -> not_refuted_by_counter_search
- partial sources unavailable -> counter_search_incomplete
- sources unreachable       -> counter_search_failed (never a fake verdict)
- corpus coverage conflict  -> internal_consistency_conflict
- read model accepts every new status (write/read vocabulary drift, cf. c0fdd73)
- the graph routes gaps through verify_gaps before the report is composed
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from src.agents.graph import uncompiled_graph
from src.models.schemas.reviews import PotentialGapResponse
from src.services.gap_countersearch import counter_query_variants, run_counter_search

GAP_3D = {
    "gap_id": "gap_test_1",
    "claim_id": "claim_gap_1",
    "aspect": "Evaluation of Vision Transformers on volumetric medical imaging",
    "papers_checked": 10,
    "coverage": [],
    "scope_statement": "Trong 10 bài… chưa thấy đề cập.",
    "counter_search_query": '"vision transformer" volumetric medical imaging',
}

MATCHING_PAPER = {
    "paper_id": "W_new_1",
    "title": "Vision Transformers for Volumetric Medical Image Segmentation",
    "authors": ["A. Author"],
    "year": 2024,
    "doi": None,
    "url": "https://example.org/w1",
    "abstract": "We evaluate vision transformer models on volumetric medical imaging datasets.",
    "cited_by_count": 10,
    "is_open_access": True,
}


class _FakeSearch:
    """Deterministic stand-in for metadata-only counter-search."""

    def __init__(
        self,
        papers_by_result: list[list[dict]] | None = None,
        *,
        warnings_by_result: list[list[str]] | None = None,
        error: Exception | None = None,
    ):
        self.calls: list[str] = []
        self._papers_by_result = papers_by_result or []
        self._warnings_by_result = warnings_by_result or []
        self._error = error

    async def search_metadata_all_sources(self, topic: str, max_results: int):
        self.calls.append(topic)
        if self._error is not None:
            raise self._error
        batch = self._papers_by_result.pop(0) if self._papers_by_result else []
        warnings = self._warnings_by_result.pop(0) if self._warnings_by_result else []
        failed = [warning.split(":", 1)[0] for warning in warnings]
        successful = [source for source in ("openalex", "semantic_scholar", "arxiv") if source not in failed]
        return (
            list(batch),
            list(warnings),
            {
                "requested_query": topic,
                "executed_query": topic,
                "successful_sources": successful,
                "failed_sources": failed,
                "warnings": list(warnings),
                "result_count": len(batch),
            },
        )


def test_counter_query_variants_are_three_distinct_and_unbiased():
    variants = counter_query_variants(GAP_3D, "vision transformers for medical image classification")
    assert len(variants) >= 3
    assert len(set(variants)) == len(variants)
    assert all(variant.strip() for variant in variants)
    # The aspect-only variant must not carry the corpus query's bias — that
    # bias is exactly what blinded campaign 4 to the 3D literature.
    aspect_only = variants[-1]
    assert "classification" not in aspect_only


async def test_lexical_match_is_candidate_not_refutation(caplog):
    caplog.set_level(logging.INFO, logger="src.services.gap_countersearch")
    caplog.set_level(logging.INFO, logger="axiom.trace")
    service = _FakeSearch(papers_by_result=[[MATCHING_PAPER], [], []])
    verdict = await run_counter_search(GAP_3D, "vision transformers medical imaging", set(), service)
    assert verdict["verification_status"] == "counter_evidence_candidate"
    candidates = verdict["counter_evidence_candidates"]
    assert [p["paper_id"] for p in candidates] == ["W_new_1"]
    assert candidates[0]["found_by_query"]  # provenance: which query found it
    assert candidates[0]["abstract"] == MATCHING_PAPER["abstract"]
    assert candidates[0]["authors"] == MATCHING_PAPER["authors"]
    assert len(verdict["counter_search_attempts"]) == len(service.calls) >= 3
    assert "verdict=counter_evidence_candidate" in caplog.text
    assert "trace_event operation=counter_search event=started status=ok" in caplog.text
    assert "trace_event operation=counter_search event=completed status=counter_evidence_candidate" in caplog.text
    assert "topic_sha256=" in caplog.text
    assert "vision transformers medical imaging" not in caplog.text


async def test_negated_abstract_is_never_auto_refuted():
    negated = {
        **MATCHING_PAPER,
        "paper_id": "W_negated",
        "abstract": "We do not evaluate vision transformer models on volumetric medical imaging datasets.",
    }
    service = _FakeSearch(papers_by_result=[[negated], [], []])
    verdict = await run_counter_search(GAP_3D, "vision transformers medical imaging", set(), service)
    # Lexical retrieval may surface it, but Phase A has no semantic adjudicator.
    assert verdict["verification_status"] == "counter_evidence_candidate"
    assert [item["paper_id"] for item in verdict["counter_evidence_candidates"]] == ["W_negated"]


async def test_related_work_only_match_is_never_auto_refuted():
    related_work = {
        **MATCHING_PAPER,
        "paper_id": "W_related_work",
        "abstract": "Related work discusses vision transformers for volumetric medical imaging datasets, but this paper evaluates none.",
    }
    service = _FakeSearch(papers_by_result=[[related_work], [], []])
    verdict = await run_counter_search(GAP_3D, "vision transformers medical imaging", set(), service)
    assert verdict["verification_status"] == "counter_evidence_candidate"
    assert [item["paper_id"] for item in verdict["counter_evidence_candidates"]] == ["W_related_work"]


async def test_corpus_paper_without_coverage_conflict_is_not_counterevidence():
    service = _FakeSearch(papers_by_result=[[MATCHING_PAPER], [MATCHING_PAPER], []])
    verdict = await run_counter_search(GAP_3D, "vision transformers medical imaging", {"W_new_1"}, service)
    assert verdict["verification_status"] == "not_refuted_by_counter_search"
    assert verdict["counter_evidence_candidates"] == []


async def test_corpus_coverage_conflict_is_recorded():
    gap = {**GAP_3D, "coverage": [{"paper_id": "W_new_1", "mentioned": False, "evidence_quote": None}]}
    service = _FakeSearch(papers_by_result=[[MATCHING_PAPER], [], []])
    verdict = await run_counter_search(gap, "vision transformers medical imaging", {"W_new_1"}, service)
    assert verdict["verification_status"] == "internal_consistency_conflict"
    assert [p["paper_id"] for p in verdict["internal_consistency_conflicts"]] == ["W_new_1"]


async def test_not_refuted_when_complete_queries_find_nothing_relevant():
    service = _FakeSearch(papers_by_result=[[], [], []])
    verdict = await run_counter_search(GAP_3D, "vision transformers medical imaging", set(), service)
    assert verdict["verification_status"] == "not_refuted_by_counter_search"
    assert verdict["counter_evidence_candidates"] == []
    assert all(
        a["result_count"] == 0 and a["error"] is None and a["executed_query"]
        for a in verdict["counter_search_attempts"]
    )


async def test_partial_source_failure_is_incomplete_and_recorded():
    warnings = ["semantic_scholar: rate limited"]
    service = _FakeSearch(papers_by_result=[[], [], []], warnings_by_result=[warnings, warnings, warnings])
    verdict = await run_counter_search(GAP_3D, "vision transformers medical imaging", set(), service)
    assert verdict["verification_status"] == "counter_search_incomplete"
    assert all(a["failed_sources"] == ["semantic_scholar"] for a in verdict["counter_search_attempts"])


async def test_all_source_warnings_never_become_absence_verdict():
    warnings = ["openalex: down", "semantic_scholar: down", "arxiv: down"]
    service = _FakeSearch(papers_by_result=[[], [], []], warnings_by_result=[warnings, warnings, warnings])
    verdict = await run_counter_search(GAP_3D, "vision transformers medical imaging", set(), service)
    assert verdict["verification_status"] == "counter_search_failed"


async def test_counter_search_failed_when_all_queries_error():
    service = _FakeSearch(error=RuntimeError("S2 throttled"))
    verdict = await run_counter_search(GAP_3D, "vision transformers medical imaging", set(), service)
    assert verdict["verification_status"] == "counter_search_failed"
    assert all(a["error"] for a in verdict["counter_search_attempts"])


RECENT_YEAR = __import__("datetime").date.today().year + 1  # luôn "năm hiện tại trở đi"


async def test_not_refuted_gap_carries_nearest_neighbours_and_recent_activity():
    # Near-miss paper calibrated against the live ranker: scores 0.27-0.33 on
    # every query variant — topical, but below the refute floor (0.35), and
    # published "this year" so it must flag active work (G2.2).
    near_miss = {
        "paper_id": "W_near",
        "title": "Vision Transformers in Clinical Notes",
        "authors": [],
        "year": RECENT_YEAR,
        "doi": None,
        "url": "https://example.org/near",
        "abstract": "Clinical notes study overview.",
        "cited_by_count": 2,
        "is_open_access": True,
    }
    service = _FakeSearch(papers_by_result=[[near_miss], [near_miss], []])
    verdict = await run_counter_search(GAP_3D, "vision transformers medical imaging", set(), service)
    assert verdict["verification_status"] == "not_refuted_by_counter_search"
    ids = [p["paper_id"] for p in verdict["nearest_papers"]]
    assert "W_near" in ids
    recent_ids = [p["paper_id"] for p in verdict["recent_activity_papers"]]
    assert "W_near" in recent_ids


async def test_nearest_neighbours_exclude_corpus_papers():
    in_corpus = dict(MATCHING_PAPER, paper_id="W_corpus", title="Vision Transformers volumetric medical imaging corpus")
    service = _FakeSearch(papers_by_result=[[in_corpus], [in_corpus], []])
    verdict = await run_counter_search(GAP_3D, "vision transformers medical imaging", {"W_corpus"}, service)
    assert verdict["verification_status"] == "not_refuted_by_counter_search"
    assert "W_corpus" not in [p["paper_id"] for p in verdict["nearest_papers"]]


async def test_positioning_statement_attached_to_not_refuted_gap(monkeypatch):
    from src.agents.nodes.axiom import _position_not_refuted_gaps

    class _FakeInvoker:
        def __init__(self, prompt, model, label, job_id=None, node_name=None):
            pass

        async def ainvoke(self, payload):
            from src.agents.prompts.research_gap import GapPositioning, GapPositioningResult

            return GapPositioningResult(
                positionings=[
                    GapPositioning(
                        gap_id="gap_a",
                        positioning_statement="Closest work covers X; the remaining difference is Y on population Z.",
                    )
                ]
            )

    monkeypatch.setattr("src.agents.nodes.axiom._StructuredLLMInvoker", _FakeInvoker)
    gap = {
        "gap_id": "gap_a",
        "aspect": "A",
        "coverage": [],
        "scope_statement": "s",
        "verification_status": "not_refuted_by_counter_search",
        "nearest_papers": [
            {"paper_id": "W_near", "title": "Closest work", "year": 2023, "relevance_score": 0.3, "found_by_query": "q"}
        ],
    }
    await _position_not_refuted_gaps({"job_id": "artifact"}, [gap], "vision transformers")
    assert gap["positioning_statement"].startswith("Closest work covers")


async def test_positioning_fails_open_without_llm(monkeypatch):
    from src.agents.nodes.axiom import _position_not_refuted_gaps

    class _BrokenInvoker:
        def __init__(self, prompt, model, label, job_id=None, node_name=None):
            pass

        async def ainvoke(self, payload):
            raise RuntimeError("provider down")

    monkeypatch.setattr("src.agents.nodes.axiom._StructuredLLMInvoker", _BrokenInvoker)
    gap = {
        "gap_id": "gap_a",
        "aspect": "A",
        "coverage": [],
        "scope_statement": "s",
        "verification_status": "not_refuted_by_counter_search",
        "nearest_papers": [
            {"paper_id": "W_near", "title": "Closest work", "year": 2023, "relevance_score": 0.3, "found_by_query": "q"}
        ],
    }
    await _position_not_refuted_gaps({"job_id": "artifact"}, [gap], "vision transformers")
    # The protocol-bound absence result stays usable, without a defence claim.
    assert gap["verification_status"] == "not_refuted_by_counter_search"
    assert "positioning_statement" not in gap


async def test_verify_gaps_node_updates_state_ledger_without_auto_ingesting_candidates(monkeypatch, caplog):
    from src.agents.nodes.axiom import verify_gaps_node

    caplog.set_level(logging.INFO, logger="src.agents.nodes.axiom")

    async def fake_run(gap, topic, corpus_ids, service=None):
        if gap["gap_id"] == "gap_a":
            return {
                "verification_status": "not_refuted_by_counter_search",
                "counter_search_attempts": [{"query": "q", "results": 0, "relevant": 0, "error": None}],
                "counter_evidence_candidates": [],
                "counter_searched_at": "2026-08-22T00:00:00+00:00",
            }
        return {
            "verification_status": "counter_evidence_candidate",
            "counter_search_attempts": [{"query": "q2", "results": 5, "relevant": 1, "error": None}],
            "counter_evidence_candidates": [
                {
                    "paper_id": "W_ref_1",
                    "title": "3D Vision Transformer Evaluation",
                    "year": 2023,
                    "url": "https://example.org/r1",
                    "source": "openalex",
                    "found_by_query": "q2",
                    "relevance_score": 0.62,
                }
            ],
            "counter_searched_at": "2026-08-22T00:00:00+00:00",
        }

    monkeypatch.setattr("src.agents.nodes.axiom.run_counter_search", fake_run)
    state = {
        "original_topic": "vision transformers",
        "papers": [{"paper_id": "p1", "title": "t", "year": 2024, "url": "u"}],
        "references": [],
        "potential_gaps": [
            {"gap_id": "gap_a", "aspect": "A", "coverage": [], "verification_status": "needs_counter_search"},
            {"gap_id": "gap_b", "aspect": "B", "coverage": [], "verification_status": "needs_counter_search"},
        ],
        "decisions": [],
    }
    result = await verify_gaps_node(state)

    statuses = {g["gap_id"]: g["verification_status"] for g in result["potential_gaps"]}
    # A candidate with no abstract cannot refute the gap; with a single (sub-protocol) attempt
    # the counter-search is reported as incomplete, never as refuting evidence.
    assert statuses == {"gap_a": "not_refuted_by_counter_search", "gap_b": "counter_search_incomplete"}
    assert result["potential_gaps"][1]["counter_evidence_adjudications"][0]["relation"] == "insufficient_abstract"
    # Phase A keeps lexical candidates out of references until adjudication.
    assert result["references"] == []
    ledger = [entry for entry in result["_ledger"] if entry["stage"] == "verify_gaps"]
    assert len(ledger) == 1
    assert ledger[0]["received"] == 2 and ledger[0]["emitted"] == 2
    assert ledger[0]["dropped"] == {}
    assert ledger[0]["detail"]["counter_search_incomplete"] == 1
    assert ledger[0]["detail"]["not_refuted_by_counter_search"] == 1
    assert ledger[0]["unexplained"] == 0
    assert result["gap_verification_completed"] is True
    assert "gap_id=gap_a" in caplog.text
    assert "gap_id=gap_b" in caplog.text


async def test_finalize_uses_database_url_from_settings_instance(monkeypatch):
    from src.agents.nodes import axiom

    captured: dict[str, str] = {}

    class _Bridge:
        def __init__(self, database_url: str):
            captured["database_url"] = database_url

        async def seal_and_enqueue(self, **_kwargs):
            return {"corpus_version_id": "corpus_1", "corpus_build_job_id": "rjob_1"}

    monkeypatch.setattr(
        axiom,
        "get_settings",
        lambda: SimpleNamespace(
            research_graph_enabled=True,
            product_database_url="",
            database_url="postgresql://test-db/axiom",
        ),
    )
    monkeypatch.setattr("src.services.axiom_corpus_bridge.AxiomCorpusBridge", _Bridge)

    result = await axiom.finalize_node(
        {
            "project_id": "prj_1",
            "user_id": "user_1",
            "job_id": "job_1",
            "execution_mode": "autonomous",
            "papers": [],
            "decisions": [],
        }
    )

    assert captured["database_url"] == "postgresql://test-db/axiom"
    assert result["corpus_version_id"] == "corpus_1"


async def test_abstract_adjudication_confirms_only_a_quoted_direct_relation(monkeypatch):
    from src.agents.nodes.axiom import verify_gaps_node
    from src.agents.prompts.research_gap import AbstractCounterEvidenceDecision, AbstractCounterEvidenceResult

    async def fake_run(gap, topic, corpus_ids, service=None):
        return {
            "verification_status": "counter_evidence_candidate",
            "counter_search_attempts": [],
            "counter_evidence_candidates": [MATCHING_PAPER],
            "nearest_papers": [],
            "recent_activity_papers": [],
        }

    class _FakeInvoker:
        def __init__(self, *args, **kwargs):
            pass

        async def ainvoke(self, payload):
            return AbstractCounterEvidenceResult(
                decisions=[
                    AbstractCounterEvidenceDecision(
                        paper_id="W_new_1",
                        relation="directly_addresses_gap",
                        evidence_quote="We evaluate vision transformer models on volumetric medical imaging datasets.",
                    )
                ]
            )

    monkeypatch.setattr("src.agents.nodes.axiom.run_counter_search", fake_run)
    monkeypatch.setattr("src.agents.nodes.axiom._StructuredLLMInvoker", _FakeInvoker)
    result = await verify_gaps_node(
        {
            "original_topic": "vision transformers medical imaging",
            "papers": [],
            "references": [],
            "potential_gaps": [{**GAP_3D, "verification_status": "needs_counter_search"}],
            "decisions": [],
        }
    )

    gap = result["potential_gaps"][0]
    assert gap["verification_status"] == "counter_evidence_confirmed_by_abstract"
    assert gap["counter_evidence_adjudications"] == [
        {
            "paper_id": "W_new_1",
            "relation": "directly_addresses_gap",
            "evidence_quote": MATCHING_PAPER["abstract"],
            "quote_validated": True,
        }
    ]
    # Phase B confirms the retained abstract only; it still does not ingest it.
    assert result["references"] == []
    ledger = next(entry for entry in result["_ledger"] if entry["stage"] == "verify_gaps")
    assert ledger["emitted"] == 1
    assert ledger["dropped"] == {}
    assert ledger["detail"]["counter_evidence_confirmed_by_abstract"] == 1
    assert ledger["dropped"].get("counter_evidence_candidate", 0) == 0
    assert "1 confirmed by abstract" in result["decisions"][-1]["reason"]


async def test_abstract_adjudication_rejects_hallucinated_quote(monkeypatch):
    from src.agents.nodes.axiom import verify_gaps_node
    from src.agents.prompts.research_gap import AbstractCounterEvidenceDecision, AbstractCounterEvidenceResult

    async def fake_run(gap, topic, corpus_ids, service=None):
        return {
            "verification_status": "counter_evidence_candidate",
            "counter_search_attempts": [],
            "counter_evidence_candidates": [MATCHING_PAPER],
            "nearest_papers": [],
            "recent_activity_papers": [],
        }

    class _FakeInvoker:
        def __init__(self, *args, **kwargs):
            pass

        async def ainvoke(self, payload):
            return AbstractCounterEvidenceResult(
                decisions=[
                    AbstractCounterEvidenceDecision(
                        paper_id="W_new_1",
                        relation="directly_addresses_gap",
                        evidence_quote="This paper definitively closes the gap.",
                    )
                ]
            )

    monkeypatch.setattr("src.agents.nodes.axiom.run_counter_search", fake_run)
    monkeypatch.setattr("src.agents.nodes.axiom._StructuredLLMInvoker", _FakeInvoker)
    result = await verify_gaps_node(
        {
            "original_topic": "vision transformers medical imaging",
            "papers": [],
            "references": [],
            "potential_gaps": [{**GAP_3D, "verification_status": "needs_counter_search"}],
            "decisions": [],
        }
    )

    gap = result["potential_gaps"][0]
    assert gap["verification_status"] == "counter_evidence_candidate"
    assert gap["counter_evidence_adjudications"][0]["relation"] == "unresolved"
    assert gap["counter_evidence_adjudications"][0]["quote_validated"] is False


async def test_abstract_adjudication_keeps_negative_relation_as_candidate(monkeypatch):
    from src.agents.nodes.axiom import verify_gaps_node
    from src.agents.prompts.research_gap import AbstractCounterEvidenceDecision, AbstractCounterEvidenceResult

    excluded = {
        **MATCHING_PAPER,
        "abstract": "We do not evaluate vision transformer models on volumetric medical imaging datasets.",
    }

    async def fake_run(gap, topic, corpus_ids, service=None):
        return {
            "verification_status": "counter_evidence_candidate",
            "counter_search_attempts": [],
            "counter_evidence_candidates": [excluded],
            "nearest_papers": [],
            "recent_activity_papers": [],
        }

    class _FakeInvoker:
        def __init__(self, *args, **kwargs):
            pass

        async def ainvoke(self, payload):
            return AbstractCounterEvidenceResult(
                decisions=[
                    AbstractCounterEvidenceDecision(
                        paper_id="W_new_1",
                        relation="explicitly_excludes_gap",
                        evidence_quote=excluded["abstract"],
                    )
                ]
            )

    monkeypatch.setattr("src.agents.nodes.axiom.run_counter_search", fake_run)
    monkeypatch.setattr("src.agents.nodes.axiom._StructuredLLMInvoker", _FakeInvoker)
    result = await verify_gaps_node(
        {
            "original_topic": "vision transformers medical imaging",
            "papers": [],
            "references": [],
            "potential_gaps": [{**GAP_3D, "verification_status": "needs_counter_search"}],
            "decisions": [],
        }
    )

    gap = result["potential_gaps"][0]
    assert gap["verification_status"] == "counter_evidence_candidate"
    assert gap["counter_evidence_adjudications"][0]["relation"] == "explicitly_excludes_gap"


async def test_abstract_adjudication_failure_never_promotes_candidate(monkeypatch):
    from src.agents.nodes.axiom import _adjudicate_counter_evidence

    class _BrokenInvoker:
        def __init__(self, *args, **kwargs):
            pass

        async def ainvoke(self, payload):
            raise RuntimeError("provider unavailable")

    gap = {
        **GAP_3D,
        "verification_status": "counter_evidence_candidate",
        "counter_evidence_candidates": [MATCHING_PAPER],
    }
    monkeypatch.setattr("src.agents.nodes.axiom._StructuredLLMInvoker", _BrokenInvoker)
    await _adjudicate_counter_evidence(gap, "vision transformers medical imaging", {})

    assert gap["verification_status"] == "counter_evidence_candidate"
    assert "RuntimeError: provider unavailable" in gap["counter_evidence_adjudication_error"]
    assert "counter_evidence_adjudications" not in gap


async def test_verify_gaps_node_is_idempotent_for_settled_gaps(monkeypatch):
    from src.agents.nodes.axiom import verify_gaps_node

    async def unexpected(gap, topic, corpus_ids, service=None):  # pragma: no cover
        raise AssertionError("settled gaps must not be re-searched")

    monkeypatch.setattr("src.agents.nodes.axiom.run_counter_search", unexpected)
    settled = {"gap_id": "gap_a", "aspect": "A", "coverage": [], "verification_status": "not_refuted_by_counter_search"}
    result = await verify_gaps_node(
        {
            "original_topic": "topic",
            "potential_gaps": [settled],
            "references": [],
            "decisions": [],
        }
    )
    assert result["potential_gaps"][0]["verification_status"] == "not_refuted_by_counter_search"
    assert result["gap_verification_completed"] is True


def test_graph_routes_gaps_through_verify_before_human_review():
    assert "verify_gaps" in uncompiled_graph.nodes
    edges = set(uncompiled_graph.edges)
    assert ("analyze_research_gaps", "verify_gaps") in edges
    assert ("verify_gaps", "human_review") in edges
    assert "compose_literature_review" not in uncompiled_graph.nodes


@pytest.mark.parametrize(
    "status",
    [
        "needs_counter_search",
        "not_refuted_by_counter_search",
        "counter_evidence_candidate",
        "counter_evidence_confirmed_by_abstract",
        "counter_search_failed",
        "counter_search_incomplete",
        "internal_consistency_conflict",
    ],
)
def test_read_model_accepts_every_write_status(status):
    # Write/read vocabulary drift 500'd entire runs twice before (c0fdd73).
    gap = {
        "gap_id": "g",
        "claim_id": "c",
        "aspect": "a",
        "papers_checked": 1,
        "coverage": [],
        "scope_statement": "s",
        "verification_status": status,
        "counter_search_attempts": [{"query": "q", "results": 0, "relevant": 0, "error": None}],
        "counter_evidence_candidates": [{"paper_id": "x", "title": "t"}],
        "nearest_papers": [{"paper_id": "n", "title": "nearest", "relevance_score": 0.3}],
        "recent_activity_papers": [],
        "positioning_statement": "Neighbours cover X; the remaining difference is Y.",
    }
    response = PotentialGapResponse(**gap)
    assert response.verification_status == status
    assert response.counter_search_attempts is not None
    assert response.positioning_statement is not None


def test_critic_separates_not_refuted_candidates_and_unverified():
    from src.agents.critic import RuleBasedCritic

    verdict = RuleBasedCritic().assess(
        {
            "papers": [{"paper_id": f"p{i}", "year": 2024} for i in range(10)],
            "claims": [
                {"claim_id": f"c{i}", "validation_status": "valid", "supporting_paper_ids": ["p0", "p1"]}
                for i in range(5)
            ],
            "rejected_claims": [],
            "potential_gaps": [
                {"verification_status": "not_refuted_by_counter_search"},
                {"verification_status": "counter_evidence_candidate"},
                {"verification_status": "counter_search_failed"},
            ],
            "validation_warnings": [],
        }
    )
    signals = verdict.signals
    assert signals["not_refuted_gaps"] == 1
    assert signals["counter_evidence_candidate_gaps"] == 1
    assert signals["unverified_gaps"] == 1  # source failure stays unverified
    codes = [d.code for d in verdict.deficiencies]
    assert "UNVERIFIED_GAPS" in codes


def test_critic_accepts_adjudicated_candidate_without_decisive_counterevidence():
    from src.agents.critic import CriticThresholds, RuleBasedCritic

    critic = RuleBasedCritic(thresholds=CriticThresholds(min_verified_gaps=1))
    verdict = critic.assess(
        {
            "papers": [{"paper_id": f"p{i}", "year": 2024} for i in range(10)],
            "claims": [
                {"claim_id": f"c{i}", "validation_status": "valid", "supporting_paper_ids": ["p0", "p1"]}
                for i in range(5)
            ],
            "rejected_claims": [],
            "potential_gaps": [
                {
                    "verification_status": "counter_evidence_candidate",
                    "counter_evidence_candidates": [{"paper_id": "cand_1"}],
                    "counter_evidence_adjudications": [
                        {
                            "paper_id": "cand_1",
                            "relation": "related_but_not_decisive",
                            "quote_validated": True,
                        }
                    ],
                }
            ],
            "validation_warnings": [],
        }
    )
    signals = verdict.signals
    assert signals["not_refuted_gaps"] == 1
    codes = [d.code for d in verdict.deficiencies]
    assert "NO_VERIFIED_GAPS" not in codes
    assert verdict.passed is True


def _near_miss_paper(paper_id: str, *, publication_date: str | None = None) -> dict:
    """Topical near miss (lexical 0.27–0.33 on every variant — below refute floor)."""
    return {
        "paper_id": paper_id,
        "title": "Vision Transformers in Clinical Notes",
        "authors": [],
        "year": int(publication_date[:4]) if publication_date else RECENT_YEAR,
        "doi": None,
        "url": f"https://example.org/{paper_id}",
        "abstract": "Clinical notes study overview.",
        "cited_by_count": 2,
        "is_open_access": True,
        **({"publication_date": publication_date} if publication_date else {}),
    }


async def test_freshness_window_uses_month_precision_not_calendar_year():
    from datetime import date, timedelta

    fresh = _near_miss_paper("W_fresh", publication_date=str(date.today() - timedelta(days=30)))
    stale_same_year = _near_miss_paper("W_stale", publication_date=str(date.today() - timedelta(days=200)))
    service = _FakeSearch(papers_by_result=[[fresh, stale_same_year], [fresh, stale_same_year], []])
    verdict = await run_counter_search(GAP_3D, "vision transformers medical imaging", set(), service)
    recent_ids = [p["paper_id"] for p in verdict["recent_activity_papers"]]
    # A year-based window would call BOTH of these "this year"; the six-month
    # window must keep only the genuinely fresh one.
    assert "W_fresh" in recent_ids
    assert "W_stale" not in recent_ids


async def test_year_only_papers_keep_the_honest_fallback_window():
    # Providers that omit publication_date still flag on the calendar-year
    # fallback — better a coarse warning than silence.
    year_only = _near_miss_paper("W_yearonly")
    service = _FakeSearch(papers_by_result=[[year_only], [year_only], []])
    verdict = await run_counter_search(GAP_3D, "vision transformers medical imaging", set(), service)
    assert "W_yearonly" in [p["paper_id"] for p in verdict["recent_activity_papers"]]


async def test_not_refuted_gap_with_fresh_work_keeps_verification(monkeypatch):
    from src.agents.nodes.axiom import verify_gaps_node

    async def fake_run(gap, topic, corpus_ids, service=None):
        return {
            "verification_status": "not_refuted_by_counter_search",
            "counter_search_attempts": [{"query": "q", "results": 0, "relevant": 0, "error": None}],
            "counter_evidence_candidates": [],
            "nearest_papers": [],
            "recent_activity_papers": [
                {"paper_id": "W_fresh", "title": "Work in progress on exactly this", "year": RECENT_YEAR}
            ],
            "counter_searched_at": "2026-08-22T00:00:00+00:00",
        }

    class _NoLLM:
        def __init__(self, *args, **kwargs):
            raise AssertionError("verification must not wait for optional positioning")

        async def ainvoke(self, payload):  # pragma: no cover
            raise AssertionError("unreachable")

    monkeypatch.setattr("src.agents.nodes.axiom.run_counter_search", fake_run)
    monkeypatch.setattr("src.agents.nodes.axiom._StructuredLLMInvoker", _NoLLM)
    result = await verify_gaps_node(
        {
            "original_topic": "vision transformers",
            "papers": [],
            "references": [],
            "potential_gaps": [{**GAP_3D, "verification_status": "needs_counter_search"}],
            "decisions": [],
        }
    )
    gap = result["potential_gaps"][0]
    assert gap["verification_status"] == "not_refuted_by_counter_search"
    assert gap["activity_status"] == "active"
    assert gap["recent_activity_papers"][0]["paper_id"] == "W_fresh"
    ledger = next(e for e in result["_ledger"] if e["stage"] == "verify_gaps")
    assert ledger["emitted"] == 1
    assert ledger["dropped"] == {}
    assert ledger["detail"]["contested"] == 0
    assert ledger["detail"]["not_refuted_by_counter_search"] == 1
    decision = result["decisions"][-1]
    assert "recent activity (independent of verification)" in decision["reason"]


def test_critic_treats_contested_as_settled_but_never_not_refuted():
    from src.agents.critic import RuleBasedCritic

    verdict = RuleBasedCritic().assess(
        {
            "papers": [{"paper_id": f"p{i}", "year": 2024} for i in range(10)],
            "claims": [
                {"claim_id": f"c{i}", "validation_status": "valid", "supporting_paper_ids": ["p0", "p1"]}
                for i in range(5)
            ],
            "rejected_claims": [],
            "potential_gaps": [{"verification_status": "contested"}],
            "validation_warnings": [],
        }
    )
    signals = verdict.signals
    assert signals["contested_gaps"] == 1
    # Settled: no loop back into counter-search; not-refuted: never.
    assert signals["unverified_gaps"] == 0
    assert signals["not_refuted_gaps"] == 0


def test_read_model_accepts_contested_status():
    response = PotentialGapResponse(
        gap_id="g",
        claim_id="c",
        aspect="a",
        papers_checked=1,
        coverage=[],
        scope_statement="s",
        verification_status="contested",
    )
    assert response.verification_status == "contested"


@pytest.mark.external
async def test_live_r2_3d_volumetric_gap_finds_a_counterevidence_candidate():
    """Acceptance test from the improvement plan (G2.1): the exact gap that
    fooled campaign 4 — "Evaluation of ViT on 3D volumetric medical imaging,
    0/10 papers mention it" — must yield a candidate for adjudication from its
    own counter-search against
    the live sources. Campaign 4 needed a full expansion child to discover
    this; the gate must catch it before anything acts on the gap."""
    gap = {
        "gap_id": "gap_r2_live",
        "claim_id": "claim_r2_live",
        "aspect": "Evaluation of Vision Transformers on 3D volumetric medical imaging modalities",
        "papers_checked": 10,
        "coverage": [],
        "scope_statement": "Trong 10 bài thu thập từ OpenAlex cho truy vấn "
        '"vision transformers for medical image classification", chưa thấy '
        "Evaluation of Vision Transformers on 3D volumetric medical imaging "
        "modalities được đề cập.",
        "counter_search_query": '"vision transformer" AND ("3D" OR "volumetric") AND '
        '("medical image classification" OR "CT" OR "MRI")',
    }
    verdict = await run_counter_search(
        gap, "vision transformers for medical image classification", corpus_paper_ids=set()
    )
    assert verdict["verification_status"] == "counter_evidence_candidate", verdict["counter_search_attempts"]
    assert verdict["counter_evidence_candidates"], "candidate verdict must retain the metadata"
    titles = " ".join(str(p.get("title") or "").lower() for p in verdict["counter_evidence_candidates"])
    assert "3d" in titles or "volumetric" in titles, titles[:300]


async def test_card_critique_attaches_verdict_and_holes(monkeypatch):
    from src.agents.nodes.axiom import _critique_gap_cards
    from src.agents.prompts.research_gap import GapCardCritique, GapCritiqueResult

    class _FakeInvoker:
        def __init__(self, prompt, model, label, job_id=None, node_name=None):
            pass

        async def ainvoke(self, payload):
            return GapCritiqueResult(
                critiques=[
                    GapCardCritique(
                        gap_id="gap_a",
                        verdict="questionable",
                        holes=["Pair rests on a single evidence paper."],
                    )
                ]
            )

    monkeypatch.setattr("src.agents.nodes.axiom._StructuredLLMInvoker", _FakeInvoker)
    gap = {
        "gap_id": "gap_a",
        "aspect": "A",
        "coverage": [],
        "scope_statement": "s",
        "verification_status": "not_refuted_by_counter_search",
        "gap_card": {
            "pairs": [{"method": "M", "dataset": "D", "evidence_paper_ids": ["p1"]}],
            "metrics": [],
            "baselines": [],
            "stakes_proxy": 1,
        },
    }
    await _critique_gap_cards({"job_id": "artifact"}, [gap], "topic")
    # Advisory only: the verdict is attached, verification unchanged.
    assert gap["verification_status"] == "not_refuted_by_counter_search"
    assert gap["card_critique"]["verdict"] == "questionable"
    assert gap["card_critique"]["holes"]


async def test_card_critique_fails_open(monkeypatch):
    from src.agents.nodes.axiom import _critique_gap_cards

    class _BrokenInvoker:
        def __init__(self, *args, **kwargs):
            pass

        async def ainvoke(self, payload):
            raise RuntimeError("provider down")

    monkeypatch.setattr("src.agents.nodes.axiom._StructuredLLMInvoker", _BrokenInvoker)
    gap = {
        "gap_id": "gap_a",
        "aspect": "A",
        "coverage": [],
        "scope_statement": "s",
        "verification_status": "not_refuted_by_counter_search",
        "gap_card": {"pairs": [], "stakes_proxy": 0},
    }
    await _critique_gap_cards({"job_id": "artifact"}, [gap], "topic")
    assert gap["verification_status"] == "not_refuted_by_counter_search"
    assert "card_critique" not in gap


async def test_human_review_payload_surfaces_contradictions_and_card_critique(monkeypatch):
    from src.agents.nodes import axiom

    captured = {}

    def fake_interrupt(payload):
        captured.update(payload)
        return {"hitl_decision": "approve"}

    monkeypatch.setattr(axiom, "interrupt", fake_interrupt)
    contradiction = {"claim_a": {"claim_id": "c1"}, "claim_b": {"claim_id": "c2"}}
    critique = {"verdict": "questionable", "holes": ["single source"]}
    result = await axiom.human_review_node(
        {
            "job_id": "job_payload",
            "claims": [],
            "references": [],
            "contradictions": [contradiction],
            "potential_gaps": [
                {
                    "gap_id": "gap_a",
                    "verification_status": "not_refuted_by_counter_search",
                    "card_critique": critique,
                }
            ],
            "decisions": [],
        }
    )

    assert captured["contradictions"] == [contradiction]
    assert captured["research_gaps"][0]["card_critique"] == critique
    assert result["hitl_payload"] == captured


@pytest.mark.asyncio
async def test_fresh_activity_does_not_override_non_decisive_adjudication(monkeypatch):
    """Freshness is independent from the quoted relation to the gap."""
    from src.agents.nodes.axiom import verify_gaps_node
    from src.agents.prompts.research_gap import (
        AbstractCounterEvidenceDecision,
        AbstractCounterEvidenceResult,
    )

    async def fake_run(gap, topic, corpus_ids, service=None):
        return {
            "verification_status": "counter_evidence_candidate",
            "counter_search_attempts": [{"query": "q", "results": 1, "relevant": 1, "error": None}],
            "counter_evidence_candidates": [
                {
                    "paper_id": "W_candidate",
                    "title": "Related work",
                    "abstract": "we study similar concepts in a different domain",
                }
            ],
            "nearest_papers": [],
            "recent_activity_papers": [
                {"paper_id": "W_fresh", "title": "Fresh work in last 6 months", "year": RECENT_YEAR}
            ],
            "counter_searched_at": "2026-09-04T00:00:00+00:00",
        }

    class _MockAdjudicationInvoker:
        def __init__(self, *args, **kwargs):
            pass

        async def ainvoke(self, payload):
            # Candidate relates to gap but is not decisive
            return AbstractCounterEvidenceResult(
                decisions=[
                    AbstractCounterEvidenceDecision(
                        paper_id="W_candidate",
                        relation="related_but_not_decisive",
                        evidence_quote="we study similar concepts in a different domain",
                    )
                ]
            )

    monkeypatch.setattr("src.agents.nodes.axiom.run_counter_search", fake_run)
    monkeypatch.setattr("src.agents.nodes.axiom._StructuredLLMInvoker", _MockAdjudicationInvoker)

    result = await verify_gaps_node(
        {
            "original_topic": "reasoning LLMs",
            "papers": [],
            "references": [],
            "potential_gaps": [{**GAP_3D, "verification_status": "needs_counter_search"}],
            "decisions": [],
        }
    )
    gap = result["potential_gaps"][0]
    assert gap["verification_status"] == "counter_evidence_candidate"
    assert gap["activity_status"] == "active"
    assert len(gap["recent_activity_papers"]) == 1


def test_critic_rejects_incomplete_adjudication_even_with_recent_activity():
    """Activity cannot clear a candidate whose adjudication is incomplete."""
    from src.agents.critic import RuleBasedCritic

    verdict = RuleBasedCritic().assess(
        {
            "papers": [{"paper_id": f"p{i}", "year": 2024} for i in range(10)],
            "claims": [
                {"claim_id": f"c{i}", "validation_status": "valid", "supporting_paper_ids": ["p0", "p1"]}
                for i in range(5)
            ],
            "rejected_claims": [],
            "potential_gaps": [
                {
                    "verification_status": "counter_evidence_candidate",
                    "counter_evidence_adjudications": [{"relation": "related_but_not_decisive"}],
                    "recent_activity_papers": [{"paper_id": "W_fresh", "year": 2026}],
                }
            ],
            "validation_warnings": [],
        }
    )
    signals = verdict.signals
    assert signals["not_refuted_gaps"] == 0


async def test_remedy_gap_merge_preserves_settled_gaps():
    """Bug N4: _merge_remedy_gaps preserves settled gaps when their checked corpus is unchanged."""
    from src.agents.nodes.axiom import _gap_paper_fingerprint, _merge_remedy_gaps
    from src.agents.state import PotentialGap

    existing_gap = {
        "gap_id": "gap_old1",
        "claim_id": "claim_old1",
        "aspect": "Intrinsic verification mechanisms",
        "papers_checked": 10,
        "coverage": [{"paper_id": f"p{i}", "mentioned": False, "evidence_quote": None} for i in range(10)],
        "scope_statement": "old statement",
        "verification_status": "not_refuted_by_counter_search",
        "counter_evidence_candidates": [],
    }
    state = {
        "job_id": "job_merge_test",
        "potential_gaps": [existing_gap],
    }
    current_papers = [{"paper_id": f"p{i}"} for i in range(10)]
    new_gap = PotentialGap(
        gap_id="gap_new1",
        claim_id="claim_new1",
        aspect="New aspect about inference benchmarks",
        papers_checked=10,
        coverage=[{"paper_id": f"p{i}", "mentioned": False, "evidence_quote": None} for i in range(10)],
        scope_statement="new statement",
    )
    new_candidate = {
        "claim_id": "claim_new1",
        "claim_type": "potential_gap",
        "text": "new statement",
        "supporting_paper_ids": [],
        "evidence": [],
    }

    existing_gap["checked_paper_fingerprints"] = {p["paper_id"]: _gap_paper_fingerprint(p) for p in current_papers}
    merged_gaps, merged_candidates = await _merge_remedy_gaps(
        state, current_papers, "LLM reasoning", [new_gap], [new_candidate]
    )

    # Both gaps must be present (1 new + 1 retained existing)
    assert len(merged_gaps) == 2
    # The existing gap should have retained its settled verification status
    old_gap_merged = next(g for g in merged_gaps if g["gap_id"] == "gap_old1")
    assert old_gap_merged["verification_status"] == "not_refuted_by_counter_search"
    # Coverage must be expanded to all 10 papers
    assert len(old_gap_merged["coverage"]) == 10
    assert {c["paper_id"] for c in old_gap_merged["coverage"]} == {f"p{i}" for i in range(10)}
    # Claim candidates must contain candidates for both gaps
    claim_ids = {c["claim_id"] for c in merged_candidates}
    assert "claim_old1" in claim_ids
    assert "claim_new1" in claim_ids
