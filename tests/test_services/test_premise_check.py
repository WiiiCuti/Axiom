"""Premise check, premise search, counter-search relevance, Related Work evidence and claim flags.

Fixtures use abstract placeholder concepts ("property A", "property B"): the behaviour under test
is topic-agnostic.
"""

import asyncio
import copy

import pytest
from pydantic import ValidationError

from src.research_programs import manuscript, premise
from src.research_programs.literature_outcome import classify_literature_category
from src.research_programs.schemas import PremiseAssessment, QuestionProposal
from src.research_programs.service import ResearchProgramService

ILL_POSED = {
    "core_concepts": ["property A", "property B"],
    "known_theoretical_results": [
        {
            "statement": "Property A and property B cannot hold together unless the groups have equal base rates.",
            "implication_for_question": "Joint satisfaction is impossible except in degenerate cases.",
            "incompatible_concepts": ["property A", "property B"],
        }
    ],
    "premise_status": "ill_posed",
    "explanation": "Result 1 already settles the question outside degenerate cases.",
    "suggested_reframe": "How far from jointly satisfying property A and property B can classifiers get as base rates differ?",
    "reframe_link": "Result 1 makes joint satisfaction impossible, so the reframe measures the gap it predicts.",
}


class FakeRepo:
    def __init__(self):
        self.saved = []

    def catalog(self, project_id):
        return []

    def save(self, program, status="running", release=False, delay=0):
        self.saved.append(status)

    def stop_children(self, program):
        pass


class PremiseAdvisor:
    def __init__(self, assessment):
        self.assessment = assessment
        self.questions = 0

    async def premise(self, packet):
        assert packet["mission"]["objective"]
        return PremiseAssessment(**self.assessment)

    async def question(self, packet):
        self.questions += 1
        if callable(getattr(self, "premise", None)):
            assert packet["premise_assessment"]["premise_status"] == self.assessment["premise_status"]
        return QuestionProposal(
            question="Does a regularised model reduce the gap between the two properties?",
            rationale="Builds on result 1 of the premise assessment.",
            within_mission=True,
        )


def program(**mission):
    return {
        "program_id": "p1",
        "project_id": "pr1",
        "requested_by": "a1",
        "mission": {
            "objective": "Can a classifier satisfy property A and property B at once on dataset D?",
            "scope": "development experiments only",
            "completion_policy": "budget",
            "exploration_only": True,
            "baseline": "nearest_centroid",
            "literature_domain_terms": ["dataset D"],
            "max_questions": None,
            "max_advisor_calls": None,
            "max_experiments": None,
            "experiments_per_question": 3,
            "rigor_min_method_families": 2,
            "rigor_min_seeds": 3,
            "rigor_min_ablation_trials": 1,
            **mission,
        },
        "state": {
            "phase": "scope",
            "cycles": [],
            "decisions": [],
            "usage": {"questions": 0, "experiments": 0, "advisor_calls": 0},
            "policy_events": [],
        },
    }


def service(advisor):
    return ResearchProgramService(FakeRepo(), literature=object(), advisor=advisor, experiments=object())


# ---------------------------------------------------------------- schema + queries


def test_not_sound_premise_requires_results_reframe_and_link():
    with pytest.raises(ValidationError):
        PremiseAssessment(**{**ILL_POSED, "suggested_reframe": ""})
    with pytest.raises(ValidationError):
        PremiseAssessment(**{**ILL_POSED, "known_theoretical_results": []})
    sound = PremiseAssessment(core_concepts=["x y"], premise_status="sound", explanation="No known result applies.")
    assert sound.suggested_reframe == ""


def test_premise_queries_are_generic_templates_over_core_concepts():
    qs = premise.premise_queries(["property A", "property B"])
    assert qs == [
        "property A property B impossibility",
        "property A property B incompatibility theorem",
        "property A property B necessary conditions",
    ]
    assert premise.premise_queries([]) == []


# ---------------------------------------------------------------- scope phase


def test_ill_posed_premise_reframes_first_question_records_event_and_premise_queries():
    p = program()
    advisor = PremiseAdvisor(ILL_POSED)
    asyncio.run(service(advisor)._tick(p))
    state = p["state"]
    assert state["premise_assessment"]["premise_status"] == "ill_posed"
    cycle = state["cycles"][0]
    # The first question IS the linked reframe; the question advisor is not asked.
    assert cycle["question"] == ILL_POSED["suggested_reframe"]
    assert "Reframe link" in cycle["rationale"] and advisor.questions == 0
    assert cycle["literature_context"]["premise_queries"] == premise.premise_queries(ILL_POSED["core_concepts"])
    assert cycle["literature_context"]["domain_terms"] == ["dataset D"]
    ev = [e for e in state["policy_events"] if e["effective"] == "reframe_question"]
    assert ev and ev[0]["premise_status"] == "ill_posed" and ev[0]["reframe_link"] == ILL_POSED["reframe_link"]
    assert state["usage"]["advisor_calls"] == 1


def test_sound_premise_asks_question_normally_without_policy_event():
    sound = {
        "core_concepts": ["method X", "method Y"],
        "premise_status": "sound",
        "explanation": "No known result applies.",
        "known_theoretical_results": [],
    }
    p = program()
    advisor = PremiseAdvisor(sound)
    asyncio.run(service(advisor)._tick(p))
    assert advisor.questions == 1
    assert not [e for e in p["state"]["policy_events"] if e["effective"] == "reframe_question"]
    assert p["state"]["cycles"][0]["literature_context"]["premise_queries"]


def test_advisor_without_premise_method_is_unchanged():
    class Plain(PremiseAdvisor):
        premise = None

    p = program()
    asyncio.run(service(Plain(ILL_POSED))._tick(p))
    assert "premise_assessment" not in p["state"]
    assert "premise_queries" not in p["state"]["cycles"][0]["literature_context"]


# ---------------------------------------------------------------- claim flags + report


CLAIMS = [
    {
        "claim_id": "c1",
        "text": "Method M allows the simultaneous optimization of property A and property B.",
        "supporting_paper_ids": ["P1"],
    },
    {"claim_id": "c2", "text": "Property A varies across model families.", "supporting_paper_ids": ["P2"]},
    {"claim_id": "c3", "text": "Property A and property B were both reported.", "supporting_paper_ids": ["P3"]},
]


def test_claims_asserting_incompatible_combination_are_flagged_not_deleted():
    flags = premise.flag_claim_conflicts(CLAIMS, ILL_POSED)
    assert [f["claim_id"] for f in flags] == ["c1", "c3"]
    assert flags[0]["result_number"] == 1
    assert premise.flag_claim_conflicts(CLAIMS, {**ILL_POSED, "premise_status": "sound"}) == []


def ill_posed_program_after_literature(premise_papers):
    p = program()
    asyncio.run(service(PremiseAdvisor(ILL_POSED))._tick(p))
    svc = service(PremiseAdvisor(ILL_POSED))
    report = {
        "claims": copy.deepcopy(CLAIMS),
        "premise_evidence": {"status": "completed", "queries": p["state"]["premise_queries"], "papers": premise_papers},
    }
    svc._absorb_premise_evidence(p, p["state"]["cycles"][0], report)
    return p, svc


def test_report_states_ill_posed_premise_with_retrieved_citation_and_flags():
    papers = [
        {
            "paper_id": "T1",
            "title": "Inherent limits of property A and B",
            "doi": "10.1/t1",
            "year": 2017,
            "relation": "states_theoretical_result",
            "evidence_quote": "no classifier can satisfy both",
            "quote_validated": True,
        },
        {
            "paper_id": "T2",
            "title": "Unrelated",
            "relation": "off_topic",
            "evidence_quote": None,
            "quote_validated": False,
        },
    ]
    p, svc = ill_posed_program_after_literature(papers)
    assert [e for e in p["state"]["policy_events"] if e["effective"] == "flag_claims"]
    rep = svc._build_report(p, "blocked:no_eligible_gap", terminal_status="blocked", blocked_reason="no_eligible_gap")
    pa = rep["premise_assessment"]
    assert pa["theoretical_literature_found"] is True and [x["paper_id"] for x in pa["retrieved_papers"]] == ["T1"]
    assert [f["claim_id"] for f in pa["flagged_claims"]] == ["c1", "c3"]
    assert rep["conclusion"].startswith("Premise assessment: The original objective was assessed as ill-posed")
    assert "[T1]" in rep["conclusion"]


def test_manuscript_premise_section_in_introduction_and_limitations():
    papers = [
        {
            "paper_id": "T1",
            "title": "Inherent limits of property A and B",
            "doi": "10.1/t1",
            "relation": "states_theoretical_result",
            "evidence_quote": "no classifier can satisfy both",
        }
    ]
    p, svc = ill_posed_program_after_literature(papers)
    rep = svc._build_report(p, "blocked:x", terminal_status="blocked", blocked_reason="x")
    pack = manuscript.build_evidence_pack(p, rep, [])
    assert pack["premise"]["premise_status"] == "ill_posed"
    assert any(x["id"] == "T1" and x["role"] == "premise" for x in pack["literature"])
    prose = {"introduction": "The objective is ill-posed by a known result [T1]. A fabricated source agrees [K99]."}
    out = manuscript.compose(pack, prose, source="llm")
    md = out["manuscript"]
    intro = md.split("## Introduction")[1].split("## Related Work")[0]
    assert "### Premise assessment" in intro and "assessed as ill-posed" in intro
    assert "[T1] Inherent limits of property A and B (doi:10.1/t1)" in intro
    assert ILL_POSED["suggested_reframe"] in intro and "c1" in intro
    limitations = md.split("## Limitations")[1].split("## Conclusion")[0]
    assert "Premise: the original objective was assessed as ill-posed" in limitations and "[T1]" in limitations
    # citations must exist: the fabricated one is removed, the retrieved one is kept
    assert "[K99]" not in md and "known result [T1]" in md
    assert any(r["reason"].startswith("unknown_citation") for r in out["validation"]["removed"])


def test_manuscript_premise_without_retrieved_papers_says_unverified():
    p, svc = ill_posed_program_after_literature([])
    rep = svc._build_report(p, "blocked:x", terminal_status="blocked", blocked_reason="x")
    md = manuscript.compose(manuscript.build_evidence_pack(p, rep, []))["manuscript"]
    assert "not confirmed by retrieved literature" in md
    assert "impossibility" in md  # the premise queries that were run are listed
    assert "Premise: the original objective" in md.split("## Limitations")[1]
    assert rep["premise_assessment"]["result_confirmation"] == "not_confirmed_by_retrieved_literature"
    assert "not confirmed by retrieved literature" in rep["conclusion"]


# ---------------------------------------------------------------- Related Work evidence (blocked/partial)


def test_related_work_reads_assessed_literature_of_blocked_cycle():
    p = program()
    diag = {
        "ranked_candidates": [
            {"paper_id": "D1", "title": "Direct paper"},
            {"paper_id": "S1", "title": "Support paper"},
        ],
        "judge_decisions": [
            {"paper_id": "D1", "abstract_excerpt": "We compare A and B."},
            {"paper_id": "S1", "abstract_excerpt": "We study A."},
        ],
        "direct": 1,
        "supporting": 1,
        "direct_paper_ids": ["D1"],
        "supporting_paper_ids": ["S1"],
    }
    p["state"]["cycles"] = [
        {
            "number": 1,
            "experiments": [],
            "literature_outcome": {
                "blocked": "no_eligible_gap",
                "diagnostics": diag,
                "exploratory_eligibility": {
                    "eligible": False,
                    "direct_paper_ids": ["D1"],
                    "supporting_paper_ids": ["S1"],
                },
            },
        }
    ]
    rep = service(object())._build_report(
        p, "blocked:no_eligible_gap", terminal_status="blocked", blocked_reason="no_eligible_gap"
    )
    pack = manuscript.build_evidence_pack(p, rep, [])
    assert [(x["id"], x["role"], x["title"]) for x in pack["literature"]] == [
        ("D1", "direct", "Direct paper"),
        ("S1", "supporting", "Support paper"),
    ]
    md = manuscript.compose(pack)["manuscript"]
    assert "No supporting or direct papers were assessed" not in md
    assert "[D1] Direct paper (direct)" in md


def test_related_work_falls_back_to_diagnostics_and_last_assessed_screening():
    p = program()
    last = {
        "judge_decisions": [{"paper_id": "S9", "abstract_excerpt": "x"}],
        "direct": 0,
        "supporting": 1,
        "supporting_paper_ids": ["S9"],
        "ranked_candidates": [{"paper_id": "S9", "title": "Nine"}],
    }
    p["state"]["cycles"] = [
        {"number": 1, "experiments": [], "literature_outcome": {"diagnostics": {"last_assessed_screening": last}}}
    ]
    rep = service(object())._build_report(p, "blocked:x", terminal_status="blocked", blocked_reason="x")
    lit = manuscript.build_evidence_pack(p, rep, [])["literature"]
    assert [(x["id"], x["title"]) for x in lit] == [("S9", "Nine")]


# ---------------------------------------------------------------- counter-search relevance


OFF = {
    "paper_id": "X1",
    "title": "Load forecasting with feature selection",
    "abstract": "We study model architecture and feature representation for load forecasting.",
}
ON = {
    "paper_id": "X2",
    "title": "Study on dataset D",
    "abstract": "We compare model architecture and feature representation on dataset D in depth.",
}
COMPLETE = [{"query": "q1", "failed_sources": [], "error": None}, {"query": "q2", "failed_sources": [], "error": None}]


def _gap(candidates, attempts=COMPLETE):
    return {
        "gap_id": "g1",
        "aspect": "model architecture versus feature representation",
        "verification_status": "counter_evidence_candidate",
        "counter_evidence_candidates": candidates,
        "counter_search_attempts": attempts,
    }


STATE = {"literature_context": {"domain_terms": ["dataset D"]}}


def test_off_topic_counter_papers_cannot_refute_and_gap_is_not_refuted(monkeypatch):
    from src.agents.nodes import axiom

    class NoLLM:
        def __init__(self, *a, **k):
            raise AssertionError("off-topic candidates must not reach the adjudication LLM")

    monkeypatch.setattr(axiom, "_StructuredLLMInvoker", NoLLM)
    gap = _gap([OFF])
    asyncio.run(axiom._adjudicate_counter_evidence(gap, "property A on dataset D", STATE))
    assert gap["counter_evidence_adjudications"][0]["relation"] == "off_topic"
    assert gap["verification_status"] == "not_refuted_by_counter_search"
    assert gap["counter_evidence_resolution"] == "all_candidates_off_topic_or_insufficient_abstract"


def test_off_topic_with_incomplete_protocol_is_incomplete_not_refuting(monkeypatch):
    from src.agents.nodes import axiom

    gap = _gap([OFF], attempts=[{"query": "q1", "failed_sources": ["openalex"]}])
    asyncio.run(axiom._adjudicate_counter_evidence(gap, "t", STATE))
    assert gap["verification_status"] == "counter_search_incomplete"


def test_on_topic_candidate_still_adjudicated_and_insufficient_mix_not_refuted(monkeypatch):
    from src.agents.nodes import axiom
    from src.agents.prompts.research_gap import AbstractCounterEvidenceDecision, AbstractCounterEvidenceResult

    seen = {}

    class Fake:
        def __init__(self, *a, **k):
            pass

        async def ainvoke(self, payload):
            seen["text"] = payload["candidates_text"]
            return AbstractCounterEvidenceResult(
                decisions=[
                    AbstractCounterEvidenceDecision(
                        paper_id="X2", relation="insufficient_abstract", evidence_quote=ON["abstract"]
                    )
                ]
            )

    monkeypatch.setattr(axiom, "_StructuredLLMInvoker", Fake)
    gap = _gap([OFF, ON])
    asyncio.run(axiom._adjudicate_counter_evidence(gap, "t", STATE))
    assert "X2" in seen["text"] and "X1" not in seen["text"]
    rel = {a["paper_id"]: a["relation"] for a in gap["counter_evidence_adjudications"]}
    assert rel == {"X1": "off_topic", "X2": "insufficient_abstract"}
    assert gap["verification_status"] == "not_refuted_by_counter_search"


def test_on_topic_decisive_candidate_still_confirms(monkeypatch):
    from src.agents.nodes import axiom
    from src.agents.prompts.research_gap import AbstractCounterEvidenceDecision, AbstractCounterEvidenceResult

    class Fake:
        def __init__(self, *a, **k):
            pass

        async def ainvoke(self, payload):
            return AbstractCounterEvidenceResult(
                decisions=[
                    AbstractCounterEvidenceDecision(
                        paper_id="X2", relation="directly_addresses_gap", evidence_quote=ON["abstract"]
                    )
                ]
            )

    monkeypatch.setattr(axiom, "_StructuredLLMInvoker", Fake)
    gap = _gap([OFF, ON])
    asyncio.run(axiom._adjudicate_counter_evidence(gap, "t", STATE))
    assert gap["verification_status"] == "counter_evidence_confirmed_by_abstract"


def test_candidate_outcome_text_does_not_claim_refuting_evidence():
    _, reason = classify_literature_category(
        gaps=[{"verification_status": "counter_evidence_candidate"}], blocked="no_eligible_gap"
    )
    assert "revealed refuting evidence" not in reason and "not confirmed as refuting" in reason
    _, reason = classify_literature_category(
        gaps=[{"verification_status": "counter_evidence_confirmed_by_abstract"}], blocked="no_eligible_gap"
    )
    assert "confirmed by a quoted abstract" in reason


# ---------------------------------------------------------------- premise search in the literature job


def test_plan_search_adds_unanchored_premise_queries(monkeypatch):
    from src.agents.nodes import axiom
    from src.agents.prompts.query_planning import SubQueryPlan

    class Planner:
        def __init__(self, *a, **k):
            pass

        async def ainvoke(self, payload):
            return SubQueryPlan(
                normalized_question="q about dataset D",
                sub_queries=["main query one"],
                required_terms=[],
                excluded_terms=[],
            )

    monkeypatch.setattr(axiom, "_StructuredLLMInvoker", Planner)
    pq = premise.premise_queries(["property A", "property B"])
    out = asyncio.run(
        axiom.plan_search_node(
            {"original_topic": "topic", "literature_context": {"domain_terms": ["dataset D"], "premise_queries": pq}}
        )
    )
    assert out["sub_queries"][0].lower() == "dataset d main query one"
    assert out["sub_queries"][1:] == pq  # unanchored
    # Main queries now carry their retrieval purpose too (comparative: dataset_anchored).
    assert out["sub_query_purposes"] == {out["sub_queries"][0]: "dataset_anchored", **{q: "premise" for q in pq}}


def test_search_routes_premise_papers_to_premise_evidence_with_validated_quotes(monkeypatch):
    from src.agents.nodes import axiom
    from src.agents.prompts.premise import PremisePaperDecision, PremisePaperResult

    pq = premise.premise_queries(["property A", "property B"])
    calls = []

    def paper(pid, title, abstract):
        return {
            "paper_id": pid,
            "title": title,
            "abstract": abstract,
            "doi": f"10.1/{pid}",
            "year": 2017,
            "source": "openalex",
            "authors": [],
        }

    class Tool:
        async def ainvoke(self, payload):
            calls.append(payload)
            if payload["query"] in pq:
                papers = [
                    paper(
                        "T1",
                        "Property A property B impossibility",
                        "We prove that property A and property B cannot hold together impossibility.",
                    ),
                    paper(
                        "T2",
                        "Property A property B necessary conditions survey",
                        "A survey of property A and property B necessary conditions in practice.",
                    ),
                ]
            else:
                papers = [paper("M1", "Main paper on dataset D", "dataset D study")]
            return {
                "papers": papers,
                "health": {"successful_sources": ["openalex"], "failed_sources": [], "result_count": len(papers)},
                "warnings": [],
            }

    class Judge:
        def __init__(self, *a, **k):
            pass

        async def ainvoke(self, payload):
            return PremisePaperResult(
                decisions=[
                    PremisePaperDecision(
                        paper_id="T1",
                        relation="states_theoretical_result",
                        result_type="theorem_or_proof",
                        quote_states_result=True,
                        evidence_quote="property A and property B cannot hold together",
                    ),
                    PremisePaperDecision(
                        paper_id="T2",
                        relation="states_theoretical_result",
                        result_type="survey_stating_result",
                        quote_states_result=True,
                        evidence_quote="an invented quote that is not in the abstract",
                    ),
                ]
            )

    monkeypatch.setattr(axiom, "search_academic_sources", Tool())
    monkeypatch.setattr(axiom, "_StructuredLLMInvoker", Judge)
    state = {
        "original_topic": "topic",
        "sub_queries": ["dataset D main", *pq],
        "search_attempt": 0,
        "literature_context": {
            "domain_terms": ["dataset D"],
            "premise_queries": pq,
            "premise_concepts": ["property A", "property B"],
        },
    }
    out = asyncio.run(axiom.search_academic_sources_node(state))
    assert [p["paper_id"] for p in out["papers"]] == ["M1"]  # premise papers never enter the main corpus
    ev = out["premise_evidence"]
    rel = {p["paper_id"]: p["relation"] for p in ev["papers"]}
    assert rel == {"T1": "states_theoretical_result", "T2": "unresolved"}
    assert ev["status"] == "completed" and ev["queries"] == pq
    assert set(out["sub_queries"]) == {"dataset D main", *pq}
    premise_calls = [c for c in calls if c["query"] in pq]
    assert premise_calls and all("anchor_terms" not in c for c in premise_calls)
    # A later search attempt does not repeat the premise search.
    out2 = asyncio.run(axiom.search_academic_sources_node({**state, **out}))
    assert "premise_evidence" not in out2
    assert premise.premise_papers(ev)[0]["paper_id"] == "T1"


def _premise_judge_run(monkeypatch, abstracts, decisions, concepts):
    from src.agents.nodes import axiom
    from src.agents.prompts.premise import PremisePaperResult

    pq = premise.premise_queries(concepts)

    class Tool:
        async def ainvoke(self, payload):
            papers = [
                {
                    "paper_id": pid,
                    "title": title,
                    "abstract": abstract,
                    "doi": None,
                    "year": 2024,
                    "source": "openalex",
                    "authors": [],
                }
                for pid, (title, abstract) in abstracts.items()
            ]
            return {
                "papers": papers,
                "health": {"successful_sources": ["openalex"], "failed_sources": [], "result_count": len(papers)},
                "warnings": [],
            }

    class Judge:
        def __init__(self, *a, **k):
            pass

        async def ainvoke(self, payload):
            return PremisePaperResult(decisions=decisions)

    monkeypatch.setattr(axiom, "search_academic_sources", Tool())
    monkeypatch.setattr(axiom, "_StructuredLLMInvoker", Judge)
    state = {"literature_context": {"premise_concepts": concepts}, "original_topic": "topic"}
    return asyncio.run(axiom._premise_search(pq, state))


def test_applied_paper_mentioning_a_concept_is_not_a_theoretical_result(monkeypatch):
    from src.agents.prompts.premise import PremisePaperDecision

    applied = (
        "A hyperparameter-tuned ensemble of zorbic trees for disease detection",
        "We apply an ensemble of zorbic trees to detect a disease. Its random sampling of rows acts as a "
        "protective measure against quandle drift, a common challenge in single trees. Accuracy reached 97%.",
    )
    theory = (
        "Limits of zorbic ensembles",
        "We prove that the quandle drift of a zorbic ensemble converges to a limit as members are added.",
    )
    quote_applied = "acts as a protective measure against quandle drift"
    concepts = ["zorbic ensemble", "quandle drift"]
    # The judge (wrongly) calls the applied paper theoretical: its result_type rejects it.
    ev = _premise_judge_run(
        monkeypatch,
        {"A1": applied, "T1": theory},
        [
            PremisePaperDecision(
                paper_id="A1",
                relation="states_theoretical_result",
                result_type="empirical_or_applied",
                quote_states_result=True,
                evidence_quote=quote_applied,
            ),
            PremisePaperDecision(
                paper_id="T1",
                relation="states_theoretical_result",
                result_type="theorem_or_proof",
                quote_states_result=True,
                evidence_quote="the quandle drift of a zorbic ensemble converges to a limit",
            ),
        ],
        concepts,
    )
    by = {p["paper_id"]: p for p in ev["papers"]}
    assert by["A1"]["relation"] == "related_not_theoretical"
    assert by["A1"]["theoretical_downgrade"] == "result_type_empirical_or_applied"
    assert by["T1"]["relation"] == "states_theoretical_result"
    assert [p["paper_id"] for p in premise.premise_papers(ev)] == ["T1"]
    # A theoretical type whose quote only mentions a concept is rejected too.
    ev = _premise_judge_run(
        monkeypatch,
        {"A1": applied},
        [
            PremisePaperDecision(
                paper_id="A1",
                relation="states_theoretical_result",
                result_type="formal_analysis",
                quote_states_result=False,
                evidence_quote=quote_applied,
            )
        ],
        concepts,
    )
    assert ev["papers"][0]["relation"] == "related_not_theoretical"
    assert ev["papers"][0]["theoretical_downgrade"] == "quote_only_mentions_concept"
    # ...and so is a quote that names none of the core concepts.
    ev = _premise_judge_run(
        monkeypatch,
        {"A1": applied},
        [
            PremisePaperDecision(
                paper_id="A1",
                relation="states_theoretical_result",
                result_type="theorem_or_proof",
                quote_states_result=True,
                evidence_quote="Accuracy reached 97%",
            )
        ],
        concepts,
    )
    assert ev["papers"][0]["theoretical_downgrade"] == "quote_names_no_core_concept"
    assert premise.premise_papers(ev) == []


def test_premise_prompt_requires_theoretical_result_type():
    from src.agents.prompts.premise import PREMISE_PAPER_SYSTEM_PROMPT, THEORETICAL_RESULT_TYPES

    assert set(THEORETICAL_RESULT_TYPES) == {"theorem_or_proof", "formal_analysis", "survey_stating_result"}
    assert (
        "empirical_or_applied" in PREMISE_PAPER_SYSTEM_PROMPT and "quote_states_result" in PREMISE_PAPER_SYSTEM_PROMPT
    )


# ---------------------------------------------------------------- regressions from the rerun


def test_premise_queries_do_not_repeat_template_words():
    qs = premise.premise_queries(["property A", "property B impossibility"])
    assert qs[0] == "property A property B impossibility"
    assert qs[1] == "property A property B impossibility incompatibility theorem"


def test_flag_needs_two_incompatible_concepts_even_when_a_condition_is_listed():
    assessment = copy.deepcopy(ILL_POSED)
    assessment["known_theoretical_results"][0]["incompatible_concepts"] = ["property A", "property B", "unequal rates"]
    flags = premise.flag_claim_conflicts(CLAIMS[:1], assessment)
    assert flags and flags[0]["matched_concepts"] == ["property A", "property B"]


def test_premise_evidence_survives_a_failed_literature_review():
    class FailedLiterature:
        def result(self, program, cycle):
            # A failed review (job error) is a permanent failure and blocks; an "unproductive" search would
            # pivot the question instead (campaign.md), which is not what this test is about.
            return {
                "blocked": "literature_did_not_complete",
                "outcome": "permanent_failure",
                "job_status": "error",
                "diagnostics": {},
                "premise_evidence": {
                    "status": "completed",
                    "queries": ["q"],
                    "papers": [
                        {
                            "paper_id": "T1",
                            "title": "Limits",
                            "relation": "states_theoretical_result",
                            "evidence_quote": "cannot both hold",
                        }
                    ],
                },
            }

    p = program()
    asyncio.run(service(PremiseAdvisor(ILL_POSED))._tick(p))
    p["state"]["phase"] = "literature_wait"
    svc = ResearchProgramService(
        FakeRepo(), literature=FailedLiterature(), advisor=PremiseAdvisor(ILL_POSED), experiments=object()
    )
    asyncio.run(svc._tick(p))
    rep = p["state"]["report"]
    assert rep["terminal_status"] == "blocked"
    assert rep["premise_assessment"]["theoretical_literature_found"] is True
    assert "[T1]" in rep["conclusion"] and "[T1] Limits" in rep["manuscript"]


def test_adapter_passes_premise_evidence_of_failed_job():
    from src.research_programs.adapters import LiteratureAdapter

    adapter = LiteratureAdapter.__new__(LiteratureAdapter)

    class Jobs:
        def get_status(self, job_id):
            return {"status": "error", "error": "x", "premise_evidence": {"status": "completed", "papers": []}}

    adapter.jobs = Jobs()
    out = adapter.result({"project_id": "p"}, {"review_job_id": "j"})
    assert out["blocked"] == "literature_did_not_complete" and out["premise_evidence"]["status"] == "completed"


# ---------------------------------------------------------------- exploration after a premise reframe


class CatalogRepo(FakeRepo):
    def catalog(self, project_id):
        return [
            {
                "dataset_id": "ds1",
                "name": "dataset D",
                "version": "1",
                "train_rows": 10,
                "validation_rows": 5,
                "features": 3,
            }
        ]


def _assessed_diagnostics(direct=0, supporting=3, required=2):
    sup = [f"S{i}" for i in range(supporting)]
    dire = [f"D{i}" for i in range(direct)]
    return {
        "reason": "insufficient_direct_coverage",
        "direct": direct,
        "supporting": supporting,
        "required_supporting": required,
        "direct_paper_ids": dire,
        "supporting_paper_ids": sup,
        "judge_decisions": [{"paper_id": x, "label": "supporting"} for x in sup]
        + [{"paper_id": x, "label": "direct"} for x in dire],
    }


def reframed_program(repo, outcome="unproductive", **mission):
    p = program(allow_exploratory=True, continue_on_failure=True, max_literature_retries=0, **mission)
    svc = ResearchProgramService(repo, literature=object(), advisor=PremiseAdvisor(ILL_POSED), experiments=object())
    asyncio.run(svc._tick(p))
    cycle = p["state"]["cycles"][0]
    assert cycle["premise_reframe"] is True
    result = {"blocked": "literature_did_not_complete", "outcome": outcome, "diagnostics": _assessed_diagnostics()}
    cycle["literature_outcome"] = {
        "blocked": result["blocked"],
        "outcome": outcome,
        "diagnostics": result["diagnostics"],
    }
    return p, svc, cycle, result


def test_reframed_question_with_dataset_proceeds_to_exploratory_planning():
    p, svc, cycle, result = reframed_program(CatalogRepo())
    svc._after_literature_blocked(p, cycle, result)
    assert p["state"]["phase"] == "plan" and "report" not in p["state"]
    lo = cycle["literature_outcome"]
    assert lo["fallback"] == "exploratory" and lo["exploratory_eligibility"]["eligible"] is True


def test_reframed_question_with_assessed_literature_but_permanent_failure_still_explores():
    p, svc, cycle, result = reframed_program(CatalogRepo(), outcome="permanent_failure")
    svc._after_literature_blocked(p, cycle, result)
    assert p["state"]["phase"] == "plan" and cycle["literature_outcome"]["fallback"] == "exploratory"


def test_reframed_question_without_dataset_blocks_with_specific_reason_in_report():
    p, svc, cycle, result = reframed_program(FakeRepo())
    svc._after_literature_blocked(p, cycle, result)
    state = p["state"]
    assert state["blocked_reason"] == "no_dataset_for_reframed_question"
    report = state["report"]
    assert report["blocked_reason"] == "no_dataset_for_reframed_question"
    assert "no registered dataset is available" in report["conclusion"]
    assert "no registered dataset is available" in report["manuscript"].split("## Limitations")[1]
    assert any(e.get("reason_code") == "no_dataset_for_reframed_question" for e in state["policy_events"])


def test_reframed_question_with_insufficient_literature_is_not_specially_blocked():
    p, svc, cycle, result = reframed_program(FakeRepo())
    result["diagnostics"] = _assessed_diagnostics(supporting=1)
    cycle["literature_outcome"]["diagnostics"] = result["diagnostics"]
    svc._after_literature_blocked(p, cycle, result)
    assert p["state"].get("blocked_reason") != "no_dataset_for_reframed_question"
    assert cycle["literature_outcome"]["exploratory_eligibility"]["reason"] == "insufficient_literature_evidence"


def test_non_reframe_cycle_keeps_the_generic_policy():
    p, svc, cycle, result = reframed_program(FakeRepo())
    cycle["premise_reframe"] = False
    svc._after_literature_blocked(p, cycle, result)
    assert p["state"].get("blocked_reason") != "no_dataset_for_reframed_question"
