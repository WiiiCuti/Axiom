"""Question-type aware retrieval: mechanism questions search the method + property first (no dataset
term), with dataset-anchored and co-occurrence queries as a secondary share; comparative questions keep
the dataset-anchored plan unchanged. No network, no LLM (placeholder names only)."""

import asyncio

import pytest

from src.agents.literature_policy import (
    MECHANISM_MAX_SECONDARY,
    dataset_terms,
    mechanism_ranking_query,
    method_terms,
    plan_retrieval,
    question_focus,
    retrieval_queries,
    select_candidates,
    strip_dataset_terms,
)
from src.agents.nodes import axiom
from src.agents.prompts.query_planning import SubQueryPlan, get_query_planning_prompt
from src.services.academic_search import cooccurrence_pairs

DATASET = "omicron"
DOMAIN = [DATASET, "alias one", "alias two"]
MECHANISM_Q = "How does the leaf budget of Zetatree affect its generalization on the Omicron dataset?"
COMPARATIVE_Q = "Does Zetatree outperform a nearest-centroid baseline on the Omicron dataset?"


def _has_dataset(q):
    low = q.casefold()
    return any(t in low for t in DOMAIN)


def _has_focus(q):
    low = q.casefold()
    return "zetatree" in low or "leaf budget" in low or "split fraction" in low


class _Planner:
    """Fake query planner: the LLM answer is fixed per question type."""

    calls = []

    def __init__(self, *a, **k):
        pass

    async def ainvoke(self, payload):
        _Planner.calls.append(payload)
        if payload["question_type"] == "mechanism":
            return SubQueryPlan(
                normalized_question=MECHANISM_Q,
                sub_queries=[
                    "Zetatree leaf budget generalization",
                    "leaf budget effect on Zetatree accuracy",
                    "Omicron dataset Zetatree tuning",
                    "Zetatree benchmark Omicron alias one",
                ],
                required_terms=["zetatree"],
                excluded_terms=[],
                method_terms=["Zetatree"],
                property_terms=["leaf budget", "split fraction"],
            )
        return SubQueryPlan(
            normalized_question=COMPARATIVE_Q,
            sub_queries=["Zetatree versus nearest centroid accuracy", "Omicron dataset Zetatree benchmark"],
            required_terms=["zetatree"],
            excluded_terms=[],
        )


@pytest.fixture
def planner(monkeypatch):
    _Planner.calls = []
    monkeypatch.setattr(axiom, "_StructuredLLMInvoker", _Planner)
    return _Planner


def _state(topic, **extra):
    return {
        "original_topic": topic,
        "literature_context": {"domain_terms": list(DOMAIN), **extra.pop("ctx", {})},
        **extra,
    }


def test_prompt_carries_question_type_and_stays_generic():
    rendered = " ".join(str(getattr(m, "prompt", m)) for m in get_query_planning_prompt().messages)
    assert "{question_type}" in rendered and "method_terms" in rendered and "property_terms" in rendered
    assert SubQueryPlan(normalized_question="abc", sub_queries=["q"]).method_terms == []


def test_mechanism_plan_targets_method_and_property_without_the_dataset(planner):
    out = asyncio.run(axiom.plan_search_node(_state(MECHANISM_Q)))
    assert planner.calls[0]["question_type"] == "mechanism"
    assert "dataset-anchored minority" in planner.calls[0]["topic"]
    subs = out["sub_queries"]
    purposes = out["sub_query_purposes"]
    primary = [q for q in subs if purposes[q] == "method_property"]
    secondary = [q for q in subs if purposes[q] == "dataset_anchored"]
    assert set(purposes) == set(subs) and set(purposes.values()) == {"method_property", "dataset_anchored"}
    assert len(primary) > len(subs) / 2, subs  # majority lack the dataset term
    assert all(not _has_dataset(q) and _has_focus(q) for q in primary), primary
    assert 1 <= len(secondary) <= MECHANISM_MAX_SECONDARY and all(_has_dataset(q) for q in secondary)
    assert subs[: len(primary)] == primary  # primary first
    assert out["question_focus"] == {"method": ["Zetatree"], "property": ["leaf budget", "split fraction"]}
    # The normalized question is not dataset-prefixed for a mechanism question.
    assert out["normalized_question"] == MECHANISM_Q and out["search_query"] == MECHANISM_Q


def test_comparative_plan_is_unchanged(planner):
    out = asyncio.run(axiom.plan_search_node(_state(COMPARATIVE_Q)))
    assert planner.calls[0]["question_type"] == "comparative"
    assert "retain in every query" in planner.calls[0]["topic"]
    assert out["sub_queries"] == [
        "omicron Zetatree versus nearest centroid accuracy",
        "Omicron dataset Zetatree benchmark",
    ]
    assert out["sub_query_purposes"] == {q: "dataset_anchored" for q in out["sub_queries"]}
    assert out["question_focus"] == {}
    assert out["normalized_question"] == COMPARATIVE_Q  # already names the dataset: unchanged


def test_comparison_cue_in_normalized_question_forces_comparative_plan(monkeypatch):
    class Planner(_Planner):
        async def ainvoke(self, payload):
            plan = await super().ainvoke(payload)
            return plan.model_copy(update={"normalized_question": "Zetatree versus baseline on Omicron"})

    monkeypatch.setattr(axiom, "_StructuredLLMInvoker", Planner)
    out = asyncio.run(axiom.plan_search_node(_state(MECHANISM_Q)))
    assert set(out["sub_query_purposes"].values()) == {"dataset_anchored"}
    assert out["question_focus"] == {}
    assert all(_has_dataset(q) for q in out["sub_queries"])


def test_planner_failure_falls_back_to_dataset_free_queries_for_mechanism(monkeypatch):
    class Broken:
        def __init__(self, *a, **k):
            pass

        async def ainvoke(self, payload):
            raise RuntimeError("planner down")

    monkeypatch.setattr(axiom, "_StructuredLLMInvoker", Broken)
    out = asyncio.run(axiom.plan_search_node(_state(MECHANISM_Q, ctx={"method_terms": ["Zetatree"]})))
    purposes = out["sub_query_purposes"]
    primary = [q for q in out["sub_queries"] if purposes[q] == "method_property"]
    assert len(primary) > len(out["sub_queries"]) / 2
    assert all(not _has_dataset(q) and "zetatree" in q.casefold() for q in primary), primary


def test_premise_queries_keep_their_purpose_in_a_mechanism_plan(planner):
    pq = ["concept alpha impossibility", "concept alpha theorem"]
    out = asyncio.run(axiom.plan_search_node(_state(MECHANISM_Q, ctx={"premise_queries": pq})))
    assert out["sub_queries"][-2:] == pq
    assert all(out["sub_query_purposes"][q] == "premise" for q in pq)


def test_plan_retrieval_composes_primary_queries_from_focus_terms():
    st = _state(MECHANISM_Q, question_focus={"method": ["Zetatree"], "property": ["leaf budget"]})
    subs, purposes = plan_retrieval(["Omicron dataset Zetatree tuning"], MECHANISM_Q, st, "mechanism")
    primary = [q for q in subs if purposes[q] == "method_property"]
    assert primary and all(not _has_dataset(q) and _has_focus(q) for q in primary)
    assert "Zetatree leaf budget" in primary
    assert len([q for q in subs if purposes[q] == "dataset_anchored"]) < len(primary)
    # comparative: identical to plain anchoring
    subs, purposes = plan_retrieval(["Zetatree tuning"], COMPARATIVE_Q, st, "comparative")
    assert subs == ["omicron Zetatree tuning"] and purposes == {"omicron Zetatree tuning": "dataset_anchored"}


def test_dataset_terms_exclude_method_focus_terms():
    st = _state(
        MECHANISM_Q,
        ctx={"domain_terms": [DATASET, "Zetatree", "alias one"]},
        question_focus={"method": ["zetatree"], "property": []},
    )
    assert dataset_terms(st) == [DATASET, "alias one"]
    assert method_terms(st) == ["zetatree"]
    assert question_focus({"literature_context": {"premise_concepts": ["Zetatree", "leaf budget"]}}) == {
        "method": ["Zetatree"],
        "property": ["leaf budget"],
    }


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (MECHANISM_Q, "How does the leaf budget of Zetatree affect its generalization?"),
        ("Zetatree tuning on Omicron", "Zetatree tuning"),
        ("omicron Zetatree leaf budget", "Zetatree leaf budget"),
        ("Zetatree alias one benchmark results", "Zetatree results"),
        ("omicron", "omicron"),  # nothing would remain: unchanged
    ],
)
def test_strip_dataset_terms(text, expected):
    assert strip_dataset_terms(text, DOMAIN) == expected


def test_mechanism_ranking_query_drops_dataset_and_adds_focus():
    st = _state(
        MECHANISM_Q,
        normalized_question=MECHANISM_Q,
        question_focus={"method": ["Zetatree"], "property": ["leaf budget", "split fraction"]},
    )
    rq = mechanism_ranking_query(MECHANISM_Q, st)
    assert not _has_dataset(rq) and rq.endswith("split fraction") and "leaf budget" in rq


def test_focus_method_terms_scope_lexical_candidates():
    st = _state(MECHANISM_Q, question_focus={"method": ["Zetatree"], "property": ["leaf budget"]})
    papers = [
        {
            "paper_id": "p1",
            "title": "Zetatree leaf budget study",
            "abstract": "Zetatree leaf budget generalization analysis.",
        },
        {"paper_id": "p2", "title": "Unrelated speech work", "abstract": "nothing in common here at all."},
    ]
    cands, diag = select_candidates(papers, st, ["Zetatree leaf budget generalization"], 5)
    assert [p["paper_id"] for p in cands] == ["p1"] and diag["domain_candidates"] == 1


def test_retrieval_queries_assigns_purposes_and_anchors():
    st = _state(
        MECHANISM_Q,
        question_focus={"method": ["Zetatree"], "property": ["leaf budget"]},
        sub_query_purposes={"planned primary": "method_property"},
    )
    rows = retrieval_queries(["planned primary", "Omicron tuning", "accuracy survey"], st, "mechanism")
    assert rows == [
        ("Zetatree planned primary", "method_property", ["Zetatree"]),
        ("Omicron tuning", "dataset_anchored", DOMAIN),
        ("Zetatree accuracy survey", "method_property", ["Zetatree"]),
    ]
    assert retrieval_queries(["accuracy survey"], st, "comparative") == [
        ("omicron accuracy survey", "dataset_anchored", DOMAIN)
    ]


def test_cooccurrence_pairs_put_method_focus_first():
    assert cooccurrence_pairs(DOMAIN, focus_terms=["Zetatree"]) == [
        (DATASET, "Zetatree"),
        (DATASET, "alias one"),
        (DATASET, "alias two"),
    ]
    assert cooccurrence_pairs([DATASET], focus_terms=["Zetatree"]) == [(DATASET, "Zetatree")]
    assert cooccurrence_pairs(DOMAIN) == [(DATASET, "alias one"), (DATASET, "alias two")]


def _fake_search(monkeypatch, calls, cooc):
    async def fake(payload):
        calls.append(payload)
        return {"papers": [], "warnings": [], "health": {"successful_sources": ["openalex"], "failed_sources": []}}

    class Tool:
        ainvoke = staticmethod(fake)

    async def fake_cooc(pairs, limit, *, metadata_only):
        cooc.append(pairs)
        return {"papers": [], "warnings": [], "health": {"successful_sources": ["openalex"], "failed_sources": []}}

    monkeypatch.setattr(axiom, "search_academic_sources", Tool())
    monkeypatch.setattr(axiom, "search_openalex_cooccurrence", fake_cooc)
    monkeypatch.setattr(axiom.get_settings(), "literature_cooccurrence_search", True)


def test_search_node_mechanism_anchors_by_purpose(monkeypatch):
    calls, cooc = [], []
    _fake_search(monkeypatch, calls, cooc)
    st = _state(
        MECHANISM_Q,
        normalized_question=MECHANISM_Q,
        max_results=10,
        question_focus={"method": ["Zetatree"], "property": ["leaf budget"]},
        sub_queries=["Zetatree leaf budget generalization", "Omicron dataset Zetatree tuning"],
        sub_query_purposes={
            "Zetatree leaf budget generalization": "method_property",
            "Omicron dataset Zetatree tuning": "dataset_anchored",
        },
    )
    out = asyncio.run(axiom.search_academic_sources_node(st))
    assert [(c["query"], c["anchor_terms"]) for c in calls] == [
        ("Zetatree leaf budget generalization", ["Zetatree"]),
        ("Omicron dataset Zetatree tuning", DOMAIN),
    ]
    assert cooc == [[(DATASET, "Zetatree"), (DATASET, "alias one"), (DATASET, "alias two")]]
    assert out["retrieval_plan"]["question_type"] == "mechanism"
    assert [r["purpose"] for r in out["retrieval_plan"]["sub_queries"]] == ["method_property", "dataset_anchored"]
    assert out["retrieval_plan"]["cooccurrence_pairs"][0] == {"pair": [DATASET, "Zetatree"], "purpose": "cooccurrence"}
    assert out["sub_query_purposes"] == st["sub_query_purposes"]


def test_search_node_comparative_anchors_every_query_with_the_dataset(monkeypatch):
    calls, cooc = [], []
    _fake_search(monkeypatch, calls, cooc)
    st = _state(
        COMPARATIVE_Q,
        normalized_question=COMPARATIVE_Q,
        max_results=10,
        sub_queries=["Zetatree versus nearest centroid accuracy"],
    )
    out = asyncio.run(axiom.search_academic_sources_node(st))
    assert [(c["query"], c["anchor_terms"]) for c in calls] == [
        ("omicron Zetatree versus nearest centroid accuracy", DOMAIN)
    ]
    assert cooc == [[(DATASET, "alias one"), (DATASET, "alias two")]]
    assert out["sub_query_purposes"] == {"omicron Zetatree versus nearest centroid accuracy": "dataset_anchored"}
