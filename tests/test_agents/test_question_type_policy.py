"""Question-type policy: comparative questions keep the strict target-dataset policy; mechanism
questions accept other-dataset studies of the same method/property as supporting. No network, no LLM."""

import asyncio
from types import SimpleNamespace

import pytest

from src.agents.literature_policy import classify_question_type, question_type
from src.agents.nodes import axiom
from src.agents.prompts.relevance import (
    QUESTION_TYPE_RULES,
    PaperRelevanceDecision,
    apply_question_type,
    derive_relevance_label,
    evidence_scope_for,
    get_paper_relevance_prompt,
)
from src.config import get_settings
from src.research_programs import manuscript, rigor
from tests.test_agents.test_program_literature_policy import paper, program_state
from tests.test_services.test_manuscript_and_rigor import FakeRepo, program, trial

COMPARATIVE_Q = "Does method Alpha outperform method Beta in accuracy on the Gamma benchmark dataset?"
MECHANISM_Q = "How do the depth and the subsample ratio of method Alpha influence its generalization on the Gamma benchmark dataset?"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (COMPARATIVE_Q, "comparative"),
        ("How does the accuracy of Alpha compare to Beta on Gamma?", "comparative"),
        ("Alpha versus Beta on Gamma", "comparative"),
        (MECHANISM_Q, "mechanism"),
        ("Why does a larger learning rate destabilise training of Alpha?", "mechanism"),
        ("What is the effect of the regularisation strength on Alpha?", "mechanism"),
        ("To what extent does Alpha improve accuracy on Gamma compared with Beta?", "comparative"),
        ("Is Alpha accurate on Gamma?", "comparative"),
        # A reference baseline is incidental when the question asks how a factor affects the method.
        (
            "How do depth and subsample ratio influence the generalization of Alpha on Gamma compared to the Beta baseline?",
            "mechanism",
        ),
        ("How does the accuracy of Alpha on Gamma compare with Beta?", "comparative"),
        ("Does the depth of Alpha affect accuracy better than Beta?", "comparative"),
        ("", "comparative"),
    ],
)
def test_deterministic_classifier(text, expected):
    assert classify_question_type(text) == expected


def test_declared_type_used_but_comparative_cue_wins():
    st = {"literature_context": {"question_type": "mechanism"}}
    assert question_type(st, MECHANISM_Q) == ("mechanism", "literature_context")
    assert question_type(st, COMPARATIVE_Q) == ("comparative", "comparative_cue")
    assert question_type({"literature_context": {"question_type": "comparative"}}, MECHANISM_Q) == (
        "comparative",
        "literature_context",
    )
    assert question_type({}, MECHANISM_Q) == ("mechanism", "deterministic_fallback")
    baseline_q = MECHANISM_Q.rstrip("?") + " compared to the Beta baseline?"
    assert question_type(st, baseline_q) == ("mechanism", "literature_context")
    # Each text is checked on its own: a comparison wording in the normalized question still wins.
    assert question_type(st, MECHANISM_Q, "How does Alpha compare with Beta on Gamma?")[0] == "comparative"
    assert question_type({"literature_context": {"question_type": "bogus"}}, "Is Alpha accurate?") == (
        "comparative",
        "deterministic_fallback",
    )


@pytest.mark.parametrize(
    ("label", "target", "sides", "comparative", "mechanism"),
    [
        # Target-dataset results: identical for both types.
        ("background", True, "both", "direct", "direct"),
        ("background", True, "one", "supporting", "supporting"),
        ("irrelevant", True, None, "supporting", "supporting"),
        # Other-dataset study of the same method and property.
        ("background", False, "both", "background", "supporting"),
        ("supporting", False, "both", "supporting", "supporting"),
        # Direct still requires the target dataset.
        ("direct", False, "both", "direct", "supporting"),
        ("direct", None, None, "direct", "supporting"),
        # Otherwise the judge label is kept, as for comparative questions (never direct).
        ("supporting", False, "one", "supporting", "supporting"),
        ("supporting", False, "none", "supporting", "supporting"),
        ("background", False, "one", "background", "background"),
        ("irrelevant", False, "both", "irrelevant", "irrelevant"),
        ("background", None, None, "background", "background"),
    ],
)
def test_label_derivation_by_question_type(label, target, sides, comparative, mechanism):
    assert derive_relevance_label(label, target, sides) == comparative
    assert derive_relevance_label(label, target, sides, question_type="comparative") == comparative
    assert derive_relevance_label(label, target, sides, question_type="mechanism") == mechanism
    d = PaperRelevanceDecision(
        paper_id="p", label=label, reason="fixture", target_dataset_results=target, sides_reported=sides
    )
    assert d.label == comparative  # the validator alone is the comparative (unchanged) policy
    assert apply_question_type(d, "mechanism").label == mechanism
    assert d.judge_label == label


def test_evidence_scope():
    assert evidence_scope_for("supporting", False) == "other_dataset"
    assert evidence_scope_for("supporting", None) == "other_dataset"
    assert evidence_scope_for("direct", True) == "target_dataset"
    assert evidence_scope_for("background", True) is None


def test_prompt_defaults_to_comparative_and_carries_rules():
    prompt = get_paper_relevance_prompt()
    base = dict(topic="q", normalized_question="q", required_terms="t", excluded_terms="e", papers_text="x")
    human = prompt.format_messages(**base)[1].content
    assert "<question_type>comparative</question_type>" in human
    assert QUESTION_TYPE_RULES["comparative"] in human
    human = prompt.format_messages(
        **base, question_type="mechanism", question_type_rules=QUESTION_TYPE_RULES["mechanism"]
    )[1].content
    assert "<question_type>mechanism</question_type>" in human and "other datasets" in human


# ------------------------------------------------------------------ screening node


def _install(monkeypatch, decisions):
    payloads = []
    monkeypatch.setattr(get_settings(), "qdrant_enabled", True)
    monkeypatch.setattr(get_settings(), "qdrant_fallback_enabled", False)

    class Store:
        collection = "fixture"
        embedding_model = "fixture-model"

        def __init__(self, **kwargs):
            pass

        async def index_and_rank(self, items, query, job_id, limit):
            return [{**p, "relevance_score": 0.9 - i * 0.01, "rank": i + 1} for i, p in enumerate(items)]

    async def judge(payload):
        payloads.append(payload)
        ids = [line[4:] for line in payload["papers_text"].split("\n") if line.startswith("ID: ")]
        # Real validated decisions, so the comparative derivation runs exactly as in production.
        return SimpleNamespace(decisions=[PaperRelevanceDecision(paper_id=pid, **decisions[pid]) for pid in ids])

    monkeypatch.setattr(axiom, "QdrantVectorStore", Store)
    monkeypatch.setattr(axiom, "_StructuredLLMInvoker", lambda *a, **kw: SimpleNamespace(ainvoke=judge))
    return payloads


# Three Alpha studies on other datasets (same method and property), one paper merely applying Alpha.
OTHER = {
    "label": "background",
    "reason": "Studies Alpha depth effects on other datasets.",
    "target_dataset_results": False,
    "sides_reported": "both",
}
DECISIONS = {
    "o1": OTHER,
    "o2": OTHER,
    "o3": OTHER,
    "app": {
        "label": "background",
        "reason": "Applies Alpha to an unrelated task.",
        "target_dataset_results": False,
        "sides_reported": "one",
    },
}


def _state(topic, ctx_type=None):
    papers = [
        paper(pid, f"Gamma benchmark Alpha study {pid}", f"Gamma benchmark Alpha depth study {pid}.")
        for pid in DECISIONS
    ]
    ctx = {"domain_terms": ["gamma benchmark"], "screening_mode": "top_k", "screening_top_k": 4}
    if ctx_type:
        ctx["question_type"] = ctx_type
    return program_state(
        original_topic=topic,
        normalized_question=topic,
        papers=papers,
        literature_context=ctx,
        required_terms=[],
        search_attempt=1,
        max_results=10,
    )


def test_mechanism_question_other_dataset_papers_are_supporting(monkeypatch):
    payloads = _install(monkeypatch, DECISIONS)
    result = asyncio.run(axiom.screen_papers_node(_state(MECHANISM_Q, "mechanism")))
    diag = result["screening_diagnostics"]
    assert diag["question_type"] == "mechanism" and diag["question_type_source"] == "literature_context"
    assert payloads[0]["question_type"] == "mechanism"
    assert payloads[0]["question_type_rules"] == QUESTION_TYPE_RULES["mechanism"]
    labels = {d["paper_id"]: d["label"] for d in diag["judge_decisions"]}
    assert labels == {"o1": "supporting", "o2": "supporting", "o3": "supporting", "app": "background"}
    scopes = {d["paper_id"]: d.get("evidence_scope") for d in diag["judge_decisions"]}
    assert scopes == {"o1": "other_dataset", "o2": "other_dataset", "o3": "other_dataset", "app": None}
    assert diag["direct"] == 0 and diag["supporting"] == 3
    assert diag["other_dataset_paper_ids"] == ["o1", "o2", "o3"]
    # The judge's own answers stay auditable next to the derived label.
    row = next(d for d in diag["judge_decisions"] if d["paper_id"] == "o1")
    assert (row["judge_label"], row["target_dataset_results"], row["sides_reported"]) == ("background", False, "both")
    # Direct still requires the target dataset: the coverage gate stays unmet.
    assert result.get("error")


def test_comparative_question_other_dataset_papers_stay_background(monkeypatch):
    payloads = _install(monkeypatch, DECISIONS)
    # Even a (wrong) declared mechanism type cannot relax a question with an explicit comparison cue.
    result = asyncio.run(axiom.screen_papers_node(_state(COMPARATIVE_Q, "mechanism")))
    diag = result["screening_diagnostics"]
    assert diag["question_type"] == "comparative"
    assert payloads[0]["question_type"] == "comparative"
    labels = {d["paper_id"]: d["label"] for d in diag["judge_decisions"]}
    assert labels == {"o1": "background", "o2": "background", "o3": "background", "app": "background"}
    assert diag["supporting"] == 0 and diag["other_dataset_paper_ids"] == []


def test_mechanism_without_declared_type_uses_fallback(monkeypatch):
    _install(monkeypatch, DECISIONS)
    diag = asyncio.run(axiom.screen_papers_node(_state(MECHANISM_Q)))["screening_diagnostics"]
    assert (diag["question_type"], diag["question_type_source"]) == ("mechanism", "deterministic_fallback")
    assert diag["supporting"] == 3


# ------------------------------------------------------------------ manuscript statement


def _pack(scope):
    p = program([trial("j1", "RandomForestClassifier", mean=0.81)])
    rows = [
        {"paper_id": pid, "label": "supporting", "reason": "r", "abstract_excerpt": f"Abstract {pid}."}
        | ({"evidence_scope": scope} if scope else {})
        for pid in ("W1", "W2")
    ]
    p["state"]["cycles"][0]["literature_context"] = {"question_type": "mechanism"}
    p["state"]["cycles"][0]["literature_outcome"] = {
        "supporting_paper_ids": ["W1", "W2"],
        "diagnostics": {
            "question_type": "mechanism",
            "judge_decisions": rows,
            "ranked_candidates": [{"paper_id": "W1", "title": "Paper one"}, {"paper_id": "W2", "title": "Paper two"}],
        },
    }
    report = {
        "terminal_status": "completed",
        "is_exploratory": True,
        "exploratory_study": {"label": "Exploratory study", "statement": "No direct paper."},
        "rigor": rigor.status(p),
    }
    return p, report


def test_manuscript_states_no_target_dataset_paper():
    p, report = _pack("other_dataset")
    pk = manuscript.build_evidence_pack(p, report, FakeRepo().catalog("pr1"))
    assert pk["literature_scope"]["no_target_dataset_paper"] is True
    assert pk["literature_scope"]["other_dataset_paper_ids"] == ["W1", "W2"]
    statement = manuscript.no_target_dataset_statement(pk)
    assert statement.startswith("No assessed paper reported results on the target dataset")
    assert statement in manuscript.mandatory_limitations(pk)
    md = asyncio.run(manuscript.synthesize(p, report, FakeRepo().catalog("pr1")))["manuscript"]
    related = md.split("## Related Work")[1].split("## Methods")[0]
    limitations = md.split("## Limitations")[1].split("## Conclusion")[0]
    assert statement in related and statement in limitations
    assert "(supporting, other dataset)" in related


@pytest.mark.parametrize("scope", ["target_dataset", None])
def test_no_statement_with_target_dataset_or_legacy_scope(scope):
    p, report = _pack(scope)
    pk = manuscript.build_evidence_pack(p, report, FakeRepo().catalog("pr1"))
    assert pk["literature_scope"]["no_target_dataset_paper"] is False
    assert manuscript.no_target_dataset_statement(pk) is None
