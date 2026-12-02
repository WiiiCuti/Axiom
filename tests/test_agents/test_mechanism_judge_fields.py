"""Mechanism-only judge fields (studies_named_method / studies_asked_property): deterministic label
derivation, schema/prompt selection by question type, and byte-identity of the comparative prompt and
schema with the committed version. No network, no LLM."""

import asyncio
import hashlib
import json
from types import SimpleNamespace

import pytest

from src.agents.nodes import axiom
from src.agents.prompts.relevance import (
    MECHANISM_FIELDS_ADDENDUM,
    PAPER_RELEVANCE_SYSTEM_PROMPT,
    QUESTION_TYPE_RULES,
    MechanismPaperRelevanceBatch,
    MechanismPaperRelevanceDecision,
    PaperRelevanceBatch,
    PaperRelevanceDecision,
    apply_question_type,
    derive_relevance_label,
    get_paper_relevance_prompt,
    relevance_batch_schema,
)
from src.config import get_settings
from tests.test_agents.test_program_literature_policy import paper, program_state
from tests.test_agents.test_question_type_policy import COMPARATIVE_Q, MECHANISM_Q

# sha256 values of the comparative judge prompt and schema at HEAD 8c18458 (relevance.py unchanged there).
HEAD_SYSTEM_PROMPT_SHA256 = "995b35c89cb650f917acd9d857577a9dd8670477165b633b757183da38d8a45c"
HEAD_SCHEMA_SHA256 = "7dd3336c6f225a185ca987abb55aeac6de3c5dd7ea1c02595a4f5ee18d37485f"
HEAD_RENDERED_SHA256 = "a92417dbf9b60d09470c7323a0683bbeb9349327316adf1efe72f0fc1aafbcb3"
HEAD_COMPARATIVE_RULES_SHA256 = "e35976bf0157d58900a857cf1bf9f49b5a3beb4e8ebbbfe107f5eb7d9528f0ca"


def _sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _render(prompt):
    msgs = prompt.format_messages(
        topic="T", normalized_question="N", required_terms="r", excluded_terms="e", papers_text="P"
    )
    return "\n".join(f"{m.type}:{m.content}" for m in msgs)


# ------------------------------------------------------------------ comparative path is byte-identical


def test_comparative_prompt_and_schema_are_byte_identical_to_head():
    assert _sha(PAPER_RELEVANCE_SYSTEM_PROMPT) == HEAD_SYSTEM_PROMPT_SHA256
    assert _sha(json.dumps(PaperRelevanceBatch.model_json_schema(), sort_keys=True)) == HEAD_SCHEMA_SHA256
    assert _sha(_render(get_paper_relevance_prompt())) == HEAD_RENDERED_SHA256
    assert _sha(_render(get_paper_relevance_prompt("comparative"))) == HEAD_RENDERED_SHA256
    assert _sha(QUESTION_TYPE_RULES["comparative"]) == HEAD_COMPARATIVE_RULES_SHA256
    assert relevance_batch_schema() is PaperRelevanceBatch
    assert relevance_batch_schema("comparative") is PaperRelevanceBatch
    assert "studies_named_method" not in PaperRelevanceDecision.model_fields


def test_mechanism_prompt_and_schema_add_only_the_explicit_fields():
    assert relevance_batch_schema("mechanism") is MechanismPaperRelevanceBatch
    rendered = _render(get_paper_relevance_prompt("mechanism"))
    assert rendered.startswith("system:" + PAPER_RELEVANCE_SYSTEM_PROMPT + MECHANISM_FIELDS_ADDENDUM)
    assert "studies_named_method" in rendered and "studies_asked_property" in rendered
    extra = set(MechanismPaperRelevanceDecision.model_fields) - set(PaperRelevanceDecision.model_fields)
    assert extra == {"studies_named_method", "studies_asked_property", "mechanism_quote"}
    assert MechanismPaperRelevanceDecision.model_fields["mechanism_quote"].metadata[0].max_length == 300


# ------------------------------------------------------------------ derivation


@pytest.mark.parametrize(
    ("label", "target", "sides", "method", "prop", "expected"),
    [
        # No target results, both explicit fields true -> supporting whatever the judge said.
        ("background", False, "one", True, True, "supporting"),
        ("background", False, "none", True, True, "supporting"),
        ("irrelevant", False, None, True, True, "supporting"),
        ("direct", False, "one", True, True, "supporting"),
        # One or both false / unanswered -> judge label kept (direct still needs the target dataset).
        ("background", False, "one", True, False, "background"),
        ("background", False, "one", False, True, "background"),
        ("background", False, "one", None, None, "background"),
        ("supporting", False, "one", True, False, "supporting"),
        ("direct", False, "one", False, False, "supporting"),
        # The older sides_reported='both' path still works when the explicit fields are missing.
        ("background", False, "both", None, None, "supporting"),
        # Target results + both true -> direct (as before for sides 'both'); one side -> supporting.
        ("background", True, "one", True, True, "direct"),
        ("background", True, "both", None, None, "direct"),
        ("background", True, "one", True, False, "supporting"),
        ("irrelevant", True, None, False, False, "supporting"),
    ],
)
def test_mechanism_derivation_from_explicit_fields(label, target, sides, method, prop, expected):
    assert derive_relevance_label(label, target, sides, "mechanism", method, prop) == expected
    # The field-based override needs a verbatim mechanism_quote from the paper (hardened 2026-10-12).
    decision = MechanismPaperRelevanceDecision(
        paper_id="p",
        label=label,
        reason="reason text",
        target_dataset_results=target,
        sides_reported=sides,
        studies_named_method=method,
        studies_asked_property=prop,
        mechanism_quote="Alpha depth study" if (method and prop) else None,
    )
    assert apply_question_type(decision, "mechanism", PAPER).label == expected
    assert decision.judge_label == label
    assert decision.mechanism_override == ("quote_verbatim" if (method and prop) else None)


PAPER = {"paper_id": "p", "title": "Gamma benchmark Alpha study", "abstract": "A Gamma  benchmark ALPHA depth study."}


@pytest.mark.parametrize(
    ("quote", "paper", "expected", "override"),
    [
        ("Alpha depth study", PAPER, "supporting", "quote_verbatim"),  # whitespace/case-insensitive
        ("gamma benchmark alpha study", PAPER, "supporting", "quote_verbatim"),  # verbatim in the title
        ("Alpha depth analysis", PAPER, "background", "quote_not_verbatim"),  # paraphrase: judge label kept
        ("depth of Alpha", PAPER, "background", "quote_not_verbatim"),
        (None, PAPER, "background", "quote_missing"),
        ("", PAPER, "background", "quote_missing"),
        ("Alpha depth study", None, "background", "quote_unverifiable_no_paper_text"),
    ],
)
def test_field_override_requires_verbatim_mechanism_quote(quote, paper, expected, override):
    d = MechanismPaperRelevanceDecision(
        paper_id="p",
        label="background",
        reason="other dataset",
        target_dataset_results=False,
        sides_reported="one",
        studies_named_method=True,
        studies_asked_property=True,
        mechanism_quote=quote,
    )
    assert apply_question_type(d, "mechanism", paper).label == expected
    assert d.mechanism_override == override and d.judge_label == "background"


def test_unverified_quote_never_touches_other_paths():
    # sides 'both' (the older path) still upgrades without the explicit fields; the quote gate is only
    # about trusting the two explicit fields.
    d = MechanismPaperRelevanceDecision(
        paper_id="p", label="background", reason="both sides", target_dataset_results=False, sides_reported="both"
    )
    assert apply_question_type(d, "mechanism", PAPER).label == "supporting" and d.mechanism_override is None
    # With target-dataset results the explicit fields count as both sides only with a verbatim quote.
    assert derive_relevance_label("background", True, "one", "mechanism", True, True, True) == "direct"
    assert derive_relevance_label("background", True, "one", "mechanism", True, True, False) == "supporting"
    assert derive_relevance_label("irrelevant", False, None, "mechanism", True, True, False) == "irrelevant"
    # A comparative decision has no override attribute and is never changed.
    c = PaperRelevanceDecision(paper_id="p", label="background", reason="comparative", target_dataset_results=False)
    assert apply_question_type(c, "comparative", PAPER).label == "background"


def test_explicit_fields_never_change_a_comparative_question():
    for method, prop in ((True, True), (True, False)):
        assert derive_relevance_label("background", False, "one", "comparative", method, prop) == "background"
        assert derive_relevance_label("background", True, "one", "comparative", method, prop) == "supporting"
    decision = MechanismPaperRelevanceDecision(
        paper_id="p",
        label="background",
        reason="reason text",
        target_dataset_results=False,
        sides_reported="one",
        studies_named_method=True,
        studies_asked_property=True,
    )
    assert apply_question_type(decision, "comparative").label == "background"


def test_tolerant_booleans_and_quote_bound():
    d = MechanismPaperRelevanceDecision(
        paper_id="p", label="background", reason="reason text", studies_named_method="yes", studies_asked_property="no"
    )
    assert (d.studies_named_method, d.studies_asked_property) == (True, False)
    d = MechanismPaperRelevanceDecision(
        paper_id="p", label="background", reason="reason text", studies_named_method="maybe"
    )
    assert d.studies_named_method is None
    with pytest.raises(ValueError):
        MechanismPaperRelevanceDecision(
            paper_id="p", label="background", reason="reason text", mechanism_quote="x" * 301
        )


# ------------------------------------------------------------------ screening node


def _install(monkeypatch, decisions, schema_cls):
    seen = {"schemas": [], "prompts": [], "payloads": []}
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
        seen["payloads"].append(payload)
        ids = [line[4:] for line in payload["papers_text"].split("\n") if line.startswith("ID: ")]
        return SimpleNamespace(decisions=[schema_cls(paper_id=pid, **decisions[pid]) for pid in ids])

    def invoker(prompt, schema, *a, **kw):
        seen["prompts"].append(prompt)
        seen["schemas"].append(schema)
        return SimpleNamespace(ainvoke=judge)

    monkeypatch.setattr(axiom, "QdrantVectorStore", Store)
    monkeypatch.setattr(axiom, "_StructuredLLMInvoker", invoker)
    return seen


# The observed failure mode: the judge answers sides 'one' and label background with a "not the target
# dataset" reason for papers that study the named method's hyperparameters on other datasets, but
# answers the two explicit fields correctly.
OTHER = {
    "label": "background",
    "reason": "Studies Alpha depth on another dataset, not the target dataset.",
    "target_dataset_results": False,
    "sides_reported": "one",
    "studies_named_method": True,
    "studies_asked_property": True,
    "mechanism_quote": "Alpha depth study",
}
# Same explicit answers, but the quote is a paraphrase: the fields are not trusted, judge label kept.
PARAPHRASED = {**OTHER, "mechanism_quote": "depth of Alpha"}
APPLY = {
    "label": "background",
    "reason": "Applies Alpha to an unrelated task.",
    "target_dataset_results": False,
    "sides_reported": "one",
    "studies_named_method": True,
    "studies_asked_property": False,
}
MECH_DECISIONS = {"o1": OTHER, "o2": OTHER, "para": PARAPHRASED, "app": APPLY}
COMP_DECISIONS = {
    k: {kk: v for kk, v in d.items() if kk not in ("studies_named_method", "studies_asked_property", "mechanism_quote")}
    for k, d in MECH_DECISIONS.items()
}


def _state(topic, ctx_type):
    papers = [
        paper(pid, f"Gamma benchmark Alpha study {pid}", f"Gamma benchmark Alpha depth study {pid}.")
        for pid in MECH_DECISIONS
    ]
    ctx = {
        "domain_terms": ["gamma benchmark"],
        "screening_mode": "top_k",
        "screening_top_k": 4,
        "question_type": ctx_type,
    }
    return program_state(
        original_topic=topic,
        normalized_question=topic,
        papers=papers,
        literature_context=ctx,
        required_terms=[],
        search_attempt=1,
        max_results=10,
    )


def test_mechanism_screening_uses_mechanism_schema_and_derives_from_fields(monkeypatch):
    seen = _install(monkeypatch, MECH_DECISIONS, MechanismPaperRelevanceDecision)
    result = asyncio.run(axiom.screen_papers_node(_state(MECHANISM_Q, "mechanism")))
    diag = result["screening_diagnostics"]
    assert diag["question_type"] == "mechanism"
    assert seen["schemas"] == [MechanismPaperRelevanceBatch]
    assert _render(seen["prompts"][0]) == _render(get_paper_relevance_prompt("mechanism"))
    assert seen["payloads"][0]["question_type_rules"] == QUESTION_TYPE_RULES["mechanism"]
    rows = {d["paper_id"]: d for d in diag["judge_decisions"]}
    assert {k: v["label"] for k, v in rows.items()} == {
        "o1": "supporting",
        "o2": "supporting",
        "para": "background",
        "app": "background",
    }
    assert rows["o1"]["evidence_scope"] == "other_dataset" and "evidence_scope" not in rows["app"]
    # The explicit answers and the judge's own label stay auditable next to the derived label.
    assert (rows["o1"]["judge_label"], rows["o1"]["sides_reported"]) == ("background", "one")
    assert (rows["o1"]["studies_named_method"], rows["o1"]["studies_asked_property"]) == (True, True)
    assert rows["o1"]["mechanism_quote"] == "Alpha depth study"
    assert rows["o1"]["mechanism_override"] == "quote_verbatim"
    # Non-verbatim quote: the explicit fields are not trusted, the judge label is kept and the reason recorded.
    assert (
        rows["para"]["mechanism_quote"] == "depth of Alpha"
        and rows["para"]["mechanism_override"] == "quote_not_verbatim"
    )
    assert rows["para"]["judge_label"] == "background" and "evidence_scope" not in rows["para"]
    assert rows["app"]["studies_asked_property"] is False and "mechanism_override" not in rows["app"]
    assert diag["supporting"] == 2 and diag["other_dataset_paper_ids"] == ["o1", "o2"]


def test_comparative_screening_keeps_comparative_schema_and_prompt(monkeypatch):
    seen = _install(monkeypatch, COMP_DECISIONS, PaperRelevanceDecision)
    result = asyncio.run(axiom.screen_papers_node(_state(COMPARATIVE_Q, "comparative")))
    diag = result["screening_diagnostics"]
    assert diag["question_type"] == "comparative"
    assert seen["schemas"] == [PaperRelevanceBatch]
    assert _sha(_render(seen["prompts"][0])) == HEAD_RENDERED_SHA256
    rows = {d["paper_id"]: d for d in diag["judge_decisions"]}
    assert {k: v["label"] for k, v in rows.items()} == {
        "o1": "background",
        "o2": "background",
        "para": "background",
        "app": "background",
    }
    assert all("studies_named_method" not in r and "mechanism_override" not in r for r in rows.values())
    assert diag["supporting"] == 0
