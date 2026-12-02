"""Deterministic final label derived from the judge's Step 1/2 structured answers."""

import pytest

from src.agents.prompts.relevance import (
    PaperRelevanceBatch,
    PaperRelevanceDecision,
    derive_relevance_label,
)


@pytest.mark.parametrize(
    ("label", "target", "sides", "expected"),
    [
        ("background", True, "both", "direct"),
        ("supporting", True, "both", "direct"),
        ("direct", True, "one", "supporting"),
        ("background", True, "one", "supporting"),
        ("irrelevant", True, "one", "supporting"),
        ("background", True, "none", "supporting"),
        ("irrelevant", True, None, "supporting"),
        ("direct", True, "none", "direct"),
        ("supporting", True, None, "supporting"),
        ("background", False, "both", "background"),
        ("supporting", False, "one", "supporting"),
        ("irrelevant", None, "both", "irrelevant"),
        ("direct", None, None, "direct"),
    ],
)
def test_derive_relevance_label(label, target, sides, expected):
    assert derive_relevance_label(label, target, sides) == expected


def test_decision_keeps_judge_label_and_derives_final():
    d = PaperRelevanceDecision(
        paper_id="p1",
        label="background",
        reason="one side only",
        target_dataset_results=True,
        sides_reported="one",
    )
    assert d.label == "supporting"
    assert d.judge_label == "background"
    assert "judge_label" not in PaperRelevanceDecision.model_json_schema()["properties"]


def test_missing_fields_default_and_keep_label():
    d = PaperRelevanceDecision(paper_id="p1", label="background", reason="general")
    assert d.target_dataset_results is None and d.sides_reported is None
    assert d.label == "background"


def test_malformed_fields_are_tolerated_in_strict_mode():
    batch = PaperRelevanceBatch.model_validate(
        {
            "decisions": [
                {
                    "paper_id": "a",
                    "label": "irrelevant",
                    "reason": "abc",
                    "target_dataset_results": "yes",
                    "sides_reported": "two",
                },
                {
                    "paper_id": "b",
                    "label": "background",
                    "reason": "abc",
                    "target_dataset_results": "maybe",
                    "sides_reported": "BOTH",
                },
                {
                    "paper_id": "c",
                    "label": "supporting",
                    "reason": "abc",
                    "target_dataset_results": None,
                    "sides_reported": None,
                },
            ]
        },
        strict=True,
        extra="forbid",
    )
    a, b, c = batch.decisions
    assert (a.target_dataset_results, a.sides_reported, a.label) == (True, None, "supporting")
    assert (b.target_dataset_results, b.sides_reported, b.label) == (None, "both", "background")
    assert c.label == "supporting"


def test_derived_direct_without_quote_is_still_subject_to_quote_rule():
    d = PaperRelevanceDecision(
        paper_id="p1",
        label="supporting",
        reason="both sides",
        target_dataset_results=True,
        sides_reported="both",
    )
    assert d.label == "direct" and d.evidence_quote is None
