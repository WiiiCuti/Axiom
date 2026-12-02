"""Small deterministic metrics used by the research-layer gold set."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Hashable, Iterable, Mapping
from typing import Any, Protocol

from src.models.schemas.scientific_graph import ScientificExtraction


class ScientificExtractionRunner(Protocol):
    async def extract(
        self,
        *,
        chunk_id: str,
        title: str,
        chunk_text: str,
        section_name: str = "unknown",
        previous_context: str = "",
        next_context: str = "",
    ) -> ScientificExtraction: ...


def precision_recall(
    predicted: Iterable[Hashable],
    expected: Iterable[Hashable],
) -> dict[str, float]:
    predicted_set = set(predicted)
    expected_set = set(expected)
    true_positive = len(predicted_set & expected_set)
    precision = true_positive / len(predicted_set) if predicted_set else 1.0 if not expected_set else 0.0
    recall = true_positive / len(expected_set) if expected_set else 1.0
    return {"precision": precision, "recall": recall}


def recall_at_k(ranked_chunk_ids: list[str], relevant_chunk_ids: list[str], k: int) -> float:
    if k < 1:
        raise ValueError("k must be positive")
    relevant = set(relevant_chunk_ids)
    if not relevant:
        return 1.0
    return len(set(ranked_chunk_ids[:k]) & relevant) / len(relevant)


def evaluate_scientific_extraction_gold(cases: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Score reviewed extraction output without treating mention text as a fact."""
    expected_by_scope: dict[str, set[tuple[str, ...]]] = defaultdict(set)
    predicted_by_scope: dict[str, set[tuple[str, ...]]] = defaultdict(set)
    expected_signatures: dict[str, set[tuple[str, ...]]] = defaultdict(set)
    predicted_positive_signatures: dict[str, set[tuple[str, ...]]] = defaultdict(set)
    forbidden_related_signatures: set[tuple[str, ...]] = set()
    expected_combinations: set[tuple[str, str, str]] = set()
    predicted_combinations: set[tuple[str, str, str]] = set()
    published_assertions = 0
    exact_evidence_assertions = 0

    for case in cases:
        text = str(case["text"])
        expected = case["expected"]
        for assertion in expected["assertions"]:
            key = _expected_assertion_key(assertion)
            expected_by_scope[assertion["assertion_scope"]].add(key)
            expected_signatures[assertion["assertion_scope"]].add(_scope_free_key(key))
        for assertion in expected.get("forbidden_positive_assertions", []):
            forbidden_related_signatures.add(_scope_free_key(_expected_assertion_key(assertion)))
        expected_combinations.update(tuple(item) for item in expected.get("combinations", []))

        extraction = ScientificExtraction.model_validate(case["captured_prediction"])
        normalized, exact = _normalized_assertions(extraction, text)
        published_assertions += len(normalized)
        exact_evidence_assertions += exact
        for item in normalized:
            key = item["key"]
            predicted_by_scope[item["scope"]].add(key)
            if item["scope"] in {"author_study", "baseline_evaluation"}:
                predicted_positive_signatures[item["scope"]].add(_scope_free_key(key))
        predicted_combinations.update(_extraction_combinations(extraction))

    scopes = sorted(set(expected_by_scope) | set(predicted_by_scope))
    by_scope = {scope: precision_recall(predicted_by_scope[scope], expected_by_scope[scope]) for scope in scopes}
    expected_all = set().union(*expected_by_scope.values()) if expected_by_scope else set()
    predicted_all = set().union(*predicted_by_scope.values()) if predicted_by_scope else set()
    positive = set().union(*predicted_positive_signatures.values()) if predicted_positive_signatures else set()
    related_or_background = (
        expected_signatures["related_work"] | expected_signatures["background"] | forbidden_related_signatures
    )
    negated = expected_signatures["negated"]
    combination_scores = precision_recall(predicted_combinations, expected_combinations)
    return {
        "assertions": precision_recall(predicted_all, expected_all),
        "assertions_by_scope": by_scope,
        "experiment_grouping": combination_scores,
        "related_work_false_positive_rate": _false_positive_rate(positive, related_or_background),
        "negation_false_positive_rate": _false_positive_rate(positive, negated),
        "cartesian_product_false_positive_rate": _not_expected_rate(
            predicted_combinations,
            expected_combinations,
        ),
        "exact_evidence_coverage": (exact_evidence_assertions / published_assertions if published_assertions else 1.0),
    }


def extraction_quality_gate(metrics: Mapping[str, Any]) -> bool:
    """Execute extraction quality gate."""
    return (
        metrics["assertions"]["precision"] == 1.0
        and metrics["assertions"]["recall"] == 1.0
        and metrics["experiment_grouping"]["precision"] == 1.0
        and metrics["experiment_grouping"]["recall"] == 1.0
        and metrics["related_work_false_positive_rate"] == 0.0
        and metrics["negation_false_positive_rate"] == 0.0
        and metrics["cartesian_product_false_positive_rate"] == 0.0
        and metrics["exact_evidence_coverage"] == 1.0
    )


async def run_scientific_extraction_gold(
    runner: ScientificExtractionRunner,
    cases: list[Mapping[str, Any]],
) -> dict[str, Any]:
    """Run the current extractor on reviewer-labelled cases for a rollout decision."""
    captured_cases: list[dict[str, Any]] = []
    for case in cases:
        captured = dict(case)
        if case.get("source_status") == "retracted":
            prediction = ScientificExtraction()
        else:
            prediction = await runner.extract(
                chunk_id=str(case["chunk_id"]),
                title="Scientific extraction gold case",
                chunk_text=str(case["text"]),
                section_name=str(case.get("section_name") or "Experiments"),
            )
        captured["captured_prediction"] = prediction.model_dump()
        captured_cases.append(captured)
    metrics = evaluate_scientific_extraction_gold(captured_cases)
    return {"passed": extraction_quality_gate(metrics), "metrics": metrics, "case_count": len(captured_cases)}


def _expected_assertion_key(assertion: Mapping[str, Any]) -> tuple[str, ...]:
    return (
        str(assertion["source"]),
        str(assertion["relation_type"]),
        str(assertion["target_type"]),
        _normalize(str(assertion["target"])),
        str(assertion["assertion_scope"]),
        str(assertion["relation_role"]),
    )


def _normalized_assertions(extraction: ScientificExtraction, text: str) -> tuple[list[dict[str, Any]], int]:
    mentions = {mention.mention_id: mention for mention in extraction.mentions}
    normalized: list[dict[str, Any]] = []
    exact = 0
    for relation in extraction.relations:
        target = mentions[relation.target_mention_id]
        source = "CURRENT_PAPER"
        if relation.source_ref != "CURRENT_PAPER":
            source_mention = mentions[relation.source_ref]
            source = f"{source_mention.entity_type}:{_normalize(source_mention.canonical_name_suggestion)}"
        key = (
            source,
            relation.relation_type,
            target.entity_type,
            _normalize(target.canonical_name_suggestion),
            relation.assertion_scope,
            relation.relation_role,
        )
        normalized.append({"key": key, "scope": relation.assertion_scope})
        exact += int(relation.quote in text)
    return normalized, exact


def _extraction_combinations(extraction: ScientificExtraction) -> set[tuple[str, str, str]]:
    mentions = {mention.mention_id: mention for mention in extraction.mentions}
    combinations: set[tuple[str, str, str]] = set()
    for group in extraction.experiment_groups:
        members = {
            mention_id
            for relation in extraction.relations
            if relation.experiment_local_id == group.experiment_local_id
            for mention_id in (relation.source_ref, relation.target_mention_id)
            if mention_id != "CURRENT_PAPER"
        }
        models = {
            _normalize(mentions[member].canonical_name_suggestion)
            for member in members
            if mentions[member].entity_type == "MODEL"
        }
        datasets = {
            _normalize(mentions[member].canonical_name_suggestion)
            for member in members
            if mentions[member].entity_type == "DATASET"
        }
        tasks = {
            _normalize(mentions[member].canonical_name_suggestion)
            for member in members
            if mentions[member].entity_type == "TASK"
        }
        if group.task_mention_id is not None:
            tasks.add(_normalize(mentions[group.task_mention_id].canonical_name_suggestion))
        combinations.update((model, dataset, task) for model in models for dataset in datasets for task in tasks)
    return combinations


def _scope_free_key(key: tuple[str, ...]) -> tuple[str, ...]:
    return key[:4]


def _false_positive_rate(predicted: set[tuple[str, ...]], forbidden: set[tuple[str, ...]]) -> float:
    return len(predicted & forbidden) / len(predicted) if predicted else 0.0


def _not_expected_rate(predicted: set[tuple[str, ...]], expected: set[tuple[str, ...]]) -> float:
    return len(predicted - expected) / len(predicted) if predicted else 0.0


def _normalize(value: str) -> str:
    return " ".join(value.casefold().split())
