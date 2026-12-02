from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.evaluation.research_gold import (
    evaluate_scientific_extraction_gold,
    extraction_quality_gate,
    run_scientific_extraction_gold,
)
from src.models.schemas.scientific_graph import ScientificExtraction


def test_reviewed_scientific_gold_set_enforces_assertion_group_and_evidence_invariants():
    path = Path(__file__).parents[1] / "fixtures" / "research_gold_set.json"
    gold = json.loads(path.read_text(encoding="utf-8"))

    assert gold["schema_version"] == "scientific_graph_v2_gold_v1"
    assert len(gold["cases"]) == 8
    metrics = evaluate_scientific_extraction_gold(gold["cases"])

    assert metrics["assertions"] == {"precision": 1.0, "recall": 1.0}
    assert metrics["experiment_grouping"] == {"precision": 1.0, "recall": 1.0}
    assert metrics["related_work_false_positive_rate"] == 0.0
    assert metrics["negation_false_positive_rate"] == 0.0
    assert metrics["cartesian_product_false_positive_rate"] == 0.0
    assert metrics["exact_evidence_coverage"] == 1.0
    assert extraction_quality_gate(metrics) is True


def test_gold_metrics_reject_a_cartesian_product_or_non_exact_evidence():
    case = {
        "text": "We evaluate M1 on D1 for T.",
        "expected": {
            "assertions": [],
            "combinations": [["m1", "d1", "t"]],
        },
        "captured_prediction": {
            "mentions": [
                {"mention_id": "m1", "entity_type": "MODEL", "surface_form": "M1", "canonical_name_suggestion": "M1"},
                {"mention_id": "d1", "entity_type": "DATASET", "surface_form": "D1", "canonical_name_suggestion": "D1"},
                {"mention_id": "d2", "entity_type": "DATASET", "surface_form": "D2", "canonical_name_suggestion": "D2"},
                {"mention_id": "t", "entity_type": "TASK", "surface_form": "T", "canonical_name_suggestion": "T"},
            ],
            "experiment_groups": [{"experiment_local_id": "e", "task_mention_id": "t", "confidence": 0.9}],
            "relations": [
                {
                    "relation_type": "USES",
                    "source_ref": "CURRENT_PAPER",
                    "target_mention_id": "m1",
                    "assertion_scope": "author_study",
                    "relation_role": "proposed_method",
                    "experiment_local_id": "e",
                    "chunk_id": "c",
                    "quote": "MISSING",
                    "confidence": 0.9,
                },
                {
                    "relation_type": "EVALUATES_ON",
                    "source_ref": "CURRENT_PAPER",
                    "target_mention_id": "d1",
                    "assertion_scope": "author_study",
                    "relation_role": "test",
                    "experiment_local_id": "e",
                    "chunk_id": "c",
                    "quote": "MISSING",
                    "confidence": 0.9,
                },
                {
                    "relation_type": "EVALUATES_ON",
                    "source_ref": "CURRENT_PAPER",
                    "target_mention_id": "d2",
                    "assertion_scope": "author_study",
                    "relation_role": "test",
                    "experiment_local_id": "e",
                    "chunk_id": "c",
                    "quote": "MISSING",
                    "confidence": 0.9,
                },
            ],
        },
    }

    metrics = evaluate_scientific_extraction_gold([case])

    assert metrics["cartesian_product_false_positive_rate"] == 0.5
    assert metrics["exact_evidence_coverage"] == 0.0
    assert extraction_quality_gate(metrics) is False


@pytest.mark.asyncio
async def test_gold_runner_evaluates_current_extractor_output_and_skips_retracted_sources():
    class CapturedRunner:
        def __init__(self):
            self.chunk_ids = []

        async def extract(self, *, chunk_id, **_kwargs):
            self.chunk_ids.append(chunk_id)
            return ScientificExtraction.model_validate(
                {
                    "mentions": [
                        {
                            "mention_id": "dataset",
                            "entity_type": "DATASET",
                            "surface_form": "Dataset C",
                            "canonical_name_suggestion": "Dataset C",
                        }
                    ],
                    "relations": [
                        {
                            "relation_type": "EVALUATES_ON",
                            "source_ref": "CURRENT_PAPER",
                            "target_mention_id": "dataset",
                            "assertion_scope": "negated",
                            "relation_role": "test",
                            "chunk_id": "gold_negated",
                            "quote": "We do not use Dataset C.",
                            "confidence": 1.0,
                        }
                    ],
                }
            )

    runner = CapturedRunner()
    result = await run_scientific_extraction_gold(
        runner,
        [
            {
                "chunk_id": "gold_negated",
                "text": "We do not use Dataset C.",
                "expected": {
                    "assertions": [
                        {
                            "source": "CURRENT_PAPER",
                            "relation_type": "EVALUATES_ON",
                            "target_type": "DATASET",
                            "target": "Dataset C",
                            "assertion_scope": "negated",
                            "relation_role": "test",
                        }
                    ],
                    "combinations": [],
                },
            },
            {
                "chunk_id": "gold_retracted",
                "text": "Ignored.",
                "source_status": "retracted",
                "expected": {"assertions": [], "combinations": []},
            },
        ],
    )

    assert result["passed"] is True
    assert runner.chunk_ids == ["gold_negated"]
