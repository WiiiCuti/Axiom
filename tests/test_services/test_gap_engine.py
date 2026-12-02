from __future__ import annotations

import pytest

from src.services.gap_engine import GapEngine


class _FakeGraphs:
    def entity_snapshots(self, **_kwargs):
        return [
            {"entity_id": "method_a", "snapshot_entity_type": "METHOD", "snapshot_canonical_name": "Method A"},
            {"entity_id": "method_b", "snapshot_entity_type": "METHOD", "snapshot_canonical_name": "Method B"},
            {"entity_id": "dataset_x", "snapshot_entity_type": "DATASET", "snapshot_canonical_name": "Dataset X"},
            {"entity_id": "dataset_y", "snapshot_entity_type": "DATASET", "snapshot_canonical_name": "Dataset Y"},
        ]

    def edge_snapshots(self, **_kwargs):
        return [
            {
                "snapshot_source_entity_id": "method_a",
                "snapshot_target_entity_id": "dataset_x",
                "snapshot_relation_type": "EVALUATES_ON",
                "snapshot_answer_eligible": True,
            }
        ]


class _FakeVectors:
    async def query_evidence(self, **_kwargs):
        return [
            {
                "chunk_id": "future",
                "section_name": "future work",
                "chunk_text": "Method A should be tested on Dataset Y.",
            },
            {"chunk_id": "results", "section_name": "results", "chunk_text": "Method A works on Dataset X."},
        ]


def _engine() -> GapEngine:
    engine = object.__new__(GapEngine)
    engine.graphs = _FakeGraphs()
    engine.vectors = _FakeVectors()
    return engine


def test_missing_evaluations_are_the_entity_cartesian_difference() -> None:
    gaps = _engine()._find_missing_evaluations("project", "graph")

    assert {(gap["subject"], gap["object"]) for gap in gaps} == {
        ("Method A", "Dataset Y"),
        ("Method B", "Dataset X"),
        ("Method B", "Dataset Y"),
    }


@pytest.mark.asyncio
async def test_gap_engine_raises_confidence_only_with_future_work_evidence() -> None:
    gaps = await _engine().detect_gaps(
        project_id="project",
        graph_version_id="graph",
        corpus_version_id="corpus",
        topic="Method A Dataset Y",
    )

    matching = next(gap for gap in gaps if "Method A" in gap["description"] and "Dataset Y" in gap["description"])
    assert matching["confidence"] == "HIGH"
    assert matching["evidence_chunks"][0]["chunk_id"] == "future"
