from __future__ import annotations

from types import SimpleNamespace

from src.services.gap_engine import GapEngine


def test_detect_from_shared_graph_returns_only_unevaluated_topic_methods(monkeypatch) -> None:
    class SharedGraphs:
        def __init__(self, _database_url: str) -> None:
            pass

        def entity_snapshots(self, **_kwargs):
            return [
                {"entity_id": "method_1", "snapshot_entity_type": "METHOD", "snapshot_canonical_name": "FedProx"},
                {"entity_id": "method_2", "snapshot_entity_type": "METHOD", "snapshot_canonical_name": "Unrelated"},
                {"entity_id": "dataset_1", "snapshot_entity_type": "DATASET", "snapshot_canonical_name": "FEMNIST"},
                {"entity_id": "dataset_2", "snapshot_entity_type": "DATASET", "snapshot_canonical_name": "CIFAR-10"},
            ]

        def edge_snapshots(self, **_kwargs):
            return [
                {
                    "snapshot_source_entity_id": "method_1",
                    "snapshot_target_entity_id": "dataset_1",
                    "snapshot_relation_type": "EVALUATES_ON",
                }
            ]

    monkeypatch.setattr("src.shared_knowledge.shared_graph_repository.SharedGraphRepository", SharedGraphs)
    engine = object.__new__(GapEngine)
    engine.graphs = SimpleNamespace(database_url="db")

    gaps = engine.detect_from_shared_graph(shared_graph_version_id="shared_1", topic="fedprox")

    assert [(gap["method"]["canonical_name"], gap["dataset"]["canonical_name"]) for gap in gaps] == [
        ("FedProx", "CIFAR-10"),
    ]
    assert engine.detect_from_shared_graph(shared_graph_version_id="shared_1", topic="missing") == []
