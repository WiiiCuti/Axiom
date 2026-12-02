"""Offline dataset integrity and evaluator contracts; no live provider calls."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from src.experiments.evaluation import classification_diagnostics
from src.experiments.schemas import ExperimentRequest, Sample
from src.experiments.service import ExperimentService
from src.research_programs.datasets.gas_sensor_drift import (
    ARCHIVE_NAME,
    BATCH_COUNTS,
    load_archive,
    mission,
    parse_batch,
)
from tests.test_services.test_experiments import Generator, Runner, enqueue_and_claim, setup_run

ARCHIVE = Path(__file__).resolve().parents[2] / ARCHIVE_NAME


@pytest.mark.skipif(not ARCHIVE.is_file(), reason="Place the supplied UCI 270 archive in the repository root")
def test_supplied_gas_archive_keeps_all_rows_features_and_temporal_splits():
    dataset, manifest = load_archive(ARCHIVE)
    assert len(dataset.train) == 3275
    assert len(dataset.validation) == 6271
    assert len(dataset.test) == 4364
    assert manifest["total_rows"] == sum(BATCH_COUNTS) == 13910
    assert manifest["metrics_computed"] is False
    for split, batches in (("train", {1, 2, 3}), ("validation", {4, 5, 6, 7}), ("test", {8, 9, 10})):
        rows = getattr(dataset, split)
        assert {r.evaluation_group for r in rows} == {f"batch_{b:02d}" for b in batches}
        assert all(len(r.features) == 128 and r.label in range(6) for r in rows)
    assert dataset.train[0].features[0] == 15596.1621
    assert dataset.train[0].label == 0
    assert "concentration" not in dataset.train[0].model_dump()
    assert mission().max_days == 30


def test_unknown_archive_is_rejected_before_parsing(tmp_path):
    archive = tmp_path / "other.zip"
    archive.write_bytes(b"different data")
    with pytest.raises(ValueError, match="checksum"):
        load_archive(archive)


@pytest.mark.parametrize("error", ["missing_feature", "unordered_index", "nonfinite", "invalid_label"])
def test_malformed_gas_rows_are_rejected(error):
    tokens = ["1;10"] + [f"{i}:{i}.0" for i in range(1, 129)]
    if error == "missing_feature":
        tokens.pop()
    elif error == "unordered_index":
        tokens[2] = "1:2.0"
    elif error == "nonfinite":
        tokens[1] = "1:nan"
    else:
        tokens[0] = "7;10"
    with pytest.raises((ValueError, ValidationError)):
        parse_batch(" ".join(tokens).encode(), 1)


def test_macro_f1_and_per_batch_scores_have_independent_expected_values():
    rows = [
        Sample(sample_id=str(i), features=[float(i)], label=label, evaluation_group="early" if i < 3 else "late")
        for i, label in enumerate([0, 0, 1, 0, 0, 1])
    ]
    result = classification_diagnostics([0, 1, 1, 0, 0, 0], rows, {0, 1})
    assert result["accuracy"] == pytest.approx(4 / 6)
    assert result["macro_f1"] == pytest.approx((0.75 + 0.5) / 2)
    assert result["by_group"]["early"]["macro_f1"] == pytest.approx(2 / 3)
    assert result["by_group"]["late"]["macro_f1"] == pytest.approx(0.4)
    with pytest.raises(ValueError, match="count"):
        classification_diagnostics([0], rows, {0, 1})
    with pytest.raises(ValueError, match="outside"):
        classification_diagnostics([99] * 6, rows, {0, 1})


def test_macro_f1_uses_fixed_training_classes_for_batches_with_absent_classes():
    rows = [Sample(sample_id="a", features=[0], label=0)]
    result = classification_diagnostics([0], rows, {0, 1})
    assert result["accuracy"] == 1
    assert result["macro_f1"] == 0.5  # absent class contributes zero, explicitly documented


async def test_grouped_exploration_scores_validation_without_exposing_groups_or_test(postgres_test_url):
    repo, project, actor, original = setup_run(postgres_test_url)
    values = original.model_dump(mode="json")
    values["mode"] = "explore"
    holdout = values["dataset"].pop("test")
    for split in ("train", "validation"):
        for index, row in enumerate(values["dataset"][split]):
            row["evaluation_group"] = f"{split}_{index % 2}"
    spec = ExperimentRequest(**values)
    job = enqueue_and_claim(repo, project, actor, spec)
    runner = Runner()
    result = await ExperimentService(repo, generator=Generator(), runner=runner).run_job(job, "worker-1")
    assert result["quality_status"] == "valid_exploration"
    assert result["selection_metric"] == "accuracy"
    assert "final_test" not in result
    assert result["rounds"][0]["diagnostics"]["macro_f1"]["mean"] == 1.0
    assert set(result["rounds"][0]["diagnostics"]["by_group"]) == {"validation_0", "validation_1"}
    assert "by_group" in result["baseline_validation_diagnostics"]
    for call in runner.calls:
        assert set(call) == {
            "code",
            "train_x",
            "train_y",
            "eval_x",
            "seed",
            "image_id",
            "timeout_seconds",
            "fit_timeout",
            "predict_timeout",
            "probe_budget",
        }
        assert "eval_y" not in call and "test" not in call
        assert call["eval_x"] != [r["features"] for r in holdout]
