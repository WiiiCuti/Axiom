"""Integration Pilot on Real Gas Sensor Drift Data (Train / Validation ONLY, NO Holdout).

Strict Holdout Protection Guidelines:
1. No reading of dataset_registration.json (which packages holdout batches 8-10).
2. Requires a dedicated, trusted development-only dataset source with clear provenance.
3. If no standalone development-only source is available: blocks and skips, refusing to touch holdout.
4. Strict assertion helper detecting any unexpected final_test or test split leaks (no loose 'or' conditions).
5. Negative test proving that assertion helper catches any leaked final_test or test partition.
6. Spy on DockerRunner confirming only train and validation splits are passed to execution.
"""

import copy
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import AsyncMock, patch
from unittest.mock import call as mock_call
from uuid import uuid4

import pytest

from src.experiments.control_verifier import compute_split_fingerprint
from src.experiments.preflight import check_preflight_compatibility
from src.experiments.runner import DockerRunner
from src.experiments.schemas import CodeProposal, ExperimentRequest
from src.experiments.service import ExperimentService
from tests.test_services.test_design_management import MemoryRepo


def assert_strict_holdout_protection(spec: ExperimentRequest | dict, result: dict) -> None:
    """Strictly assert that no holdout data or final test evaluation was performed."""
    # 1. Spec must not contain any test split
    spec = spec.model_dump() if isinstance(spec, ExperimentRequest) else spec
    dataset = spec.get("dataset", {})
    if dataset.get("test") is not None:
        raise AssertionError("Holdout violation: 'test' split found in experiment spec dataset!")
    if spec.get("mode") != "explore":
        raise AssertionError(f"Holdout violation: mode is '{spec.get('mode')}', must be 'explore'!")

    # 2. Final test result must be strictly None or empty, never populated with metrics
    final_test = result.get("final_test")
    if final_test is not None and final_test != {}:
        raise AssertionError(f"Holdout violation: Unexpected non-empty final_test evaluation: {final_test}")

    # 3. Quality status for explore mode must be valid_exploration
    quality_status = result.get("quality_status")
    if quality_status not in ("valid_exploration", None):
        raise AssertionError(f"Unexpected quality_status in explore mode: {quality_status}")


def test_real_gas_data_pilot_negative_final_test_detected():
    """Negative test: Deliberately inject a leaked final_test or test split into result; assertion must fail."""
    # Case A: Injected final_test with metrics
    leaked_final_test_result = {
        "spec": {
            "mode": "explore",
            "dataset": {"name": "gas", "train": [], "validation": []},
        },
        "quality_status": "valid_exploration",
        "final_test": {"metrics": {"mean": 0.85}, "protocol_status": "passed"},
    }
    with pytest.raises(AssertionError) as exc_a:
        assert_strict_holdout_protection(leaked_final_test_result["spec"], leaked_final_test_result)
    assert "Holdout violation: Unexpected non-empty final_test evaluation" in str(exc_a.value)

    # Case B: Injected 'test' partition in spec
    leaked_split_result = {
        "spec": {
            "mode": "explore",
            "dataset": {
                "name": "gas",
                "train": [],
                "validation": [],
                "test": [{"sample_id": "leak_01", "features": [1.0], "label": 0}],
            },
        },
        "quality_status": "valid_exploration",
        "final_test": {},
    }
    with pytest.raises(AssertionError) as exc_b:
        assert_strict_holdout_protection(leaked_split_result["spec"], leaked_split_result)
    assert "Holdout violation: 'test' split found in experiment spec dataset!" in str(exc_b.value)

    # Case C: Mode is confirm instead of explore
    confirm_mode_result = {
        "spec": {
            "mode": "confirm",
            "dataset": {"name": "gas", "train": [], "validation": []},
        },
        "quality_status": "valid_exploration",
        "final_test": {},
    }
    with pytest.raises(AssertionError) as exc_c:
        assert_strict_holdout_protection(confirm_mode_result["spec"], confirm_mode_result)
    assert "Holdout violation: mode is 'confirm'" in str(exc_c.value)


def verify_development_run(spec: ExperimentRequest, result: dict, calls: list) -> dict:
    """Validate split identity and independently recompute both sets of seed metrics."""
    assert_strict_holdout_protection(spec, result)
    assert result["quality_status"] == "valid_exploration"
    assert len(result["rounds"]) == 1
    train_x = [row.features for row in spec.dataset.train]
    train_y = [row.label for row in spec.dataset.train]
    eval_x = [row.features for row in spec.dataset.validation]
    labels = [row.label for row in spec.dataset.validation]
    assert labels
    assert len(calls) == 2 * len(spec.seeds)
    for call in calls:
        assert call.kwargs["train_x"] == train_x, "Training features differ"
        assert call.kwargs["train_y"] == train_y, "Training labels differ"
        assert call.kwargs["eval_x"] == eval_x, "Validation features differ"
        assert call.kwargs["image_id"] == result["image_id"]

    report = {
        "dataset": {
            "name": spec.dataset.name,
            "version": spec.dataset.version,
            "provenance": spec.dataset.provenance,
            "train_fingerprint": compute_split_fingerprint(spec.dataset.train),
            "validation_fingerprint": compute_split_fingerprint(spec.dataset.validation),
        },
        "measurements": {},
    }
    records = {"baseline": result["baseline_evaluation"], "candidate": result["rounds"][0]}
    expected_runs = sorted((record["code"], seed) for record in records.values() for seed in spec.seeds)
    assert sorted((call.kwargs["code"], call.kwargs["seed"]) for call in calls) == expected_runs
    for name, record in records.items():
        executions = record["executions"]
        assert [ex["seed"] for ex in executions] == list(spec.seeds)
        assert record["protocol_status"] == "passed"
        ctx = record["execution_context"]
        assert ctx["code_hash"] == hashlib.sha256(record["code"].encode()).hexdigest()
        assert ctx["image_id"] == result["image_id"]
        assert ctx["runtime_profile"] == spec.runtime_profile
        assert ctx["seeds"] == list(spec.seeds)
        for key in ("train_fingerprint", "validation_fingerprint"):
            assert ctx[key] == report["dataset"][key]
        checked = []
        for ex in executions:
            predictions = ex["predictions"]
            assert len(predictions) == len(labels)
            assert ex["protocol_status"] == "passed"
            assert ex["fit_seconds"] > 0 and ex["predict_seconds"] > 0
            accuracy = sum(p == y for p, y in zip(predictions, labels)) / len(labels)
            assert ex["accuracy"] == pytest.approx(accuracy, abs=1e-12, rel=0)
            checked.append(
                {
                    "seed": ex["seed"],
                    "predictions": predictions,
                    "reported_accuracy": ex["accuracy"],
                    "recomputed_accuracy": accuracy,
                    "fit_seconds": ex["fit_seconds"],
                    "predict_seconds": ex["predict_seconds"],
                    "protocol_status": ex["protocol_status"],
                }
            )
        mean = sum(ex["recomputed_accuracy"] for ex in checked) / len(checked)
        assert record["metrics"]["mean"] == pytest.approx(mean, abs=1e-12, rel=0)
        if name == "baseline":
            assert result["baseline_validation"] == pytest.approx(mean, abs=1e-12, rel=0)
        report["measurements"][name] = {
            "code": record["code"],
            "execution_context": copy.deepcopy(ctx),
            "reported_mean": record["metrics"]["mean"],
            "recomputed_mean": mean,
            "executions": checked,
        }
    return report


def write_pilot_artifact(destination: Path, artifact: dict) -> None:
    with destination.open("x", encoding="utf-8") as output:
        json.dump(artifact, output, indent=2, allow_nan=False)


async def _synthetic_development_run():
    from tests.test_services.test_docker_synthetic_integration import _make_docker_split_spec

    spec = _make_docker_split_spec()
    code = """from sklearn.neighbors import NearestCentroid
def fit(train_x, train_y, seed):
    return NearestCentroid().fit(train_x, train_y)
def predict(model, eval_x):
    return model.predict(eval_x).tolist()
"""
    job = {
        "job_id": "synthetic_pilot_evidence",
        "project_id": "p_test",
        "spec": spec.model_dump(),
        "source": {"gap": None},
        "state": {
            "phase": "validation",
            "rounds": [],
            "best_round": None,
            "baseline_validation": None,
            "control_info": None,
            "image_id": "sha256:synthetic",
        },
    }
    repo = MemoryRepo()
    repo.jobs[job["job_id"]] = job
    generator = AsyncMock()
    generator.propose.return_value = CodeProposal(code=code, rationale="Synthetic evidence", core_mechanism="NC")
    runner = AsyncMock()
    runner.run.return_value = {
        "predictions": [row.label for row in spec.dataset.validation],
        "protocol_status": "passed",
        "protocol_reason": None,
        "stderr": "",
        "duration_seconds": 0.02,
        "fit_seconds": 0.01,
        "predict_seconds": 0.01,
    }
    state = await ExperimentService(repo, generator=generator, runner=runner).run_job(job, "test_worker")
    return spec, state, runner.run.call_args_list


@pytest.mark.asyncio
async def test_pilot_helpers_accept_service_state_and_write_exclusive_artifact(tmp_path):
    spec, state, calls = await _synthetic_development_run()
    assert "spec" not in state
    report = verify_development_run(spec, state, calls)
    report["execution_kind"] = "synthetic_mock_runner"
    destination = tmp_path / "pilot.json"
    write_pilot_artifact(destination, report)
    assert json.loads(destination.read_text()) == report
    with pytest.raises(FileExistsError):
        write_pilot_artifact(destination, report)


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["train_x", "train_y", "eval_x"])
async def test_pilot_rejects_wrong_split_content_with_same_row_count(field):
    spec, state, calls = await _synthetic_development_run()
    changed = [mock_call(**copy.deepcopy(item.kwargs)) for item in calls]
    value = changed[0].kwargs[field]
    if field == "train_y":
        value[0] = 1 - value[0]
    else:
        value[0][0] += 999
    with pytest.raises(AssertionError):
        verify_development_run(spec, state, changed)


@pytest.mark.asyncio
@pytest.mark.parametrize("group", ["baseline", "candidate"])
@pytest.mark.parametrize("field", ["accuracy", "mean"])
async def test_pilot_rejects_inconsistent_seed_and_aggregate_metrics(group, field):
    spec, state, calls = await _synthetic_development_run()
    record = state["baseline_evaluation"] if group == "baseline" else state["rounds"][0]
    if field == "accuracy":
        record["executions"][0]["accuracy"] = 0.25
    else:
        record["metrics"]["mean"] = 0.25
    with pytest.raises(AssertionError):
        verify_development_run(spec, state, calls)


@pytest.mark.asyncio
async def test_real_gas_data_pilot_explore_mode():
    """Run a controlled pilot on real Gas Sensor Drift dataset using real Docker sandbox.

    CRITICAL: Does NOT read dataset_registration.json (which contains holdout batches 8-10).
    Requires a dedicated development-only source. If absent, reports BLOCKER and skips.
    """
    dev_only_dataset_path = Path("data/research/gas_sensor_drift/dataset_development_only.json")
    if not dev_only_dataset_path.exists():
        pytest.skip(
            "BLOCKER: Nguồn development-only độc lập không chứa holdout "
            f"('{dev_only_dataset_path}') chưa sẵn sàng. Tuyệt đối không nạp file chứa holdout để tự tách."
        )

    expected_hash = os.environ.get("AXIOM_DEV_DATA_SHA256")
    if os.environ.get("AXIOM_RUN_DEV_PILOT") != "1" or not expected_hash:
        pytest.skip("BLOCKER: Explicit approval and independently verified development-only SHA256 required")
    source_bytes = dev_only_dataset_path.read_bytes()
    source_hash = hashlib.sha256(source_bytes).hexdigest()
    assert source_hash == expected_hash, "Development-only source differs from approved digest"
    raw_data = json.loads(source_bytes)["dataset"]
    # Verify this dev-only dataset explicitly has no test split
    assert "test" not in raw_data, "Development-only dataset must not contain holdout/test split"

    train_rows = raw_data["train"]
    val_rows = raw_data["validation"]
    assert len(train_rows) == 3275
    assert len(val_rows) == 6271
    assert len(train_rows[0]["features"]) == 128

    spec_dict = {
        "mode": "explore",
        "dataset": {
            "name": "UCI 270 Gas Sensor Array Drift — temporal dev-only",
            "version": "uci270-temporal-dev-only",
            "provenance": "UCI Gas Sensor Array Drift — batches 1-3 train, 4-7 validation",
            "train": train_rows,
            "validation": val_rows,
        },
        "report_version_id": "rep_gas_pilot_001",
        "gap_id": "gap_gas_pilot_001",
        "hypothesis": "Feature scaling with PCA improves classifier stability on gas sensor drift",
        "method_description": "Apply StandardScaler and PCA feature projection before NearestCentroid classifier",
        "manipulated_factor": "PCA feature projection",
        "control_reference": "baseline",
        "baseline": "nearest_centroid",
        "seeds": [11, 23, 37],
        "max_rounds": 1,
        "runtime_profile": "cpu_ml",
        "candidate_interface": "fit_predict_split",
        "schema_version": "classification_split",
    }
    spec = ExperimentRequest.model_validate(spec_dict)

    candidate_code = """
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestCentroid
def fit(train_x, train_y, seed):
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(train_x)
    pca = PCA(n_components=10, random_state=seed)
    x_pca = pca.fit_transform(x_scaled)
    clf = NearestCentroid()
    clf.fit(x_pca, train_y)
    return {"scaler": scaler, "pca": pca, "clf": clf}
def predict(model, eval_x):
    x_s = model["scaler"].transform(eval_x)
    x_p = model["pca"].transform(x_s)
    return list(model["clf"].predict(x_p))
"""
    pf = check_preflight_compatibility(candidate_code, {"input_dim": 128})
    assert pf["status"] == "valid", f"Candidate failed preflight: {pf}"

    repo = MemoryRepo()
    job_id = "job_real_gas_pilot_explore"
    job = {
        "job_id": job_id,
        "project_id": "p_gas_pilot",
        "status": "pending",
        "spec": spec.model_dump(),
        "source": {"gap": None, "source_kind": "gap_backed"},
        "state": {
            "phase": "validation",
            "rounds": [],
            "baseline_validation": None,
            "best_round": None,
            "control_info": None,
        },
    }
    repo.jobs[job_id] = job

    class PilotGenerator:
        async def propose(self, *args, **kwargs):
            return CodeProposal(
                code=candidate_code,
                rationale="StandardScaler + PCA(10) + NearestCentroid on 128 sensor features",
                core_mechanism="PCA feature projection",
                auxiliary_techniques=["StandardScaler"],
                baseline_differentiation="Adds PCA dimensionality reduction to NearestCentroid",
                prior_round_delta="Initial candidate round",
            )

    real_runner = DockerRunner(runtime_profile="cpu_ml")

    with patch.object(real_runner, "run", wraps=real_runner.run) as spy_run:
        service = ExperimentService(repository=repo, generator=PilotGenerator(), runner=real_runner)
        result = await service.run_job(job, "worker_pilot")

        # 1. Strict holdout protection verification
        artifact = verify_development_run(spec, result, spy_run.call_args_list)
        artifact["source"] = {"path": str(dev_only_dataset_path), "sha256": source_hash}
        artifact["execution_kind"] = "real_docker_memory_repository"
        destination = Path("audit") / f"development_pilot_{uuid4().hex}.json"
        write_pilot_artifact(destination, artifact)
        print(f"Pilot evidence: {destination}")
