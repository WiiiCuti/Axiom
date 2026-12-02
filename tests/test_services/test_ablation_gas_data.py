"""3-Configuration Ablation Study on Real Gas Sensor Drift Data.

Ablation Configurations (Train / Validation ONLY, NO Holdout):
- Config 1: Raw NearestCentroid (no preprocessing)
- Config 2: StandardScaler + NearestCentroid (Axiom baseline standard)
- Config 3: StandardScaler + PCA(10) + NearestCentroid (Dimensionality reduction candidate)

Strict Holdout Protection:
1. No reading dataset_registration.json (which packages holdout batches 8-10).
2. Pinned development-only dataset (dataset_development_only.json).
3. Mode must be explore; final_test must be empty.
4. Exactly 9 runner executions across seeds [11, 23, 37].
"""

import copy
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import AsyncMock, patch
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
    spec = spec.model_dump() if isinstance(spec, ExperimentRequest) else spec
    dataset = spec.get("dataset", {})
    if dataset.get("test") is not None:
        raise AssertionError("Holdout violation: 'test' split found in experiment spec dataset!")
    if spec.get("mode") != "explore":
        raise AssertionError(f"Holdout violation: mode is '{spec.get('mode')}', must be 'explore'!")

    final_test = result.get("final_test")
    if final_test is not None and final_test != {}:
        raise AssertionError(f"Holdout violation: Unexpected non-empty final_test evaluation: {final_test}")

    quality_status = result.get("quality_status")
    if quality_status not in ("valid_exploration", None):
        raise AssertionError(f"Unexpected quality_status in explore mode: {quality_status}")


def test_ablation_negative_final_test_detected():
    """Negative test: Deliberately inject a leaked final_test or test split into result; assertion must fail."""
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


def verify_ablation_run(spec: ExperimentRequest, result: dict, calls: list) -> dict:
    """Validate all 3 configurations (9 calls total) and independently recompute metrics."""
    assert_strict_holdout_protection(spec, result)
    assert result["quality_status"] == "valid_exploration"
    assert len(result["rounds"]) == 2

    train_x = [row.features for row in spec.dataset.train]
    train_y = [row.label for row in spec.dataset.train]
    eval_x = [row.features for row in spec.dataset.validation]
    labels = [row.label for row in spec.dataset.validation]
    # Verify 1-to-1 linkage: each of the 3 configs * 3 seeds must map to exactly 1 runner call
    assert len(calls) == 3 * len(spec.seeds)

    report = {
        "dataset": {
            "name": spec.dataset.name,
            "version": spec.dataset.version,
            "provenance": spec.dataset.provenance,
            "train_fingerprint": compute_split_fingerprint(spec.dataset.train),
            "validation_fingerprint": compute_split_fingerprint(spec.dataset.validation),
        },
        "configurations": {},
        "ablation_analysis": {},
    }

    # Map the 3 configurations:
    # Config 1: Round 1 (Raw NearestCentroid)
    # Config 2: Baseline (StandardScaler + NearestCentroid)
    # Config 3: Round 2 (StandardScaler + PCA(10) + NearestCentroid)
    configs_map = {
        "config_1_raw_nearest_centroid": result["rounds"][0],
        "config_2_standard_scaler_nearest_centroid": result["baseline_evaluation"],
        "config_3_standard_scaler_pca10_nearest_centroid": result["rounds"][1],
    }

    matched_call_indices = set()
    for name, record in configs_map.items():
        executions = record["executions"]
        assert [ex["seed"] for ex in executions] == list(spec.seeds)
        assert record["protocol_status"] == "passed"
        ctx = record["execution_context"]
        assert ctx["code_hash"] == hashlib.sha256(record["code"].encode()).hexdigest()
        assert ctx["image_id"] == result["image_id"]
        assert ctx["runtime_profile"] == spec.runtime_profile
        assert ctx["seeds"] == list(spec.seeds)

        checked = []
        for ex in executions:
            # Verify strict 1-to-1 linkage to runner calls
            matching_calls = [
                (idx, call)
                for idx, call in enumerate(calls)
                if call.kwargs.get("code") == record["code"] and call.kwargs.get("seed") == ex["seed"]
            ]
            assert len(matching_calls) == 1, (
                f"Config '{name}' seed {ex['seed']}: expected 1 runner call, found {len(matching_calls)}"
            )
            call_idx, matched_call = matching_calls[0]
            assert call_idx not in matched_call_indices, f"Call {call_idx} was matched more than once"
            matched_call_indices.add(call_idx)

            assert matched_call.kwargs["train_x"] == train_x, "Training features differ from spec"
            assert matched_call.kwargs["train_y"] == train_y, "Training labels differ from spec"
            assert matched_call.kwargs["eval_x"] == eval_x, "Validation features differ from spec"
            assert matched_call.kwargs["image_id"] == result["image_id"]

            predictions = ex["predictions"]
            assert len(predictions) == len(labels)
            assert ex["protocol_status"] == "passed"
            assert ex["fit_seconds"] > 0 and ex["predict_seconds"] > 0
            accuracy = sum(p == y for p, y in zip(predictions, labels)) / len(labels)
            assert ex["accuracy"] == pytest.approx(accuracy, abs=1e-12, rel=0)
            checked.append(
                {
                    "seed": ex["seed"],
                    "reported_accuracy": ex["accuracy"],
                    "recomputed_accuracy": accuracy,
                    "fit_seconds": ex["fit_seconds"],
                    "predict_seconds": ex["predict_seconds"],
                    "protocol_status": ex["protocol_status"],
                    "predictions": list(predictions),
                }
            )
        mean = sum(ex["recomputed_accuracy"] for ex in checked) / len(checked)
        assert record["metrics"]["mean"] == pytest.approx(mean, abs=1e-12, rel=0)

        report["configurations"][name] = {
            "code": record["code"],
            "execution_context": copy.deepcopy(ctx),
            "reported_mean": record["metrics"]["mean"],
            "recomputed_mean": mean,
            "executions": checked,
        }

    assert len(matched_call_indices) == len(calls), "Not all runner calls were linked to executions"

    c1_mean = report["configurations"]["config_1_raw_nearest_centroid"]["recomputed_mean"]
    c2_mean = report["configurations"]["config_2_standard_scaler_nearest_centroid"]["recomputed_mean"]
    c3_mean = report["configurations"]["config_3_standard_scaler_pca10_nearest_centroid"]["recomputed_mean"]

    delta_scaling = c2_mean - c1_mean
    delta_pca = c3_mean - c2_mean
    delta_total = c3_mean - c1_mean

    report["ablation_analysis"] = {
        "config_1_mean": c1_mean,
        "config_2_mean": c2_mean,
        "config_3_mean": c3_mean,
        "delta_scaling": delta_scaling,
        "delta_pca": delta_pca,
        "delta_total": delta_total,
        "delta_scaling_percentage_points": delta_scaling * 100,
        "delta_pca_percentage_points": delta_pca * 100,
        "delta_total_percentage_points": delta_total * 100,
        "delta_scaling_relative_percent": (delta_scaling / c1_mean * 100) if c1_mean else 0.0,
        "delta_pca_relative_percent": (delta_pca / c2_mean * 100) if c2_mean else 0.0,
        "delta_total_relative_percent": (delta_total / c1_mean * 100) if c1_mean else 0.0,
    }

    return report


def write_ablation_artifact(destination: Path, artifact: dict) -> None:
    with destination.open("x", encoding="utf-8") as output:
        json.dump(artifact, output, indent=2, allow_nan=False)


def verify_ablation_artifact_roundtrip(artifact_path: Path, validation_labels: list[int]) -> dict:
    """Independently read an ablation artifact from disk, verify schema,
    recompute accuracy directly from `predictions`, and verify that
    reported and recomputed metrics match within 1e-12 tolerance.
    """
    with artifact_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    assert "configurations" in data, "Missing 'configurations' key in artifact"
    assert "ablation_analysis" in data, "Missing 'ablation_analysis' key in artifact"

    val_len = len(validation_labels)
    assert val_len > 0, "Validation labels cannot be empty"

    recomputed_config_means = {}

    for config_name, config_data in data["configurations"].items():
        executions = config_data.get("executions", [])
        assert executions, f"No executions found in configuration '{config_name}'"

        recomputed_seed_accs = []
        for ex in executions:
            if "predictions" not in ex:
                raise KeyError(
                    f"Execution record for seed {ex.get('seed')} in '{config_name}' is missing 'predictions' key"
                )
            preds = ex["predictions"]
            assert len(preds) == val_len, (
                f"Mismatch in prediction length ({len(preds)}) vs validation labels ({val_len}) for seed {ex['seed']}"
            )
            acc = sum(p == y for p, y in zip(preds, validation_labels)) / val_len
            reported_acc = ex.get("reported_accuracy")
            stored_recomp_acc = ex.get("recomputed_accuracy")
            assert reported_acc == pytest.approx(acc, abs=1e-12, rel=0), (
                f"Seed {ex['seed']} in '{config_name}': reported_accuracy ({reported_acc}) != independently recomputed ({acc})"
            )
            assert stored_recomp_acc == pytest.approx(acc, abs=1e-12, rel=0), (
                f"Seed {ex['seed']} in '{config_name}': stored recomputed_accuracy ({stored_recomp_acc}) != independently recomputed ({acc})"
            )
            recomputed_seed_accs.append(acc)

        config_mean = sum(recomputed_seed_accs) / len(recomputed_seed_accs)
        reported_mean = config_data.get("reported_mean")
        stored_recomp_mean = config_data.get("recomputed_mean")
        assert reported_mean == pytest.approx(config_mean, abs=1e-12, rel=0), (
            f"Config '{config_name}': reported_mean ({reported_mean}) != independently recomputed mean ({config_mean})"
        )
        assert stored_recomp_mean == pytest.approx(config_mean, abs=1e-12, rel=0), (
            f"Config '{config_name}': stored recomputed_mean ({stored_recomp_mean}) != independently recomputed mean ({config_mean})"
        )
        recomputed_config_means[config_name] = config_mean

    c1 = recomputed_config_means["config_1_raw_nearest_centroid"]
    c2 = recomputed_config_means["config_2_standard_scaler_nearest_centroid"]
    c3 = recomputed_config_means["config_3_standard_scaler_pca10_nearest_centroid"]

    delta_scaling = c2 - c1
    delta_pca = c3 - c2
    delta_total = c3 - c1

    analysis = data["ablation_analysis"]
    assert analysis["delta_scaling"] == pytest.approx(delta_scaling, abs=1e-12, rel=0)
    assert analysis["delta_pca"] == pytest.approx(delta_pca, abs=1e-12, rel=0)
    assert analysis["delta_total"] == pytest.approx(delta_total, abs=1e-12, rel=0)

    return {
        "status": "verified",
        "configurations": recomputed_config_means,
        "delta_scaling": delta_scaling,
        "delta_pca": delta_pca,
        "delta_total": delta_total,
    }


@pytest.mark.asyncio
async def test_ablation_harness_synthetic_mock(tmp_path):
    from tests.test_services.test_docker_synthetic_integration import _make_docker_split_spec

    spec = _make_docker_split_spec()
    spec.seeds = [11, 23, 37]
    spec.min_improvement = 0.5
    spec.max_rounds = 2

    job = {
        "job_id": "synthetic_ablation_job",
        "project_id": "p_test_ablation",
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

    class MockGenerator:
        async def propose(self, spec, gap, prior_rounds):
            round_idx = len(prior_rounds) + 1
            code = f"""from sklearn.neighbors import NearestCentroid
def fit(train_x, train_y, seed):
    return NearestCentroid().fit(train_x, train_y)
def predict(model, eval_x):
    return [{round_idx} for _ in eval_x]
"""
            return CodeProposal(
                code=code,
                rationale=f"Synthetic round {round_idx}",
                core_mechanism=f"Mechanism {round_idx}",
            )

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

    service = ExperimentService(repo, generator=MockGenerator(), runner=runner)
    state = await service.run_job(job, "test_worker")
    assert len(runner.run.call_args_list) == 9
    report = verify_ablation_run(spec, state, runner.run.call_args_list)
    report["execution_kind"] = "synthetic_mock_runner"
    destination = tmp_path / "ablation_synthetic.json"
    write_ablation_artifact(destination, report)
    assert destination.exists()

    # Round-trip audit verification from saved JSON artifact
    val_labels = [row.label for row in spec.dataset.validation]
    rt_res = verify_ablation_artifact_roundtrip(destination, val_labels)
    assert rt_res["status"] == "verified"


def test_ablation_artifact_roundtrip_missing_predictions(tmp_path):
    """Ensure that missing 'predictions' in execution record causes KeyError during independent audit."""
    mock_artifact = {
        "configurations": {
            "config_1_raw_nearest_centroid": {
                "reported_mean": 0.5,
                "recomputed_mean": 0.5,
                "executions": [
                    {
                        "seed": 11,
                        "reported_accuracy": 0.5,
                        "recomputed_accuracy": 0.5,
                        # 'predictions' is intentionally omitted
                    }
                ],
            }
        },
        "ablation_analysis": {},
    }
    art_path = tmp_path / "bad_artifact.json"
    with art_path.open("w", encoding="utf-8") as f:
        json.dump(mock_artifact, f)

    with pytest.raises(KeyError) as exc_info:
        verify_ablation_artifact_roundtrip(art_path, [0, 1])
    assert "missing 'predictions' key" in str(exc_info.value)


@pytest.mark.asyncio
async def test_real_gas_data_ablation_explore_mode():
    """Run full 3-configuration ablation study on real Gas Sensor Drift dataset using real Docker sandbox."""
    dev_only_dataset_path = Path("data/research/gas_sensor_drift/dataset_development_only.json")
    if not dev_only_dataset_path.exists():
        pytest.skip("BLOCKER: Nguon development-only doc lap ('dataset_development_only.json') chua san sang.")

    expected_hash = os.environ.get("AXIOM_DEV_DATA_SHA256")
    if os.environ.get("AXIOM_RUN_DEV_PILOT") != "1" or not expected_hash:
        pytest.skip("BLOCKER: Explicit approval and independently verified development-only SHA256 required")

    source_bytes = dev_only_dataset_path.read_bytes()
    source_hash = hashlib.sha256(source_bytes).hexdigest()
    assert source_hash == expected_hash, "Development-only source differs from approved digest"

    raw_data = json.loads(source_bytes)["dataset"]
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
        "report_version_id": "rep_gas_ablation_001",
        "gap_id": "gap_gas_ablation_001",
        "hypothesis": "Isolate the effects of StandardScaler and PCA(10) on NearestCentroid for gas sensor drift",
        "method_description": "3-configuration ablation: Raw vs StandardScaler vs StandardScaler+PCA(10)",
        "manipulated_factor": "Preprocessing & Dimensionality Reduction Ablation",
        "control_reference": "baseline",
        "baseline": "nearest_centroid",  # Evaluates Config 2: StandardScaler + NearestCentroid
        "seeds": [11, 23, 37],
        "max_rounds": 2,  # Round 1: Config 1 (Raw), Round 2: Config 3 (PCA)
        "min_improvement": 0.5,  # High threshold to guarantee both rounds run
        "runtime_profile": "cpu_ml",
        "candidate_interface": "fit_predict_split",
        "schema_version": "classification_split",
    }
    spec = ExperimentRequest.model_validate(spec_dict)

    # Config 1: Raw NearestCentroid
    code_config_1 = """from sklearn.neighbors import NearestCentroid
def fit(train_x, train_y, seed):
    clf = NearestCentroid()
    clf.fit(train_x, train_y)
    return clf
def predict(model, eval_x):
    return [int(label) for label in model.predict(eval_x)]
"""

    # Config 3: StandardScaler + PCA(10) + NearestCentroid (Identical to pilot candidate)
    code_config_3 = """from sklearn.preprocessing import StandardScaler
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

    # Preflight verification on all configurations
    pf1 = check_preflight_compatibility(code_config_1, {"input_dim": 128})
    assert pf1["status"] == "valid", f"Config 1 failed preflight: {pf1}"

    pf3 = check_preflight_compatibility(code_config_3, {"input_dim": 128})
    assert pf3["status"] == "valid", f"Config 3 failed preflight: {pf3}"

    repo = MemoryRepo()
    job_id = "job_real_gas_ablation_explore"
    job = {
        "job_id": job_id,
        "project_id": "p_gas_ablation",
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

    class AblationGenerator:
        async def propose(self, spec, gap, prior_rounds):
            round_idx = len(prior_rounds) + 1
            if round_idx == 1:
                return CodeProposal(
                    code=code_config_1,
                    rationale="Raw NearestCentroid without scaling or dimensionality reduction (Ablation Config 1)",
                    core_mechanism="NearestCentroid raw",
                    auxiliary_techniques=[],
                    baseline_differentiation="Removes StandardScaler to isolate pure feature scaling effect",
                    prior_round_delta="Raw baseline configuration",
                )
            elif round_idx == 2:
                return CodeProposal(
                    code=code_config_3,
                    rationale="StandardScaler + PCA(10) + NearestCentroid on 128 sensor features (Ablation Config 3)",
                    core_mechanism="PCA feature projection",
                    auxiliary_techniques=["StandardScaler"],
                    baseline_differentiation="Adds PCA(10) to StandardScaler + NearestCentroid",
                    prior_round_delta="Adds PCA dimensionality reduction on standardized features",
                )
            raise ValueError(f"Unexpected round index {round_idx}")

    real_runner = DockerRunner(runtime_profile="cpu_ml")

    with patch.object(real_runner, "run", wraps=real_runner.run) as spy_run:
        service = ExperimentService(repository=repo, generator=AblationGenerator(), runner=real_runner)
        result = await service.run_job(job, "worker_ablation")

        artifact = verify_ablation_run(spec, result, spy_run.call_args_list)
        artifact["source"] = {"path": str(dev_only_dataset_path), "sha256": source_hash}
        artifact["execution_kind"] = "real_docker_memory_repository"
        artifact_id = uuid4().hex
        destination = Path("audit") / f"ablation_gas_pilot_{artifact_id}.json"
        write_ablation_artifact(destination, artifact)
        print(f"\nAblation evidence artifact: {destination}")

        # Independent round-trip verification directly from written JSON artifact
        val_labels = [row.label for row in spec.dataset.validation]
        roundtrip_summary = verify_ablation_artifact_roundtrip(destination, val_labels)
        assert roundtrip_summary["status"] == "verified"
        print(f"Roundtrip verification passed: {roundtrip_summary['configurations']}")
