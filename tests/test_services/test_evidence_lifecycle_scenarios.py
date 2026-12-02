"""Axiom test evidence lifecycle scenarios module."""

from __future__ import annotations

import copy
from unittest.mock import AsyncMock

import pytest

from src.experiments.schemas import CodeProposal, ExperimentRequest
from src.experiments.service import ExperimentService
from tests.test_services.test_design_management import (
    MemoryRepo,
    _make_synth_spec,
    make_mock_runner,
)

CODE = """
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestCentroid
def fit(train_x, train_y, seed):
    scaler = StandardScaler().fit(train_x)
    pca = PCA(n_components=1).fit(scaler.transform(train_x))
    clf = NearestCentroid().fit(pca.transform(scaler.transform(train_x)), train_y)
    return scaler, pca, clf
def predict(model, eval_x):
    scaler, pca, clf = model
    return list(clf.predict(pca.transform(scaler.transform(eval_x))))
"""


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        "legacy_baseline_context",
        "candidate_missing_context",
        "candidate_old_version",
        "candidate_wrong_train",
        "candidate_wrong_code_hash",
        "train_changed",
        "external_context_mismatch",
        "external_code_hash",
        "stale_best",
        "valid_resume",
    ],
)
async def test_evidence_lifecycle_quality_review_scenarios(case: str):
    """Execute test evidence lifecycle quality review scenarios."""
    spec = _make_synth_spec(max_rounds=2).model_dump()
    spec["dataset"].pop("test", None)
    spec.update(
        schema_version="classification_split",
        candidate_interface="fit_predict_split",
        runtime_profile="cpu_ml",
        mode="explore",
        baseline="nearest_centroid",
        hypothesis="PCA improves accuracy",
        method_description="Apply StandardScaler then PCA before NearestCentroid",
        manipulated_factor="PCA projection",
    )
    spec = ExperimentRequest.model_validate(spec).model_dump()
    repo = MemoryRepo()
    job = {
        "job_id": f"review_{case}",
        "project_id": "p1",
        "status": "pending",
        "spec": spec,
        "source": {"gap": None, "source_kind": "gap_backed"},
        "state": {
            "phase": "validation",
            "rounds": [],
            "baseline_validation": None,
            "best_round": None,
            "stop_reason": None,
        },
    }
    repo.jobs[job["job_id"]] = job
    snapshots = []
    checkpoint = repo.checkpoint

    def capture(job=None, worker_id=None, state=None, completed=False, **kwargs):
        checkpoint(job=job, worker_id=worker_id, state=state, completed=completed, **kwargs)
        if state and state.get("rounds") and state["rounds"][-1].get("decision"):
            snapshots.append(copy.deepcopy(repo.jobs[job["job_id"]]))

    repo.checkpoint = capture
    generator = AsyncMock()
    generator.propose.return_value = CodeProposal(code=CODE, rationale="Review fixture", core_mechanism="PCA")
    runner = make_mock_runner()
    runner.resolve_image.return_value = "sha256:original"
    service = ExperimentService(repository=repo, generator=generator, runner=runner)
    original = await service.run_job(job, "worker")
    assert original["rounds"][0]["verified_control"] is True

    saved = snapshots[0]
    resumed = copy.deepcopy(next(s for s in snapshots if len(s["state"]["rounds"]) == 2))
    candidate = resumed["state"]["rounds"][0]

    target = MemoryRepo()
    target.jobs[job["job_id"]] = resumed

    if case == "legacy_baseline_context":
        resumed["state"]["baseline_evaluation"].pop("execution_context", None)
    elif case == "candidate_missing_context":
        candidate.pop("execution_context", None)
    elif case == "candidate_old_version":
        candidate["execution_context"]["verifier_version"] = "obsolete"
    elif case == "candidate_wrong_train":
        candidate["execution_context"]["train_fingerprint"] = "different_train"
    elif case == "candidate_wrong_code_hash":
        candidate["execution_context"]["code_hash"] = "different_code"
    elif case == "train_changed":
        resumed = copy.deepcopy(saved)
        resumed["spec"]["dataset"]["train"][0]["features"][0] += 1000
        target.jobs[job["job_id"]] = resumed
    elif case == "external_context_mismatch":
        resumed["spec"]["control_reference"] = "external"
        baseline = copy.deepcopy(saved["state"]["baseline_evaluation"])
        baseline.update(
            round=1,
            status="valid",
            observed_design=service._resolve_control_info(
                ExperimentRequest.model_validate(saved["spec"]), saved["state"], job["job_id"]
            )["observed_design"],
        )
        baseline["execution_context"]["validation_fingerprint"] = "different_validation"
        baseline["execution_context"]["image_id"] = "sha256:other"
        target.jobs["external"] = {
            "job_id": "external",
            "status": "completed",
            "spec": copy.deepcopy(saved["spec"]),
            "state": {"best_round": 1, "image_id": "sha256:original", "rounds": [baseline]},
        }
    elif case == "external_code_hash":
        resumed["spec"]["control_reference"] = "external"
        baseline = copy.deepcopy(saved["state"]["baseline_evaluation"])
        baseline.update(
            round=1,
            status="valid",
            observed_design=service._resolve_control_info(
                ExperimentRequest.model_validate(saved["spec"]), saved["state"], job["job_id"]
            )["observed_design"],
        )
        baseline["execution_context"]["code_hash"] = "sha256:unrelated_code"
        target.jobs["external"] = {
            "job_id": "external",
            "status": "completed",
            "spec": copy.deepcopy(saved["spec"]),
            "state": {"best_round": 1, "image_id": "sha256:original", "rounds": [baseline]},
        }
    elif case == "stale_best":
        resumed = copy.deepcopy(saved)
        resumed["spec"]["dataset"]["train"][0]["features"][0] += 1000
        target.jobs[job["job_id"]] = resumed
    elif case == "valid_resume":
        pass  # Unmodified valid snapshot

    replay_runner = make_mock_runner()
    result = await ExperimentService(repository=target, generator=generator, runner=replay_runner).run_job(
        resumed, "worker"
    )

    if case == "legacy_baseline_context":
        assert result["control_info"]["protocol_status"] == "unverified"
        assert result["verified_control"] is False
        assert result["rounds"][-1]["control_verification_status"] == "unverified"
        assert replay_runner.run.call_count == 0
    elif case in (
        "candidate_missing_context",
        "candidate_old_version",
        "candidate_wrong_train",
        "candidate_wrong_code_hash",
    ):
        assert result["control_info"]["protocol_status"] == "passed"
        assert result["verified_control"] is False
        assert result["rounds"][-1]["control_verification_status"] == "unverified"
        assert replay_runner.run.call_count == 0
    elif case == "train_changed":
        assert result["control_info"]["protocol_status"] == "unverified"
        assert result["verified_control"] is False
        assert result["rounds"][-1]["control_verification_status"] == "unverified"
        assert replay_runner.run.call_count == 3
    elif case == "external_context_mismatch":
        assert result["control_info"]["protocol_status"] == "passed"
        assert result["verified_control"] is False
        assert result["rounds"][-1]["control_verification_status"] == "violated"
        assert replay_runner.run.call_count == 0
    elif case == "external_code_hash":
        assert result["control_info"]["protocol_status"] == "unverified"
        assert result["verified_control"] is False
        assert result["rounds"][-1]["control_verification_status"] == "unverified"
        assert replay_runner.run.call_count == 0
    elif case == "stale_best":
        assert result["control_info"]["protocol_status"] == "unverified"
        assert result["verified_control"] is False
        assert result["rounds"][-1]["control_verification_status"] == "unverified"
        assert result["best_round"] == 2
        assert replay_runner.run.call_count == 3
    elif case == "valid_resume":
        assert result["control_info"]["protocol_status"] == "passed"
        assert result["verified_control"] is True
        assert result["rounds"][-1]["control_verification_status"] == "verified"
        assert result["best_round"] == 1
        assert replay_runner.run.call_count == 0


@pytest.mark.asyncio
async def test_missing_protocol_status_review_scenario():
    """Verifies axiom_missing_protocol_review.py scenario:

    When runner outputs predictions without protocol_status, executions record None,
    baseline protocol is unverified, and certified is false.
    """
    spec = _make_synth_spec(max_rounds=1).model_dump()
    spec["dataset"].pop("test", None)
    spec.update(
        schema_version="classification_split",
        candidate_interface="fit_predict_split",
        runtime_profile="cpu_ml",
        mode="explore",
        baseline="nearest_centroid",
        hypothesis="PCA improves accuracy",
        method_description="Apply StandardScaler then PCA before NearestCentroid",
        manipulated_factor="PCA projection",
    )
    spec = ExperimentRequest.model_validate(spec).model_dump()
    repo = MemoryRepo()
    job = {
        "job_id": "review_missing_proto",
        "project_id": "p1",
        "status": "pending",
        "spec": spec,
        "source": {"gap": None, "source_kind": "gap_backed"},
        "state": {
            "phase": "validation",
            "rounds": [],
            "baseline_validation": None,
            "best_round": None,
            "stop_reason": None,
        },
    }
    repo.jobs[job["job_id"]] = job

    generator = AsyncMock()
    generator.propose.return_value = CodeProposal(code=CODE, rationale="Review fixture", core_mechanism="PCA")

    runner = AsyncMock()

    async def mock_run(*args, **kwargs):
        return {"predictions": [0, 1, 0, 1, 0, 1], "stderr": "", "duration_seconds": 0.05}

    runner.run = AsyncMock(side_effect=mock_run)
    runner.resolve_image = AsyncMock(return_value="sha256:original")

    service = ExperimentService(repository=repo, generator=generator, runner=runner)
    original = await service.run_job(job, "worker")

    assert original["rounds"][0]["verified_control"] is False
    assert original["rounds"][0]["control_verification_status"] == "unverified"
    assert original.get("verified_control") is False
    assert (original.get("control_info") or {}).get("protocol_status") == "unverified"
    assert all(ex.get("protocol_status") is None for ex in original["rounds"][0]["executions"])


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["test_started", "finished"])
async def test_legacy_terminal_review_scenario(phase: str):
    """Verifies axiom_legacy_terminal_review.py scenario:

    Snapshots with verifier_version == '2.0.0' resuming from terminal phases
    must be demoted to verified_control = False on both job and round, with 0 runner calls.
    """
    spec = _make_synth_spec(max_rounds=2).model_dump()
    spec.update(
        schema_version="classification_split",
        candidate_interface="fit_predict_split",
        runtime_profile="cpu_ml",
        mode="standalone",
        baseline="nearest_centroid",
    )
    repo = MemoryRepo()
    state = {
        "phase": phase,
        "stop_reason": "round_limit",
        "best_round": 1,
        "verified_control": True,
        "control_verification_status": "verified",
        "rounds": [
            {
                "round": 1,
                "status": "valid",
                "verified_control": True,
                "control_verification_status": "verified",
                "execution_context": {"verifier_version": "2.0.0"},
            }
        ],
    }
    job = {
        "job_id": f"legacy_terminal_{phase}",
        "project_id": "p1",
        "status": "running",
        "spec": spec,
        "state": state,
        "source": {"gap": None},
    }
    repo.jobs[job["job_id"]] = job
    runner = AsyncMock()
    result = await ExperimentService(repository=repo, generator=AsyncMock(), runner=runner).run_job(job, "worker")

    assert result["verified_control"] is False
    assert result["rounds"][0]["verified_control"] is False
    assert runner.run.call_count == 0
    if phase == "test_started":
        assert result["stop_reason"] == "final_test_interrupted"
    else:
        assert result["stop_reason"] == "round_limit"
