"""Axiom test docker synthetic integration module."""

import copy
import subprocess
from unittest.mock import AsyncMock, patch

import pytest

from src.experiments.preflight import check_preflight_compatibility
from src.experiments.runner import DockerRunner, SandboxError
from src.experiments.schemas import CodeProposal, ExperimentRequest
from src.experiments.service import ExperimentService
from tests.test_services.test_design_management import MemoryRepo


def _make_docker_split_spec(mode: str = "explore", max_rounds: int = 1) -> ExperimentRequest:
    ds = {
        "name": "synth_docker_test",
        "version": "1.0",
        "provenance": "synthetic",
        "train": [{"sample_id": f"tr{i}", "features": [float(i), float(i * 2)], "label": i % 2} for i in range(10)],
        "validation": [
            {"sample_id": f"va{i}", "features": [float(i + 100), float(i * 2 + 100)], "label": i % 2} for i in range(6)
        ],
    }
    if mode == "confirm":
        ds["test"] = [
            {"sample_id": f"te{i}", "features": [float(i + 200), float(i * 2 + 200)], "label": i % 2} for i in range(6)
        ]
    req_dict = {
        "mode": mode,
        "dataset": ds,
        "report_version_id": "rep_docker_001",
        "gap_id": "gap_docker_001",
        "hypothesis": "NearestCentroid baseline succeeds on synthetic 2D data",
        "method_description": "Train NearestCentroid on synthetic 2D features",
        "manipulated_factor": "classifier algorithm",
        "control_reference": "baseline",
        "baseline": "nearest_centroid",
        "seeds": [11, 23, 37],
        "max_rounds": max_rounds,
        "runtime_profile": "cpu_ml",
        "candidate_interface": "fit_predict_split",
        "schema_version": "classification_split",
    }
    if mode == "confirm":
        req_dict["confirmation_of"] = "job_docker_prior_001"
    return ExperimentRequest.model_validate(req_dict)


@pytest.mark.asyncio
async def test_docker_synthetic_invalid_candidate_service_flow():
    """Invalid candidate is aborted by service before DockerRunner; baseline calls are distinct."""
    invalid_code = """
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
def fit(train_x, train_y, seed):
    lda = LinearDiscriminantAnalysis(solver='lsqr')
    lda.fit_transform(train_x, train_y)
    return lda
def predict(model, eval_x):
    return list(model.predict(eval_x))
"""
    pf = check_preflight_compatibility(invalid_code, {"input_dim": 2})
    assert pf["status"] == "invalid"

    spec = _make_docker_split_spec(mode="explore", max_rounds=1)
    repo = MemoryRepo()
    job_id = "job_docker_invalid_flow"
    job = {
        "job_id": job_id,
        "project_id": "p_docker",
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

    real_runner = DockerRunner(runtime_profile="cpu_ml")

    class InvalidGenerator:
        async def propose(self, *args, **kwargs):
            return CodeProposal(
                code=invalid_code,
                rationale="Attempting LDA lsqr fit_transform",
                core_mechanism="LDA projection",
                auxiliary_techniques=[],
                baseline_differentiation="LDA",
                prior_round_delta="Initial candidate",
            )

    with patch.object(real_runner, "run", wraps=real_runner.run) as spy_run:
        service = ExperimentService(repository=repo, generator=InvalidGenerator(), runner=real_runner)
        result = await service.run_job(job, "worker_docker")

        # Baseline was evaluated in real Docker (3 seeds for baseline)
        assert result["baseline_validation"] is not None
        assert spy_run.call_count == 3
        # Candidate was preflighted as invalid; runner was NEVER called with invalid candidate code
        assert not any(call.kwargs.get("code") == invalid_code for call in spy_run.call_args_list)

        rounds = result["rounds"]
        assert len(rounds) == 1
        assert rounds[0]["status"] == "invalid"
        assert rounds[0]["preflight_status"] == "invalid"
        assert rounds[0].get("executions") is None or rounds[0].get("executions") == []


@pytest.mark.asyncio
async def test_docker_synthetic_valid_candidate_service_flow():
    """Valid candidate flows through ExperimentService and real DockerRunner to produce runtime evidence."""
    valid_code = """
from sklearn.neighbors import NearestCentroid
def fit(train_x, train_y, seed):
    clf = NearestCentroid()
    clf.fit(train_x, train_y)
    return clf
def predict(model, eval_x):
    return list(model.predict(eval_x))
"""
    spec = _make_docker_split_spec(mode="explore", max_rounds=1)
    repo = MemoryRepo()
    job_id = "job_docker_valid_flow"
    job = {
        "job_id": job_id,
        "project_id": "p_docker",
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

    class ValidGenerator:
        async def propose(self, *args, **kwargs):
            return CodeProposal(
                code=valid_code,
                rationale="Valid NearestCentroid on synthetic 2D features",
                core_mechanism="NearestCentroid",
                auxiliary_techniques=[],
                baseline_differentiation="Identical to baseline",
                prior_round_delta="Initial round",
            )

    real_runner = DockerRunner(runtime_profile="cpu_ml")
    with patch.object(real_runner, "run", wraps=real_runner.run) as spy_run:
        service = ExperimentService(repository=repo, generator=ValidGenerator(), runner=real_runner)
        result = await service.run_job(job, "worker_docker")

        # 3 calls for baseline + 3 calls for candidate = 6 total runner calls
        assert spy_run.call_count == 6
        assert len(result["rounds"]) == 1
        r1 = result["rounds"][0]
        assert r1["status"] == "valid"
        assert r1["protocol_status"] == "passed"
        assert "mean" in r1["metrics"]
        assert len(r1["executions"]) == 3
        for ex in r1["executions"]:
            assert ex["protocol_status"] == "passed"
            assert len(ex["predictions"]) == 6
            assert ex["fit_seconds"] is not None
            assert ex["predict_seconds"] is not None


@pytest.mark.asyncio
async def test_docker_synthetic_unknown_candidate_service_flow():
    """Unknown candidate (dynamic solver) flows through ExperimentService and real DockerRunner."""
    unknown_code = """
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
def fit(train_x, train_y, seed):
    chosen_solver = "svd" if seed > 0 else "lsqr"
    model = LinearDiscriminantAnalysis(solver=chosen_solver)
    model.fit(train_x, train_y)
    return model
def predict(model, eval_x):
    return list(model.predict(eval_x))
"""
    pf = check_preflight_compatibility(unknown_code, {"input_dim": 2})
    assert pf["status"] == "unknown"

    spec = _make_docker_split_spec(mode="explore", max_rounds=1)
    repo = MemoryRepo()
    job_id = "job_docker_unknown_flow"
    job = {
        "job_id": job_id,
        "project_id": "p_docker",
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

    class UnknownGenerator:
        async def propose(self, *args, **kwargs):
            return CodeProposal(
                code=unknown_code,
                rationale="Dynamic solver dependent on seed",
                core_mechanism="LDA dynamic solver",
                auxiliary_techniques=[],
                baseline_differentiation="LDA with dynamic svd solver",
                prior_round_delta="Initial candidate round",
            )

    real_runner = DockerRunner(runtime_profile="cpu_ml")
    with patch.object(real_runner, "run", wraps=real_runner.run) as spy_run:
        service = ExperimentService(repository=repo, generator=UnknownGenerator(), runner=real_runner)
        result = await service.run_job(job, "worker_docker")

        # Unknown candidate was NOT blocked before runner; executed in Docker across 3 seeds
        assert spy_run.call_count == 6
        candidate_calls = [c for c in spy_run.call_args_list if c.kwargs.get("code") == unknown_code]
        assert len(candidate_calls) == 3

        r1 = result["rounds"][0]
        assert r1["preflight_status"] == "unknown"
        assert r1["status"] == "valid"
        assert r1["protocol_status"] == "passed"
        assert len(r1["executions"]) == 3
        for ex in r1["executions"]:
            assert ex["protocol_status"] == "passed"
            assert len(ex["predictions"]) == 6


@pytest.mark.asyncio
async def test_docker_synthetic_timeout_and_container_cleanup():
    """An infinite loop in fit() must trigger deadline timeout and exact container must be removed."""
    infinite_loop_code = """
import time
def fit(train_x, train_y, seed):
    while True:
        time.sleep(0.1)
def predict(model, eval_x):
    return [0] * len(eval_x)
"""
    runner = DockerRunner(runtime_profile="cpu_ml")
    image_id = await runner.resolve_image()

    captured_container_name = None
    orig_command = runner.command

    def _intercept_command(name, img_id, secs):
        nonlocal captured_container_name
        captured_container_name = name
        return orig_command(name, img_id, secs)

    runner.command = _intercept_command

    train_x = [[float(i), float(i * 2)] for i in range(10)]
    train_y = [i % 2 for i in range(10)]
    eval_x = [[float(i + 100), float(i * 2 + 100)] for i in range(6)]

    with pytest.raises(SandboxError) as exc_info:
        await runner.run(
            code=infinite_loop_code,
            train_x=train_x,
            train_y=train_y,
            eval_x=eval_x,
            seed=11,
            image_id=image_id,
            timeout_seconds=10,
            fit_timeout=1,  # 1 second timeout
            predict_timeout=1,
            probe_budget=1.0,
        )

    # Strictly confirm the error message indicates execution deadline or phase timeout
    err_text = str(exc_info.value).lower()
    assert "timeout" in err_text and ("exceeded timeout" in err_text or "deadline" in err_text)
    assert captured_container_name is not None
    assert captured_container_name.startswith("axiom-experiment-")

    # Strictly verify that the exact container (running or stopped) is removed
    proc = subprocess.run(
        ["docker", "ps", "-a", "--filter", f"name=^{captured_container_name}$", "--format", "{{.Names}}"],
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    assert proc.returncode == 0
    assert proc.stdout.strip() == "", f"Container {captured_container_name} still exists in Docker after cleanup!"


@pytest.mark.asyncio
async def test_docker_synthetic_resume_from_real_snapshot():
    """Verify resume, deduplication, and stale snapshot rejection using real Docker execution output."""
    spec = _make_docker_split_spec(mode="explore", max_rounds=2)
    repo = MemoryRepo()
    job_id = "job_docker_real_snapshot_test"

    valid_code = """
from sklearn.neighbors import NearestCentroid
def fit(train_x, train_y, seed):
    clf = NearestCentroid()
    clf.fit(train_x, train_y)
    return clf
def predict(model, eval_x):
    return list(model.predict(eval_x))
"""
    # Step 1: Run round 1 with real Docker to obtain an authentic snapshot
    job = {
        "job_id": job_id,
        "project_id": "p_docker",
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

    class ValidGenerator:
        async def propose(self, *args, **kwargs):
            return CodeProposal(
                code=valid_code,
                rationale="Valid NearestCentroid",
                core_mechanism="NearestCentroid",
                auxiliary_techniques=[],
                baseline_differentiation="NearestCentroid",
                prior_round_delta="Initial round",
            )

    real_runner = DockerRunner(runtime_profile="cpu_ml")
    service = ExperimentService(repository=repo, generator=ValidGenerator(), runner=real_runner)
    result_round1 = await service.run_job(job, "worker_docker")

    real_round = result_round1["rounds"][0]
    assert real_round["status"] == "valid"
    assert "mean" in real_round["metrics"]
    assert len(real_round["executions"]) == 3
    assert real_round["execution_context"]["image_id"].startswith("sha256:")

    # Step 2: Test duplicate candidate proposing identical code
    # Service must detect duplicate and NOT call DockerRunner again for candidate
    job_dup = {
        "job_id": "job_docker_dup_test",
        "project_id": "p_docker",
        "status": "in_progress",
        "spec": spec.model_dump(),
        "source": {"gap": None, "source_kind": "gap_backed"},
        "state": {
            "phase": "validation",
            "rounds": [real_round],
            "baseline_validation": result_round1["baseline_validation"],
            "baseline_validation_diagnostics": result_round1["baseline_validation_diagnostics"],
            "baseline_evaluation": result_round1["baseline_evaluation"],
            "best_round": 1,
            "control_info": None,
            "image_id": result_round1.get("image_id"),
        },
    }
    repo.jobs[job_dup["job_id"]] = job_dup

    with patch.object(real_runner, "run", wraps=real_runner.run) as spy_run_dup:
        service_dup = ExperimentService(repository=repo, generator=ValidGenerator(), runner=real_runner)
        result_dup = await service_dup.run_job(job_dup, "worker_docker")

        # Candidate was a duplicate of round 1; runner was NOT called
        assert spy_run_dup.call_count == 0
        assert len(result_dup["rounds"]) == 2
        r2 = result_dup["rounds"][1]
        assert r2.get("duplicate_of") == 1
        assert r2["metrics"] == real_round["metrics"]

    # Step 3: Stale/invalid code in historical snapshot must be rejected by current verifier
    invalid_code = """
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
def fit(train_x, train_y, seed):
    lda = LinearDiscriminantAnalysis(solver='lsqr')
    lda.fit_transform(train_x, train_y)
    return lda
def predict(model, eval_x):
    return list(model.predict(eval_x))
"""
    stale_round = dict(real_round)
    stale_round["code"] = invalid_code
    stale_round["preflight_status"] = "valid"  # Stale permissive flag

    job_stale = {
        "job_id": "job_docker_stale_test",
        "project_id": "p_docker",
        "status": "in_progress",
        "spec": _make_docker_split_spec(mode="explore", max_rounds=1).model_dump(),
        "source": {"gap": None, "source_kind": "gap_backed"},
        "state": {
            "phase": "validation",
            "rounds": [stale_round],
            "baseline_validation": result_round1["baseline_validation"],
            "baseline_validation_diagnostics": result_round1["baseline_validation_diagnostics"],
            "baseline_evaluation": result_round1["baseline_evaluation"],
            "best_round": 1,
            "control_info": None,
            "image_id": result_round1.get("image_id"),
        },
    }
    repo.jobs[job_stale["job_id"]] = job_stale

    with patch.object(real_runner, "run", wraps=real_runner.run) as spy_run_stale:
        service_stale = ExperimentService(repository=repo, generator=AsyncMock(), runner=real_runner)
        result_stale = await service_stale.run_job(job_stale, "worker_docker")

        # Rejected from best round
        assert result_stale["stop_reason"] == "no_compatible_measurement"
        assert result_stale["best_round"] is None
        assert spy_run_stale.call_count == 0

        # Historical metrics preserved
        assert result_stale["rounds"][0]["metrics"] == real_round["metrics"]
        assert result_stale["rounds"][0]["preflight_status"] == "valid"
        # Reverified preflight stored separately
        assert result_stale["reverified_preflight"]["1"]["status"] == "invalid"

    # Step 4: Resume at test_started returns final_test_interrupted without calling runner
    job_interrupted = {
        "job_id": "job_docker_interrupted_test",
        "project_id": "p_docker",
        "status": "in_progress",
        "spec": _make_docker_split_spec(mode="confirm", max_rounds=1).model_dump(),
        "source": {"gap": None, "source_kind": "gap_backed"},
        "state": {
            "phase": "test_started",
            "rounds": [real_round],
            "baseline_validation": result_round1["baseline_validation"],
            "baseline_validation_diagnostics": result_round1["baseline_validation_diagnostics"],
            "baseline_evaluation": result_round1["baseline_evaluation"],
            "best_round": 1,
            "control_info": None,
            "image_id": result_round1.get("image_id"),
        },
    }
    repo.jobs[job_interrupted["job_id"]] = job_interrupted

    with patch.object(real_runner, "run", wraps=real_runner.run) as spy_run_int:
        service_int = ExperimentService(repository=repo, generator=AsyncMock(), runner=real_runner)
        result_int = await service_int.run_job(job_interrupted, "worker_docker")

        assert result_int["stop_reason"] == "final_test_interrupted"
        assert spy_run_int.call_count == 0

    # Step 5: Resume at finished phase returns immediately without calling runner
    job_finished = {
        "job_id": "job_docker_finished_test",
        "project_id": "p_docker",
        "status": "in_progress",
        "spec": _make_docker_split_spec(mode="explore", max_rounds=1).model_dump(),
        "source": {"gap": None, "source_kind": "gap_backed"},
        "state": {
            "phase": "finished",
            "stop_reason": "round_limit",
            "rounds": [real_round],
            "baseline_validation": result_round1["baseline_validation"],
            "baseline_validation_diagnostics": result_round1["baseline_validation_diagnostics"],
            "baseline_evaluation": result_round1["baseline_evaluation"],
            "best_round": 1,
            "control_info": None,
            "image_id": result_round1.get("image_id"),
        },
    }
    repo.jobs[job_finished["job_id"]] = job_finished

    with patch.object(real_runner, "run", wraps=real_runner.run) as spy_run_fin:
        service_fin = ExperimentService(repository=repo, generator=AsyncMock(), runner=real_runner)
        result_fin = await service_fin.run_job(job_finished, "worker_docker")

        assert result_fin["stop_reason"] == "round_limit"
        assert spy_run_fin.call_count == 0


@pytest.mark.asyncio
async def test_docker_synthetic_confirm_final_test_once_from_real_checkpoints():
    """Execute confirmation, then resume actual pre-final and completed checkpoints."""
    spec = _make_docker_split_spec(mode="confirm")
    code = """from sklearn.neighbors import NearestCentroid
def fit(train_x, train_y, seed):
    return NearestCentroid().fit(train_x, train_y)
def predict(model, eval_x):
    return model.predict(eval_x).tolist()
"""
    job = {
        "job_id": "job_docker_confirm_once",
        "project_id": "p_docker",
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
    repo = MemoryRepo()
    repo.jobs[job["job_id"]] = job
    checkpoints = {}
    checkpoint = repo.checkpoint

    def capture_checkpoint(job, worker_id, state, completed=False):
        checkpoint(job, worker_id, state, completed=completed)
        if state["phase"] == "test_started" and state.get("final_test") == {}:
            checkpoints.setdefault("test_started", copy.deepcopy(repo.jobs[job["job_id"]]))
        if completed:
            checkpoints["finished"] = copy.deepcopy(repo.jobs[job["job_id"]])

    generator = AsyncMock()
    generator.propose.return_value = CodeProposal(
        code=code,
        rationale="Synthetic confirmation",
        core_mechanism="NearestCentroid",
    )
    runner = DockerRunner(runtime_profile="cpu_ml")
    with patch.object(runner, "run", wraps=runner.run) as spy:
        # Confirmation consumes an already selected development candidate; it never proposes one.
        job["spec"] = _make_docker_split_spec(mode="explore").model_dump()
        development = await ExperimentService(repo, generator=generator, runner=runner).run_job(job, "worker_docker")
        assert development["quality_status"] == "valid_exploration"
        job["state"] = copy.deepcopy(development)
        job["state"]["phase"] = "validation"
        job["state"].pop("quality_status", None)
        job["spec"] = spec.model_dump()
        job["status"] = "pending"
        with patch.object(repo, "checkpoint", side_effect=capture_checkpoint):
            result = await ExperimentService(repo, generator=generator, runner=runner).run_job(job, "worker_docker")

    assert result["quality_status"] == "valid_result", result
    assert set(checkpoints) == {"test_started", "finished"}
    assert generator.propose.await_count == 1
    assert spy.call_count == 4 * len(spec.seeds)
    baseline_code = result["baseline_evaluation"]["code"]
    validation_x = [row.features for row in spec.dataset.validation]
    test_x = [row.features for row in spec.dataset.test]
    expected = sorted(
        (candidate_code, seed, split)
        for candidate_code in (baseline_code, code)
        for seed in spec.seeds
        for split in ("validation", "test")
    )
    actual = []
    for invocation in spy.call_args_list:
        args = invocation.kwargs
        assert args["train_x"] == [row.features for row in spec.dataset.train]
        assert args["train_y"] == [row.label for row in spec.dataset.train]
        assert args["image_id"] == result["image_id"]
        assert args["eval_x"] in (validation_x, test_x)
        split = "validation" if args["eval_x"] == validation_x else "test"
        actual.append((args["code"], args["seed"], split))
    assert sorted(actual) == expected
    for record in (result["final_test"], result["baseline_test_evaluation"]):
        assert [ex["seed"] for ex in record["executions"]] == list(spec.seeds)
        accuracies = []
        for execution in record["executions"]:
            assert execution["protocol_status"] == "passed"
            predictions = execution["predictions"]
            assert len(predictions) == len(spec.dataset.test)
            accuracy = sum(p == row.label for p, row in zip(predictions, spec.dataset.test)) / len(predictions)
            assert execution["accuracy"] == pytest.approx(accuracy)
            accuracies.append(accuracy)
        assert record["metrics"]["mean"] == pytest.approx(sum(accuracies) / len(accuracies))

    for phase, saved_job in checkpoints.items():
        resumed_job = copy.deepcopy(saved_job)
        resumed_repo = MemoryRepo()
        resumed_repo.jobs[resumed_job["job_id"]] = resumed_job
        resumed_generator = AsyncMock()
        with patch.object(runner, "run", wraps=runner.run) as resumed_spy:
            resumed = await ExperimentService(
                resumed_repo,
                generator=resumed_generator,
                runner=runner,
            ).run_job(resumed_job, "worker_resume")
        resumed_spy.assert_not_called()
        resumed_generator.propose.assert_not_called()
        assert resumed["phase"] == "finished"
        assert resumed["final_test"] == saved_job["state"]["final_test"]
        assert len(resumed["rounds"]) == len(saved_job["state"]["rounds"])
        if phase == "test_started":
            assert resumed["stop_reason"] == "final_test_interrupted"
            assert resumed["final_test"] == {}
        else:
            assert resumed["quality_status"] == "valid_result"
            assert resumed["baseline_test_evaluation"] == result["baseline_test_evaluation"]


@pytest.mark.asyncio
async def test_docker_synthetic_v2_serialization_regression():
    """Execute test docker synthetic v2 serialization regression."""
    runner = DockerRunner(runtime_profile="cpu_ml")
    image_id = await runner.resolve_image()

    train_x = [[float(i), float(i * 2)] for i in range(10)]
    train_y = [i % 2 for i in range(10)]
    eval_x = [[float(i + 100), float(i * 2 + 100)] for i in range(6)]

    # Case A: predict returns raw np.ndarray
    code_raw_np = """
from sklearn.neighbors import NearestCentroid
def fit(train_x, train_y, seed):
    clf = NearestCentroid()
    clf.fit(train_x, train_y)
    return clf
def predict(model, eval_x):
    return model.predict(eval_x)
"""
    res_a = await runner.run(
        code=code_raw_np,
        train_x=train_x,
        train_y=train_y,
        eval_x=eval_x,
        seed=11,
        image_id=image_id,
        timeout_seconds=30,
        fit_timeout=10,
        predict_timeout=5,
    )
    assert res_a["protocol_status"] == "passed"
    assert len(res_a["predictions"]) == 6
    assert all(type(p) is int for p in res_a["predictions"])

    # Case B: predict returns list(np.ndarray) containing np.int64
    code_list_np = """
from sklearn.neighbors import NearestCentroid
def fit(train_x, train_y, seed):
    clf = NearestCentroid()
    clf.fit(train_x, train_y)
    return clf
def predict(model, eval_x):
    return list(model.predict(eval_x))
"""
    res_b = await runner.run(
        code=code_list_np,
        train_x=train_x,
        train_y=train_y,
        eval_x=eval_x,
        seed=11,
        image_id=image_id,
        timeout_seconds=30,
        fit_timeout=10,
        predict_timeout=5,
    )
    assert res_b["protocol_status"] == "passed"
    assert len(res_b["predictions"]) == 6
    assert all(type(p) is int for p in res_b["predictions"])

    # Case C: predict returns pure Python list of ints
    code_plain_list = """
def fit(train_x, train_y, seed):
    return "dummy"
def predict(model, eval_x):
    return [int(row[0]) % 2 for row in eval_x]
"""
    res_c = await runner.run(
        code=code_plain_list,
        train_x=train_x,
        train_y=train_y,
        eval_x=eval_x,
        seed=11,
        image_id=image_id,
        timeout_seconds=30,
        fit_timeout=10,
        predict_timeout=5,
    )
    assert res_c["protocol_status"] == "passed"
    assert res_c["predictions"] == [0, 1, 0, 1, 0, 1]
    assert all(type(p) is int for p in res_c["predictions"])


@pytest.mark.asyncio
async def test_docker_synthetic_v1_serialization_regression():
    """Execute test docker synthetic v1 serialization regression."""
    runner = DockerRunner(image="axiom-ml-sandbox:latest", runtime_profile="cpu_stdlib")
    image_id = await runner.resolve_image()

    train_x = [[float(i), float(i * 2)] for i in range(10)]
    train_y = [i % 2 for i in range(10)]
    eval_x = [[float(i + 100), float(i * 2 + 100)] for i in range(6)]

    # Case A: predict returns raw np.ndarray with np.int64
    code_v1_raw_np = """
import numpy as np
def predict(train_x, train_y, eval_x, seed):
    return np.array([int(row[0]) % 2 for row in eval_x], dtype=np.int64)
"""
    res_a = await runner.run(
        code=code_v1_raw_np,
        train_x=train_x,
        train_y=train_y,
        eval_x=eval_x,
        seed=11,
        image_id=image_id,
        timeout_seconds=30,
        probe_budget=2.0,
    )
    assert res_a["protocol_status"] == "passed"
    assert len(res_a["predictions"]) == 6
    assert res_a["predictions"] == [0, 1, 0, 1, 0, 1]
    assert all(type(p) is int for p in res_a["predictions"])

    # Case B: predict returns list(np.ndarray) containing np.int64
    code_v1_list_np = """
import numpy as np
def predict(train_x, train_y, eval_x, seed):
    arr = np.array([int(row[0]) % 2 for row in eval_x], dtype=np.int64)
    return list(arr)
"""
    res_b = await runner.run(
        code=code_v1_list_np,
        train_x=train_x,
        train_y=train_y,
        eval_x=eval_x,
        seed=11,
        image_id=image_id,
        timeout_seconds=30,
        probe_budget=2.0,
    )
    assert res_b["protocol_status"] == "passed"
    assert len(res_b["predictions"]) == 6
    assert res_b["predictions"] == [0, 1, 0, 1, 0, 1]
    assert all(type(p) is int for p in res_b["predictions"])

    # Case C: predict returns plain Python list
    code_v1_plain_list = """
def predict(train_x, train_y, eval_x, seed):
    return [int(row[0]) % 2 for row in eval_x]
"""
    res_c = await runner.run(
        code=code_v1_plain_list,
        train_x=train_x,
        train_y=train_y,
        eval_x=eval_x,
        seed=11,
        image_id=image_id,
        timeout_seconds=30,
        probe_budget=2.0,
    )
    assert res_c["protocol_status"] == "passed"
    assert res_c["predictions"] == [0, 1, 0, 1, 0, 1]
    assert all(type(p) is int for p in res_c["predictions"])
