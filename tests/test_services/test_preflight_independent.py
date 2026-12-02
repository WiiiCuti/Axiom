"""Axiom test preflight independent module."""

from unittest.mock import AsyncMock

import pytest

from src.experiments.preflight import (
    ERR_LDA_LSQR_TRANSFORM,
    PREFLIGHT_VERSION,
    WARN_DYNAMIC_CONSTRUCT,
    check_preflight_compatibility,
)
from src.experiments.service import ExperimentService
from tests.test_services.test_design_management import MemoryRepo, _make_synth_spec


def test_independent_c1_mutate_model_infer_through_box_list():
    code = """
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
def fit(train_x, train_y, seed):
    model = LinearDiscriminantAnalysis(solver="lsqr")
    model.fit(train_x, train_y)
    box = [model]
    if seed > 0:
        model.set_params(solver="svd")
    return box[0]
def predict(model, eval_x):
    return model.transform(eval_x).tolist()
"""
    res = check_preflight_compatibility(code, {"input_dim": 10})
    assert res["status"] == "unknown"
    assert not any(d["code"] == ERR_LDA_LSQR_TRANSFORM for d in res["diagnostics"])
    assert any(d["code"] == WARN_DYNAMIC_CONSTRUCT for d in res["diagnostics"])


def test_independent_c2_mutate_box_dict_infer_through_model():
    code = """
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
def fit(train_x, train_y, seed):
    model = LinearDiscriminantAnalysis(solver="lsqr")
    model.fit(train_x, train_y)
    box = {"m": model}
    if seed > 0:
        box["m"].set_params(solver="svd")
    return model
def predict(model, eval_x):
    return model.transform(eval_x).tolist()
"""
    res = check_preflight_compatibility(code, {"input_dim": 10})
    assert res["status"] == "unknown"
    assert not any(d["code"] == ERR_LDA_LSQR_TRANSFORM for d in res["diagnostics"])
    assert any(d["code"] == WARN_DYNAMIC_CONSTRUCT for d in res["diagnostics"])


def test_independent_c3_mixed_nested_container_both_directions():
    # 3a: Mutate nested container access, return model
    code_a = """
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
def fit(train_x, train_y, seed):
    model = LinearDiscriminantAnalysis(solver="lsqr")
    model.fit(train_x, train_y)
    box = {"level1": [{"nested": (model,)}]}
    if seed > 0:
        box["level1"][0]["nested"][0].set_params(solver="svd")
    return model
def predict(model, eval_x):
    return model.transform(eval_x).tolist()
"""
    res_a = check_preflight_compatibility(code_a, {"input_dim": 10})
    assert res_a["status"] == "unknown"
    assert not any(d["code"] == ERR_LDA_LSQR_TRANSFORM for d in res_a["diagnostics"])

    # 3b: Mutate model directly, return through nested container access
    code_b = """
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
def fit(train_x, train_y, seed):
    model = LinearDiscriminantAnalysis(solver="lsqr")
    model.fit(train_x, train_y)
    box = {"level1": [{"nested": (model,)}]}
    if seed > 0:
        model.set_params(solver="svd")
    return box["level1"][0]["nested"][0]
def predict(model, eval_x):
    return model.transform(eval_x).tolist()
"""
    res_b = check_preflight_compatibility(code_b, {"input_dim": 10})
    assert res_b["status"] == "unknown"
    assert not any(d["code"] == ERR_LDA_LSQR_TRANSFORM for d in res_b["diagnostics"])


def test_independent_c4_independent_model_error_preserved():
    code = """
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
def fit(train_x, train_y, seed):
    model = LinearDiscriminantAnalysis(solver="lsqr")
    other = LinearDiscriminantAnalysis(solver="lsqr")
    box = {"items": [model]}
    if seed > 0:
        box["items"][0].set_params(solver="svd")
    other.fit_transform(train_x, train_y)
    return other
def predict(model, eval_x):
    return model.predict(eval_x).tolist()
"""
    res = check_preflight_compatibility(code, {"input_dim": 10})
    assert res["status"] == "invalid"
    assert any(d["code"] == ERR_LDA_LSQR_TRANSFORM for d in res["diagnostics"])
    assert any(d["code"] == WARN_DYNAMIC_CONSTRUCT for d in res["diagnostics"])


def test_independent_c5_shared_component_vs_separate_construction():
    # 5a: Shared component in pipeline becomes uncertain together
    code_shared = """
from sklearn.pipeline import Pipeline
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors import NearestCentroid
def fit(train_x, train_y, seed):
    lda = LinearDiscriminantAnalysis(solver="lsqr")
    pipe = Pipeline([("lda", lda), ("clf", NearestCentroid())])
    if seed > 0:
        lda.set_params(solver="svd")
    pipe.fit(train_x, train_y)
    return pipe
def predict(model, eval_x):
    return model.predict(eval_x).tolist()
"""
    res_shared = check_preflight_compatibility(code_shared, {"input_dim": 10})
    assert res_shared["status"] == "unknown"
    assert any(d["code"] == WARN_DYNAMIC_CONSTRUCT for d in res_shared["diagnostics"])

    # 5b: Separately constructed identical models do NOT become uncertain together
    code_separate = """
from sklearn.pipeline import Pipeline
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors import NearestCentroid
def fit(train_x, train_y, seed):
    lda1 = LinearDiscriminantAnalysis(solver="lsqr")
    lda2 = LinearDiscriminantAnalysis(solver="lsqr")
    pipe = Pipeline([("lda", lda2), ("clf", NearestCentroid())])
    if seed > 0:
        lda1.set_params(solver="svd")
    pipe.fit(train_x, train_y)
    return pipe
def predict(model, eval_x):
    return model.predict(eval_x).tolist()
"""
    res_separate = check_preflight_compatibility(code_separate, {"input_dim": 10})
    assert res_separate["status"] == "invalid"
    assert any(d["code"] == ERR_LDA_LSQR_TRANSFORM for d in res_separate["diagnostics"])
    assert any(d["code"] == WARN_DYNAMIC_CONSTRUCT for d in res_separate["diagnostics"])


@pytest.mark.asyncio
async def test_independent_c6_resume_rejects_invalid_code_preserves_evidence():
    invalid_code = """
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
def fit(train_x, train_y, seed):
    lda = LinearDiscriminantAnalysis(solver='lsqr')
    lda.fit_transform(train_x, train_y)
    return lda
def predict(model, eval_x):
    return list(model.predict(eval_x))
"""
    spec = _make_synth_spec(max_rounds=1)
    legacy_round = {
        "round": 1,
        "code": invalid_code,
        "status": "valid",
        "decision": "round_limit",
        "metrics": {"mean": 0.88},
        "preflight_status": "valid",  # Stale permissive flag
        "executions": [
            {"seed": 11, "protocol_status": "passed", "accuracy": 0.88},
            {"seed": 23, "protocol_status": "passed", "accuracy": 0.88},
            {"seed": 37, "protocol_status": "passed", "accuracy": 0.88},
        ],
        "protocol_status": "passed",
        "execution_context": {
            "image_id": "sha256:test_img",
            "code_hash": "dummy_hash",
            "runtime_profile": "cpu_stdlib",
            "seeds": [11, 23, 37],
        },
    }
    repo = MemoryRepo()
    job = {
        "job_id": "independent_c6_resume_job",
        "project_id": "p1",
        "status": "in_progress",
        "spec": spec.model_dump(),
        "source": {"gap": None, "source_kind": "gap_backed"},
        "state": {
            "phase": "validation",
            "rounds": [legacy_round],
            "baseline_validation": {"mean": 0.5},
            "best_round": 1,
            "control_info": None,
            "image_id": "sha256:test_img",
        },
    }
    repo.jobs[job["job_id"]] = job

    runner = AsyncMock()
    service = ExperimentService(repository=repo, generator=AsyncMock(), runner=runner)
    result = await service.run_job(job, "worker_1")

    # Round must be rejected from best round
    assert result["stop_reason"] == "no_compatible_measurement"
    assert result["best_round"] is None
    assert runner.run.call_count == 0

    # Historical snapshot evidence must remain untouched
    assert result["rounds"][0]["metrics"]["mean"] == 0.88
    assert result["rounds"][0]["preflight_status"] == "valid"

    # Current verification is stored separately in reverified_preflight
    assert "reverified_preflight" in result
    assert result["reverified_preflight"]["1"]["status"] == "invalid"
    assert result["reverified_preflight"]["1"]["version"] == PREFLIGHT_VERSION
