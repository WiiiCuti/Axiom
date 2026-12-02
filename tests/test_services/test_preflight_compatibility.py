"""Regression test suite for Preflight API Compatibility in Axiom.

Covers all 10 required regression test scenarios:
1. lsqr + transform, lsqr + fit_transform, lsqr as intermediate Pipeline step: invalid
2. lsqr + fit/predict: not blocked by transform rule (valid)
3. Pipeline valid within supported scope: valid
4. Dynamic solver, unsupported estimator, dynamic control flow: unknown
5. Alias and constructor unused: no false positives
6. Same object fit on 128 dimensions but inference receives 2 dimensions: invalid
7. Valid dimension flow vs unknown dimension flow: correctly classified
8. Service: invalid does not call runner, provides diagnostics for repair, does not exceed budget
9. Service: unknown still executes runner; valid does not self-certify
10. Duplicate/resume does not bypass preflight error; evidence lifecycle is preserved
"""

from unittest.mock import AsyncMock, patch

import pytest

from src.experiments.preflight import (
    ERR_DIMENSION_MISMATCH,
    ERR_LDA_LSQR_TRANSFORM,
    PREFLIGHT_VERSION,
    WARN_DYNAMIC_CONSTRUCT,
    WARN_DYNAMIC_SOLVER,
    WARN_UNKNOWN_DIMENSION,
    check_preflight_compatibility,
)
from src.experiments.runner import SandboxError
from src.experiments.schemas import CodeProposal, ExperimentRequest
from src.experiments.service import ExperimentService
from tests.test_services.test_design_management import (
    MemoryRepo,
    _make_synth_spec,
)


@pytest.mark.parametrize(
    "container,access",
    [
        ("[model]", "box[0]"),
        ("(model,)", "box[0]"),
        ('{"m": model}', 'box["m"]'),
        ('{"items": [(model,)]}', 'box["items"][0][0]'),
    ],
)
@pytest.mark.parametrize("mutate_container", [False, True])
def test_nested_container_alias_mutation_is_unknown(container, access, mutate_container):
    mutate = access if mutate_container else "model"
    infer = "model" if mutate_container else access
    code = f"""
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
def fit(train_x, train_y, seed):
    model = LinearDiscriminantAnalysis(solver="lsqr")
    model.fit(train_x, train_y)
    box = {container}
    if seed > 0:
        {mutate}.set_params(solver="svd")
    return {infer}
def predict(model, eval_x):
    return model.transform(eval_x).tolist()
"""
    result = check_preflight_compatibility(code, {"input_dim": 10})
    assert result["status"] == "unknown"
    assert not any(d["code"] == ERR_LDA_LSQR_TRANSFORM for d in result["diagnostics"])


def test_container_invalidation_preserves_independent_model_error():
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
    result = check_preflight_compatibility(code, {"input_dim": 10})
    assert result["status"] == "invalid"
    assert any(d["code"] == ERR_LDA_LSQR_TRANSFORM for d in result["diagnostics"])
    assert any(d["code"] == WARN_DYNAMIC_CONSTRUCT for d in result["diagnostics"])


def make_mock_runner(fail_on_code=None):
    runner = AsyncMock()

    async def _run(code, **kwargs):
        if fail_on_code and any(f in code for f in fail_on_code):
            raise SandboxError("Container exit 137: OOM")
        eval_x = kwargs.get("eval_x", [])
        n_preds = len(eval_x) if eval_x else 6
        return {
            "predictions": [i % 2 for i in range(n_preds)],
            "stderr": "",
            "duration_seconds": 0.1,
            "protocol_status": "passed",
            "protocol_reason": None,
        }

    runner.run.side_effect = _run
    return runner


def test_lda_lsqr_with_transform_is_invalid():
    code = """
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
def fit(train_x, train_y, seed):
    lda = LinearDiscriminantAnalysis(solver='lsqr')
    lda.fit(train_x, train_y)
    return lda
def predict(model, eval_x):
    return list(model.transform(eval_x))
"""
    res = check_preflight_compatibility(code, train_metadata={"input_dim": 10})
    assert res["status"] == "invalid"
    assert res["version"] == PREFLIGHT_VERSION
    assert any(d["code"] == ERR_LDA_LSQR_TRANSFORM for d in res["diagnostics"])
    assert "lsqr" in res["summary"].lower()


def test_lda_lsqr_with_fit_transform_is_invalid():
    code = """
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors import NearestCentroid
def predict(train_x, train_y, eval_x, seed):
    lda = LinearDiscriminantAnalysis(solver='lsqr')
    x_tr = lda.fit_transform(train_x, train_y)
    clf = NearestCentroid()
    clf.fit(x_tr, train_y)
    return list(clf.predict(lda.transform(eval_x)))
"""
    res = check_preflight_compatibility(code, train_metadata={"input_dim": 10})
    assert res["status"] == "invalid"
    codes = [d["code"] for d in res["diagnostics"]]
    assert ERR_LDA_LSQR_TRANSFORM in codes


def test_lda_lsqr_intermediate_pipeline_step_is_invalid():
    code = """
from sklearn.pipeline import make_pipeline
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors import NearestCentroid
def fit(train_x, train_y, seed):
    model = make_pipeline(LinearDiscriminantAnalysis(solver='lsqr'), NearestCentroid())
    return model.fit(train_x, train_y)
def predict(model, eval_x):
    return list(model.predict(eval_x))
"""
    res = check_preflight_compatibility(code, train_metadata={"input_dim": 10})
    assert res["status"] == "invalid"
    codes = [d["code"] for d in res["diagnostics"]]
    assert ERR_LDA_LSQR_TRANSFORM in codes


def test_lda_lsqr_intermediate_named_pipeline_is_invalid():
    code = """
from sklearn.pipeline import Pipeline
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors import NearestCentroid
def fit(train_x, train_y, seed):
    model = Pipeline([
        ('lda_step', LinearDiscriminantAnalysis(solver='lsqr')),
        ('clf_step', NearestCentroid()),
    ])
    return model.fit(train_x, train_y)
def predict(model, eval_x):
    return list(model.predict(eval_x))
"""
    res = check_preflight_compatibility(code, train_metadata={"input_dim": 10})
    assert res["status"] == "invalid"
    lda_diags = [d for d in res["diagnostics"] if d["code"] == ERR_LDA_LSQR_TRANSFORM]
    assert len(lda_diags) >= 1
    assert lda_diags[0]["pipeline_step"] in {"lda_step", "LinearDiscriminantAnalysis"}


def test_lda_lsqr_fit_and_predict_only_is_not_blocked():
    code = """
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
def fit(train_x, train_y, seed):
    clf = LinearDiscriminantAnalysis(solver='lsqr')
    clf.fit(train_x, train_y)
    return clf
def predict(model, eval_x):
    return list(model.predict(eval_x))
"""
    res = check_preflight_compatibility(code, train_metadata={"input_dim": 10})
    assert res["status"] == "valid"
    assert not any(d["code"] == ERR_LDA_LSQR_TRANSFORM for d in res["diagnostics"])


def test_lda_lsqr_as_terminal_pipeline_estimator_is_valid():
    code = """
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
def fit(train_x, train_y, seed):
    pipe = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver='lsqr'))
    return pipe.fit(train_x, train_y)
def predict(model, eval_x):
    return list(model.predict(eval_x))
"""
    res = check_preflight_compatibility(code, train_metadata={"input_dim": 10})
    assert res["status"] == "valid"
    assert not any(d["code"] == ERR_LDA_LSQR_TRANSFORM for d in res["diagnostics"])


def test_valid_pipeline_in_supported_scope():
    code = """
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
def fit(train_x, train_y, seed):
    pipe = make_pipeline(StandardScaler(), PCA(n_components=5), SVC())
    return pipe.fit(train_x, train_y)
def predict(model, eval_x):
    return list(model.predict(eval_x))
"""
    res = check_preflight_compatibility(code, train_metadata={"input_dim": 10})
    assert res["status"] == "valid"
    assert res["diagnostics"] == []


def test_dynamic_solver_is_unknown():
    code = """
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
def fit(train_x, train_y, seed):
    dyn_solver = choose_solver()
    lda = LinearDiscriminantAnalysis(solver=dyn_solver)
    lda.fit(train_x, train_y)
    return lda
def predict(model, eval_x):
    return list(model.transform(eval_x))
"""
    res = check_preflight_compatibility(code, train_metadata={"input_dim": 10})
    assert res["status"] == "unknown"
    assert any(d["code"] == WARN_DYNAMIC_SOLVER or d["severity"] == "warning" for d in res["diagnostics"])


def test_unsupported_estimator_is_unknown():
    code = """
from my_custom_lib import CustomClassifier
def fit(train_x, train_y, seed):
    clf = CustomClassifier()
    clf.fit(train_x, train_y)
    return clf
def predict(model, eval_x):
    return list(model.predict(eval_x))
"""
    res = check_preflight_compatibility(code, train_metadata={"input_dim": 10})
    assert res["status"] == "unknown"


def test_unsupported_control_flow_is_unknown():
    code = """
from sklearn.svm import SVC
def fit(train_x, train_y, seed):
    clf = SVC()
    if seed > 0:
        clf.fit(train_x, train_y)
    return clf
def predict(model, eval_x):
    return list(model.predict(eval_x))
"""
    res = check_preflight_compatibility(code, train_metadata={"input_dim": 10})
    assert res["status"] == "unknown"
    assert any(d["code"] == WARN_DYNAMIC_CONSTRUCT for d in res["diagnostics"])


def test_unused_constructor_and_alias_no_false_errors():
    code = """
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.neighbors import NearestCentroid as NC
def fit(train_x, train_y, seed):
    unused_lda = LDA(solver='lsqr')
    clf = NC()
    clf.fit(train_x, train_y)
    return clf
def predict(model, eval_x):
    return list(model.predict(eval_x))
"""
    res = check_preflight_compatibility(code, train_metadata={"input_dim": 10})
    assert res["status"] == "valid"
    assert res["diagnostics"] == []


def test_same_object_fit_128_infer_2_is_invalid():
    code = """
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
def fit(train_x, train_y, seed):
    first = StandardScaler()
    second = PCA(n_components=2)
    clf = SVC()
    x = first.fit_transform(train_x)
    x = second.fit_transform(x)
    clf.fit(x, train_y)
    return first, second, clf
def predict(model, eval_x):
    first, second, clf = model
    # eval_x has 128 features, but clf was fitted on 2 features
    return list(clf.predict(eval_x))
"""
    res = check_preflight_compatibility(code, train_metadata={"input_dim": 128})
    assert res["status"] == "invalid"
    dim_diags = [d for d in res["diagnostics"] if d["code"] == ERR_DIMENSION_MISMATCH]
    assert len(dim_diags) >= 1
    assert "fitted on 2 dimensions" in dim_diags[0]["message"].lower() or "128" in dim_diags[0]["message"]


def test_same_object_fit_128_inference_receives_projected_2_is_invalid():
    code = """
from sklearn.manifold import Isomap
from sklearn.svm import SVC
def predict(train_x, train_y, eval_x, seed):
    iso = Isomap(n_components=2)
    clf = SVC()
    clf.fit(train_x, train_y)  # clf fit on 128
    ev_emb = iso.fit_transform(eval_x)  # 2-dim
    return list(clf.predict(ev_emb))  # clf receives 2-dim at predict
"""
    res = check_preflight_compatibility(code, train_metadata={"input_dim": 128})
    assert res["status"] == "invalid"
    assert any(d["code"] == ERR_DIMENSION_MISMATCH for d in res["diagnostics"])


def test_valid_dimension_flow():
    code = """
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
def fit(train_x, train_y, seed):
    first = StandardScaler()
    second = PCA(n_components=10)
    clf = SVC()
    x = first.fit_transform(train_x)
    x = second.fit_transform(x)
    clf.fit(x, train_y)
    return first, second, clf
def predict(model, eval_x):
    first, second, clf = model
    return list(clf.predict(second.transform(first.transform(eval_x))))
"""
    res = check_preflight_compatibility(code, train_metadata={"input_dim": 128})
    assert res["status"] == "valid"
    assert res["diagnostics"] == []


def test_data_dependent_dimension_is_unknown():
    code = """
from sklearn.decomposition import PCA
from sklearn.svm import SVC
def fit(train_x, train_y, seed):
    pca = PCA(n_components=0.95)
    clf = SVC()
    x = pca.fit_transform(train_x)
    clf.fit(x, train_y)
    return pca, clf
def predict(model, eval_x):
    pca, clf = model
    return list(clf.predict(pca.transform(eval_x)))
"""
    res = check_preflight_compatibility(code, train_metadata={"input_dim": 128})
    assert res["status"] == "unknown"
    assert any(d["code"] == WARN_UNKNOWN_DIMENSION for d in res["diagnostics"])


def test_invalid_and_unknown_combined_retains_both_and_is_invalid():
    code = """
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from some_unsupported_pkg import CustomFilter
def fit(train_x, train_y, seed):
    lda = LinearDiscriminantAnalysis(solver='lsqr')
    lda.fit(train_x, train_y)
    f = CustomFilter()
    return lda, f
def predict(model, eval_x):
    lda, f = model
    return list(lda.transform(eval_x))
"""
    res = check_preflight_compatibility(code, train_metadata={"input_dim": 10})
    assert res["status"] == "invalid"
    codes = {d["code"] for d in res["diagnostics"]}
    assert ERR_LDA_LSQR_TRANSFORM in codes
    assert any(c != ERR_LDA_LSQR_TRANSFORM for c in codes)


@pytest.mark.asyncio
async def test_service_preflight_invalid_skips_runner_and_routes_to_repair():
    spec = _make_synth_spec(max_rounds=2)
    invalid_code = """
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
def fit(train_x, train_y, seed):
    lda = LinearDiscriminantAnalysis(solver='lsqr')
    lda.fit(train_x, train_y)
    return lda
def predict(model, eval_x):
    return list(model.transform(eval_x))
"""
    repaired_code = """
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
def fit(train_x, train_y, seed):
    lda = LinearDiscriminantAnalysis(solver='svd')
    lda.fit(train_x, train_y)
    return lda
def predict(model, eval_x):
    return list(model.transform(eval_x))
"""
    repo = MemoryRepo()
    job = {
        "job_id": "preflight_test_job",
        "project_id": "p1",
        "status": "pending",
        "spec": spec.model_dump(),
        "source": {"gap": None, "source_kind": "gap_backed"},
        "state": {
            "phase": "validation",
            "rounds": [],
            "baseline_validation": None,
            "best_round": None,
            "control_info": None,
            "image_id": "sha256:img",
        },
    }
    repo.jobs[job["job_id"]] = job

    generator = AsyncMock()
    generator.propose.side_effect = [
        CodeProposal(code=invalid_code, rationale="First try with lsqr transform", core_mechanism="LDA"),
        CodeProposal(code=repaired_code, rationale="Repaired to svd solver", core_mechanism="LDA"),
    ]

    runner = make_mock_runner()
    runner.resolve_image.return_value = "sha256:img"

    service = ExperimentService(repository=repo, generator=generator, runner=runner)
    result = await service.run_job(job, "worker_1")

    rounds = result["rounds"]
    assert len(rounds) == 2
    # Round 1: Preflight caught the error
    r1 = rounds[0]
    assert r1["preflight_status"] == "invalid"
    assert r1["status"] == "invalid"
    assert "Preflight API compatibility failed" in r1["error"]
    assert r1["decision"] == "repair"
    assert r1["diagnostics"]["preflight"]["status"] == "invalid"

    # Verify runner was only called for round 2, NOT round 1!
    # With 1 seed, runner is called once per seed
    assert len(r1.get("executions", [])) == 0
    # Round 2 runs validation seeds (3) + final test evaluation seeds (3)
    assert runner.run.call_count == len(spec.seeds) * 2

    # Verify round 2 generator proposal was given round 1 failure
    second_call_history = generator.propose.call_args_list[1][0][2]
    assert len(second_call_history) == 1
    assert "Preflight API compatibility failed" in second_call_history[0]["error"]


@pytest.mark.asyncio
async def test_service_preflight_unknown_still_runs_and_valid_does_not_self_certify():
    spec = _make_synth_spec(max_rounds=1)
    valid_code = """
from sklearn.neighbors import NearestCentroid
def fit(train_x, train_y, seed):
    clf = NearestCentroid()
    clf.fit(train_x, train_y)
    return clf
def predict(model, eval_x):
    return list(model.predict(eval_x))
"""
    repo = MemoryRepo()
    job = {
        "job_id": "preflight_valid_job",
        "project_id": "p1",
        "status": "pending",
        "spec": spec.model_dump(),
        "source": {"gap": None, "source_kind": "gap_backed"},
        "state": {
            "phase": "validation",
            "rounds": [],
            "baseline_validation": None,
            "best_round": None,
            "control_info": None,
            "image_id": "sha256:img",
        },
    }
    repo.jobs[job["job_id"]] = job

    generator = AsyncMock()
    generator.propose.return_value = CodeProposal(code=valid_code, rationale="Valid NC", core_mechanism="NC")

    runner = make_mock_runner()
    runner.resolve_image.return_value = "sha256:img"

    service = ExperimentService(repository=repo, generator=generator, runner=runner)
    result = await service.run_job(job, "worker_1")

    r1 = result["rounds"][0]
    assert r1["preflight_status"] == "valid"
    assert runner.run.call_count > 0
    # Valid preflight does NOT grant verified_control without execution verification
    # Because control_info was None in job, verified_control must remain False
    assert result.get("verified_control") is False


@pytest.mark.asyncio
async def test_service_duplicate_does_not_bypass_preflight_invalid():
    spec = _make_synth_spec(max_rounds=2)
    invalid_code = """
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
def fit(train_x, train_y, seed):
    lda = LinearDiscriminantAnalysis(solver='lsqr')
    lda.fit(train_x, train_y)
    return lda
def predict(model, eval_x):
    return list(model.transform(eval_x))
"""
    repo = MemoryRepo()
    job = {
        "job_id": "preflight_dup_job",
        "project_id": "p1",
        "status": "pending",
        "spec": spec.model_dump(),
        "source": {"gap": None, "source_kind": "gap_backed"},
        "state": {
            "phase": "validation",
            "rounds": [],
            "baseline_validation": None,
            "best_round": None,
            "control_info": None,
            "image_id": "sha256:img",
        },
    }
    repo.jobs[job["job_id"]] = job

    generator = AsyncMock()
    # Generator proposes the exact same invalid code twice
    generator.propose.side_effect = [
        CodeProposal(code=invalid_code, rationale="Attempt 1", core_mechanism="LDA"),
        CodeProposal(code=invalid_code, rationale="Attempt 2 (duplicate)", core_mechanism="LDA"),
    ]

    runner = make_mock_runner()
    runner.resolve_image.return_value = "sha256:img"

    service = ExperimentService(repository=repo, generator=generator, runner=runner)
    result = await service.run_job(job, "worker_1")

    rounds = result["rounds"]
    assert len(rounds) == 2
    assert rounds[0]["status"] == "invalid"
    assert rounds[1]["status"] == "invalid"
    # Round 2 must NOT be marked duplicate_of round 1 or bypassed to valid
    assert rounds[1].get("duplicate_of") is None
    assert runner.run.call_count == 0


def test_case1_unused_pipeline_declaration_not_blocked():
    """Case 1: Declaring an invalid pipeline that is never used/fitted must NOT mark the candidate invalid."""
    code = """
from sklearn.pipeline import Pipeline
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors import NearestCentroid

def fit(train_x, train_y, seed=42):
    unused_pipe = Pipeline([("lda", LinearDiscriminantAnalysis(solver="lsqr")), ("clf", NearestCentroid())])
    model = NearestCentroid()
    model.fit(train_x, train_y)
    return model

def predict(model, eval_x):
    return list(model.predict(eval_x))
"""
    res = check_preflight_compatibility(code, train_metadata={"input_dim": 10})
    assert res["status"] == "valid", f"Expected valid for unused pipeline, got {res['status']}"
    assert not any(d["code"] == "ERR_LDA_LSQR_TRANSFORM" for d in res["diagnostics"])


def test_case2_conditional_model_reassignment_yields_unknown():
    """Case 2: Reassigning model inside an if branch is an uncertain runtime state -> must yield 'unknown'."""
    code = """
from sklearn.pipeline import Pipeline
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors import NearestCentroid

def fit(train_x, train_y, seed=42):
    model = Pipeline([("lda", LinearDiscriminantAnalysis(solver="lsqr")), ("clf", NearestCentroid())])
    if seed > 0:
        model = NearestCentroid()
    model.fit(train_x, train_y)
    return model

def predict(model, eval_x):
    return list(model.predict(eval_x))
"""
    res = check_preflight_compatibility(code, train_metadata={"input_dim": 10})
    assert res["status"] == "unknown", f"Expected unknown due to conditional branching, got {res['status']}"
    assert any(d["code"] == "WARN_DYNAMIC_CONSTRUCT" for d in res["diagnostics"])


def test_case3_lda_positional_lsqr_fit_transform_fails():
    """Case 3: LDA('lsqr').fit_transform(...) using positional argument must be detected as invalid."""
    code_pos = """
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

def fit(train_x, train_y, seed=42):
    lda = LinearDiscriminantAnalysis("lsqr")
    feat = lda.fit_transform(train_x, train_y)
    return lda

def predict(model, eval_x):
    return list(model.predict(eval_x))
"""
    res_pos = check_preflight_compatibility(code_pos, train_metadata={"input_dim": 10})
    assert res_pos["status"] == "invalid"
    assert any(d["code"] == "ERR_LDA_LSQR_TRANSFORM" for d in res_pos["diagnostics"])

    code_alias = """
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA

def fit(train_x, train_y, seed=42):
    lda = LDA("lsqr")
    feat = lda.fit_transform(train_x, train_y)
    return lda

def predict(model, eval_x):
    return list(model.predict(eval_x))
"""
    res_alias = check_preflight_compatibility(code_alias, train_metadata={"input_dim": 10})
    assert res_alias["status"] == "invalid"
    assert any(d["code"] == "ERR_LDA_LSQR_TRANSFORM" for d in res_alias["diagnostics"])


def test_case4_dynamic_solver_yields_unknown():
    """Case 4: Dynamic/unresolved solver passed to fit or predict must yield 'unknown'."""
    code_param = """
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

def fit(train_x, train_y, solver="lsqr", seed=42):
    model = LinearDiscriminantAnalysis(solver=solver)
    model.fit(train_x, train_y)
    return model

def predict(model, eval_x):
    return list(model.predict(eval_x))
"""
    res_param = check_preflight_compatibility(code_param, train_metadata={"input_dim": 10})
    assert res_param["status"] == "unknown"
    assert any(d["code"] == "WARN_DYNAMIC_SOLVER" for d in res_param["diagnostics"])

    code_pipe = """
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

def fit(train_x, train_y, solver="svd", seed=42):
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LinearDiscriminantAnalysis(solver=solver))
    ])
    model.fit(train_x, train_y)
    return model

def predict(model, eval_x):
    return list(model.predict(eval_x))
"""
    res_pipe = check_preflight_compatibility(code_pipe, train_metadata={"input_dim": 10})
    assert res_pipe["status"] == "unknown"
    assert any(d["code"] == "WARN_DYNAMIC_SOLVER" for d in res_pipe["diagnostics"])


def test_case5_pca_exceeds_input_dimension_in_pipeline_fit():
    """Case 5: Pipeline with PCA n_components > input_dim during fit must yield 'invalid'."""
    code_kw = """
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestCentroid

def fit(train_x, train_y, seed=42):
    model = Pipeline([
        ("pca", PCA(n_components=20)),
        ("clf", NearestCentroid())
    ])
    model.fit(train_x, train_y)
    return model

def predict(model, eval_x):
    return list(model.predict(eval_x))
"""
    res_kw = check_preflight_compatibility(code_kw, train_metadata={"input_dim": 10})
    assert res_kw["status"] == "invalid"
    assert any(d["code"] == "ERR_DIMENSION_MISMATCH" for d in res_kw["diagnostics"])

    code_pos = """
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestCentroid

def fit(train_x, train_y, seed=42):
    model = Pipeline([
        ("pca", PCA(20)),
        ("clf", NearestCentroid())
    ])
    model.fit(train_x, train_y)
    return model

def predict(model, eval_x):
    return list(model.predict(eval_x))
"""
    res_pos = check_preflight_compatibility(code_pos, train_metadata={"input_dim": 10})
    assert res_pos["status"] == "invalid"
    assert any(d["code"] == "ERR_DIMENSION_MISMATCH" for d in res_pos["diagnostics"])


@pytest.mark.asyncio
async def test_service_real_unknown_preflight_continues_to_runner():
    """Service must record diagnostics for preflight 'unknown' but NOT abort; runner must execute."""
    spec = _make_synth_spec(max_rounds=1)
    unknown_code = """
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

def fit(train_x, train_y, solver="svd", seed=42):
    clf = LinearDiscriminantAnalysis(solver=solver)
    clf.fit(train_x, train_y)
    return clf

def predict(model, eval_x):
    return list(model.predict(eval_x))
"""
    repo = MemoryRepo()
    job = {
        "job_id": "preflight_unknown_job",
        "project_id": "p1",
        "status": "pending",
        "spec": spec.model_dump(),
        "source": {"gap": None, "source_kind": "gap_backed"},
        "state": {
            "phase": "validation",
            "rounds": [],
            "baseline_validation": None,
            "best_round": None,
            "control_info": None,
            "image_id": "sha256:img",
        },
    }
    repo.jobs[job["job_id"]] = job

    generator = AsyncMock()
    generator.propose.return_value = CodeProposal(
        code=unknown_code, rationale="Dynamic solver test", core_mechanism="LDA"
    )

    runner = make_mock_runner()
    runner.resolve_image.return_value = "sha256:img"

    service = ExperimentService(repository=repo, generator=generator, runner=runner)
    result = await service.run_job(job, "worker_1")

    rounds = result["rounds"]
    assert len(rounds) == 1
    r1 = rounds[0]
    assert r1["preflight_status"] == "unknown"
    assert len(r1["preflight_diagnostics"]) > 0
    assert r1["status"] == "valid"
    assert runner.run.call_count > 0


@pytest.mark.asyncio
async def test_service_legacy_snapshot_without_preflight_resume():
    """Resuming from a legacy snapshot without preflight fields must work smoothly and preserve evidence invariants."""
    spec = _make_synth_spec(max_rounds=2)
    valid_code_r1 = """
from sklearn.neighbors import NearestCentroid
def fit(train_x, train_y, seed):
    clf = NearestCentroid()
    clf.fit(train_x, train_y)
    return clf
def predict(model, eval_x):
    return list(model.predict(eval_x))
"""
    valid_code_r2 = """
from sklearn.neighbors import NearestCentroid
def fit(train_x, train_y, seed):
    clf = NearestCentroid(metric='manhattan')
    clf.fit(train_x, train_y)
    return clf
def predict(model, eval_x):
    return list(model.predict(eval_x))
"""
    legacy_r1 = {
        "round": 1,
        "code": valid_code_r1,
        "status": "valid",
        "decision": "continue",
        "metrics": {"mean": 0.5},
        "ast_fingerprint": "ast_fp_legacy",
        "protocol_status": "passed",
        "control_verification_status": "unverified",
        "verified_control": False,
        "executions": [
            {"seed": 11, "status": "ok", "protocol_status": "passed"},
            {"seed": 23, "status": "ok", "protocol_status": "passed"},
            {"seed": 37, "status": "ok", "protocol_status": "passed"},
        ],
    }

    repo = MemoryRepo()
    job = {
        "job_id": "legacy_resume_job",
        "project_id": "p1",
        "status": "in_progress",
        "spec": spec.model_dump(),
        "source": {"gap": None, "source_kind": "gap_backed"},
        "state": {
            "phase": "validation",
            "rounds": [legacy_r1],
            "baseline_validation": {"mean": 0.4},
            "best_round": 1,
            "control_info": None,
            "image_id": "sha256:img",
        },
    }
    repo.jobs[job["job_id"]] = job

    generator = AsyncMock()
    generator.propose.return_value = CodeProposal(
        code=valid_code_r2, rationale="Round 2 proposal", core_mechanism="NC_manhattan"
    )

    runner = make_mock_runner()
    runner.resolve_image.return_value = "sha256:img"

    service = ExperimentService(repository=repo, generator=generator, runner=runner)
    result = await service.run_job(job, "worker_1")

    rounds = result["rounds"]
    assert len(rounds) == 2
    assert rounds[0]["round"] == 1
    assert rounds[1]["round"] == 2
    assert rounds[1]["preflight_status"] == "valid"
    assert runner.run.call_count > 0


def test_truncated_svd_equal_dimension_is_valid():
    code = """
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestCentroid
def fit(train_x, train_y, seed):
    svd = TruncatedSVD(n_components=10)
    clf = NearestCentroid()
    clf.fit(svd.fit_transform(train_x), train_y)
    return {"svd": svd, "clf": clf}
def predict(model, eval_x):
    return list(model["clf"].predict(model["svd"].transform(eval_x)))
"""
    res = check_preflight_compatibility(code, train_metadata={"input_dim": 10})
    assert res["status"] == "valid"
    assert len(res["diagnostics"]) == 0


def test_truncated_svd_exceeding_dimension_is_invalid():
    code = """
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestCentroid
def fit(train_x, train_y, seed):
    svd = TruncatedSVD(n_components=11)
    clf = NearestCentroid()
    clf.fit(svd.fit_transform(train_x), train_y)
    return {"svd": svd, "clf": clf}
def predict(model, eval_x):
    return list(model["clf"].predict(model["svd"].transform(eval_x)))
"""
    res = check_preflight_compatibility(code, train_metadata={"input_dim": 10})
    assert res["status"] == "invalid"
    assert any(d["code"] == ERR_DIMENSION_MISMATCH for d in res["diagnostics"])


def test_factor_analysis_exceeding_dimension_is_valid():
    code = """
from sklearn.decomposition import FactorAnalysis
from sklearn.neighbors import NearestCentroid
def fit(train_x, train_y, seed):
    fa = FactorAnalysis(n_components=20)
    clf = NearestCentroid()
    clf.fit(fa.fit_transform(train_x), train_y)
    return {"fa": fa, "clf": clf}
def predict(model, eval_x):
    return list(model["clf"].predict(model["fa"].transform(eval_x)))
"""
    res = check_preflight_compatibility(code, train_metadata={"input_dim": 10})
    assert res["status"] == "valid"
    assert len(res["diagnostics"]) == 0


def test_if_branch_unpacking_assignment_yields_unknown():
    code = """
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
def fit(train_x, train_y, seed):
    model = LinearDiscriminantAnalysis(solver='lsqr')
    if seed > 0:
        model, other = get_models()
    model.fit(train_x, train_y)
    return model
def predict(model, eval_x):
    return list(model.transform(eval_x))
"""
    res = check_preflight_compatibility(code, train_metadata={"input_dim": 10})
    assert res["status"] == "unknown"
    assert any(d["code"] == WARN_DYNAMIC_CONSTRUCT for d in res["diagnostics"])
    assert not any(d["code"] == ERR_LDA_LSQR_TRANSFORM for d in res["diagnostics"])


def test_if_branch_method_call_set_params_yields_unknown():
    code = """
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
def fit(train_x, train_y, seed):
    model = LinearDiscriminantAnalysis(solver='lsqr')
    if seed > 0:
        model.set_params(solver='svd')
    model.fit(train_x, train_y)
    return model
def predict(model, eval_x):
    return list(model.transform(eval_x))
"""
    res = check_preflight_compatibility(code, train_metadata={"input_dim": 10})
    assert res["status"] == "unknown"
    assert any(d["code"] == WARN_DYNAMIC_CONSTRUCT for d in res["diagnostics"])
    assert not any(d["code"] == ERR_LDA_LSQR_TRANSFORM for d in res["diagnostics"])


@pytest.mark.asyncio
async def test_legacy_snapshot_v1_invalid_code_rejected_from_best_and_final_test():
    """Execute test legacy snapshot v1 invalid code rejected from best and final test."""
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

    legacy_r1 = {
        "round": 1,
        "code": invalid_code,
        "status": "valid",
        "decision": "round_limit",
        "metrics": {"mean": 0.85},
    }

    repo = MemoryRepo()
    job = {
        "job_id": "legacy_v1_invalid_job",
        "project_id": "p1",
        "status": "in_progress",
        "spec": spec.model_dump(),
        "source": {"gap": None, "source_kind": "gap_backed"},
        "state": {
            "phase": "validation",
            "rounds": [legacy_r1],
            "baseline_validation": {"mean": 0.5},
            "best_round": 1,
            "control_info": None,
        },
    }

    repo.jobs[job["job_id"]] = job

    generator = AsyncMock()
    runner = make_mock_runner()

    service = ExperimentService(repository=repo, generator=generator, runner=runner)
    result = await service.run_job(job, "worker_1")

    assert result["stop_reason"] == "no_compatible_measurement"
    assert result["best_round"] is None
    assert runner.run.call_count == 0
    # Historical record is preserved without mutation
    assert result["rounds"][0]["metrics"]["mean"] == 0.85


@pytest.mark.asyncio
async def test_final_test_defensive_gate_aborts_without_running_when_best_invalid():
    """Even if an invalid round reaches final test phase, the preflight gate must abort before evaluate."""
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

    repo = MemoryRepo()
    job = {
        "job_id": "direct_final_test_gate_job",
        "project_id": "p1",
        "status": "in_progress",
        "spec": spec.model_dump(),
        "source": {"gap": None, "source_kind": "gap_backed"},
        "state": {
            "phase": "validation",
            "rounds": [
                {
                    "round": 1,
                    "code": invalid_code,
                    "status": "valid",
                    "decision": "validation_target_met",
                    "metrics": {"mean": 0.95},
                    "preflight_status": "valid",  # artificially simulate stale flag
                }
            ],
            "baseline_validation": {"mean": 0.5},
            "best_round": 1,
            "control_info": None,
        },
    }
    repo.jobs[job["job_id"]] = job

    generator = AsyncMock()
    runner = make_mock_runner()

    service = ExperimentService(repository=repo, generator=generator, runner=runner)
    with patch("src.experiments.service._is_round_compatible_with_context", return_value=(True, None)):
        result = await service.run_job(job, "worker_1")

    # Final test defensive gate must abort before evaluate() and not call runner
    assert result["stop_reason"] == "final_test_failed"
    assert runner.run.call_count == 0
    assert "final_test" in result
    assert "Preflight API compatibility failed" in result["final_test"].get("error", "")


def test_truncated_svd_arpack_equal_dimension_is_invalid():
    code = """
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestCentroid
def fit(train_x, train_y, seed):
    svd = TruncatedSVD(n_components=10, algorithm='arpack')
    clf = NearestCentroid()
    clf.fit(svd.fit_transform(train_x), train_y)
    return {"svd": svd, "clf": clf}
def predict(model, eval_x):
    return list(model["clf"].predict(model["svd"].transform(eval_x)))
"""
    res = check_preflight_compatibility(code, train_metadata={"input_dim": 10})
    assert res["status"] == "invalid"
    assert any(d["code"] == ERR_DIMENSION_MISMATCH for d in res["diagnostics"])
    assert any("arpack" in d["message"] for d in res["diagnostics"])


def test_truncated_svd_arpack_less_dimension_is_valid():
    code = """
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestCentroid
def fit(train_x, train_y, seed):
    svd = TruncatedSVD(n_components=9, algorithm='arpack')
    clf = NearestCentroid()
    clf.fit(svd.fit_transform(train_x), train_y)
    return {"svd": svd, "clf": clf}
def predict(model, eval_x):
    return list(model["clf"].predict(model["svd"].transform(eval_x)))
"""
    res = check_preflight_compatibility(code, train_metadata={"input_dim": 10})
    assert res["status"] == "valid"
    assert len(res["diagnostics"]) == 0


def test_if_branch_aliased_model_mutation_yields_unknown():
    code = """
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
def fit(train_x, train_y, seed):
    model = LinearDiscriminantAnalysis(solver='lsqr')
    alias = model
    if seed > 0:
        alias.set_params(solver="svd")
    model.fit(train_x, train_y)
    return model
def predict(model, eval_x):
    return list(model.transform(eval_x))
"""
    res = check_preflight_compatibility(code, train_metadata={"input_dim": 10})
    assert res["status"] == "unknown"
    assert any(d["code"] == WARN_DYNAMIC_CONSTRUCT for d in res["diagnostics"])
    assert not any(d["code"] == ERR_LDA_LSQR_TRANSFORM for d in res["diagnostics"])


@pytest.mark.asyncio
async def test_legacy_snapshot_v2_explore_mode_invalid_code_rejected():
    """In classification_split explore mode, a round with stale 'unknown' status but invalid code under current verifier must be rejected."""
    invalid_code = """
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestCentroid
def fit(train_x, train_y, seed):
    svd = TruncatedSVD(n_components=10, algorithm='arpack')
    clf = NearestCentroid()
    clf.fit(svd.fit_transform(train_x), train_y)
    return {"svd": svd, "clf": clf}
def predict(model, eval_x):
    return list(model["clf"].predict(model["svd"].transform(eval_x)))
"""
    spec_dict = {
        "mode": "explore",
        "dataset": {
            "name": "synth_10d",
            "version": "1.0",
            "provenance": "test",
            "train": [{"sample_id": f"tr{i}", "features": [float(i)] * 10, "label": i % 2} for i in range(10)],
            "validation": [
                {"sample_id": f"va{i}", "features": [float(i + 100)] * 10, "label": i % 2} for i in range(6)
            ],
        },
        "report_version_id": "rep_v2_001",
        "gap_id": "gap_v2_001",
        "hypothesis": "test hypothesis",
        "method_description": "test method",
        "manipulated_factor": "SVD projection",
        "control_reference": "baseline",
        "baseline": "nearest_centroid",
        "seeds": [11, 23, 37],
        "max_rounds": 1,
        "runtime_profile": "cpu_ml",
        "candidate_interface": "fit_predict_split",
        "schema_version": "classification_split",
    }
    spec = ExperimentRequest.model_validate(spec_dict)

    legacy_r1 = {
        "round": 1,
        "code": invalid_code,
        "status": "valid",
        "decision": "round_limit",
        "metrics": {"mean": 0.90},
        "preflight_status": "unknown",  # Stale permissive status in legacy snapshot
        "executions": [
            {"seed": 11, "protocol_status": "passed", "accuracy": 0.90},
            {"seed": 23, "protocol_status": "passed", "accuracy": 0.90},
            {"seed": 37, "protocol_status": "passed", "accuracy": 0.90},
        ],
        "protocol_status": "passed",
        "execution_context": {
            "image_id": "sha256:img",
            "code_hash": "dummy",
            "runtime_profile": "cpu_ml",
            "seeds": [11, 23, 37],
        },
    }

    repo = MemoryRepo()
    job = {
        "job_id": "v2_explore_invalid_resume_job",
        "project_id": "p1",
        "status": "in_progress",
        "spec": spec.model_dump(),
        "source": {"gap": None, "source_kind": "gap_backed"},
        "state": {
            "phase": "validation",
            "rounds": [legacy_r1],
            "baseline_evaluation": {
                "execution_context": {
                    "image_id": "sha256:img",
                    "code_hash": "dummy_base",
                    "runtime_profile": "cpu_ml",
                    "seeds": [11, 23, 37],
                },
                "executions": [{"seed": s, "protocol_status": "passed", "accuracy": 0.80} for s in [11, 23, 37]],
                "protocol_status": "passed",
                "metrics": {"mean": 0.80},
                "diagnostics": {
                    "accuracy": {"mean": 0.80},
                    "macro_f1": {"mean": 0.80},
                    "by_group": {},
                },
            },
            "baseline_validation": {"mean": 0.80},
            "best_round": 1,
            "control_info": None,
            "image_id": "sha256:img",
        },
    }
    repo.jobs[job["job_id"]] = job

    generator = AsyncMock()
    runner = make_mock_runner()

    service = ExperimentService(repository=repo, generator=generator, runner=runner)
    result = await service.run_job(job, "worker_1")

    # Round 1 must be rejected from best round
    assert result["stop_reason"] == "no_compatible_measurement"
    assert result["best_round"] is None
    assert result.get("quality_status") != "valid_exploration"
    assert runner.run.call_count == 0

    # Historical evidence is preserved untouched
    assert result["rounds"][0]["metrics"]["mean"] == 0.90
    assert result["rounds"][0]["preflight_status"] == "unknown"

    # Current re-verification is recorded separately
    assert "reverified_preflight" in result
    assert result["reverified_preflight"]["1"]["status"] == "invalid"
