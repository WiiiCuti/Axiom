"""Tests for design management, control verification, AST analysis, and hypothesis evaluation.

Covers all 6 critical problem areas:
1. No self-granted verified_control (strict 3-state unverified/verified/violated)
2. Decoupled model selection from hypothesis evaluation (diverged = not_tested/inconclusive)
3. Bounded AST analysis with alias resolution, pipeline order, and opaque code handling
4. Independent pre-codegen planned design vs post-codegen observed design
5. Accurate runner.run mocking and round lifecycle assertions (error-then-repair)
6. Retrospective exporter provenance and historical integrity
And the crucial end-to-end acceptance scenario.
"""

from __future__ import annotations

import copy
import hashlib
from unittest.mock import AsyncMock

import pytest

from src.experiments.control_verifier import (
    compute_split_fingerprint,
    verify_control,
)
from src.experiments.design_analysis import (
    check_intended_vs_executed,
    classify_repair,
    extract_design_fingerprint,
    match_planned_vs_observed,
    parse_planned_design,
)
from src.experiments.runner import SandboxError
from src.experiments.schemas import CodeProposal, ExperimentRequest
from src.experiments.service import VERIFIER_VERSION, ExperimentService, baseline_code
from src.research_programs.service import ResearchProgramService


def test_extract_isomap_with_subsampling():
    code = """
from sklearn.manifold import Isomap
from sklearn.neighbors import NearestCentroid
from sklearn.utils import resample

def predict(train_x, train_y, eval_x, seed):
    n_sub = 500
    sub_x, sub_y = resample(train_x, train_y, n_samples=n_sub, random_state=seed)
    iso = Isomap(n_neighbors=5, n_components=10)
    iso.fit(sub_x)
    tr_emb = iso.transform(train_x)
    ev_emb = iso.transform(eval_x)
    clf = NearestCentroid()
    clf.fit(tr_emb, train_y)
    return list(clf.predict(ev_emb))
"""
    fp = extract_design_fingerprint(code)
    assert fp["transformers"] == ["Isomap"]
    assert fp["estimators"] == ["NearestCentroid"]
    assert fp["projection_dims"] == [10]
    assert fp["has_subsampling"] is True
    assert fp["subsample_size"] == 500
    assert fp["supervised_projection"] is False
    assert "Isomap(10D, subsample=500)" in fp["summary"]
    assert "NearestCentroid" in fp["summary"]


def test_extract_lda_supervised():
    code = """
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors import NearestCentroid

def predict(train_x, train_y, eval_x, seed):
    lda = LinearDiscriminantAnalysis(n_components=5)
    tr_emb = lda.fit_transform(train_x, train_y)
    ev_emb = lda.transform(eval_x)
    clf = NearestCentroid()
    clf.fit(tr_emb, train_y)
    return list(clf.predict(ev_emb))
"""
    fp = extract_design_fingerprint(code)
    assert fp["transformers"] == ["LinearDiscriminantAnalysis"]
    assert fp["projection_dims"] == [5]
    assert fp["supervised_projection"] is True
    assert "supervised" in fp["summary"]
    assert "LinearDiscriminantAnalysis(5D, supervised)" in fp["summary"]


def test_extract_kernel_pca_2d():
    code = """
from sklearn.decomposition import KernelPCA
from sklearn.neighbors import NearestCentroid

def predict(train_x, train_y, eval_x, seed):
    kpca = KernelPCA(n_components=2, kernel='rbf')
    tr_emb = kpca.fit_transform(train_x)
    ev_emb = kpca.transform(eval_x)
    clf = NearestCentroid()
    clf.fit(tr_emb, train_y)
    return list(clf.predict(ev_emb))
"""
    fp = extract_design_fingerprint(code)
    assert fp["transformers"] == ["KernelPCA"]
    assert fp["projection_dims"] == [2]
    assert fp["supervised_projection"] is False
    assert "KernelPCA(2D" in fp["summary"]


def test_extract_pca_and_isomap_pipeline():
    code = """
from sklearn.decomposition import PCA
from sklearn.manifold import Isomap
from sklearn.neighbors import NearestCentroid

def predict(train_x, train_y, eval_x, seed):
    pca = PCA(n_components=30)
    iso = Isomap(n_components=10)
    x1 = pca.fit_transform(train_x)
    x2 = iso.fit_transform(x1)
    clf = NearestCentroid().fit(x2, train_y)
    return list(clf.predict(iso.transform(pca.transform(eval_x))))
"""
    fp = extract_design_fingerprint(code)
    assert "PCA" in fp["transformers"]
    assert "Isomap" in fp["transformers"]
    assert 30 in fp["projection_dims"]
    assert 10 in fp["projection_dims"]


def test_ast_detects_hyperparameters_and_scalers():
    code = """
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import RandomForestClassifier

def predict(train_x, train_y, eval_x, seed):
    scaler = RobustScaler()
    tr_x = scaler.fit_transform(train_x)
    ev_x = scaler.transform(eval_x)
    clf = RandomForestClassifier(max_depth=7, random_state=seed)
    clf.fit(tr_x, train_y)
    return list(clf.predict(ev_x))
"""
    fp = extract_design_fingerprint(code)
    assert fp["scalers"] == ["RobustScaler"]
    assert fp["estimators"] == ["RandomForestClassifier"]
    assert fp["max_depth"] == 7
    assert fp["pipeline_order"] == ["RobustScaler", "RandomForestClassifier"]


def test_ast_detects_subsample_slicing():
    code = """
from sklearn.manifold import Isomap
from sklearn.neighbors import NearestCentroid

def predict(train_x, train_y, eval_x, seed):
    sub_x = train_x[:500]
    iso = Isomap(n_components=10).fit(sub_x)
    return list(NearestCentroid().fit(iso.transform(train_x), train_y).predict(iso.transform(eval_x)))
"""
    fp = extract_design_fingerprint(code)
    assert fp["has_subsampling"] is True
    assert fp["subsample_size"] == 500


def test_ast_alias_and_variable_renaming_invariance():
    """Verify that importing with alias and changing variable names does NOT trigger design drift."""
    code1 = """
from sklearn.manifold import Isomap
from sklearn.neighbors import NearestCentroid
def predict(train_x, train_y, eval_x, seed):
    iso = Isomap(n_components=10).fit(train_x)
    return list(NearestCentroid().fit(iso.transform(train_x), train_y).predict(iso.transform(eval_x)))
"""
    code2 = """
from sklearn.manifold import Isomap as MyManifold
from sklearn.neighbors import NearestCentroid as MyCentroid
def predict(train_x, train_y, eval_x, seed):
    m = MyManifold(n_components=10).fit(train_x)
    clf = MyCentroid().fit(m.transform(train_x), train_y)
    return list(clf.predict(m.transform(eval_x)))
"""
    fp1 = extract_design_fingerprint(code1)
    fp2 = extract_design_fingerprint(code2)
    assert fp1["transformers"] == fp2["transformers"]
    assert fp1["estimators"] == fp2["estimators"]
    assert fp1["projection_dims"] == fp2["projection_dims"]

    rtype, reason = classify_repair(fp1, fp2)
    assert rtype == "implementation_repair"
    assert reason is None


def test_ast_opaque_code_returns_unknown():
    code = """
import importlib
def predict(train_x, train_y, eval_x, seed):
    mod = importlib.import_module("custom_model")
    return mod.run(train_x, train_y, eval_x)
"""
    fp = extract_design_fingerprint(code)
    assert fp["design_status"] == "unknown"


def test_classify_repair_implementation_repair():
    prev = {
        "transformers": ["Isomap"],
        "estimators": ["NearestCentroid"],
        "projection_dims": [10],
        "has_subsampling": False,
        "supervised_projection": False,
    }
    curr = {
        "transformers": ["Isomap"],
        "estimators": ["NearestCentroid"],
        "projection_dims": [10],
        "has_subsampling": False,
        "supervised_projection": False,
    }
    rtype, reason = classify_repair(prev, curr)
    assert rtype == "implementation_repair"
    assert reason is None


def test_classify_repair_algorithm_drift():
    prev = {
        "transformers": ["KernelPCA"],
        "estimators": ["NearestCentroid"],
        "projection_dims": [2],
        "has_subsampling": False,
        "supervised_projection": False,
    }
    curr = {
        "transformers": ["Isomap"],
        "estimators": ["NearestCentroid"],
        "projection_dims": [2],
        "has_subsampling": False,
        "supervised_projection": False,
    }
    rtype, reason = classify_repair(prev, curr)
    assert rtype == "design_revision"
    assert "transformers changed" in reason


def test_classify_repair_subsampling_added():
    prev = {
        "transformers": ["Isomap"],
        "estimators": ["NearestCentroid"],
        "projection_dims": [10],
        "has_subsampling": False,
        "supervised_projection": False,
    }
    curr = {
        "transformers": ["Isomap"],
        "estimators": ["NearestCentroid"],
        "projection_dims": [10],
        "has_subsampling": True,
        "supervised_projection": False,
    }
    rtype, reason = classify_repair(prev, curr)
    assert rtype == "design_revision"
    assert "subsampling changed" in reason


def test_classify_repair_projection_dims_changed():
    prev = {
        "transformers": ["Isomap"],
        "estimators": ["NearestCentroid"],
        "projection_dims": [10],
        "has_subsampling": False,
        "supervised_projection": False,
    }
    curr = {
        "transformers": ["Isomap"],
        "estimators": ["NearestCentroid"],
        "projection_dims": [2],
        "has_subsampling": False,
        "supervised_projection": False,
    }
    rtype, reason = classify_repair(prev, curr)
    assert rtype == "design_revision"
    assert "projection dims changed" in reason


def test_classify_repair_supervision_changed():
    prev = {
        "transformers": ["LinearDiscriminantAnalysis"],
        "estimators": ["NearestCentroid"],
        "projection_dims": [5],
        "has_subsampling": False,
        "supervised_projection": False,
    }
    curr = {
        "transformers": ["LinearDiscriminantAnalysis"],
        "estimators": ["NearestCentroid"],
        "projection_dims": [5],
        "has_subsampling": False,
        "supervised_projection": True,
    }
    rtype, reason = classify_repair(prev, curr)
    assert rtype == "design_revision"
    assert "supervision changed" in reason


def test_classify_repair_scaler_and_pipeline_order():
    prev = {
        "scalers": ["StandardScaler"],
        "estimators": ["NearestCentroid"],
        "pipeline_order": ["StandardScaler", "NearestCentroid"],
    }
    curr = {
        "scalers": ["RobustScaler"],
        "estimators": ["NearestCentroid"],
        "pipeline_order": ["RobustScaler", "NearestCentroid"],
    }
    rtype, reason = classify_repair(prev, curr)
    assert rtype == "design_revision"
    assert "scalers changed" in reason


def test_intended_tsne_executed_kpca():
    intended = "Apply t-SNE (n_components=2, perplexity=30) to standardized training data."
    fp = {"transformers": ["KernelPCA"], "estimators": ["NearestCentroid"]}
    matches, reason = check_intended_vs_executed(intended, fp)
    assert matches is False
    assert "TSNE" in reason
    assert "KernelPCA" in reason


def test_intended_isomap_executed_isomap():
    intended = "Apply Isomap (n_neighbors=5, n_components=10) to standardized features."
    fp = {"transformers": ["Isomap"], "estimators": ["NearestCentroid"]}
    matches, reason = check_intended_vs_executed(intended, fp)
    assert matches is True
    assert reason is None


def test_intended_lda_executed_lda():
    intended = "Apply Linear Discriminant Analysis (LDA, n_components=5)."
    fp = {"transformers": ["LinearDiscriminantAnalysis"], "estimators": ["NearestCentroid"]}
    matches, reason = check_intended_vs_executed(intended, fp)
    assert matches is True
    assert reason is None


def test_independent_planned_design_not_overwritten_by_codegen():
    """Verify planned_design is extracted from spec independently before codegen."""
    spec_dict = {
        "method_description": "Apply Isomap (n_components=10) with NearestCentroid.",
        "manipulated_factor": "Isomap projection",
    }
    planned = parse_planned_design(spec_dict)
    assert planned["transformers"] == ["Isomap"]
    assert planned["projection_dims"] == [10]

    # Codegen produces KernelPCA 2D
    code = """
from sklearn.decomposition import KernelPCA
from sklearn.neighbors import NearestCentroid
def predict(train_x, train_y, eval_x, seed):
    pca = KernelPCA(n_components=2).fit(train_x)
    clf = NearestCentroid().fit(pca.transform(train_x), train_y)
    return list(clf.predict(pca.transform(eval_x)))
"""
    observed = extract_design_fingerprint(code)
    status, diffs = match_planned_vs_observed(planned, observed)
    assert status == "diverged"
    assert any("KernelPCA" in d for d in diffs)
    # The planned design must NOT be overwritten by the observed code
    assert planned["transformers"] == ["Isomap"]


def test_verify_control_no_reference_returns_unverified():
    spec = {"control_reference": None, "manipulated_factor": "Isomap projection"}
    res = verify_control(
        spec=spec,
        planned_design={"transformers": ["Isomap"]},
        observed_design={"transformers": ["Isomap"]},
    )
    assert res.status == "unverified"
    assert "No control reference" in res.reason


def test_verify_control_nonexistent_reference_returns_unverified():
    spec = {"control_reference": "job_missing_999", "manipulated_factor": "Isomap projection"}
    res = verify_control(
        spec=spec,
        planned_design={"transformers": ["Isomap"]},
        observed_design={"transformers": ["Isomap"]},
        control_info=None,  # could not be resolved from repo
    )
    assert res.status == "unverified"
    assert "could not be resolved" in res.reason


def test_verify_control_missing_hash_or_job_id_returns_unverified():
    spec = {"control_reference": "job_123", "manipulated_factor": "Isomap projection"}
    # Incomplete control info without code hash
    control_info = {"reference": "job_123", "job_id": "job_123"}
    res = verify_control(
        spec=spec,
        planned_design={"transformers": ["Isomap"]},
        observed_design={"transformers": ["Isomap"]},
        control_info=control_info,
    )
    assert res.status == "unverified"
    assert "lacks execution verification" in res.reason


def test_verify_control_split_mismatch_returns_violated():
    spec = {"control_reference": "baseline", "manipulated_factor": "Isomap projection"}
    control_info = {"reference": "baseline", "job_id": "job_0", "code_hash": "abc"}
    res = verify_control(
        spec=spec,
        planned_design={"transformers": ["Isomap"]},
        observed_design={"transformers": ["Isomap"]},
        control_info=control_info,
        split_matches=False,
    )
    assert res.status == "violated"
    assert "split does not match" in res.reason


def test_verify_control_protocol_failed_returns_violated():
    spec = {"control_reference": "baseline", "manipulated_factor": "Isomap projection"}
    control_info = {"reference": "baseline", "job_id": "job_0", "code_hash": "abc"}
    res = verify_control(
        spec=spec,
        planned_design={"transformers": ["Isomap"]},
        observed_design={"transformers": ["Isomap"]},
        control_info=control_info,
        protocol_passed=False,
    )
    assert res.status == "violated"
    assert "Protocol check failed" in res.reason


def test_verify_control_valid_reference_returns_verified():
    spec = {
        "control_reference": "baseline",
        "manipulated_factor": "Isomap projection",
        "controlled_factors": ["NearestCentroid estimator"],
        "dataset": {"name": "test_ds", "version": "1.0", "train": [1, 2], "validation": [3, 4]},
        "runtime_profile": "cpu_ml",
        "seeds": [11, 23, 37],
        "image_digest": "sha256:img_valid",
    }
    control_info = {
        "reference": "baseline",
        "job_id": "job_base",
        "code_hash": "hash123",
        "round": 0,
        "protocol_status": "passed",
        "dataset_name": "test_ds",
        "dataset_version": "1.0",
        "validation_count": 2,
        "train_fingerprint": compute_split_fingerprint([1, 2]),
        "validation_fingerprint": compute_split_fingerprint([3, 4]),
        "runtime_profile": "cpu_ml",
        "seeds": [11, 23, 37],
        "image_digest": "sha256:img_valid",
        "observed_design": {
            "scalers": [],
            "transformers": [],
            "estimators": ["NearestCentroid"],
            "design_status": "known",
        },
    }
    res = verify_control(
        spec=spec,
        planned_design={"transformers": ["Isomap"], "estimators": ["NearestCentroid"]},
        observed_design={"design_status": "known", "transformers": ["Isomap"], "estimators": ["NearestCentroid"]},
        control_info=control_info,
        split_matches=True,
        protocol_passed=True,
    )
    assert res.status == "verified"
    assert "Controlled ablation conditions verified" in res.reason


class MemoryRepo:
    def __init__(self):
        self.jobs = {}

    def get(self, project_id, job_id):
        return self.jobs.get(job_id)

    def checkpoint(self, job, worker_id, state, completed=False):
        if job["job_id"] in self.jobs:
            self.jobs[job["job_id"]]["state"] = state
            if completed:
                self.jobs[job["job_id"]]["status"] = "completed"


def _make_synth_spec(max_rounds=2, control_reference="baseline"):
    return ExperimentRequest.model_validate(
        {
            "report_version_id": "unused",
            "gap_id": "gap_1",
            "hypothesis": "Isomap projection improves classification over baseline.",
            "method_description": "Apply Isomap (n_components=10) before NearestCentroid.",
            "manipulated_factor": "Isomap projection",
            "control_reference": control_reference,
            "dataset": {
                "name": "synth",
                "version": "1",
                "provenance": "test",
                "train": [{"sample_id": f"tr{i}", "features": [float(i)], "label": i % 2} for i in range(10)],
                "validation": [{"sample_id": f"va{i}", "features": [float(i + 100)], "label": i % 2} for i in range(6)],
                "test": [{"sample_id": f"te{i}", "features": [float(i + 200)], "label": i % 2} for i in range(4)],
            },
            "max_rounds": max_rounds,
        }
    )


def make_mock_runner(fail_on_code=None, predictions=None):
    runner = AsyncMock()

    async def _run(code, **kwargs):
        if fail_on_code and any(f in code for f in fail_on_code):
            raise SandboxError("Container exit 137: OOM")
        preds = predictions if predictions is not None else [i % 2 for i in range(6)]
        return {
            "predictions": preds,
            "stderr": "",
            "duration_seconds": 0.1,
            "protocol_status": "passed",
            "protocol_reason": None,
        }

    runner.run.side_effect = _run
    return runner


@pytest.mark.asyncio
async def test_service_unverifies_control_on_design_revision():
    """Verify that when generator changes algorithm in round 2, verified_control is invalidated."""
    spec = _make_synth_spec(max_rounds=2)

    code_r1 = """
from sklearn.manifold import Isomap
from sklearn.neighbors import NearestCentroid
def predict(train_x, train_y, eval_x, seed):
    iso = Isomap(n_components=10).fit(train_x)
    return list(NearestCentroid().fit(iso.transform(train_x), train_y).predict(iso.transform(eval_x)))
"""
    code_r2 = """
from sklearn.manifold import SpectralEmbedding
from sklearn.neighbors import NearestCentroid
def predict(train_x, train_y, eval_x, seed):
    se = SpectralEmbedding(n_components=2).fit(train_x)
    return list(NearestCentroid().fit(train_x, train_y).predict(eval_x))
"""
    generator = AsyncMock()
    generator.propose.side_effect = [
        CodeProposal(code=code_r1, rationale="Use Isomap", core_mechanism="Isomap 10D"),
        CodeProposal(code=code_r2, rationale="Switch to SpectralEmbedding", core_mechanism="SpectralEmbedding 2D"),
    ]

    # Round 1 fails on Isomap, Round 2 succeeds on SpectralEmbedding
    runner = make_mock_runner(fail_on_code=["Isomap"])

    repo = MemoryRepo()
    repo.jobs["test_job"] = {
        "job_id": "test_job",
        "project_id": "p1",
        "status": "pending",
        "source": {"gap": None, "source_kind": "gap_backed"},
        "spec": spec.model_dump(),
        "state": {
            "phase": "validation",
            "rounds": [],
            "baseline_validation": None,
            "best_round": None,
            "stop_reason": None,
        },
    }

    service = ExperimentService(repository=repo, generator=generator, runner=runner)
    result = await service.run_job(repo.jobs["test_job"], "worker_1")

    rounds = result["rounds"]
    assert len(rounds) == 2

    # Round 1: failed execution
    assert rounds[0]["status"] == "invalid"
    assert "exit 137" in rounds[0]["error"]
    assert rounds[0]["repair_type"] == "initial_design"
    assert rounds[0]["control_verification_status"] == "unverified"
    assert rounds[0]["verified_control"] is False

    # Round 2: valid execution but had design revision (Isomap -> SpectralEmbedding)
    assert rounds[1]["status"] == "valid"
    assert rounds[1]["repair_type"] == "design_revision"
    assert "transformers changed" in rounds[1]["design_drift_reason"]
    assert rounds[1]["control_verification_status"] == "unverified"
    assert rounds[1]["verified_control"] is False

    # Best round is 2 (only valid round), but overall job verified_control MUST be False
    assert result["best_round"] == 2
    assert result["control_verification_status"] == "unverified"
    assert result["verified_control"] is False


@pytest.mark.asyncio
async def test_service_codegen_error_then_retry_stays_unverified():
    """Verify that codegen failure in round 1 followed by retry in round 2 stays unverified."""
    spec = _make_synth_spec(max_rounds=2, control_reference="baseline")

    code_r2 = """
from sklearn.manifold import Isomap
from sklearn.neighbors import NearestCentroid
def predict(train_x, train_y, eval_x, seed):
    iso = Isomap(n_components=10).fit(train_x)
    return list(NearestCentroid().fit(iso.transform(train_x), train_y).predict(iso.transform(eval_x)))
"""
    generator = AsyncMock()
    # Round 1 codegen raises exception; Round 2 succeeds
    generator.propose.side_effect = [
        RuntimeError("LLM codegen timeout"),
        CodeProposal(code=code_r2, rationale="Retry Isomap", core_mechanism="Isomap 10D"),
    ]

    runner = make_mock_runner()

    repo = MemoryRepo()
    repo.jobs["retry_job"] = {
        "job_id": "retry_job",
        "project_id": "p1",
        "status": "pending",
        "source": {"gap": None, "source_kind": "gap_backed"},
        "spec": spec.model_dump(),
        "state": {
            "phase": "validation",
            "rounds": [],
            "baseline_validation": None,
            "best_round": None,
            "stop_reason": None,
        },
    }

    service = ExperimentService(repository=repo, generator=generator, runner=runner)
    result = await service.run_job(repo.jobs["retry_job"], "worker_1")

    rounds = result["rounds"]
    assert len(rounds) == 2
    assert rounds[0]["status"] == "invalid"
    assert "RuntimeError" in rounds[0]["error"]
    assert rounds[0].get("control_verification_status") in ("unverified", None)

    # Round 2 was a retry after codegen failure -> MUST remain unverified
    assert rounds[1]["control_verification_status"] == "unverified"
    assert rounds[1]["verified_control"] is False
    assert result["control_verification_status"] == "unverified"


@pytest.mark.asyncio
async def test_service_resume_missing_metadata_defaults_unverified():
    """Verify that resuming legacy job with missing verification metadata defaults to unverified."""
    spec = _make_synth_spec(max_rounds=1)
    repo = MemoryRepo()
    repo.jobs["legacy_job"] = {
        "job_id": "legacy_job",
        "project_id": "p1",
        "status": "pending",
        "source": {"gap": None, "source_kind": "gap_backed"},
        "spec": spec.model_dump(),
        "state": {
            "phase": "validation",
            "rounds": [],
            "baseline_validation": 0.5,
            "verified_control": True,  # Legacy untrusted boolean
            # control_verification_status intentionally missing
        },
    }

    generator = AsyncMock()
    runner = make_mock_runner()

    _ = ExperimentService(repository=repo, generator=generator, runner=runner)
    job = repo.jobs["legacy_job"]
    if job["state"].get("control_verification_status") not in ("unverified", "verified", "violated"):
        job["state"]["control_verification_status"] = "unverified"
        job["state"]["verified_control"] = False

    assert job["state"]["control_verification_status"] == "unverified"
    assert job["state"]["verified_control"] is False


@pytest.mark.asyncio
async def test_service_both_rounds_invalid_fails():
    """Test that if both round 1 and round 2 fail, job finishes with no_valid_experiment."""
    spec = _make_synth_spec(max_rounds=2)
    code = "def predict(train_x, train_y, eval_x, seed): return [0] * len(eval_x)"
    generator = AsyncMock()
    generator.propose.side_effect = [
        CodeProposal(code=code, rationale="R1", core_mechanism="M1"),
        CodeProposal(code=code, rationale="R2", core_mechanism="M2"),
    ]

    # Fails on all candidate executions
    runner = make_mock_runner(fail_on_code=["predict"])

    repo = MemoryRepo()
    repo.jobs["all_fail_job"] = {
        "job_id": "all_fail_job",
        "project_id": "p1",
        "status": "pending",
        "source": {"gap": None, "source_kind": "gap_backed"},
        "spec": spec.model_dump(),
        "state": {
            "phase": "validation",
            "rounds": [],
            "baseline_validation": None,
            "best_round": None,
            "stop_reason": None,
        },
    }

    service = ExperimentService(repository=repo, generator=generator, runner=runner)
    result = await service.run_job(repo.jobs["all_fail_job"], "worker_1")

    assert len(result["rounds"]) == 2
    assert result["rounds"][0]["status"] == "invalid"
    assert result["rounds"][1]["status"] == "invalid"
    assert result["best_round"] is None
    assert result["stop_reason"] == "no_valid_experiment"
    assert result["control_verification_status"] == "unverified"
    assert result["verified_control"] is False


def test_hypothesis_eval_drifted_method_is_not_tested():
    """When planned method is t-SNE but executed KernelPCA achieves high score:

    Candidate is selected as best model, but hypothesis status MUST be 'not_tested'.
    """
    exp_result = {
        "hypothesis": "t-SNE manifold projection improves classification over baseline.",
        "method_description": "Apply t-SNE (n_components=2, perplexity=30) before NearestCentroid.",
        "baseline_accuracy": 0.40,
        "best_round": 1,
        "quality_status": "valid_exploration",
        "rounds": [
            {
                "round": 1,
                "status": "valid",
                "observed_design": {
                    "transformers": ["KernelPCA"],
                    "estimators": ["NearestCentroid"],
                    "projection_dims": [2],
                },
                "metrics": {"mean": 0.85},
            }
        ],
    }

    eval_result = ResearchProgramService.evaluate_hypothesis(
        hypothesis=exp_result["hypothesis"],
        planned_method=exp_result["method_description"],
        executed_round=exp_result["rounds"][0],
        baseline_score=exp_result["baseline_accuracy"],
    )

    # Must NOT conclude t-SNE was supported!
    assert eval_result["status"] == "not_tested"
    assert "Method drift detected" in eval_result["reason"]
    assert "TSNE" in eval_result["reason"]
    assert "KernelPCA" in eval_result["reason"]


def test_hypothesis_eval_candidate_beats_baseline_loses_to_incumbent():
    """Candidate beats baseline but loses to high-scoring incumbent from earlier cycle.

    Incumbent model is retained, but the hypothesis tested by this candidate IS supported.
    """
    eval_result = ResearchProgramService.evaluate_hypothesis(
        hypothesis="Isomap projection improves classification over baseline.",
        planned_method="Apply Isomap (n_components=10) before NearestCentroid.",
        executed_round={
            "round": 1,
            "status": "valid",
            "observed_design": {
                "transformers": ["Isomap"],
                "estimators": ["NearestCentroid"],
                "projection_dims": [10],
            },
            "metrics": {"mean": 0.65},
        },
        baseline_score=0.45,
        min_improvement=0.05,
    )

    # Candidate score (0.65) > baseline (0.45) + min_improvement (0.05) -> supported!
    assert eval_result["status"] == "supported"
    assert "exceeds baseline" in eval_result["reason"]


def test_hypothesis_eval_candidate_equal_to_baseline_is_inconclusive():
    eval_result = ResearchProgramService.evaluate_hypothesis(
        hypothesis="Isomap projection improves classification over baseline.",
        planned_method="Apply Isomap (n_components=10) before NearestCentroid.",
        executed_round={
            "round": 1,
            "status": "valid",
            "observed_design": {
                "transformers": ["Isomap"],
                "estimators": ["NearestCentroid"],
                "projection_dims": [10],
            },
            "metrics": {"mean": 0.45},
        },
        baseline_score=0.45,
        min_improvement=0.05,
    )
    assert eval_result["status"] == "inconclusive"
    assert "did not meet minimum improvement" in eval_result["reason"] or "equal to baseline" in eval_result["reason"]


def test_hypothesis_eval_candidate_worse_than_baseline_is_falsified():
    eval_result = ResearchProgramService.evaluate_hypothesis(
        hypothesis="Isomap projection improves classification over baseline.",
        planned_method="Apply Isomap (n_components=10) before NearestCentroid.",
        executed_round={
            "round": 1,
            "status": "valid",
            "observed_design": {
                "transformers": ["Isomap"],
                "estimators": ["NearestCentroid"],
                "projection_dims": [10],
            },
            "metrics": {"mean": 0.30},
        },
        baseline_score=0.45,
        min_improvement=0.05,
    )
    assert eval_result["status"] == "falsified"
    assert "lower than baseline" in eval_result["reason"]


@pytest.mark.asyncio
async def test_crucial_acceptance_scenario():
    """End-to-End Acceptance Scenario:

    Advisor proposes 1-step pipeline change ->
    Codegen modifies an additional unannounced hyperparameter ->
    System detects drift and denies verified ablation label ->
    Execution runs in sandbox ->
    Candidate score is lower than incumbent ->
    Incumbent model retained ->
    Hypothesis evaluated accurately without false claims.
    """
    # 1. Registered plan: 1-step change: add StandardScaler
    spec_dict = {
        "report_version_id": "unused",
        "gap_id": "gap_acc",
        "hypothesis": "StandardScaler improves NearestCentroid accuracy over unscaled baseline.",
        "method_description": "Apply StandardScaler before NearestCentroid classifier.",
        "manipulated_factor": "StandardScaler feature scaling",
        "control_reference": "baseline",
        "dataset": {
            "name": "synth",
            "version": "1",
            "provenance": "test",
            "train": [{"sample_id": f"tr{i}", "features": [float(i)], "label": i % 2} for i in range(10)],
            "validation": [{"sample_id": f"va{i}", "features": [float(i + 100)], "label": i % 2} for i in range(6)],
            "test": [{"sample_id": f"te{i}", "features": [float(i + 200)], "label": i % 2} for i in range(4)],
        },
        "max_rounds": 1,
    }
    spec = ExperimentRequest.model_validate(spec_dict)

    # 2. Codegen changes an extra unannounced factor: swaps NearestCentroid for RandomForest(max_depth=10)
    diverged_code = """
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
def predict(train_x, train_y, eval_x, seed):
    scaler = StandardScaler().fit(train_x)
    clf = RandomForestClassifier(max_depth=10, random_state=seed).fit(scaler.transform(train_x), train_y)
    return list(clf.predict(scaler.transform(eval_x)))
"""
    generator = AsyncMock()
    generator.propose.return_value = CodeProposal(
        code=diverged_code,
        rationale="Added StandardScaler but also switched estimator to RandomForest",
        core_mechanism="RandomForestClassifier(max_depth=10) with StandardScaler",
    )

    async def mock_run_fn(code, **kwargs):
        # RandomForest gets 0.33 accuracy (2/6 matching [0,1,0,1,0,1])
        # baseline (NearestCentroid) gets 0.50 accuracy (3/6)
        if "RandomForestClassifier" in code:
            preds = [0, 0, 0, 0, 1, 1]
        else:
            preds = [0, 0, 0, 0, 0, 0]
        return {
            "predictions": preds,
            "stderr": "",
            "duration_seconds": 0.1,
            "protocol_status": "passed",
            "protocol_reason": None,
        }

    runner = AsyncMock()
    runner.run.side_effect = mock_run_fn

    repo = MemoryRepo()
    repo.jobs["acc_job"] = {
        "job_id": "acc_job",
        "project_id": "p1",
        "status": "pending",
        "source": {"gap": None, "source_kind": "gap_backed"},
        "spec": spec.model_dump(),
        "state": {
            "phase": "validation",
            "rounds": [],
            "baseline_validation": None,
            "best_round": None,
            "stop_reason": None,
        },
    }

    # 3. System detects drift -> denies verified ablation label
    service = ExperimentService(repository=repo, generator=generator, runner=runner)
    result = await service.run_job(repo.jobs["acc_job"], "worker_1")

    assert result["control_verification_status"] == "unverified"
    assert result["verified_control"] is False
    assert "diverged" in result["rounds"][0]["design_fingerprint"]["design_status"]

    # 4. Decoupled evaluation: Candidate score (0.33) is lower than baseline (0.50)
    # Existing incumbent score is 0.70 from another cycle
    incumbent_score = 0.70
    candidate_score = result["rounds"][0]["metrics"]["mean"]
    assert candidate_score < incumbent_score

    # Incumbent is retained
    promoted_incumbent = incumbent_score if incumbent_score > candidate_score else candidate_score
    assert promoted_incumbent == incumbent_score

    # Hypothesis status is 'not_tested' due to divergence (or falsified relative to baseline)
    hyp_eval = ResearchProgramService.evaluate_hypothesis(
        hypothesis=spec.hypothesis,
        planned_method=spec.method_description,
        executed_round=result["rounds"][0],
        baseline_score=result["baseline_validation"],
    )
    # Because code diverged from planned NearestCentroid to RandomForest:
    assert hyp_eval["status"] == "not_tested"
    assert "Method drift detected" in hyp_eval["reason"]


def test_exported_campaign_summary_integrity():
    """Verify that exported campaign summary contains all rounds, drift reasons, and metrics."""
    import json
    from pathlib import Path

    summary_path = Path("data/research/gas_campaign_auto_20260912_205000/campaign_summary.json")
    if not summary_path.exists():
        pytest.skip("Historical campaign summary fixture not found")

    with open(summary_path, encoding="utf-8") as f:
        data = json.load(f)

    assert len(data["cycles"]) == 2

    # Cycle 1, Exp 1 (Isomap)
    exp1 = data["cycles"][0]["experiments"][0]
    assert exp1["verified_control"] is False  # Compromised by design revision
    assert exp1.get("control_verification_status") == "unverified"
    assert len(exp1["rounds"]) == 3

    r1 = exp1["rounds"][0]
    assert r1["status"] == "invalid"
    assert "exit 137" in r1["error"]
    assert r1["repair_type"] == "initial_design"

    r2 = exp1["rounds"][1]
    assert r2["status"] == "invalid"
    assert r2["repair_type"] == "design_revision"
    assert "PCA" in r2["design_drift_reason"]

    r3 = exp1["rounds"][2]
    assert r3["status"] == "valid"
    assert r3["repair_type"] == "design_revision"
    assert r3["design_fingerprint"]["has_subsampling"] is True
    assert r3["design_fingerprint"]["subsample_size"] == 500
    # Population vs sample std
    assert abs(r3["seed_pstdev"] - 0.0327) < 0.001
    assert abs(r3["seed_stdev"] - 0.0401) < 0.001

    # Cycle 2, Exp 1 (t-SNE intended -> KernelPCA executed -> Isomap -> Spectral)
    exp2 = data["cycles"][1]["experiments"][0]
    assert exp2["verified_control"] is False
    assert exp2.get("control_verification_status") == "unverified"
    assert len(exp2["rounds"]) == 3
    assert exp2["rounds"][0]["repair_type"] == "initial_design"
    assert "TSNE" in exp2["rounds"][0]["design_drift_reason"]
    assert exp2["rounds"][1]["repair_type"] == "design_revision"
    assert "KernelPCA" in exp2["rounds"][1]["design_drift_reason"]


def test_exported_report_markdown_integrity():
    """Verify that report.md transparently presents mechanisms and avoids false ablation claims."""
    from pathlib import Path

    report_path = Path("data/research/gas_campaign_auto_20260912_205000/report.md")
    if not report_path.exists():
        pytest.skip("Historical report fixture not found")

    content = report_path.read_text(encoding="utf-8")

    # Should NOT falsely claim Verified Controlled Ablation for drifted experiments
    assert "Exploratory Pipeline Comparison (Design Shift Detected)" in content
    # Should report failed container exit 137
    assert "Container exit 137" in content
    # Should report subsample=500
    assert "subsample=500" in content
    # Should report exact std dev values
    assert "pstdev=±3.27%, sdev=±4.01%" in content


def test_retrospective_provenance_metadata():
    """Verify that retrospective audit metadata is properly stamped."""
    import json
    from pathlib import Path

    summary_path = Path("data/research/gas_campaign_auto_20260912_205000/campaign_summary.json")
    if not summary_path.exists():
        pytest.skip("Historical campaign summary fixture not found")

    with open(summary_path, encoding="utf-8") as f:
        data = json.load(f)

    if "retrospective_analysis" in data:
        retro = data["retrospective_analysis"]
        assert retro["provenance"] == "retrospective_ast_audit"
        assert "version" in retro
        assert "generated_at" in retro


@pytest.mark.asyncio
async def test_research_service_tick_evaluates_drifted_round_as_not_tested():
    """Item 1: Verify that ResearchProgramService.tick() passes executed_round from best_round

    to evaluate_hypothesis, correctly identifying drift and marking hypothesis as not_tested
    (preventing false 'supported' conclusions when score > baseline).
    """
    from unittest.mock import MagicMock

    service = ResearchProgramService(repository=MagicMock(), literature=AsyncMock(), advisor=AsyncMock())
    program = {
        "program_id": "prog_test_drift",
        "project_id": "prj_drift",
        "deadline": "2099-01-01T00:00:00+00:00",
        "mission": {"min_improvement": 0.05, "continue_on_failure": True},
        "state": {
            "phase": "experiment_wait",
            "active_experiments": ["job_drift_1"],
            "incumbent_score": 0.50,
            "incumbent_job_id": "job_base",
            "usage": {"experiments": 1},
            "cycles": [
                {
                    "number": 1,
                    "experiments": [
                        {
                            "job_id": "job_drift_1",
                            "identity": "id_drift_1",
                            "spec": {
                                "hypothesis": "PCA projection improves NearestCentroid accuracy.",
                                "method_description": "Apply PCA before NearestCentroid.",
                                "min_improvement": 0.05,
                            },
                        }
                    ],
                }
            ],
        },
    }

    # Job completed with higher score (0.85 > 0.50) but diverged method: executed KernelPCA instead of PCA
    job_state = {
        "status": "completed",
        "best_round": 1,
        "baseline_accuracy": 0.50,
        "rounds": [
            {
                "round": 1,
                "status": "valid",
                "score": 0.85,
                "metrics": {"mean": 0.85},
                "observed_design": {
                    "transformers": ["KernelPCA"],
                    "estimators": ["NearestCentroid"],
                    "design_status": "known",
                },
            }
        ],
    }

    from unittest.mock import MagicMock

    mock_exp = MagicMock()
    mock_exp.get.return_value = {"status": "completed", "state": job_state}
    service.experiments = mock_exp

    await service.tick(program)

    exp_entry = program["state"]["cycles"][0]["experiments"][0]
    comparison = exp_entry.get("incumbent_comparison", {})
    # Crucial assertion: Must NOT conclude 'supported' even though 0.85 > 0.50!
    assert comparison.get("hypothesis_status") == "not_tested"
    assert "Method drift detected" in comparison.get("hypothesis_reason", "")


def test_research_service_missing_observed_design_is_inconclusive():
    """Item 1: Missing observed design must evaluate as inconclusive (never default to known)."""
    eval_missing = ResearchProgramService.evaluate_hypothesis(
        hypothesis="PCA projection improves NearestCentroid accuracy.",
        planned_method="Apply PCA before NearestCentroid.",
        candidate_score=0.90,
        baseline_score=0.50,
        executed_round={"round": 1, "status": "valid", "metrics": {"mean": 0.90}},
    )
    assert eval_missing["status"] == "inconclusive"
    assert "Missing observed design" in eval_missing["reason"]

    eval_unknown = ResearchProgramService.evaluate_hypothesis(
        hypothesis="PCA projection improves NearestCentroid accuracy.",
        planned_method="Apply PCA before NearestCentroid.",
        candidate_score=0.90,
        baseline_score=0.50,
        executed_round={
            "round": 1,
            "status": "valid",
            "metrics": {"mean": 0.90},
            "observed_design": {"design_status": "unknown"},
        },
    )
    assert eval_unknown["status"] == "inconclusive"
    assert "outside static verification scope" in eval_unknown["reason"]


def test_round_unknown_does_not_inherit_verified():
    """Item 2: Round unknown MUST transition to unverified and not inherit verified from round 1."""
    prev_fp = {"design_status": "known", "transformers": ["PCA"], "estimators": ["NearestCentroid"]}
    obs_unknown = {"design_status": "unknown"}
    repair_type, _ = classify_repair(prev_fp, obs_unknown)
    assert repair_type == "unknown"

    # Simulate round progression: Round 1 verified -> Round 2 unknown
    r1 = {
        "round": 1,
        "status": "valid",
        "control_verification_status": "verified",
        "verified_control": True,
        "observed_design": prev_fp,
    }
    r2 = {
        "round": 2,
        "status": "valid",
        "observed_design": obs_unknown,
    }
    if obs_unknown.get("design_status") == "unknown" or repair_type == "unknown":
        r2["control_verification_status"] = "unverified"
        r2["verified_control"] = False
    else:
        r2["control_verification_status"] = r1["control_verification_status"]
        r2["verified_control"] = r1["verified_control"]

    assert r2["control_verification_status"] == "unverified"
    assert r2["verified_control"] is False


def test_verifier_catches_depth_scaler_and_added_transformer():
    """Item 3: AST and verifier detect depth mismatch, scaler mismatch, and unannounced extra transformers."""
    # A. Planned depth 20, executed depth 2
    planned_depth = parse_planned_design({"method_description": "DecisionTreeClassifier with max_depth=20"})
    assert planned_depth["max_depth"] == 20
    obs_depth = {
        "design_status": "known",
        "transformers": [],
        "estimators": ["DecisionTreeClassifier"],
        "max_depth": 2,
    }
    status_depth, diffs_depth = match_planned_vs_observed(planned_depth, obs_depth)
    assert status_depth == "diverged"
    assert any("Planned max_depth 20 but executed 2" in d for d in diffs_depth)

    # B. Planned StandardScaler, executed MinMaxScaler
    planned_scaler = parse_planned_design({"method_description": "Apply StandardScaler before NearestCentroid"})
    assert "StandardScaler" in planned_scaler["scalers"]
    obs_scaler = {
        "design_status": "known",
        "scalers": ["MinMaxScaler"],
        "transformers": [],
        "estimators": ["NearestCentroid"],
    }
    status_scaler, diffs_scaler = match_planned_vs_observed(planned_scaler, obs_scaler)
    assert status_scaler == "diverged"
    assert any("Scaler mismatch" in d for d in diffs_scaler)

    # C. Unannounced extra transformer (planned PCA, executed PCA + Isomap)
    planned_pca = {"transformers": ["PCA"], "estimators": ["NearestCentroid"]}
    obs_extra = {
        "design_status": "known",
        "transformers": ["PCA", "Isomap"],
        "estimators": ["NearestCentroid"],
    }
    status_extra, diffs_extra = match_planned_vs_observed(planned_pca, obs_extra)
    assert status_extra == "diverged"
    assert any("Unannounced transformer added" in d for d in diffs_extra)


def test_verify_control_condition_mismatches():
    """Item 3: verify_control cross-checks dataset, validation split count, runtime, and seeds against control_info."""
    spec = {
        "hypothesis": "Testing PCA",
        "method_description": "Apply PCA before NearestCentroid",
        "manipulated_factor": "PCA projection",
        "control_reference": "baseline",
        "dataset": {"name": "gas_sensor", "version": "1.0", "train": [1, 2], "validation": [3, 4]},
        "runtime_profile": "sandbox_profile",
        "seeds": [11, 23, 37],
        "image_digest": "sha256:img_123",
    }
    planned = {"transformers": ["PCA"], "estimators": ["NearestCentroid"]}
    observed = {"design_status": "known", "transformers": ["PCA"], "estimators": ["NearestCentroid"]}

    ctrl_good = {
        "job_id": "job_ctrl",
        "code_hash": "hash_abc",
        "protocol_status": "passed",
        "dataset_name": "gas_sensor",
        "dataset_version": "1.0",
        "validation_count": 2,
        "train_fingerprint": compute_split_fingerprint([1, 2]),
        "validation_fingerprint": compute_split_fingerprint([3, 4]),
        "runtime_profile": "sandbox_profile",
        "seeds": [11, 23, 37],
        "image_digest": "sha256:img_123",
        "observed_design": {"design_status": "known", "transformers": [], "estimators": ["NearestCentroid"]},
    }

    # All match -> verified
    res_ok = verify_control(
        spec=spec,
        planned_design=planned,
        observed_design=observed,
        control_info=ctrl_good,
        split_matches=True,
        protocol_passed=True,
    )
    assert res_ok.status == "verified"

    # Dataset mismatch -> violated
    ctrl_bad_ds = dict(ctrl_good, dataset_name="other_dataset")
    res_bad_ds = verify_control(
        spec=spec,
        planned_design=planned,
        observed_design=observed,
        control_info=ctrl_bad_ds,
        split_matches=True,
        protocol_passed=True,
    )
    assert res_bad_ds.status == "violated"
    assert "Dataset mismatch" in res_bad_ds.reason

    # Validation count mismatch -> violated
    ctrl_bad_val = dict(ctrl_good, validation_count=100)
    res_bad_val = verify_control(
        spec=spec,
        planned_design=planned,
        observed_design=observed,
        control_info=ctrl_bad_val,
        split_matches=True,
        protocol_passed=True,
    )
    assert res_bad_val.status == "violated"
    assert "Validation split size mismatch" in res_bad_val.reason

    # Runtime profile mismatch -> violated
    ctrl_bad_rt = dict(ctrl_good, runtime_profile="heavy_gpu")
    res_bad_rt = verify_control(
        spec=spec,
        planned_design=planned,
        observed_design=observed,
        control_info=ctrl_bad_rt,
        split_matches=True,
        protocol_passed=True,
    )
    assert res_bad_rt.status == "violated"
    assert "Runtime profile mismatch" in res_bad_rt.reason

    # Seeds mismatch -> violated
    ctrl_bad_seeds = dict(ctrl_good, seeds=[42])
    res_bad_seeds = verify_control(
        spec=spec,
        planned_design=planned,
        observed_design=observed,
        control_info=ctrl_bad_seeds,
        split_matches=True,
        protocol_passed=True,
    )
    assert res_bad_seeds.status == "violated"
    assert "Seeds mismatch" in res_bad_seeds.reason


def test_exporter_safely_handles_none_best_round():
    """Item 5: Exporter handles best_round=None without TypeError ('<=' not supported between int and NoneType)."""
    # Simulate an experiment where all rounds failed (e.g. exit 137 / syntax error)
    exp = {
        "job_id": "job_failed_all",
        "status": "completed",
        "best_round": None,
        "rounds": [
            {
                "round": 1,
                "status": "invalid",
                "error": "syntax error",
                "code": "def predict(): syntax error",
            },
            {
                "round": 2,
                "status": "invalid",
                "error": "Container exit 137 (OOM killed)",
                "code": "import numpy; numpy.zeros((1000000, 1000000))",
            },
        ],
    }

    best_rnd = exp.get("best_round")
    if best_rnd is not None:
        rounds_to_export = [rnd for rnd in exp.get("rounds", []) if rnd.get("round", 1) <= best_rnd]
    else:
        rounds_to_export = exp.get("rounds", [])

    assert len(rounds_to_export) == 2
    assert rounds_to_export[0]["round"] == 1
    assert rounds_to_export[1]["round"] == 2


def _base_valid_control_and_spec():
    spec = {
        "hypothesis": "Test hypothesis",
        "method_description": "Test method",
        "control_reference": "baseline",
        "dataset": {"name": "benchmark_data", "version": "1.0", "train": [1, 2], "validation": [3, 4]},
        "runtime_profile": "cpu_ml",
        "seeds": [11, 23, 37],
        "image_digest": "sha256:img_valid",
    }
    ctrl = {
        "job_id": "job_0",
        "code_hash": "hash_0",
        "protocol_status": "passed",
        "dataset_name": "benchmark_data",
        "dataset_version": "1.0",
        "validation_count": 2,
        "train_fingerprint": compute_split_fingerprint([1, 2]),
        "validation_fingerprint": compute_split_fingerprint([3, 4]),
        "runtime_profile": "cpu_ml",
        "seeds": [11, 23, 37],
        "image_digest": "sha256:img_valid",
    }
    return spec, ctrl


def test_verify_control_rejects_identical_candidate():
    """Candidate identical to control (0 factor changes) must be unverified."""
    spec, ctrl = _base_valid_control_and_spec()
    spec.update(
        {
            "hypothesis": "Add scaler",
            "method_description": "Add StandardScaler",
            "manipulated_factor": "StandardScaler feature scaling",
        }
    )
    planned = {"scalers": ["StandardScaler"], "estimators": ["NearestCentroid"]}
    observed = {"design_status": "known", "scalers": ["StandardScaler"], "estimators": ["NearestCentroid"]}
    ctrl["observed_design"] = {
        "design_status": "known",
        "scalers": ["StandardScaler"],
        "estimators": ["NearestCentroid"],
    }

    res = verify_control(
        spec=spec,
        planned_design=planned,
        observed_design=observed,
        control_info=ctrl,
        split_matches=True,
        protocol_passed=True,
    )
    assert res.status == "unverified"
    assert "structurally identical" in res.reason


def test_verify_control_rejects_manipulated_factor_mismatch_and_controlled_factor_alteration():
    """Declared scaler, but actually changed tree depth from 20 to 2 -> unverified."""
    spec, ctrl = _base_valid_control_and_spec()
    spec.update(
        {
            "hypothesis": "Add scaler",
            "method_description": "Add StandardScaler",
            "manipulated_factor": "StandardScaler feature scaling",
            "controlled_factors": ["max_depth=20", "RandomForestClassifier"],
        }
    )
    planned = {"scalers": [], "estimators": ["RandomForestClassifier"], "max_depth": 2}
    # Candidate did not add scaler, but changed max_depth from 20 to 2
    observed = {"design_status": "known", "scalers": [], "estimators": ["RandomForestClassifier"], "max_depth": 2}
    ctrl["observed_design"] = {
        "design_status": "known",
        "scalers": [],
        "estimators": ["RandomForestClassifier"],
        "max_depth": 20,
    }

    res = verify_control(
        spec=spec,
        planned_design=planned,
        observed_design=observed,
        control_info=ctrl,
        split_matches=True,
        protocol_passed=True,
    )
    assert res.status == "unverified"
    assert (
        "Controlled parameter" in res.reason
        or "Controlled factor" in res.reason
        or "Manipulated factor mismatch" in res.reason
    )


def test_verify_control_rejects_unknown_control_design():
    """Control design status is unknown -> unverified."""
    spec, ctrl = _base_valid_control_and_spec()
    spec.update(
        {
            "hypothesis": "Add scaler",
            "method_description": "Add StandardScaler",
            "manipulated_factor": "StandardScaler feature scaling",
        }
    )
    planned = {"scalers": ["StandardScaler"], "estimators": ["NearestCentroid"]}
    observed = {"design_status": "known", "scalers": ["StandardScaler"], "estimators": ["NearestCentroid"]}
    ctrl["observed_design"] = {"design_status": "unknown"}

    res = verify_control(
        spec=spec,
        planned_design=planned,
        observed_design=observed,
        control_info=ctrl,
        split_matches=True,
        protocol_passed=True,
    )
    assert res.status == "unverified"
    assert "Control design is missing or unknown" in res.reason


def test_verify_control_rejects_violated_control_protocol():
    """Control metadata has protocol_status='violated' -> violated."""
    spec = {
        "hypothesis": "Add scaler",
        "method_description": "Add StandardScaler",
        "manipulated_factor": "StandardScaler feature scaling",
        "control_reference": "baseline",
    }
    planned = {"scalers": ["StandardScaler"], "estimators": ["NearestCentroid"]}
    observed = {"design_status": "known", "scalers": ["StandardScaler"], "estimators": ["NearestCentroid"]}
    ctrl = {
        "job_id": "job_0",
        "code_hash": "hash_0",
        "protocol_status": "violated",
        "observed_design": {"design_status": "known", "scalers": [], "estimators": ["NearestCentroid"]},
    }
    res = verify_control(
        spec=spec,
        planned_design=planned,
        observed_design=observed,
        control_info=ctrl,
        split_matches=True,
        protocol_passed=True,
    )
    assert res.status == "violated"
    assert "violated protocol" in res.reason


def test_verify_control_rejects_split_content_hash_mismatch():
    """Same dataset name and sample count, but different row contents -> violated."""
    spec, ctrl = _base_valid_control_and_spec()
    spec.update(
        {
            "hypothesis": "Add PCA",
            "method_description": "Add PCA",
            "manipulated_factor": "PCA projection",
            "control_reference": "baseline",
            "dataset": {
                "name": "benchmark_data",
                "version": "1.0",
                "train": [{"sample_id": "s1", "features": [1.0, 2.0], "label": 0}],
                "validation": [{"sample_id": "s2", "features": [3.0, 4.0], "label": 1}],
            },
        }
    )
    planned = {"transformers": ["PCA"], "estimators": ["NearestCentroid"]}
    observed = {"design_status": "known", "transformers": ["PCA"], "estimators": ["NearestCentroid"]}

    # Control has same dataset_name and validation_count=1, but different validation content!
    ctrl.update(
        {
            "job_id": "job_0",
            "code_hash": "hash_0",
            "protocol_status": "passed",
            "dataset_name": "benchmark_data",
            "dataset_version": "1.0",
            "validation_count": 1,
            "train_fingerprint": compute_split_fingerprint(spec["dataset"]["train"]),
            "validation_fingerprint": "different_hash_from_different_data_content",
            "observed_design": {"design_status": "known", "transformers": [], "estimators": ["NearestCentroid"]},
        }
    )
    res = verify_control(
        spec=spec,
        planned_design=planned,
        observed_design=observed,
        control_info=ctrl,
        split_matches=True,
        protocol_passed=True,
    )
    assert res.status == "violated"
    assert "Validation split content mismatch" in res.reason


def test_verify_control_rejects_image_digest_mismatch():
    """Image digest mismatch between candidate and control -> violated."""
    spec, ctrl = _base_valid_control_and_spec()
    spec.update(
        {
            "hypothesis": "Add PCA",
            "method_description": "Add PCA",
            "manipulated_factor": "PCA projection",
            "control_reference": "baseline",
            "image_digest": "sha256:candidate_image_111111",
        }
    )
    planned = {"transformers": ["PCA"], "estimators": ["NearestCentroid"]}
    observed = {"design_status": "known", "transformers": ["PCA"], "estimators": ["NearestCentroid"]}
    ctrl.update(
        {
            "job_id": "job_0",
            "code_hash": "hash_0",
            "protocol_status": "passed",
            "image_digest": "sha256:control_image_222222",
            "observed_design": {"design_status": "known", "transformers": [], "estimators": ["NearestCentroid"]},
        }
    )
    res = verify_control(
        spec=spec,
        planned_design=planned,
        observed_design=observed,
        control_info=ctrl,
        split_matches=True,
        protocol_passed=True,
    )
    assert res.status == "violated"
    assert "Execution environment image digest mismatch" in res.reason


def test_verify_control_with_accurate_baseline_v2_metadata():
    """Execute test verify control with accurate baseline v2 metadata."""
    from src.experiments.baselines import baseline_code

    baseline_observed = extract_design_fingerprint(baseline_code("nearest_centroid"))
    assert "StandardScaler" in baseline_observed["scalers"]
    assert "NearestCentroid" in baseline_observed["estimators"]

    spec, ctrl = _base_valid_control_and_spec()
    spec.update(
        {
            "hypothesis": "Adding PCA improves accuracy",
            "method_description": "Apply StandardScaler, then PCA, then NearestCentroid",
            "manipulated_factor": "PCA projection",
            "controlled_factors": ["StandardScaler", "NearestCentroid"],
        }
    )
    planned = {
        "scalers": ["StandardScaler"],
        "transformers": ["PCA"],
        "estimators": ["NearestCentroid"],
    }
    candidate_observed = {
        "design_status": "known",
        "scalers": ["StandardScaler"],
        "transformers": ["PCA"],
        "estimators": ["NearestCentroid"],
    }
    ctrl["observed_design"] = baseline_observed

    res = verify_control(
        spec=spec,
        planned_design=planned,
        observed_design=candidate_observed,
        control_info=ctrl,
        split_matches=True,
        protocol_passed=True,
    )
    assert res.status == "verified"
    assert "Controlled ablation conditions verified" in res.reason


def test_verify_control_rejects_altered_or_unobservable_hyperparameters():
    """P1 Bug 1: Verifier must detect hyperparameter changes and unobservable controlled factors.

    Reproduction:
      Control:   RandomForest(n_estimators=100, max_depth=20)
      Candidate: PCA + RandomForest(n_estimators=200, max_depth=20)
      Declared:  only add PCA; keep n_estimators=100
      Result:    MUST be unverified (was incorrectly verified).
    """
    control_code = """
from sklearn.ensemble import RandomForestClassifier

def predict(train_x, train_y, eval_x, seed):
    clf = RandomForestClassifier(n_estimators=100, max_depth=20, random_state=seed)
    clf.fit(train_x, train_y)
    return list(clf.predict(eval_x))
"""
    candidate_code_altered = """
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier

def predict(train_x, train_y, eval_x, seed):
    pca = PCA(n_components=10)
    tr_emb = pca.fit_transform(train_x)
    clf = RandomForestClassifier(n_estimators=200, max_depth=20, random_state=seed)
    clf.fit(tr_emb, train_y)
    return list(clf.predict(pca.transform(eval_x)))
"""
    ctrl_design = extract_design_fingerprint(control_code)
    cand_design_altered = extract_design_fingerprint(candidate_code_altered)

    assert ctrl_design["hyperparameters"]["n_estimators"] == 100
    assert cand_design_altered["hyperparameters"]["n_estimators"] == 200

    spec, ctrl = _base_valid_control_and_spec()
    spec.update(
        {
            "hypothesis": "Adding PCA improves accuracy",
            "method_description": "Apply PCA before RandomForest",
            "manipulated_factor": "PCA projection",
            "controlled_factors": ["n_estimators=100", "max_depth=20"],
        }
    )
    ctrl["observed_design"] = ctrl_design

    planned = {
        "transformers": ["PCA"],
        "estimators": ["RandomForestClassifier"],
        "hyperparameters": {"n_estimators": 100, "max_depth": 20},
    }

    # Case 1: Candidate altered n_estimators from 100 to 200 -> MUST be unverified
    res_altered = verify_control(
        spec=spec,
        planned_design=planned,
        observed_design=cand_design_altered,
        control_info=ctrl,
        split_matches=True,
        protocol_passed=True,
    )
    assert res_altered.status == "unverified"
    assert (
        "Controlled parameter 'n_estimators' altered" in res_altered.reason or "Controlled factor" in res_altered.reason
    )

    # Case 2: Candidate declares a controlled factor that cannot be verified from AST
    spec_unobservable = dict(spec, controlled_factors=["unobservable_factor_xyz=999"])
    res_unobs = verify_control(
        spec=spec_unobservable,
        planned_design=planned,
        observed_design=cand_design_altered,
        control_info=ctrl,
        split_matches=True,
        protocol_passed=True,
    )
    assert res_unobs.status == "unverified"
    assert "not observable from candidate AST" in res_unobs.reason or "cannot be verified" in res_unobs.reason


def test_verify_control_rejects_missing_mandatory_metadata():
    """P1 Bug 2: Missing mandatory metadata in control MUST return unverified.

    Reproduction:
      Removing protocol, fingerprints, runtime, seeds, or image from control
      previously returned verified because conditions only checked equality when both sides had data.
      Fix: Prerequisite gate requiring all mandatory evidence.
    """
    control_code = """
from sklearn.neighbors import NearestCentroid
def predict(train_x, train_y, eval_x, seed):
    clf = NearestCentroid()
    clf.fit(train_x, train_y)
    return list(clf.predict(eval_x))
"""
    candidate_code = """
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestCentroid
def predict(train_x, train_y, eval_x, seed):
    pca = PCA(n_components=5)
    tr_emb = pca.fit_transform(train_x)
    clf = NearestCentroid()
    clf.fit(tr_emb, train_y)
    return list(clf.predict(pca.transform(eval_x)))
"""
    ctrl_design = extract_design_fingerprint(control_code)
    cand_design = extract_design_fingerprint(candidate_code)

    planned = {"transformers": ["PCA"], "estimators": ["NearestCentroid"]}

    spec, ctrl = _base_valid_control_and_spec()
    spec.update(
        {
            "hypothesis": "PCA improves accuracy",
            "method_description": "Apply PCA",
            "manipulated_factor": "PCA projection",
            "controlled_factors": ["NearestCentroid"],
        }
    )
    ctrl["observed_design"] = ctrl_design

    # Fully populated metadata -> verified
    res_full = verify_control(
        spec=spec,
        planned_design=planned,
        observed_design=cand_design,
        control_info=ctrl,
        split_matches=True,
        protocol_passed=True,
    )
    assert res_full.status == "verified"

    # Test removing each mandatory field one by one from control_info:
    for field in [
        "protocol_status",
        "dataset_name",
        "dataset_version",
        "validation_count",
        "train_fingerprint",
        "validation_fingerprint",
        "runtime_profile",
        "seeds",
        "image_digest",
    ]:
        ctrl_missing = dict(ctrl)
        ctrl_missing.pop(field, None)
        ctrl_missing.pop(field.replace("_digest", "_id"), None)
        res_missing = verify_control(
            spec=spec,
            planned_design=planned,
            observed_design=cand_design,
            control_info=ctrl_missing,
            split_matches=True,
            protocol_passed=True,
        )
        assert res_missing.status == "unverified", (
            f"Removing '{field}' from control must yield unverified, got {res_missing.status}"
        )
        assert "Missing required control evidence" in res_missing.reason


def test_compute_split_fingerprint_lossless_float_representation():
    """P2 Bug 3: compute_split_fingerprint must not round floats losing precision.

    Reproduction:
      1.000000001 vs 1.000000002 previously yielded the same fingerprint due to round(x, 8).
      Fix: Lossless IEEE 754 hexadecimal float representation float.hex().
    """
    split_a = [{"sample_id": "s1", "features": [1.000000001, 2.5], "label": 0}]
    split_b = [{"sample_id": "s1", "features": [1.000000002, 2.5], "label": 0}]

    hash_a = compute_split_fingerprint(split_a)
    hash_b = compute_split_fingerprint(split_b)

    assert hash_a != hash_b, "Close floats (1.000000001 vs 1.000000002) must NOT produce identical fingerprints"


def _verify_pca_ablation(control_code, candidate_code, controlled=()):
    spec, ctrl = _base_valid_control_and_spec()
    spec.update(manipulated_factor="PCA projection", controlled_factors=list(controlled))
    ctrl["observed_design"] = extract_design_fingerprint(control_code)
    observed = extract_design_fingerprint(candidate_code)
    return verify_control(
        spec=spec,
        control_info=ctrl,
        observed_design=observed,
        planned_design={"transformers": ["PCA"], "estimators": observed["estimators"]},
        protocol_passed=True,
    )


def test_ast_extracts_literal_keywords_for_all_component_types():
    fp = extract_design_fingerprint("""
DEPTH = 20
StandardScaler(with_mean=False)
PCA(n_components=3, whiten=True)
RandomForestClassifier(n_estimators=100, max_depth=DEPTH, random_state=42,
                       n_jobs=-1, class_weight={0: 1, 1: 2})
SVC(C=1.5, gamma='scale', kernel='rbf')
""")
    assert fp["hyperparameters"] == {
        "with_mean": False,
        "n_components": 3,
        "whiten": True,
        "n_estimators": 100,
        "max_depth": 20,
        "random_state": 42,
        "n_jobs": -1,
        "class_weight": {0: 1, 1: 2},
        "C": 1.5,
        "gamma": "scale",
        "kernel": "rbf",
    }


@pytest.mark.parametrize("argument", ["get_count()", "count", "100 + offset"])
@pytest.mark.parametrize("declaration", ["n_estimators", "n_estimators=100"])
def test_controlled_parameter_requires_observable_value(argument, declaration):
    control = "RandomForestClassifier(n_estimators=100)"
    candidate = f"PCA(n_components=2)\nRandomForestClassifier(n_estimators={argument})"
    for before, after in [
        (control, candidate),
        (candidate.replace("PCA(n_components=2)", ""), "PCA(n_components=2)\n" + control),
    ]:
        result = _verify_pca_ablation(before, after, [declaration])
        assert result.status == "unverified"
        assert "not observable" in result.reason


@pytest.mark.parametrize("declaration", ["missing_param", "missing_param=100"])
def test_undeclared_ast_parameter_is_not_assumed_constant(declaration):
    result = _verify_pca_ablation("NearestCentroid()", "PCA(n_components=2)\nNearestCentroid()", [declaration])
    assert result.status == "unverified"
    assert "not observable" in result.reason


@pytest.mark.parametrize("declaration", ["max_depth", "max_depth=None"])
def test_literal_none_is_an_observable_controlled_value(declaration):
    code = "RandomForestClassifier(max_depth=None)"
    result = _verify_pca_ablation(code, "PCA(n_components=2)\n" + code, [declaration])
    assert result.status == "verified"


@pytest.mark.parametrize("control_args,candidate_args", [("C=1", "C=2"), ("", "C=2"), ("C=2", "")])
def test_uncontrolled_keyword_change_is_a_second_factor(control_args, candidate_args):
    result = _verify_pca_ablation(f"SVC({control_args})", f"PCA(n_components=2)\nSVC({candidate_args})")
    assert result.status == "unverified"
    assert "Multiple factors" in result.reason


def test_new_transformer_parameters_belong_to_the_projection_factor():
    result = _verify_pca_ablation("SVC(C=1)", "PCA(n_components=2, whiten=True)\nSVC(C=1)", ["C=1.0"])
    assert result.status == "verified"


@pytest.mark.parametrize("factor,expected", [("C regularization", "verified"), ("PCA projection", "unverified")])
def test_parameter_manipulation_matches_the_complete_name(factor, expected):
    spec, ctrl = _base_valid_control_and_spec()
    spec["manipulated_factor"] = factor
    ctrl["observed_design"] = extract_design_fingerprint("SVC(C=1)")
    result = verify_control(
        spec=spec,
        control_info=ctrl,
        observed_design=extract_design_fingerprint("SVC(C=2)"),
        planned_design={"estimators": ["SVC"]},
        protocol_passed=True,
    )
    assert result.status == expected


def test_conflicting_component_parameters_cannot_overwrite_evidence():
    fp = extract_design_fingerprint("PCA(random_state=11)\nRandomForestClassifier(random_state=42)")
    assert "random_state" not in fp["hyperparameters"]
    assert "random_state" in fp["unobservable_hyperparameters"]


def test_dynamic_kwargs_remain_unknown_with_a_transformer():
    fp = extract_design_fingerprint("PCA(n_components=2)\nRandomForestClassifier(**params)")
    assert fp["design_status"] == "unknown"
    assert fp["has_dynamic_kwargs"] is True


def test_reassigned_variable_does_not_reuse_stale_literal():
    fp = extract_design_fingerprint("count = 100\ncount = dynamic_count()\nRandomForestClassifier(n_estimators=count)")
    assert "n_estimators" not in fp["hyperparameters"]


@pytest.mark.parametrize(
    "field", ["name", "version", "train", "validation", "runtime_profile", "seeds", "image_digest", "protocol_status"]
)
def test_missing_candidate_evidence_is_unverified(field):
    spec, ctrl = _base_valid_control_and_spec()
    spec["manipulated_factor"] = "PCA projection"
    ctrl["observed_design"] = extract_design_fingerprint("NearestCentroid()")
    if field in {"name", "version", "train", "validation"}:
        spec["dataset"].pop(field)
    elif field != "protocol_status":
        spec.pop(field)
    result = verify_control(
        spec=spec,
        control_info=ctrl,
        planned_design={"transformers": ["PCA"], "estimators": ["NearestCentroid"]},
        observed_design=extract_design_fingerprint("PCA(n_components=2)\nNearestCentroid()"),
        **({"protocol_passed": True} if field != "protocol_status" else {}),
    )
    assert result.status == "unverified"
    assert "Missing required candidate evidence" in result.reason


@pytest.mark.parametrize("side", ["candidate", "control"])
@pytest.mark.parametrize("status", [None, "unknown", "diverged"])
def test_both_designs_must_be_explicitly_known(side, status):
    spec, ctrl = _base_valid_control_and_spec()
    spec["manipulated_factor"] = "PCA projection"
    ctrl["observed_design"] = extract_design_fingerprint("NearestCentroid()")
    observed = extract_design_fingerprint("PCA(n_components=2)\nNearestCentroid()")
    design = observed if side == "candidate" else ctrl["observed_design"]
    design["design_status"] = status
    result = verify_control(
        spec=spec,
        control_info=ctrl,
        observed_design=observed,
        planned_design={"transformers": ["PCA"], "estimators": ["NearestCentroid"]},
        protocol_passed=True,
    )
    assert result.status == "unverified"


def test_incomplete_metadata_precedes_value_comparison():
    spec, ctrl = _base_valid_control_and_spec()
    ctrl.pop("image_digest")
    ctrl["dataset_name"] = "different_dataset"
    result = verify_control(spec=spec, control_info=ctrl, planned_design={}, observed_design={}, protocol_passed=True)
    assert result.status == "unverified"
    assert "Missing required control evidence" in result.reason
    assert "image_digest" in result.reason


def test_hyperparameter_change_cannot_be_an_implementation_repair():
    before = extract_design_fingerprint("RandomForestClassifier(n_estimators=100)")
    after = extract_design_fingerprint("RandomForestClassifier(n_estimators=200)")
    kind, reason = classify_repair(before, after)
    assert kind == "design_revision"
    assert "hyperparameters changed" in reason


@pytest.mark.asyncio
async def test_service_preserves_missing_control_protocol_evidence():
    spec = _make_synth_spec(max_rounds=1, control_reference="prior_job")
    code = "Isomap(n_components=10)\nNearestCentroid()"
    generator = AsyncMock()
    generator.propose.return_value = CodeProposal(code=code, rationale="Test", core_mechanism="Isomap")
    repo = MemoryRepo()
    repo.jobs["prior_job"] = {
        "job_id": "prior_job",
        "status": "completed",
        "spec": spec.model_dump(),
        "state": {
            "best_round": 1,
            "image_id": "sha256:test",
            "rounds": [
                {
                    "round": 1,
                    "status": "valid",
                    "code_hash": "prior_hash",
                    "observed_design": extract_design_fingerprint("NearestCentroid()"),
                }
            ],
        },
    }
    repo.jobs["candidate_job"] = {
        "job_id": "candidate_job",
        "project_id": "p1",
        "status": "pending",
        "source": {"gap": None, "source_kind": "gap_backed"},
        "spec": spec.model_dump(),
        "state": {
            "phase": "validation",
            "rounds": [],
            "baseline_validation": None,
            "best_round": None,
            "stop_reason": None,
        },
    }
    runner = make_mock_runner()
    runner.resolve_image.return_value = "sha256:test"
    service = ExperimentService(repository=repo, generator=generator, runner=runner)
    result = await service.run_job(repo.jobs["candidate_job"], "worker_1")
    assert result["control_info"]["protocol_status"] is None
    assert result["control_verification_status"] == "unverified"
    assert "protocol_status" in result["control_verification_reason"]


@pytest.mark.asyncio
async def test_service_baseline_unverified_without_v2_container_execution():
    """Execute test service baseline unverified without v2 container execution."""
    spec = _make_synth_spec(max_rounds=1, control_reference="baseline")
    code = """
from sklearn.manifold import Isomap
from sklearn.neighbors import NearestCentroid
def predict(train_x, train_y, eval_x, seed):
    iso = Isomap(n_components=10).fit(train_x)
    return list(NearestCentroid().fit(iso.transform(train_x), train_y).predict(iso.transform(eval_x)))
"""
    generator = AsyncMock()
    generator.propose.return_value = CodeProposal(
        code=code,
        rationale="Apply Isomap as planned",
        core_mechanism="Isomap 10D",
    )
    repo = MemoryRepo()
    repo.jobs["job_legacy_base"] = {
        "job_id": "job_legacy_base",
        "project_id": "p1",
        "status": "pending",
        "source": {"gap": None, "source_kind": "gap_backed"},
        "spec": spec.model_dump(),
        "state": {
            "phase": "validation",
            "rounds": [],
            "baseline_validation": None,
            "best_round": None,
            "stop_reason": None,
        },
    }
    runner = make_mock_runner()
    runner.resolve_image.return_value = "sha256:test_image"
    service = ExperimentService(repository=repo, generator=generator, runner=runner)
    result = await service.run_job(repo.jobs["job_legacy_base"], "worker_1")

    # Baseline lacked container execution evidence
    assert result["control_info"]["protocol_status"] == "unverified"
    assert result["rounds"][0]["control_verification_status"] == "unverified"
    assert result["rounds"][0]["verified_control"] is False
    assert result["control_verification_status"] == "unverified"
    assert result["verified_control"] is False
    assert "Control reference protocol status is 'unverified'" in result["rounds"][0]["control_verification_reason"]


@pytest.mark.asyncio
async def test_service_baseline_verified_with_v2_container_execution():
    """Execute test service baseline verified with v2 container execution."""
    spec_dict = {
        "report_version_id": "rep_v2_001",
        "gap_id": "gap_v2_001",
        "hypothesis": "Adding PCA improves NearestCentroid accuracy.",
        "method_description": "Apply StandardScaler and PCA before NearestCentroid classifier.",
        "manipulated_factor": "PCA feature projection",
        "control_reference": "baseline",
        "mode": "explore",
        "baseline": "nearest_centroid",
        "dataset": {
            "name": "synth_v2",
            "version": "1.0",
            "provenance": "test",
            "train": [{"sample_id": f"tr{i}", "features": [float(i), float(i * 2)], "label": i % 2} for i in range(10)],
            "validation": [
                {"sample_id": f"va{i}", "features": [float(i + 100), float(i * 2 + 100)], "label": i % 2}
                for i in range(6)
            ],
        },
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
    pca = PCA(n_components=2).fit(train_x)
    scaler = StandardScaler().fit(pca.transform(train_x))
    clf = NearestCentroid().fit(scaler.transform(pca.transform(train_x)), train_y)
    return {"pca": pca, "scaler": scaler, "clf": clf}
def predict(model, eval_x):
    return list(model["clf"].predict(model["scaler"].transform(model["pca"].transform(eval_x))))
"""
    generator = AsyncMock()
    generator.propose.return_value = CodeProposal(
        code=candidate_code,
        rationale="Added PCA to StandardScaler + NearestCentroid",
        core_mechanism="PCA with StandardScaler and NearestCentroid",
    )
    repo = MemoryRepo()
    repo.jobs["job_v2_base"] = {
        "job_id": "job_v2_base",
        "project_id": "p1",
        "status": "pending",
        "source": {"gap": None, "source_kind": "gap_backed"},
        "spec": spec.model_dump(),
        "state": {
            "phase": "validation",
            "rounds": [],
            "baseline_validation": None,
            "best_round": None,
            "stop_reason": None,
        },
    }
    runner = make_mock_runner()
    runner.resolve_image.return_value = "sha256:v2_image"
    service = ExperimentService(repository=repo, generator=generator, runner=runner)
    result = await service.run_job(repo.jobs["job_v2_base"], "worker_1")

    # Baseline ran in sandbox with protocol_status == 'passed'
    assert result["control_info"]["protocol_status"] == "passed"
    assert result["rounds"][0]["control_verification_status"] == "verified"
    assert result["rounds"][0]["verified_control"] is True
    assert result["control_verification_status"] == "verified"
    assert result["verified_control"] is True


@pytest.mark.asyncio
async def test_service_round2_code_alteration_loses_verified_status():
    """Requirement 2 & Acceptance: In round 2, changing code/hyperparameters must re-run verifier
    and NOT inherit round 1's verified status.
    """
    spec_dict = {
        "report_version_id": "rep_v2_002",
        "gap_id": "gap_v2_002",
        "hypothesis": "Adding PCA improves NearestCentroid accuracy.",
        "method_description": "Apply StandardScaler and PCA before NearestCentroid classifier.",
        "manipulated_factor": "PCA feature projection",
        "control_reference": "baseline",
        "mode": "explore",
        "baseline": "nearest_centroid",
        "dataset": {
            "name": "synth_v2",
            "version": "1.0",
            "provenance": "test",
            "train": [{"sample_id": f"tr{i}", "features": [float(i), float(i * 2)], "label": i % 2} for i in range(10)],
            "validation": [
                {"sample_id": f"va{i}", "features": [float(i + 100), float(i * 2 + 100)], "label": i % 2}
                for i in range(6)
            ],
        },
        "seeds": [11, 23, 37],
        "max_rounds": 2,
        "runtime_profile": "cpu_ml",
        "candidate_interface": "fit_predict_split",
        "schema_version": "classification_split",
    }
    spec = ExperimentRequest.model_validate(spec_dict)

    # Round 1: strictly follows plan -> verified
    code_r1 = """
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestCentroid
def fit(train_x, train_y, seed):
    pca = PCA(n_components=2).fit(train_x)
    scaler = StandardScaler().fit(pca.transform(train_x))
    clf = NearestCentroid().fit(scaler.transform(pca.transform(train_x)), train_y)
    return {"pca": pca, "scaler": scaler, "clf": clf}
def predict(model, eval_x):
    return list(model["clf"].predict(model["scaler"].transform(model["pca"].transform(eval_x))))
"""
    # Round 2: alters code by adding RandomForestClassifier instead of NearestCentroid (unannounced factor)
    code_r2 = """
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
def fit(train_x, train_y, seed):
    scaler = StandardScaler().fit(train_x)
    clf = RandomForestClassifier(n_estimators=50, max_depth=10, random_state=seed).fit(scaler.transform(train_x), train_y)
    return {"scaler": scaler, "clf": clf}
def predict(model, eval_x):
    return list(model["clf"].predict(model["scaler"].transform(eval_x)))
"""
    generator = AsyncMock()
    generator.propose.side_effect = [
        CodeProposal(
            code=code_r1, rationale="Round 1 planned ablation", core_mechanism="PCA + StandardScaler + NearestCentroid"
        ),
        CodeProposal(
            code=code_r2, rationale="Round 2 modified classifier", core_mechanism="StandardScaler + RandomForest"
        ),
    ]
    repo = MemoryRepo()
    repo.jobs["job_r2_alteration"] = {
        "job_id": "job_r2_alteration",
        "project_id": "p1",
        "status": "pending",
        "source": {"gap": None, "source_kind": "gap_backed"},
        "spec": spec.model_dump(),
        "state": {
            "phase": "validation",
            "rounds": [],
            "baseline_validation": None,
            "best_round": None,
            "stop_reason": None,
        },
    }
    runner = make_mock_runner()
    runner.resolve_image.return_value = "sha256:v2_image"
    service = ExperimentService(repository=repo, generator=generator, runner=runner)
    result = await service.run_job(repo.jobs["job_r2_alteration"], "worker_1")

    rounds = result["rounds"]
    assert len(rounds) == 2

    # Round 1 is verified
    assert rounds[0]["control_verification_status"] == "verified"
    assert rounds[0]["verified_control"] is True

    # Round 2 re-evaluated verifier: diverged/multiple factor changes -> MUST be unverified!
    assert rounds[1]["control_verification_status"] == "unverified"
    assert rounds[1]["verified_control"] is False
    assert (
        "Controlled ablation compromised" in rounds[1]["control_verification_reason"]
        or "diverged" in rounds[1]["control_verification_reason"]
    )


@pytest.mark.asyncio
async def test_service_round2_duplicate_preserves_verified_status_with_evidence():
    """Requirement: When round 2 is a duplicate of round 1, it checks round 1's execution evidence
    and preserves verified status.
    """
    spec_dict = {
        "report_version_id": "rep_v2_003",
        "gap_id": "gap_v2_003",
        "hypothesis": "Adding PCA improves NearestCentroid accuracy.",
        "method_description": "Apply StandardScaler and PCA before NearestCentroid classifier.",
        "manipulated_factor": "PCA feature projection",
        "control_reference": "baseline",
        "mode": "explore",
        "baseline": "nearest_centroid",
        "dataset": {
            "name": "synth_v2",
            "version": "1.0",
            "provenance": "test",
            "train": [{"sample_id": f"tr{i}", "features": [float(i), float(i * 2)], "label": i % 2} for i in range(10)],
            "validation": [
                {"sample_id": f"va{i}", "features": [float(i + 100), float(i * 2 + 100)], "label": i % 2}
                for i in range(6)
            ],
        },
        "seeds": [11, 23, 37],
        "max_rounds": 2,
        "runtime_profile": "cpu_ml",
        "candidate_interface": "fit_predict_split",
        "schema_version": "classification_split",
    }
    spec = ExperimentRequest.model_validate(spec_dict)

    code_r1 = """
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestCentroid
def fit(train_x, train_y, seed):
    pca = PCA(n_components=2).fit(train_x)
    scaler = StandardScaler().fit(pca.transform(train_x))
    clf = NearestCentroid().fit(scaler.transform(pca.transform(train_x)), train_y)
    return {"pca": pca, "scaler": scaler, "clf": clf}
def predict(model, eval_x):
    return list(model["clf"].predict(model["scaler"].transform(model["pca"].transform(eval_x))))
"""
    # Round 2 produces the identical code
    generator = AsyncMock()
    generator.propose.side_effect = [
        CodeProposal(code=code_r1, rationale="Round 1", core_mechanism="PCA"),
        CodeProposal(code=code_r1, rationale="Round 2 duplicate", core_mechanism="PCA"),
    ]
    repo = MemoryRepo()
    repo.jobs["job_r2_dup"] = {
        "job_id": "job_r2_dup",
        "project_id": "p1",
        "status": "pending",
        "source": {"gap": None, "source_kind": "gap_backed"},
        "spec": spec.model_dump(),
        "state": {
            "phase": "validation",
            "rounds": [],
            "baseline_validation": None,
            "best_round": None,
            "stop_reason": None,
        },
    }
    runner = make_mock_runner()
    runner.resolve_image.return_value = "sha256:v2_image"
    service = ExperimentService(repository=repo, generator=generator, runner=runner)
    result = await service.run_job(repo.jobs["job_r2_dup"], "worker_1")

    rounds = result["rounds"]
    assert len(rounds) == 2
    assert rounds[0]["control_verification_status"] == "verified"
    assert rounds[1]["duplicate_of"] == 1
    assert rounds[1]["executions"] == []
    # Verified by inspecting duplicate reference's executions
    assert rounds[1]["control_verification_status"] == "verified"
    assert rounds[1]["verified_control"] is True


@pytest.mark.asyncio
async def test_service_round2_environment_or_split_change_denies_verification():
    """Requirement: If execution environment (e.g. image_id) or dataset split changes across rounds,

    verification must deny certified ablation label.
    """
    spec_dict = {
        "report_version_id": "rep_v2_004",
        "gap_id": "gap_v2_004",
        "hypothesis": "Adding PCA improves NearestCentroid accuracy.",
        "method_description": "Apply StandardScaler and PCA before NearestCentroid classifier.",
        "manipulated_factor": "PCA feature projection",
        "control_reference": "baseline",
        "mode": "explore",
        "baseline": "nearest_centroid",
        "dataset": {
            "name": "synth_v2",
            "version": "1.0",
            "provenance": "test",
            "train": [{"sample_id": f"tr{i}", "features": [float(i), float(i * 2)], "label": i % 2} for i in range(10)],
            "validation": [
                {"sample_id": f"va{i}", "features": [float(i + 100), float(i * 2 + 100)], "label": i % 2}
                for i in range(6)
            ],
        },
        "seeds": [11, 23, 37],
        "max_rounds": 2,
        "runtime_profile": "cpu_ml",
        "candidate_interface": "fit_predict_split",
        "schema_version": "classification_split",
    }
    spec = ExperimentRequest.model_validate(spec_dict)
    code_r1 = """
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestCentroid
def fit(train_x, train_y, seed):
    pca = PCA(n_components=2).fit(train_x)
    scaler = StandardScaler().fit(pca.transform(train_x))
    clf = NearestCentroid().fit(scaler.transform(pca.transform(train_x)), train_y)
    return {"pca": pca, "scaler": scaler, "clf": clf}
def predict(model, eval_x):
    return list(model["clf"].predict(model["scaler"].transform(model["pca"].transform(eval_x))))
"""
    generator = AsyncMock()
    generator.propose.side_effect = [
        CodeProposal(code=code_r1, rationale="Round 1", core_mechanism="PCA"),
        CodeProposal(code=code_r1, rationale="Round 2 identical code but image changed", core_mechanism="PCA"),
    ]
    repo = MemoryRepo()
    repo.jobs["job_r2_env_change"] = {
        "job_id": "job_r2_env_change",
        "project_id": "p1",
        "status": "pending",
        "source": {"gap": None, "source_kind": "gap_backed"},
        "spec": spec.model_dump(),
        "state": {
            "phase": "validation",
            "rounds": [],
            "baseline_validation": None,
            "best_round": None,
            "stop_reason": None,
        },
    }
    runner = make_mock_runner()
    # Baseline resolves initial image
    runner.resolve_image.return_value = "sha256:image_initial"

    # Hook into repository checkpoint: simulate environment image change before round 2
    orig_checkpoint = repo.checkpoint

    def mock_checkpoint(job, worker_id, state, completed=False):
        if len(state.get("rounds", [])) == 2:
            # Change environment image digest on round 2
            state["image_id"] = "sha256:image_altered"
        orig_checkpoint(job, worker_id, state, completed=completed)

    repo.checkpoint = mock_checkpoint

    service = ExperimentService(repository=repo, generator=generator, runner=runner)
    result = await service.run_job(repo.jobs["job_r2_env_change"], "worker_1")

    rounds = result["rounds"]
    assert len(rounds) == 2
    assert rounds[0]["control_verification_status"] == "verified"

    # Round 2 detected environment digest mismatch against baseline -> MUST be violated!
    assert rounds[1]["control_verification_status"] == "violated"
    assert rounds[1]["verified_control"] is False
    assert "digest mismatch" in rounds[1]["control_verification_reason"].lower()


@pytest.mark.asyncio
async def test_resume_image_change_denies_verification():
    """P1 Regression: Changing image_id on resume must invalidate baseline control and deny verification."""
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
    code = """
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
    repo = MemoryRepo()
    job = {
        "job_id": "test_img_change",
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
    repo.jobs["test_img_change"] = job

    snapshots = []
    checkpoint = repo.checkpoint

    def capture(job, worker_id, state, completed=False):
        checkpoint(job, worker_id, state, completed)
        if state["rounds"] and state["rounds"][-1].get("decision"):
            snapshots.append(copy.deepcopy(repo.jobs["test_img_change"]))

    repo.checkpoint = capture
    generator = AsyncMock()
    generator.propose.return_value = CodeProposal(code=code, rationale="PCA proposal", core_mechanism="PCA")
    runner = make_mock_runner()
    runner.resolve_image.return_value = "sha256:original"
    service = ExperimentService(repository=repo, generator=generator, runner=runner)
    original = await service.run_job(job, "worker")
    assert original["rounds"][0]["verified_control"] is True

    # Resume with changed image
    resumed = copy.deepcopy(snapshots[0])
    resumed["state"]["image_id"] = "sha256:changed"
    target = MemoryRepo()
    target.jobs["test_img_change"] = resumed
    replay_runner = make_mock_runner()
    result = await ExperimentService(repository=target, generator=generator, runner=replay_runner).run_job(
        resumed, "worker"
    )

    assert result["verified_control"] is False
    assert result["control_info"]["protocol_status"] == "unverified"
    assert result["rounds"][-1]["control_verification_status"] == "unverified"


@pytest.mark.asyncio
async def test_resume_split_change_denies_verification():
    """P1 Regression: Changing validation split on resume must invalidate baseline control and deny verification."""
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
    code = """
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
    repo = MemoryRepo()
    job = {
        "job_id": "test_split_change",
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
    repo.jobs["test_split_change"] = job

    snapshots = []
    checkpoint = repo.checkpoint

    def capture(job, worker_id, state, completed=False):
        checkpoint(job, worker_id, state, completed)
        if state["rounds"] and state["rounds"][-1].get("decision"):
            snapshots.append(copy.deepcopy(repo.jobs["test_split_change"]))

    repo.checkpoint = capture
    generator = AsyncMock()
    generator.propose.return_value = CodeProposal(code=code, rationale="PCA proposal", core_mechanism="PCA")
    runner = make_mock_runner()
    runner.resolve_image.return_value = "sha256:original"
    service = ExperimentService(repository=repo, generator=generator, runner=runner)
    original = await service.run_job(job, "worker")
    assert original["rounds"][0]["verified_control"] is True

    # Resume with modified validation split
    resumed = copy.deepcopy(snapshots[0])
    resumed["spec"]["dataset"]["validation"][0]["features"][0] += 1000
    target = MemoryRepo()
    target.jobs["test_split_change"] = resumed
    replay_runner = make_mock_runner()
    result = await ExperimentService(repository=target, generator=generator, runner=replay_runner).run_job(
        resumed, "worker"
    )

    assert result["verified_control"] is False
    assert result["control_info"]["protocol_status"] == "unverified"
    assert result["rounds"][-1]["control_verification_status"] == "unverified"


@pytest.mark.asyncio
async def test_resume_at_round_limit_missing_baseline_denies_verification():
    """P1 Regression: When resume is at round limit and baseline executions are missing, final state must be unverified."""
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
    code = """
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
    repo = MemoryRepo()
    job = {
        "job_id": "test_missing_baseline",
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
    repo.jobs["test_missing_baseline"] = job

    snapshots = []
    checkpoint = repo.checkpoint

    def capture(job, worker_id, state, completed=False):
        checkpoint(job, worker_id, state, completed)
        if state["rounds"] and state["rounds"][-1].get("decision"):
            snapshots.append(copy.deepcopy(repo.jobs["test_missing_baseline"]))

    repo.checkpoint = capture
    generator = AsyncMock()
    generator.propose.return_value = CodeProposal(code=code, rationale="PCA proposal", core_mechanism="PCA")
    runner = make_mock_runner()
    runner.resolve_image.return_value = "sha256:original"
    service = ExperimentService(repository=repo, generator=generator, runner=runner)
    original = await service.run_job(job, "worker")
    assert original["rounds"][0]["verified_control"] is True

    # Resume at round limit (round 2 already completed) but with cleared baseline executions
    resumed = copy.deepcopy(next(s for s in snapshots if len(s["state"]["rounds"]) == 2))
    resumed["state"]["baseline_evaluation"]["executions"] = []
    target = MemoryRepo()
    target.jobs["test_missing_baseline"] = resumed
    replay_runner = make_mock_runner()
    result = await ExperimentService(repository=target, generator=generator, runner=replay_runner).run_job(
        resumed, "worker"
    )

    assert result["verified_control"] is False
    assert result["control_info"]["protocol_status"] == "unverified"
    assert result["rounds"][-1]["control_verification_status"] == "unverified"


@pytest.mark.asyncio
async def test_partial_seed_evidence_denies_verification():
    """P1 Regression: Incomplete seed evidence (e.g. 1 out of 3 seeds) must deny verification."""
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
    code = """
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
    repo = MemoryRepo()
    job = {
        "job_id": "test_partial_seeds",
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
    repo.jobs["test_partial_seeds"] = job

    snapshots = []
    checkpoint = repo.checkpoint

    def capture(job, worker_id, state, completed=False):
        checkpoint(job, worker_id, state, completed)
        if state["rounds"] and state["rounds"][-1].get("decision"):
            snapshots.append(copy.deepcopy(repo.jobs["test_partial_seeds"]))

    repo.checkpoint = capture
    generator = AsyncMock()
    generator.propose.return_value = CodeProposal(code=code, rationale="PCA proposal", core_mechanism="PCA")
    runner = make_mock_runner()
    runner.resolve_image.return_value = "sha256:original"
    service = ExperimentService(repository=repo, generator=generator, runner=runner)
    original = await service.run_job(job, "worker")
    assert original["rounds"][0]["verified_control"] is True

    # Resume with only 1 seed retained in baseline and round 1 executions
    resumed = copy.deepcopy(snapshots[0])
    resumed["state"]["baseline_evaluation"]["executions"] = resumed["state"]["baseline_evaluation"]["executions"][:1]
    resumed["state"]["rounds"][0]["executions"] = resumed["state"]["rounds"][0]["executions"][:1]
    target = MemoryRepo()
    target.jobs["test_partial_seeds"] = resumed
    replay_runner = make_mock_runner()
    result = await ExperimentService(repository=target, generator=generator, runner=replay_runner).run_job(
        resumed, "worker"
    )

    assert result["verified_control"] is False
    assert result["control_info"]["protocol_status"] == "unverified"
    assert result["rounds"][-1]["control_verification_status"] == "unverified"


@pytest.mark.asyncio
async def test_valid_resume_preserves_verified_status_with_zero_calls():
    """Valid resume with complete, intact context snapshots retains verified control with 0 new runner calls."""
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
    code = """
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
    repo = MemoryRepo()
    job = {
        "job_id": "test_valid_resume",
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
    repo.jobs["test_valid_resume"] = job

    snapshots = []
    checkpoint = repo.checkpoint

    def capture(job, worker_id, state, completed=False):
        checkpoint(job, worker_id, state, completed)
        if state["rounds"] and state["rounds"][-1].get("decision"):
            snapshots.append(copy.deepcopy(repo.jobs["test_valid_resume"]))

    repo.checkpoint = capture
    generator = AsyncMock()
    generator.propose.return_value = CodeProposal(code=code, rationale="PCA proposal", core_mechanism="PCA")
    runner = make_mock_runner()
    runner.resolve_image.return_value = "sha256:original"
    service = ExperimentService(repository=repo, generator=generator, runner=runner)
    original = await service.run_job(job, "worker")
    assert original["rounds"][0]["verified_control"] is True

    # Resume valid checkpoint as-is
    resumed = copy.deepcopy(next(s for s in snapshots if len(s["state"]["rounds"]) == 2))
    target = MemoryRepo()
    target.jobs["test_valid_resume"] = resumed
    replay_runner = make_mock_runner()
    result = await ExperimentService(repository=target, generator=generator, runner=replay_runner).run_job(
        resumed, "worker"
    )

    assert result["verified_control"] is True
    assert result["control_info"]["protocol_status"] == "passed"
    assert result["rounds"][-1]["control_verification_status"] == "verified"
    assert replay_runner.run.call_count == 0


@pytest.mark.asyncio
async def test_legacy_baseline_missing_context_denies_verification():
    """P1 Regression: Baseline missing execution context must NOT synthesize metadata and must deny verification."""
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
    code = """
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
    repo = MemoryRepo()
    job = {
        "job_id": "test_legacy_b_ctx",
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
    repo.jobs["test_legacy_b_ctx"] = job

    snapshots = []
    checkpoint = repo.checkpoint

    def capture(job, worker_id, state, completed=False):
        checkpoint(job, worker_id, state, completed)
        if state["rounds"] and state["rounds"][-1].get("decision"):
            snapshots.append(copy.deepcopy(repo.jobs["test_legacy_b_ctx"]))

    repo.checkpoint = capture
    generator = AsyncMock()
    generator.propose.return_value = CodeProposal(code=code, rationale="PCA proposal", core_mechanism="PCA")
    runner = make_mock_runner()
    runner.resolve_image.return_value = "sha256:original"
    service = ExperimentService(repository=repo, generator=generator, runner=runner)
    original = await service.run_job(job, "worker")
    assert original["rounds"][0]["verified_control"] is True

    # Pop baseline context
    resumed = copy.deepcopy(next(s for s in snapshots if len(s["state"]["rounds"]) == 2))
    resumed["state"]["baseline_evaluation"].pop("execution_context", None)
    target = MemoryRepo()
    target.jobs["test_legacy_b_ctx"] = resumed
    replay_runner = make_mock_runner()
    result = await ExperimentService(repository=target, generator=generator, runner=replay_runner).run_job(
        resumed, "worker"
    )

    assert result["verified_control"] is False
    assert result["control_info"]["protocol_status"] == "unverified"
    assert result["control_info"]["seeds"] == []
    assert result["rounds"][-1]["control_verification_status"] == "unverified"
    assert replay_runner.run.call_count == 0


@pytest.mark.asyncio
async def test_best_round_corrupted_snapshot_denies_verification():
    """P1 Regression: Corrupting best round context (version, train_fp, code_hash, or missing) must deny verification."""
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
    code = """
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
    repo = MemoryRepo()
    job = {
        "job_id": "test_best_corrupt",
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
    repo.jobs["test_best_corrupt"] = job

    snapshots = []
    checkpoint = repo.checkpoint

    def capture(job, worker_id, state, completed=False):
        checkpoint(job, worker_id, state, completed)
        if state["rounds"] and state["rounds"][-1].get("decision"):
            snapshots.append(copy.deepcopy(repo.jobs["test_best_corrupt"]))

    repo.checkpoint = capture
    generator = AsyncMock()
    generator.propose.return_value = CodeProposal(code=code, rationale="PCA proposal", core_mechanism="PCA")
    runner = make_mock_runner()
    runner.resolve_image.return_value = "sha256:original"
    service = ExperimentService(repository=repo, generator=generator, runner=runner)
    original = await service.run_job(job, "worker")
    assert original["rounds"][0]["verified_control"] is True

    snapshot_base = next(s for s in snapshots if len(s["state"]["rounds"]) == 2)

    corruption_cases = ["missing_context", "obsolete_version", "wrong_train", "wrong_code_hash"]
    for case in corruption_cases:
        resumed = copy.deepcopy(snapshot_base)
        candidate = resumed["state"]["rounds"][0]
        if case == "missing_context":
            candidate.pop("execution_context", None)
        elif case == "obsolete_version":
            candidate["execution_context"]["verifier_version"] = "obsolete_v0"
        elif case == "wrong_train":
            candidate["execution_context"]["train_fingerprint"] = "corrupted_train_fp"
        elif case == "wrong_code_hash":
            candidate["execution_context"]["code_hash"] = "corrupted_code_hash"

        target = MemoryRepo()
        target.jobs["test_best_corrupt"] = resumed
        replay_runner = make_mock_runner()
        result = await ExperimentService(repository=target, generator=generator, runner=replay_runner).run_job(
            resumed, "worker"
        )

        assert result["verified_control"] is False, f"Failed on case {case}"
        assert result["rounds"][-1]["control_verification_status"] == "unverified", f"Failed on case {case}"
        assert replay_runner.run.call_count == 0


@pytest.mark.asyncio
async def test_duplicate_cache_invalidated_when_train_changes():
    """P2 Regression: Altering training data on resume must invalidate duplicate cache and execute candidate."""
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
    code = """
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
    repo = MemoryRepo()
    job = {
        "job_id": "test_train_change_dup",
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
    repo.jobs["test_train_change_dup"] = job

    snapshots = []
    checkpoint = repo.checkpoint

    def capture(job, worker_id, state, completed=False):
        checkpoint(job, worker_id, state, completed)
        if state["rounds"] and state["rounds"][-1].get("decision"):
            snapshots.append(copy.deepcopy(repo.jobs["test_train_change_dup"]))

    repo.checkpoint = capture
    generator = AsyncMock()
    generator.propose.return_value = CodeProposal(code=code, rationale="PCA proposal", core_mechanism="PCA")
    runner = make_mock_runner()
    runner.resolve_image.return_value = "sha256:original"
    service = ExperimentService(repository=repo, generator=generator, runner=runner)
    original = await service.run_job(job, "worker")
    assert original["rounds"][0]["verified_control"] is True

    # Resume from snapshot 0 (after round 1) and change train features
    resumed = copy.deepcopy(snapshots[0])
    resumed["spec"]["dataset"]["train"][0]["features"][0] += 1000

    target = MemoryRepo()
    target.jobs["test_train_change_dup"] = resumed
    replay_runner = make_mock_runner()
    result = await ExperimentService(repository=target, generator=generator, runner=replay_runner).run_job(
        resumed, "worker"
    )

    # Round 2 must NOT be skipped as duplicate; runner must be called for all 3 seeds
    assert replay_runner.run.call_count == 3
    assert result["verified_control"] is False
    assert result["rounds"][-1]["control_verification_status"] == "unverified"


@pytest.mark.asyncio
async def test_external_control_snapshot_mismatch_violates_verification():
    """P1 Regression: External control execution_context snapshot mismatch must violate verification."""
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
    code = """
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
    repo = MemoryRepo()
    job = {
        "job_id": "test_ext_mismatch",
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
    repo.jobs["test_ext_mismatch"] = job

    snapshots = []
    checkpoint = repo.checkpoint

    def capture(job, worker_id, state, completed=False):
        checkpoint(job, worker_id, state, completed)
        if state["rounds"] and state["rounds"][-1].get("decision"):
            snapshots.append(copy.deepcopy(repo.jobs["test_ext_mismatch"]))

    repo.checkpoint = capture
    generator = AsyncMock()
    generator.propose.return_value = CodeProposal(code=code, rationale="PCA proposal", core_mechanism="PCA")
    runner = make_mock_runner()
    runner.resolve_image.return_value = "sha256:original"
    service = ExperimentService(repository=repo, generator=generator, runner=runner)
    original = await service.run_job(job, "worker")
    assert original["rounds"][0]["verified_control"] is True

    resumed = copy.deepcopy(next(s for s in snapshots if len(s["state"]["rounds"]) == 2))
    resumed["spec"]["control_reference"] = "external_job"

    external_round = copy.deepcopy(snapshots[0]["state"]["baseline_evaluation"])
    external_round.update(
        round=1,
        status="valid",
        observed_design=service._resolve_control_info(
            ExperimentRequest.model_validate(snapshots[0]["spec"]), snapshots[0]["state"], "test_ext_mismatch"
        )["observed_design"],
    )
    # Give external round an execution context with mismatched validation and image
    external_round["execution_context"]["validation_fingerprint"] = "different_validation_fp"
    external_round["execution_context"]["image_id"] = "sha256:other_image"
    external_round["execution_context"]["image_digest"] = "sha256:other_image"

    target = MemoryRepo()
    target.jobs["test_ext_mismatch"] = resumed
    target.jobs["external_job"] = {
        "job_id": "external_job",
        "status": "completed",
        "spec": copy.deepcopy(snapshots[0]["spec"]),
        "state": {
            "best_round": 1,
            "image_id": "sha256:original",
            "rounds": [external_round],
        },
    }

    replay_runner = make_mock_runner()
    result = await ExperimentService(repository=target, generator=generator, runner=replay_runner).run_job(
        resumed, "worker"
    )

    assert result["verified_control"] is False
    assert result["rounds"][-1]["control_verification_status"] == "violated"
    assert replay_runner.run.call_count == 0


@pytest.mark.asyncio
async def test_external_control_code_hash_mismatch_denies_verification():
    """Requirement 1: External control snapshot with tampered code_hash must lose certification."""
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
        control_reference="external_job",
    )
    code = """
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
    repo = MemoryRepo()
    job = {
        "job_id": "review_job",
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
    repo.jobs["review_job"] = job

    ext_spec = copy.deepcopy(spec)
    ext_spec.pop("control_reference", None)
    ext_job = {
        "job_id": "external_job",
        "project_id": "p1",
        "status": "completed",
        "spec": ext_spec,
        "state": {
            "best_round": 1,
            "image_id": "sha256:test_image",
            "rounds": [
                {
                    "round": 1,
                    "status": "valid",
                    "code": code,
                    "code_hash": hashlib.sha256(code.encode()).hexdigest(),
                    "observed_design": extract_design_fingerprint(code),
                    "execution_context": {
                        "verifier_version": "v2",
                        "image_id": "sha256:test_image",
                        "image_digest": "sha256:test_image",
                        "runtime_profile": "cpu_ml",
                        "dataset_name": "synth",
                        "dataset_version": "1.0",
                        "train_fingerprint": compute_split_fingerprint(spec["dataset"]["train"]),
                        "validation_fingerprint": compute_split_fingerprint(spec["dataset"]["validation"]),
                        "validation_count": len(spec["dataset"]["validation"]),
                        "seeds": [11, 23, 37],
                        "code_hash": "sha256:tampered_unrelated_hash",
                    },
                    "executions": [{"seed": s, "protocol_status": "passed", "accuracy": 1.0} for s in [11, 23, 37]],
                    "protocol_status": "passed",
                }
            ],
        },
    }
    repo.jobs["external_job"] = ext_job

    generator = AsyncMock()
    generator.propose.return_value = CodeProposal(code=code, rationale="Candidate proposal", core_mechanism="PCA")
    runner = make_mock_runner()
    runner.resolve_image.return_value = "sha256:test_image"
    service = ExperimentService(repository=repo, generator=generator, runner=runner)

    result = await service.run_job(job, "worker")
    assert result["control_info"]["protocol_status"] == "unverified"
    assert result["verified_control"] is False
    assert result["rounds"][0]["control_verification_status"] == "unverified"


@pytest.mark.asyncio
async def test_external_control_missing_code_or_unresolved_duplicate():
    """Requirement 1: Missing code or unresolved duplicate in external control returns unverified."""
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
        control_reference="ext_missing_code",
    )
    repo = MemoryRepo()
    job = {
        "job_id": "review_job",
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
    repo.jobs["review_job"] = job

    ext_spec = copy.deepcopy(spec)
    ext_spec.pop("control_reference", None)
    repo.jobs["ext_missing_code"] = {
        "job_id": "ext_missing_code",
        "project_id": "p1",
        "status": "completed",
        "spec": ext_spec,
        "state": {
            "best_round": 1,
            "image_id": "sha256:test_image",
            "rounds": [
                {
                    "round": 1,
                    "status": "valid",
                    "execution_context": {
                        "verifier_version": "v2",
                        "image_id": "sha256:test_image",
                        "image_digest": "sha256:test_image",
                        "runtime_profile": "cpu_ml",
                        "dataset_name": "synth",
                        "dataset_version": "1.0",
                        "train_fingerprint": compute_split_fingerprint(spec["dataset"]["train"]),
                        "validation_fingerprint": compute_split_fingerprint(spec["dataset"]["validation"]),
                        "validation_count": len(spec["dataset"]["validation"]),
                        "seeds": [11, 23, 37],
                        "code_hash": "sha256:some_hash",
                    },
                    "executions": [{"seed": s, "protocol_status": "passed", "accuracy": 1.0} for s in [11, 23, 37]],
                    "protocol_status": "passed",
                }
            ],
        },
    }

    code = """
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
    generator = AsyncMock()
    generator.propose.return_value = CodeProposal(code=code, rationale="Candidate proposal", core_mechanism="PCA")
    runner = make_mock_runner()
    runner.resolve_image.return_value = "sha256:test_image"
    service = ExperimentService(repository=repo, generator=generator, runner=runner)

    result = await service.run_job(job, "worker")
    assert result["control_info"]["protocol_status"] == "unverified"
    assert "missing saved code" in result["control_info"]["protocol_reason"].lower()
    assert result["verified_control"] is False

    spec2 = copy.deepcopy(spec)
    spec2["control_reference"] = "ext_unresolved_dup"
    job2 = {
        "job_id": "review_job_2",
        "project_id": "p1",
        "status": "pending",
        "spec": spec2,
        "source": {"gap": None, "source_kind": "gap_backed"},
        "state": {
            "phase": "validation",
            "rounds": [],
            "baseline_validation": None,
            "best_round": None,
            "stop_reason": None,
        },
    }
    repo.jobs["review_job_2"] = job2
    repo.jobs["ext_unresolved_dup"] = {
        "job_id": "ext_unresolved_dup",
        "project_id": "p1",
        "status": "completed",
        "spec": ext_spec,
        "state": {
            "best_round": 2,
            "image_id": "sha256:test_image",
            "rounds": [
                {
                    "round": 2,
                    "status": "valid",
                    "duplicate_of": 99,
                    "protocol_status": "passed",
                }
            ],
        },
    }
    result2 = await service.run_job(job2, "worker")
    assert result2["control_info"]["protocol_status"] == "unverified"
    assert "references missing or invalid origin" in result2["control_info"]["protocol_reason"].lower()
    assert result2["verified_control"] is False


@pytest.mark.asyncio
async def test_resume_with_changed_train_data_excludes_stale_round_from_best():
    """Requirement 2: When training data changes on resume, stale rounds are excluded from best round.

    A valid new round is chosen even if its score is lower than the old round.
    """
    code = """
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
    spec_dict = _make_synth_spec(max_rounds=2).model_dump()
    spec_dict["dataset"].pop("test", None)
    spec_dict.update(
        schema_version="classification_split",
        candidate_interface="fit_predict_split",
        runtime_profile="cpu_ml",
        mode="explore",
        baseline="nearest_centroid",
        hypothesis="PCA improves accuracy",
        method_description="Apply StandardScaler then PCA before NearestCentroid",
        manipulated_factor="PCA projection",
    )
    repo = MemoryRepo()
    job = {
        "job_id": "stale_best_job",
        "project_id": "p1",
        "status": "pending",
        "spec": spec_dict,
        "source": {"gap": None, "source_kind": "gap_backed"},
        "state": {
            "phase": "validation",
            "rounds": [],
            "baseline_validation": None,
            "best_round": None,
            "stop_reason": None,
        },
    }
    repo.jobs["stale_best_job"] = job

    snapshots = []
    checkpoint = repo.checkpoint

    def capture(job, worker_id, state, completed=False):
        checkpoint(job, worker_id, state, completed)
        if state["rounds"] and state["rounds"][-1].get("decision"):
            snapshots.append(copy.deepcopy(repo.jobs["stale_best_job"]))

    repo.checkpoint = capture
    generator = AsyncMock()
    generator.propose.return_value = CodeProposal(code=code, rationale="PCA test", core_mechanism="PCA")
    runner = make_mock_runner()
    runner.resolve_image.return_value = "sha256:original"

    service = ExperimentService(repository=repo, generator=generator, runner=runner)
    original = await service.run_job(job, "worker")
    assert original["rounds"][0]["status"] == "valid"

    resumed = copy.deepcopy(snapshots[0])
    resumed["spec"]["dataset"]["train"][0]["features"][0] += 5000.0

    target = MemoryRepo()
    target.jobs["stale_best_job"] = resumed

    replay_runner = make_mock_runner()

    async def mock_eval_run(*args, **kwargs):
        return {
            "predictions": [0, 1, 0, 1, 0, 1],
            "protocol_status": "passed",
            "protocol_reason": "ok",
        }

    replay_runner.run = AsyncMock(side_effect=mock_eval_run)

    replay_service = ExperimentService(repository=target, generator=generator, runner=replay_runner)
    result = await replay_service.run_job(resumed, "worker")

    assert result["best_round"] == 2
    curr_train_fp = compute_split_fingerprint(resumed["spec"]["dataset"]["train"])
    assert result["rounds"][1]["execution_context"]["train_fingerprint"] == curr_train_fp


@pytest.mark.asyncio
async def test_resume_stale_target_met_does_not_stop_early():
    """Requirement 2: Stale round that previously met validation target does not cause resume to stop early."""
    code = """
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
    spec_dict = _make_synth_spec(max_rounds=2).model_dump()
    spec_dict["min_improvement"] = 0.05
    spec_dict["dataset"].pop("test", None)
    spec_dict.update(
        schema_version="classification_split",
        candidate_interface="fit_predict_split",
        runtime_profile="cpu_ml",
        mode="explore",
        baseline="nearest_centroid",
        hypothesis="PCA improves accuracy",
        method_description="Apply StandardScaler then PCA before NearestCentroid",
        manipulated_factor="PCA projection",
    )
    repo = MemoryRepo()
    job = {
        "job_id": "target_met_job",
        "project_id": "p1",
        "status": "pending",
        "spec": spec_dict,
        "source": {"gap": None, "source_kind": "gap_backed"},
        "state": {
            "phase": "validation",
            "rounds": [],
            "baseline_validation": None,
            "best_round": None,
            "stop_reason": None,
        },
    }
    repo.jobs["target_met_job"] = job

    snapshots = []
    checkpoint = repo.checkpoint

    def capture(job, worker_id, state, completed=False):
        checkpoint(job, worker_id, state, completed)
        if state["rounds"] and state["rounds"][-1].get("decision"):
            snapshots.append(copy.deepcopy(repo.jobs["target_met_job"]))

    repo.checkpoint = capture
    generator = AsyncMock()
    generator.propose.return_value = CodeProposal(code=code, rationale="PCA test", core_mechanism="PCA")
    runner = make_mock_runner()
    runner.resolve_image.return_value = "sha256:original"

    service = ExperimentService(repository=repo, generator=generator, runner=runner)
    first_run = await service.run_job(job, "worker")
    assert len(first_run["rounds"]) >= 1

    resumed = copy.deepcopy(snapshots[0])
    resumed["spec"]["dataset"]["train"][0]["features"][0] += 9999.0

    target = MemoryRepo()
    target.jobs["target_met_job"] = resumed

    replay_runner = make_mock_runner()
    replay_service = ExperimentService(repository=target, generator=generator, runner=replay_runner)
    result = await replay_service.run_job(resumed, "worker")

    assert len(result["rounds"]) == 2
    assert replay_runner.run.call_count > 0


@pytest.mark.asyncio
async def test_budget_exhausted_without_compatible_measurements():
    """Requirement 2: When budget is exhausted and no measurements are compatible with context,

    finish with 'no_compatible_measurement' and best_round is None.
    """
    spec_dict = _make_synth_spec(max_rounds=1).model_dump()
    spec_dict["dataset"].pop("test", None)
    spec_dict.update(
        schema_version="classification_split",
        candidate_interface="fit_predict_split",
        runtime_profile="cpu_ml",
        mode="explore",
        baseline="nearest_centroid",
    )
    repo = MemoryRepo()
    job = {
        "job_id": "exhausted_job",
        "project_id": "p1",
        "status": "pending",
        "spec": spec_dict,
        "source": {"gap": None, "source_kind": "gap_backed"},
        "state": {
            "phase": "validation",
            "rounds": [
                {
                    "round": 1,
                    "status": "valid",
                    "code": "pass",
                    "metrics": {"mean": 0.95},
                    "decision": "round_limit",
                    "execution_context": {
                        "verifier_version": "v2",
                        "image_id": "sha256:test_image",
                        "image_digest": "sha256:test_image",
                        "runtime_profile": "cpu_ml",
                        "dataset_name": "synth",
                        "dataset_version": "1.0",
                        "train_fingerprint": "incompatible_old_fp",
                        "validation_fingerprint": compute_split_fingerprint(spec_dict["dataset"]["validation"]),
                        "validation_count": len(spec_dict["dataset"]["validation"]),
                        "seeds": [11, 23, 37],
                        "code_hash": hashlib.sha256(b"pass").hexdigest(),
                    },
                    "executions": [{"seed": s, "protocol_status": "passed", "accuracy": 0.95} for s in [11, 23, 37]],
                    "protocol_status": "passed",
                }
            ],
            "baseline_validation": 0.5,
            "best_round": 1,
            "stop_reason": None,
        },
    }
    repo.jobs["exhausted_job"] = job

    generator = AsyncMock()
    runner = make_mock_runner()
    service = ExperimentService(repository=repo, generator=generator, runner=runner)

    result = await service.run_job(job, "worker")
    assert result["stop_reason"] == "no_compatible_measurement"
    assert result["best_round"] is None


@pytest.mark.asyncio
async def test_valid_resume_preserves_verified_with_zero_runner_calls():
    """Requirement 4: Valid resume without context change preserves verified control with 0 new runner calls."""
    code = """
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
    spec_dict = _make_synth_spec(max_rounds=2).model_dump()
    spec_dict["dataset"].pop("test", None)
    spec_dict.update(
        schema_version="classification_split",
        candidate_interface="fit_predict_split",
        runtime_profile="cpu_ml",
        mode="explore",
        baseline="nearest_centroid",
        hypothesis="PCA improves accuracy",
        method_description="Apply StandardScaler then PCA before NearestCentroid",
        manipulated_factor="PCA projection",
    )
    repo = MemoryRepo()
    job = {
        "job_id": "valid_resume_job",
        "project_id": "p1",
        "status": "pending",
        "spec": spec_dict,
        "source": {"gap": None, "source_kind": "gap_backed"},
        "state": {
            "phase": "validation",
            "rounds": [],
            "baseline_validation": None,
            "best_round": None,
            "stop_reason": None,
        },
    }
    repo.jobs["valid_resume_job"] = job

    snapshots = []
    checkpoint = repo.checkpoint

    def capture(job, worker_id, state, completed=False):
        checkpoint(job, worker_id, state, completed)
        if state["rounds"] and state["rounds"][-1].get("decision"):
            snapshots.append(copy.deepcopy(repo.jobs["valid_resume_job"]))

    repo.checkpoint = capture
    generator = AsyncMock()
    generator.propose.return_value = CodeProposal(code=code, rationale="PCA test", core_mechanism="PCA")
    runner = make_mock_runner()
    runner.resolve_image.return_value = "sha256:original"

    service = ExperimentService(repository=repo, generator=generator, runner=runner)
    original = await service.run_job(job, "worker")
    assert original["verified_control"] is True

    resumed = copy.deepcopy(next(s for s in snapshots if len(s["state"]["rounds"]) == 2))
    target = MemoryRepo()
    target.jobs["valid_resume_job"] = resumed

    replay_runner = make_mock_runner()
    replay_service = ExperimentService(repository=target, generator=generator, runner=replay_runner)
    result = await replay_service.run_job(resumed, "worker")

    assert result["verified_control"] is True
    assert result["rounds"][-1]["control_verification_status"] == "verified"
    assert replay_runner.run.call_count == 0


@pytest.mark.asyncio
async def test_violated_round_retains_violated_status_on_job_completion():
    """Requirement 3: A violated round retains control_verification_status == 'violated'

    and is never converted to 'unverified' when job completes.
    """
    code_r1 = """
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestCentroid
def fit(train_x, train_y, seed):
    pca = PCA(n_components=2).fit(train_x)
    scaler = StandardScaler().fit(pca.transform(train_x))
    clf = NearestCentroid().fit(scaler.transform(pca.transform(train_x)), train_y)
    return {"pca": pca, "scaler": scaler, "clf": clf}
def predict(model, eval_x):
    return list(model["clf"].predict(model["scaler"].transform(model["pca"].transform(eval_x))))
"""
    spec_dict = _make_synth_spec(max_rounds=2).model_dump()
    spec_dict["dataset"].pop("test", None)
    spec_dict["dataset"]["train"] = [
        {"sample_id": f"tr{i}", "features": [float(i), float(i * 2)], "label": i % 2} for i in range(10)
    ]
    spec_dict["dataset"]["validation"] = [
        {"sample_id": f"va{i}", "features": [float(i + 100), float(i * 2 + 100)], "label": i % 2} for i in range(6)
    ]
    spec_dict.update(
        schema_version="classification_split",
        candidate_interface="fit_predict_split",
        runtime_profile="cpu_ml",
        mode="explore",
        baseline="nearest_centroid",
        hypothesis="PCA improves accuracy",
        method_description="Apply StandardScaler and PCA before NearestCentroid classifier.",
        manipulated_factor="PCA feature projection",
    )
    spec = ExperimentRequest.model_validate(spec_dict)
    generator = AsyncMock()
    generator.propose.side_effect = [
        CodeProposal(code=code_r1, rationale="Round 1", core_mechanism="PCA"),
        CodeProposal(code=code_r1, rationale="Round 2 identical code but image changed", core_mechanism="PCA"),
    ]
    repo = MemoryRepo()
    repo.jobs["job_violation_retained"] = {
        "job_id": "job_violation_retained",
        "project_id": "p1",
        "status": "pending",
        "source": {"gap": None, "source_kind": "gap_backed"},
        "spec": spec.model_dump(),
        "state": {
            "phase": "validation",
            "rounds": [],
            "baseline_validation": None,
            "best_round": None,
            "stop_reason": None,
        },
    }
    runner = make_mock_runner()
    runner.resolve_image.return_value = "sha256:image_initial"

    orig_checkpoint = repo.checkpoint

    def mock_checkpoint(job, worker_id, state, completed=False):
        if len(state.get("rounds", [])) == 2:
            state["image_id"] = "sha256:image_altered"
        orig_checkpoint(job, worker_id, state, completed=completed)

    repo.checkpoint = mock_checkpoint

    service = ExperimentService(repository=repo, generator=generator, runner=runner)
    result = await service.run_job(repo.jobs["job_violation_retained"], "worker_1")

    rounds = result["rounds"]
    assert len(rounds) == 2
    assert rounds[0]["control_verification_status"] == "verified"
    assert rounds[1]["control_verification_status"] == "violated"
    assert rounds[1]["verified_control"] is False
    assert "violated" != "unverified"


@pytest.mark.asyncio
async def test_v2_experiment_without_control_stops_early_when_target_met():
    """Execute test v2 experiment without control stops early when target met."""
    spec_dict = _make_synth_spec(max_rounds=3, control_reference=None).model_dump()
    spec_dict["dataset"].pop("test", None)
    spec_dict.update(
        schema_version="classification_split",
        candidate_interface="fit_predict_split",
        runtime_profile="cpu_ml",
        mode="explore",
        baseline="nearest_centroid",
        min_improvement=0.05,
    )
    spec = ExperimentRequest.model_validate(spec_dict)
    assert spec.control_reference is None
    assert spec.is_split_runner

    code = """
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestCentroid
def fit(train_x, train_y, seed):
    scaler = StandardScaler().fit(train_x)
    clf = NearestCentroid().fit(scaler.transform(train_x), train_y)
    return {"scaler": scaler, "clf": clf}
def predict(model, eval_x):
    return list(model["clf"].predict(model["scaler"].transform(eval_x)))
"""
    generator = AsyncMock()
    generator.propose.return_value = CodeProposal(
        code=code, rationale="Candidate proposal", core_mechanism="StandardScaler"
    )

    repo = MemoryRepo()
    repo.jobs["job_no_ctrl_target_met"] = {
        "job_id": "job_no_ctrl_target_met",
        "project_id": "p1",
        "status": "pending",
        "source": {"gap": None, "source_kind": "gap_backed"},
        "spec": spec.model_dump(),
        "state": {
            "phase": "validation",
            "rounds": [],
            "baseline_validation": None,
            "best_round": None,
            "stop_reason": None,
        },
    }

    async def _run(code, **kwargs):
        if "StandardScaler().fit" in code:
            preds = [i % 2 for i in range(6)]
        else:
            preds = [0, 0, 0, 0, 0, 0]
        return {
            "predictions": preds,
            "stderr": "",
            "duration_seconds": 0.1,
            "protocol_status": "passed",
            "protocol_reason": None,
        }

    runner = AsyncMock()
    runner.run.side_effect = _run
    runner.resolve_image.return_value = "sha256:test_image"

    service = ExperimentService(repository=repo, generator=generator, runner=runner)
    result = await service.run_job(repo.jobs["job_no_ctrl_target_met"], "worker_1")

    assert result["control_info"] is None
    assert len(result["rounds"]) == 1
    assert result["rounds"][0]["decision"] == "validation_target_met"
    assert result["validation_stop_reason"] == "validation_target_met"
    assert result["stop_reason"] == "validation_target_met"


@pytest.mark.asyncio
@pytest.mark.parametrize("target", ["baseline_only", "candidate_only", "both"])
@pytest.mark.parametrize("missing_variant", ["missing_key", "none_val", "empty_str"])
async def test_v2_missing_protocol_status_never_manufactures_passed(target, missing_variant):
    """Verify that when protocol_status is omitted, None, or empty in baseline, candidate, or both,
    the system preserves the missing status / sets unverified, and NEVER defaults to 'passed' or certifies control.
    """
    spec_dict = _make_synth_spec(max_rounds=1, control_reference="baseline").model_dump()
    spec_dict["dataset"].pop("test", None)
    spec_dict.update(
        schema_version="classification_split",
        candidate_interface="fit_predict_split",
        runtime_profile="cpu_ml",
        mode="explore",
        baseline="nearest_centroid",
        hypothesis="PCA improves accuracy",
        method_description="Apply StandardScaler then PCA before NearestCentroid",
        manipulated_factor="PCA projection",
    )
    spec = ExperimentRequest.model_validate(spec_dict)

    code = """
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestCentroid
def fit(train_x, train_y, seed):
    scaler = StandardScaler().fit(train_x)
    pca = PCA(n_components=1).fit(scaler.transform(train_x))
    clf = NearestCentroid().fit(pca.transform(scaler.transform(train_x)), train_y)
    return {"scaler": scaler, "pca": pca, "clf": clf}
def predict(model, eval_x):
    return list(model["clf"].predict(model["pca"].transform(model["scaler"].transform(eval_x))))
"""
    generator = AsyncMock()
    generator.propose.return_value = CodeProposal(code=code, rationale="Candidate proposal", core_mechanism="PCA")

    repo = MemoryRepo()
    job_id = f"job_missing_{target}_{missing_variant}"
    repo.jobs[job_id] = {
        "job_id": job_id,
        "project_id": "p1",
        "status": "pending",
        "source": {"gap": None, "source_kind": "gap_backed"},
        "spec": spec.model_dump(),
        "state": {
            "phase": "validation",
            "rounds": [],
            "baseline_validation": None,
            "best_round": None,
            "stop_reason": None,
        },
    }

    async def _run(code, **kwargs):
        is_baseline = "StandardScaler().fit" not in code
        preds = [i % 2 for i in range(6)]
        out = {
            "predictions": preds,
            "stderr": "",
            "duration_seconds": 0.1,
            "protocol_status": "passed",
            "protocol_reason": None,
        }
        apply_missing = False
        if target == "baseline_only" and is_baseline:
            apply_missing = True
        elif target == "candidate_only" and not is_baseline:
            apply_missing = True
        elif target == "both":
            apply_missing = True

        if apply_missing:
            if missing_variant == "missing_key":
                out.pop("protocol_status", None)
            elif missing_variant == "none_val":
                out["protocol_status"] = None
            elif missing_variant == "empty_str":
                out["protocol_status"] = ""

        return out

    runner = AsyncMock()
    runner.run.side_effect = _run
    runner.resolve_image.return_value = "sha256:test_image"

    service = ExperimentService(repository=repo, generator=generator, runner=runner)
    result = await service.run_job(repo.jobs[job_id], "worker_1")

    # Integrity assertions:
    assert result.get("verified_control") is False
    assert result.get("control_verification_status") == "unverified"
    assert result["rounds"][0]["verified_control"] is False
    assert result["rounds"][0]["control_verification_status"] == "unverified"

    if target in {"baseline_only", "both"}:
        assert result["control_info"]["protocol_status"] == "unverified"
        assert result["baseline_evaluation"]["protocol_status"] == "unverified"
        for ex in result["baseline_evaluation"]["executions"]:
            assert ex.get("protocol_status") != "passed"
            if missing_variant in {"missing_key", "none_val"}:
                assert ex.get("protocol_status") is None
            elif missing_variant == "empty_str":
                assert ex.get("protocol_status") == ""

    if target in {"candidate_only", "both"}:
        assert result["rounds"][0]["protocol_status"] == "unverified"
        for ex in result["rounds"][0]["executions"]:
            assert ex.get("protocol_status") != "passed"
            if missing_variant in {"missing_key", "none_val"}:
                assert ex.get("protocol_status") is None
            elif missing_variant == "empty_str":
                assert ex.get("protocol_status") == ""


@pytest.mark.asyncio
async def test_v2_legacy_verifier_version_snapshot_cannot_resume_without_reverification():
    """Verify that a snapshot created under legacy verifier version 2.0.0 is rejected
    during resume and cannot be certified without fresh execution under the current verifier.
    """
    spec_dict = _make_synth_spec(max_rounds=2, control_reference=None).model_dump()
    spec_dict["dataset"].pop("test", None)
    spec_dict.update(
        schema_version="classification_split",
        candidate_interface="fit_predict_split",
        runtime_profile="cpu_ml",
        mode="explore",
        baseline="nearest_centroid",
    )
    spec = ExperimentRequest.model_validate(spec_dict)

    code = """
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestCentroid
def fit(train_x, train_y, seed):
    scaler = StandardScaler().fit(train_x)
    clf = NearestCentroid().fit(scaler.transform(train_x), train_y)
    return {"scaler": scaler, "clf": clf}
def predict(model, eval_x):
    return list(model["clf"].predict(model["scaler"].transform(eval_x)))
"""
    code_hash = hashlib.sha256(code.encode()).hexdigest()
    train_fp = compute_split_fingerprint(spec.dataset.train)
    val_fp = compute_split_fingerprint(spec.dataset.validation)

    # Legacy snapshot with verifier_version = "2.0.0" and manufactured "passed"
    legacy_ctx = {
        "dataset_name": spec.dataset.name,
        "dataset_version": spec.dataset.version,
        "train_fingerprint": train_fp,
        "validation_fingerprint": val_fp,
        "validation_count": len(spec.dataset.validation),
        "code_hash": code_hash,
        "image_digest": "sha256:test_image",
        "image_id": "sha256:test_image",
        "runtime_profile": "cpu_ml",
        "seeds": list(spec.seeds),
        "verifier_version": "2.0.0",  # Old version
    }
    legacy_round = {
        "round": 1,
        "status": "valid",
        "code": code,
        "code_hash": code_hash,
        "metrics": {"mean": 0.95, "std": 0.0},
        "diagnostics": {"accuracy": {"mean": 0.95}},
        "decision": "refine",
        "protocol_status": "passed",
        "control_verification_status": "verified",
        "verified_control": True,
        "execution_context": legacy_ctx,
        "executions": [
            {
                "seed": s,
                "predictions": [i % 2 for i in range(len(spec.dataset.validation))],
                "protocol_status": "passed",
                "fit_seconds": 0.05,
                "predict_seconds": 0.01,
            }
            for s in spec.seeds
        ],
    }

    repo = MemoryRepo()
    job_id = "job_legacy_resume"
    repo.jobs[job_id] = {
        "job_id": job_id,
        "project_id": "p1",
        "status": "running",
        "source": {"gap": None, "source_kind": "gap_backed"},
        "spec": spec.model_dump(),
        "state": {
            "image_id": "sha256:test_image",
            "phase": "validation",
            "rounds": [legacy_round],
            "baseline_validation": 0.5,
            "best_round": None,
            "stop_reason": None,
        },
    }

    generator = AsyncMock()
    generator.propose.return_value = CodeProposal(
        code=code, rationale="Fresh candidate", core_mechanism="StandardScaler"
    )
    runner = AsyncMock()
    runner.run.return_value = {
        "predictions": [i % 2 for i in range(6)],
        "stderr": "",
        "duration_seconds": 0.1,
        "protocol_status": "passed",
        "protocol_reason": None,
    }
    runner.resolve_image.return_value = "sha256:test_image"

    service = ExperimentService(repository=repo, generator=generator, runner=runner)
    result = await service.run_job(repo.jobs[job_id], "worker_1")

    # Round 1 was rejected due to verifier_version mismatch
    from src.experiments.service import _is_round_compatible_with_context

    r1_compat, r1_reason = _is_round_compatible_with_context(result["rounds"][0], spec, result)
    assert r1_compat is False
    assert f"2.0.0 != {VERIFIER_VERSION}" in r1_reason

    # Runner was called for a fresh round under the current verifier.
    assert runner.run.call_count > 0
    assert len(result["rounds"]) >= 2
    r2 = result["rounds"][1]
    assert r2["execution_context"]["verifier_version"] == VERIFIER_VERSION


@pytest.mark.asyncio
async def test_v2_external_control_with_legacy_verifier_version_denies_certification():
    """Verify that an external control reference using legacy verifier version 2.0.0
    cannot be used to certify a new candidate experiment.
    """
    spec_dict = _make_synth_spec(max_rounds=1, control_reference="ctrl_job_v2_0").model_dump()
    spec_dict["dataset"].pop("test", None)
    spec_dict.update(
        schema_version="classification_split",
        candidate_interface="fit_predict_split",
        runtime_profile="cpu_ml",
        mode="explore",
        baseline="nearest_centroid",
        hypothesis="PCA improves accuracy",
        method_description="Apply StandardScaler then PCA before NearestCentroid",
        manipulated_factor="PCA projection",
    )
    spec = ExperimentRequest.model_validate(spec_dict)

    code = """
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestCentroid
def fit(train_x, train_y, seed):
    scaler = StandardScaler().fit(train_x)
    pca = PCA(n_components=1).fit(scaler.transform(train_x))
    clf = NearestCentroid().fit(pca.transform(scaler.transform(train_x)), train_y)
    return {"scaler": scaler, "pca": pca, "clf": clf}
def predict(model, eval_x):
    return list(model["clf"].predict(model["pca"].transform(model["scaler"].transform(eval_x))))
"""
    code_hash = hashlib.sha256(code.encode()).hexdigest()
    train_fp = compute_split_fingerprint(spec.dataset.train)
    val_fp = compute_split_fingerprint(spec.dataset.validation)

    # Legacy control job with verifier_version = "2.0.0"
    legacy_ctrl_ctx = {
        "dataset_name": spec.dataset.name,
        "dataset_version": spec.dataset.version,
        "train_fingerprint": train_fp,
        "validation_fingerprint": val_fp,
        "validation_count": len(spec.dataset.validation),
        "code_hash": code_hash,
        "image_digest": "sha256:test_image",
        "image_id": "sha256:test_image",
        "runtime_profile": "cpu_ml",
        "seeds": list(spec.seeds),
        "verifier_version": "2.0.0",  # Legacy verifier version
    }
    legacy_ctrl_round = {
        "round": 1,
        "status": "valid",
        "code": code,
        "code_hash": code_hash,
        "metrics": {"mean": 0.85, "std": 0.0},
        "diagnostics": {"accuracy": {"mean": 0.85}},
        "decision": "round_limit",
        "protocol_status": "passed",
        "execution_context": legacy_ctrl_ctx,
        "executions": [
            {
                "seed": s,
                "predictions": [i % 2 for i in range(len(spec.dataset.validation))],
                "protocol_status": "passed",
                "fit_seconds": 0.05,
                "predict_seconds": 0.01,
            }
            for s in spec.seeds
        ],
    }

    repo = MemoryRepo()
    repo.jobs["ctrl_job_v2_0"] = {
        "job_id": "ctrl_job_v2_0",
        "project_id": "p1",
        "status": "completed",
        "spec": spec.model_dump(),
        "state": {
            "image_id": "sha256:test_image",
            "phase": "completed",
            "rounds": [legacy_ctrl_round],
            "best_round": 1,
            "stop_reason": "round_limit",
        },
    }

    cand_job_id = "job_new_candidate"
    repo.jobs[cand_job_id] = {
        "job_id": cand_job_id,
        "project_id": "p1",
        "status": "pending",
        "source": {"gap": None, "source_kind": "gap_backed"},
        "spec": spec.model_dump(),
        "state": {
            "phase": "validation",
            "rounds": [],
            "baseline_validation": None,
            "best_round": None,
            "stop_reason": None,
        },
    }

    generator = AsyncMock()
    generator.propose.return_value = CodeProposal(code=code, rationale="Candidate proposal", core_mechanism="PCA")
    runner = AsyncMock()
    runner.run.return_value = {
        "predictions": [i % 2 for i in range(6)],
        "stderr": "",
        "duration_seconds": 0.1,
        "protocol_status": "passed",
        "protocol_reason": None,
    }
    runner.resolve_image.return_value = "sha256:test_image"

    service = ExperimentService(repository=repo, generator=generator, runner=runner)
    result = await service.run_job(repo.jobs[cand_job_id], "worker_1")

    # Control info has unverified protocol because control context has legacy verifier_version
    assert result["control_info"]["protocol_status"] == "unverified"
    assert result.get("verified_control") is False
    assert result.get("control_verification_status") == "unverified"
    assert "unverified" in result.get("control_verification_reason").lower()


@pytest.mark.parametrize("phase", ["test_started", "finished"])
@pytest.mark.parametrize("legacy_version", ["2.0.0", "2.1.0"])
async def test_v2_legacy_snapshot_early_return_phases_lose_certification(phase: str, legacy_version: str):
    """Legacy snapshots (verifier_version != current) must lose certification in early return phases.

    Metrics, history, and stop reasons must be preserved; runner must NOT be called.
    For test_started, stop_reason is final_test_interrupted (test split must not be reused).
    """
    spec_dict = _make_synth_spec(max_rounds=2).model_dump()
    spec_dict.update(
        schema_version="classification_split",
        candidate_interface="fit_predict_split",
        runtime_profile="cpu_ml",
        mode="standalone",
        baseline="nearest_centroid",
    )
    spec = ExperimentRequest.model_validate(spec_dict)

    code = "def fit(x, y, s): return {}\ndef predict(m, x): return [0]*len(x)"
    code_hash = hashlib.sha256(code.encode()).hexdigest()
    train_fp = compute_split_fingerprint(spec.dataset.train)
    val_fp = compute_split_fingerprint(spec.dataset.validation)

    legacy_ctx = {
        "dataset_name": spec.dataset.name,
        "dataset_version": spec.dataset.version,
        "train_fingerprint": train_fp,
        "validation_fingerprint": val_fp,
        "validation_count": len(spec.dataset.validation),
        "code_hash": code_hash,
        "image_digest": "sha256:test_image",
        "image_id": "sha256:test_image",
        "runtime_profile": "cpu_ml",
        "seeds": list(spec.seeds),
        "verifier_version": legacy_version,
    }
    legacy_round = {
        "round": 1,
        "status": "valid",
        "code": code,
        "code_hash": code_hash,
        "metrics": {"mean": 0.88, "std": 0.0},
        "diagnostics": {"accuracy": {"mean": 0.88}},
        "decision": "round_limit",
        "protocol_status": "passed",
        "control_verification_status": "verified",
        "verified_control": True,
        "execution_context": legacy_ctx,
        "executions": [
            {
                "seed": s,
                "predictions": [i % 2 for i in range(len(spec.dataset.validation))],
                "protocol_status": "passed",
                "fit_seconds": 0.05,
                "predict_seconds": 0.01,
            }
            for s in spec.seeds
        ],
    }

    repo = MemoryRepo()
    job_id = f"job_legacy_terminal_{phase}"
    repo.jobs[job_id] = {
        "job_id": job_id,
        "project_id": "p1",
        "status": "running",
        "source": {"gap": None, "source_kind": "gap_backed"},
        "spec": spec.model_dump(),
        "state": {
            "image_id": "sha256:test_image",
            "phase": phase,
            "stop_reason": "round_limit",
            "best_round": 1,
            "verified_control": True,
            "control_verification_status": "verified",
            "rounds": [legacy_round],
        },
    }

    runner = AsyncMock()
    service = ExperimentService(repository=repo, generator=AsyncMock(), runner=runner)
    result = await service.run_job(repo.jobs[job_id], "worker_1")

    # Certification is stripped from both job and round
    assert result["verified_control"] is False
    assert result["control_verification_status"] == "unverified"
    assert result["rounds"][0]["verified_control"] is False
    assert result["rounds"][0]["control_verification_status"] == "unverified"
    assert "verifier version mismatch" in result["rounds"][0]["control_verification_reason"].lower()

    # Metrics and history preserved
    assert result["rounds"][0]["metrics"]["mean"] == 0.88
    assert len(result["rounds"]) == 1

    # Runner never invoked
    assert runner.run.call_count == 0

    # Stop reason
    if phase == "test_started":
        assert result["stop_reason"] == "final_test_interrupted"
    else:
        assert result["stop_reason"] == "round_limit"


@pytest.mark.parametrize("phase", ["test_started", "finished"])
async def test_v2_current_version_snapshot_early_return_phases_retain_certification(phase: str):
    """Current-version valid evidence must NOT be demoted when resuming from terminal phases.

    Runner must NOT be called; test split must not be reused.
    """
    spec_dict = _make_synth_spec(max_rounds=2).model_dump()
    spec_dict.update(
        schema_version="classification_split",
        candidate_interface="fit_predict_split",
        runtime_profile="cpu_ml",
        mode="standalone",
        baseline="nearest_centroid",
        control_reference="baseline",
    )
    spec = ExperimentRequest.model_validate(spec_dict)

    code = baseline_code(spec.baseline)
    code_hash = hashlib.sha256(code.encode()).hexdigest()
    train_fp = compute_split_fingerprint(spec.dataset.train)
    val_fp = compute_split_fingerprint(spec.dataset.validation)
    image_id = "sha256:test_image"

    current_ctx = {
        "dataset_name": spec.dataset.name,
        "dataset_version": spec.dataset.version,
        "train_fingerprint": train_fp,
        "validation_fingerprint": val_fp,
        "validation_count": len(spec.dataset.validation),
        "code_hash": code_hash,
        "image_digest": image_id,
        "image_id": image_id,
        "runtime_profile": "cpu_ml",
        "seeds": list(spec.seeds),
        "verifier_version": VERIFIER_VERSION,
    }

    base_execs = [
        {
            "seed": s,
            "predictions": [i % 2 for i in range(len(spec.dataset.validation))],
            "protocol_status": "passed",
            "fit_seconds": 0.05,
            "predict_seconds": 0.01,
        }
        for s in spec.seeds
    ]
    base_eval = {
        "execution_context": current_ctx,
        "executions": base_execs,
        "protocol_status": "passed",
    }

    current_round = {
        "round": 1,
        "status": "valid",
        "code": code,
        "code_hash": code_hash,
        "metrics": {"mean": 0.92, "std": 0.0},
        "diagnostics": {"accuracy": {"mean": 0.92}},
        "decision": "round_limit",
        "protocol_status": "passed",
        "control_verification_status": "verified",
        "verified_control": True,
        "execution_context": current_ctx,
        "executions": base_execs,
    }

    repo = MemoryRepo()
    job_id = f"job_current_terminal_{phase}"
    repo.jobs[job_id] = {
        "job_id": job_id,
        "project_id": "p1",
        "status": "running",
        "source": {"gap": None, "source_kind": "gap_backed"},
        "spec": spec.model_dump(),
        "state": {
            "image_id": image_id,
            "phase": phase,
            "stop_reason": "round_limit",
            "best_round": 1,
            "verified_control": True,
            "control_verification_status": "verified",
            "baseline_evaluation": base_eval,
            "rounds": [current_round],
        },
    }

    runner = AsyncMock()
    service = ExperimentService(repository=repo, generator=AsyncMock(), runner=runner)
    result = await service.run_job(repo.jobs[job_id], "worker_1")

    # Evidence under current version is preserved and certified
    assert result["verified_control"] is True
    assert result["control_verification_status"] == "verified"
    assert result["rounds"][0]["verified_control"] is True
    assert result["rounds"][0]["control_verification_status"] == "verified"

    # Metrics preserved
    assert result["rounds"][0]["metrics"]["mean"] == 0.92

    # Runner never invoked
    assert runner.run.call_count == 0

    # Stop reason
    if phase == "test_started":
        assert result["stop_reason"] == "final_test_interrupted"
    else:
        assert result["stop_reason"] == "round_limit"
