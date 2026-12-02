"""Offline acceptance of metadata-only registration and multi-dataset policy."""

import copy
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pandas as pd
import pytest

from src.experiments.preflight import check_preflight_compatibility
from src.research_programs import manuscript, rigor, stats
from src.research_programs.dataset_properties import describe_dataset, rotation_probe
from src.research_programs.dataset_sources.openml import register_openml
from src.research_programs.schemas import ResearchPlan
from src.research_programs.service import ResearchProgramService
from src.research_programs.tuning import tuning_refusal
from tests.test_services.test_manuscript_and_rigor import FakeRepo, program, trial


def source(n_features=3):
    x = pd.DataFrame(np.random.default_rng(4).normal(size=(100, n_features)))
    x.columns = [f"f{i}" for i in range(n_features)]
    return SimpleNamespace(
        data=x,
        target=pd.Series(["negative", "positive"] * 50),
        details={"name": "fixture", "version": "1", "md5_checksum": "fixture-md5"},
    )


class RegistrationRepo:
    def __init__(self):
        self.registered = []

    def register_dataset(self, project, dataset):
        self.registered.append(dataset.model_dump(mode="json"))
        return {"dataset_id": "fixture-dataset"}


def test_registration_deterministic_provenance_and_no_payload_leak(caplog, capsys):
    repo = RegistrationRepo()

    def fetcher(**kwargs):
        return source()

    a = register_openml(repo, "p", 1, fetcher=fetcher)
    b = register_openml(repo, "p", 1, fetcher=fetcher)
    assert a == b and repo.registered[0] == repo.registered[1]
    assert a["rows"] == {"train": 60, "validation": 20, "test": 20}
    provenance = json.loads(repo.registered[0]["provenance"])
    assert provenance["openml_id"] == 1 and provenance["split_seed"] == 42
    assert provenance["version"] == "1" and provenance["source_sha256"]
    assert provenance["preprocessing"]["labels"] == {"negative": 0, "positive": 1}
    public = json.dumps(a) + caplog.text + capsys.readouterr().out
    for row in repo.registered[0]["test"]:
        assert row["sample_id"] not in public
        assert str(row["features"]) not in public


def test_feature_cap_stops_before_registration():
    repo = RegistrationRepo()
    with pytest.raises(ValueError, match="128"):
        register_openml(repo, "p", 1, fetcher=lambda **kwargs: source(129))
    assert repo.registered == []


class TrainOnly(dict):
    def __getitem__(self, key):
        assert key == "train", "Attempt to read a non-training split"
        return super().__getitem__(key)


def fixture_train():
    s = source()
    return TrainOnly(train=[{"features": row.tolist(), "label": i % 2} for i, row in enumerate(s.data.to_numpy())])


def test_properties_only_access_train_and_are_deterministic():
    data = fixture_train()
    assert describe_dataset(data) == describe_dataset(data)
    probe = rotation_probe(data)
    assert probe == rotation_probe(data)
    assert probe["split"] == "train" and probe["folds"] == 3


def test_sign_test_counts_datasets_not_replicates():
    rows = [
        {"dataset_id": f"d{i}", "method_family": family, "valid": True, "mean": score, "trial_kind": "main"}
        for i in range(4)
        for family, score in (("A", 0.8), ("B", 0.6))
    ]
    result = stats.cross_dataset_comparisons(rows + [dict(rows[0], mean=0.99)])[0]
    assert result["n"] == 4 and result["wins"] == 4 and result["losses"] == 0
    assert result["mean_diff"] == pytest.approx(0.2)
    assert result["p_value"] == 0.125


def test_rigor_requires_each_family_on_each_dataset():
    trials = [dict(trial(f"{family}{d}", family), dataset_id=f"d{d}") for family in ("A", "B") for d in range(3)]
    p = program(trials, rigor_min_datasets=3, rigor_min_ablation_trials=0)
    assert rigor.status(p)["met"]
    trials.pop()
    assert not rigor.status(p)["met"]


def plan(**kwargs):
    return ResearchPlan(
        action="experiment",
        reason="Test a concrete design",
        evidence_ids=["ds1"],
        dataset_id="ds1",
        method_family="MLPClassifier",
        **kwargs,
    )


def test_tuning_cap_and_incumbent_scope():
    trials = [trial(f"j{i}", "MLPClassifier") for i in range(3)]
    for t in trials:
        t["incumbent_comparison"] = {"candidate_score": 0.8, "beat_incumbent": False, "incumbent_job_id": "baseline"}
    p = program(trials)
    assert "tuning_cap" in tuning_refusal(p, plan())
    assert tuning_refusal(p, plan(trial_kind="analysis")) is None
    p["state"]["incumbents"] = {"ds1": {"job_id": "new"}}
    assert tuning_refusal(p, plan()) is None


@pytest.mark.parametrize("family", ["XGBClassifier", "MLPClassifier"])
def test_preflight_model_keywords(family):
    module = "xgboost" if family == "XGBClassifier" else "sklearn.neural_network"
    template = f"""from {module} import {family}
def fit(train_x, train_y, seed):
    model = {family}(%s)
    model.fit(train_x, train_y)
    return model
def predict(model, eval_x):
    return model.predict(eval_x)
"""
    assert (
        check_preflight_compatibility(template % "random_state=42", train_metadata={"n_features": 3})["status"]
        != "invalid"
    )
    assert (
        check_preflight_compatibility(template % "not_a_parameter=1", train_metadata={"n_features": 3})["status"]
        == "invalid"
    )


def test_no_pairing_between_datasets():
    rows = [manuscript._trial_row(dict(trial(f"j{i}", "A"), dataset_id=f"d{i}"), 0.5) for i in range(2)]
    assert not manuscript._statistics(rows)["comparisons"]


@pytest.mark.asyncio
async def test_baseline_each_dataset_and_legacy(monkeypatch):
    from src.research_programs import baseline

    result = {"validation_metrics": {"accuracy": 0.5}}
    runner = AsyncMock(return_value=result)
    monkeypatch.setattr(baseline, "run_baseline_development_v2", runner)
    repo = FakeRepo()
    repo.dataset = lambda project, dataset_id: fixture_train()
    for ids in (["ds1"], ["ds1", "ds2"]):
        p = program([], baseline_dataset_ids=ids[1:], experiment_schema_version="classification_split")
        p["state"].pop("baseline_result")
        p["state"]["phase"] = "baseline"
        service = ResearchProgramService(repo, literature=object(), advisor=object(), experiments=object())
        for _ in ids:
            await service.tick(p)
        assert set(p["state"]["baseline_results"]) == set(ids)
        assert p["state"]["baseline_result"] == result
        assert p["state"]["phase"] == "scope"


@pytest.mark.external
def test_openml_optional_network():
    summary = register_openml(RegistrationRepo(), "p", 61)
    assert summary["openml_id"] == 61


def development_fixture():
    rows = fixture_train()["train"]
    tagged = [{"sample_id": f"s{i}", **r} for i, r in enumerate(rows)]
    return {
        "name": "fixture",
        "version": "1",
        "provenance": "synthetic offline fixture",
        "train": tagged[:60],
        "validation": tagged[60:],
    }


@pytest.mark.asyncio
async def test_plan_expands_with_shared_identity_and_budget():
    repo = FakeRepo()
    repo.dataset = lambda project, dataset_id: development_fixture()
    repo.catalog = lambda project: [{"dataset_id": d} for d in ("ds1", "ds2")]
    p = program(
        [],
        max_experiments=2,
        max_advisor_calls=10,
        experiments_per_question=2,
        experiment_rounds=1,
        min_improvement=0.02,
        experiment_schema_version="classification_split",
    )
    p["state"]["usage"]["advisor_calls"] = 0
    p["state"]["cycles"][0].update(
        question="A scientific question",
        report_version_id="r1",
        gaps=[{"gap_id": "g1", "verification_status": "not_refuted_by_counter_search"}],
    )
    advisor = SimpleNamespace(
        plan=AsyncMock(
            return_value=ResearchPlan(
                action="experiment",
                reason="Evaluate same design on both datasets",
                evidence_ids=["ds1"],
                dataset_ids=["ds1", "ds2"],
                gap_id="g1",
                method_family="MLPClassifier",
                hypothesis="The tested mechanism changes classification accuracy",
                method_description="MLPClassifier with fixed learning rate and fixed seeds",
            )
        )
    )
    service = ResearchProgramService(repo, literature=object(), advisor=advisor, experiments=object())
    limited = json.loads(json.dumps(p))
    limited["mission"]["max_experiments"] = 1
    await service.tick(limited)
    assert limited["state"]["usage"]["experiments"] == 0
    assert limited["state"]["cycles"][0]["experiments"] == []
    advisor.plan.reset_mock()
    await service.tick(p)
    assert p["state"]["phase"] == "experiment_dispatch"
    p["state"]["phase"] = "decide"  # First child has completed; consume the already approved next dataset.
    await service.tick(p)
    trials = p["state"]["cycles"][0]["experiments"]
    assert [t["dataset_id"] for t in trials] == ["ds1", "ds2"]
    assert len({t["spec"]["plan_identity"] for t in trials}) == 1
    assert p["state"]["usage"]["experiments"] == 2
    assert advisor.plan.await_count == 1


@pytest.mark.asyncio
async def test_tuning_refusal_records_policy_without_spending_experiment():
    trials = [trial(f"j{i}", "MLPClassifier") for i in range(3)]
    for t in trials:
        t["incumbent_comparison"] = {"candidate_score": 0.8, "beat_incumbent": False, "incumbent_job_id": "baseline"}
    p = program(trials, experiments_per_question=10, max_advisor_calls=10)
    p["state"]["cycles"][0]["question"] = "A scientific question"
    p["state"]["usage"]["advisor_calls"] = 0
    advisor = SimpleNamespace(plan=AsyncMock(return_value=plan()))
    service = ResearchProgramService(FakeRepo(), literature=object(), advisor=advisor, experiments=object())
    await service.tick(p)
    assert p["state"]["usage"]["experiments"] == 3
    assert "tuning_cap" in p["state"]["rigor_feedback"]
    assert p["state"]["policy_events"]


def test_openml_registration_repository_idempotence(postgres_test_url):
    from tests.test_services.test_research_programs import setup_program

    repository, p, *_ = setup_program(postgres_test_url)
    first = register_openml(repository, p["project_id"], 1, fetcher=lambda **kwargs: source())
    second = register_openml(repository, p["project_id"], 1, fetcher=lambda **kwargs: source())
    assert first == second
    catalog = repository.catalog(p["project_id"])
    assert sum(row["dataset_id"] == first["dataset_id"] for row in catalog) == 1


# ---------------------------------------------------------------- reviewer fixes


def _block_sklearn(monkeypatch):
    import builtins

    real = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name == "sklearn" or name.startswith("sklearn."):
            raise ImportError("sklearn unavailable in this interpreter")
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)


@pytest.mark.asyncio
async def test_legacy_single_dataset_baseline_without_sklearn(monkeypatch):
    repo = FakeRepo()
    repo.dataset = lambda project, dataset_id: development_fixture()
    p = program([])  # legacy mission: baseline_dataset_id only, classification_single
    p["state"].pop("baseline_result")
    p["state"]["phase"] = "baseline"
    _block_sklearn(monkeypatch)
    service = ResearchProgramService(repo, literature=object(), advisor=object(), experiments=object())
    await service.tick(p)
    state = p["state"]
    assert state["phase"] == "scope"
    assert state["baseline_result"]["validation_metrics"]["accuracy"] is not None
    assert "dataset_properties" not in state and not state.get("per_dataset_incumbents")


@pytest.mark.asyncio
async def test_multi_dataset_baseline_survives_property_failure(monkeypatch):
    from src.research_programs import baseline

    monkeypatch.setattr(
        baseline, "run_baseline_development_v2", AsyncMock(return_value={"validation_metrics": {"accuracy": 0.5}})
    )
    repo = FakeRepo()
    repo.dataset = lambda project, dataset_id: development_fixture()
    p = program([], baseline_dataset_ids=["ds2"], experiment_schema_version="classification_split")
    p["state"].pop("baseline_result")
    p["state"]["phase"] = "baseline"
    _block_sklearn(monkeypatch)
    service = ResearchProgramService(repo, literature=object(), advisor=object(), experiments=object())
    await service.tick(p)
    await service.tick(p)
    state = p["state"]
    assert state["phase"] == "scope" and set(state["baseline_results"]) == {"ds1", "ds2"}
    assert all(
        v["status"] == "unavailable" and "ImportError" in v["reason"] for v in state["dataset_properties"].values()
    )


@pytest.mark.asyncio
async def test_analysis_trial_counts_budget_reads_train_only_and_reaches_manuscript():
    repo = FakeRepo()
    seen = []

    def dataset(project, dataset_id, *, program_id=None):
        seen.append(program_id)
        return fixture_train()  # raises if anything but "train" is read

    repo.dataset = dataset
    trials = [dict(trial(f"j{i}", "MLPClassifier"), dataset_id="ds1") for i in range(2)]
    p = program(
        trials,
        experiments_per_question=10,
        max_advisor_calls=10,
        max_experiments=10,
        baseline_dataset_ids=["ds1"],
        enable_rotation_probe=True,
    )
    p["state"]["cycles"][0]["question"] = "A scientific question"
    p["state"]["usage"]["advisor_calls"] = 0
    advisor = SimpleNamespace(plan=AsyncMock(return_value=plan(trial_kind="analysis")))
    service = ResearchProgramService(repo, literature=object(), advisor=advisor, experiments=object())
    await service.tick(p)
    state = p["state"]
    assert state["usage"]["experiments"] == 3 and state["phase"] == "plan"
    assert seen == [None]  # development access only; never the confirmation path
    analysis = state["cycles"][0]["experiments"][-1]
    assert analysis["trial_kind"] == "analysis" and analysis["dataset_id"] == "ds1"
    props = state["dataset_properties"]["ds1"]
    assert props["split"] == "train" and props["rotation_probe"]["status"] == "completed"
    assert rigor.method_family(analysis) is None
    report = {"terminal_status": "completed", "is_exploratory": True, "rigor": rigor.status(p)}
    p["state"]["per_dataset_incumbents"] = True
    pk = manuscript.build_evidence_pack(p, report, FakeRepo().catalog("pr1"))
    md = manuscript.compose(pk, {})["manuscript"]
    assert "Dataset properties (train split only)" in md
    assert not any(c["a"] == "unknown" or c["b"] == "unknown" for c in pk["cross_dataset"])


@pytest.mark.asyncio
async def test_tuning_refusal_consumes_an_advisor_call():
    trials = [trial(f"j{i}", "MLPClassifier") for i in range(3)]
    for t in trials:
        t["incumbent_comparison"] = {"candidate_score": 0.8, "beat_incumbent": False, "incumbent_job_id": "baseline"}
    p = program(trials, experiments_per_question=10, max_advisor_calls=2)
    p["state"]["cycles"][0]["question"] = "A scientific question"
    p["state"]["usage"]["advisor_calls"] = 0
    advisor = SimpleNamespace(plan=AsyncMock(return_value=plan()))
    service = ResearchProgramService(FakeRepo(), literature=object(), advisor=advisor, experiments=object())
    await service.tick(p)
    await service.tick(p)
    assert p["state"]["usage"]["advisor_calls"] == 2
    assert len([e for e in p["state"]["policy_events"] if e["effective"] == "analysis_required"]) == 2
    await service.tick(p)  # advisor budget exhausted: the refusal loop is bounded
    assert advisor.plan.await_count == 2
    assert p["state"]["usage"]["experiments"] == 3


def _run_wrapper(tmp_path, code, extra_path=None):
    import os
    import subprocess
    import sys
    from pathlib import Path

    wrapper = Path("src/experiments/sandbox/fit_predict_split.py").resolve()
    payload = {
        "code": code,
        "train_x": [[0.0], [1.0], [0.1], [0.9]],
        "train_y": [0, 1, 0, 1],
        "eval_x": [[0.0], [1.0]],
        "seed": 1,
    }
    env = {**os.environ, "PYTHONPATH": str(extra_path) if extra_path else ""}
    out = subprocess.run(
        [sys.executable, str(wrapper)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        env=env,
        cwd=tmp_path,
        timeout=60,
    )
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout.strip().splitlines()[-1]), out.stderr


STDLIB_CANDIDATE = """
def fit(train_x, train_y, seed):
    return sorted(zip(train_x, train_y))
def predict(model, eval_x):
    return [min(model, key=lambda r: abs(r[0][0] - x[0]))[1] for x in eval_x]
"""


def test_wrapper_runs_without_xgboost(tmp_path):
    result, _ = _run_wrapper(tmp_path, STDLIB_CANDIDATE)
    assert result["protocol_status"] == "passed" and result["predictions"] == [0, 1]


def test_wrapper_forces_single_thread_xgboost(tmp_path):
    fake = tmp_path / "fake"
    (fake / "xgboost").mkdir(parents=True)
    (fake / "xgboost" / "__init__.py").write_text(
        "class XGBModel:\n"
        "    def __init__(self, n_jobs=None):\n        self.n_jobs = n_jobs\n"
        "    def get_xgb_params(self):\n        return {'n_jobs': self.n_jobs}\n"
    )
    code = (
        STDLIB_CANDIDATE
        + """
import sys
from xgboost import XGBModel
m = XGBModel(n_jobs=8)
print("PARAMS", sorted(m.get_xgb_params().items()), m.n_jobs, file=sys.stderr)
"""
    )
    result, stderr = _run_wrapper(tmp_path, code, extra_path=fake)
    assert result["protocol_status"] == "passed"
    assert "PARAMS [('device', 'cpu'), ('n_jobs', 1), ('nthread', 1)] 1" in stderr


def test_provenance_limit_reports_reason_without_values():
    s = source()
    s.data["cat"] = [f"category-value-{i:03d}-" + "x" * 40 for i in range(100)]
    with pytest.raises(ValueError) as err:
        register_openml(RegistrationRepo(), "p", 1, fetcher=lambda **kwargs: s)
    message = str(err.value)
    assert "2000-character" in message and "1 ordinal-encoded categorical features" in message
    assert "category-value" not in message


def test_planned_xgboost_design_matches_observed_estimator():
    from src.experiments.design_analysis import (
        extract_design_fingerprint,
        match_planned_vs_observed,
        parse_planned_design,
    )

    code = (
        "from xgboost import XGBClassifier\n"
        "def fit(train_x, train_y, seed):\n    return XGBClassifier(random_state=seed).fit(train_x, train_y)\n"
        "def predict(model, eval_x):\n    return model.predict(eval_x)\n"
    )
    planned = parse_planned_design({"method_description": "XGBoost classifier with default settings"})
    assert planned["estimators"] == ["XGBClassifier"]
    assert match_planned_vs_observed(planned, extract_design_fingerprint(code))[0] == "matched"


def _multi_pack(cross=True):
    rows = [
        dict(trial(f"{f}{d}", f, mean=m), dataset_id=f"d{d}") for d in range(3) for f, m in (("A", 0.8), ("B", 0.7))
    ]
    p = program(rows, rigor_min_ablation_trials=0)
    p["state"]["per_dataset_incumbents"] = True
    catalog = [
        {"dataset_id": f"d{d}", "name": "D", "version": "1", "train_rows": 10, "validation_rows": 5, "features": 2}
        for d in range(3)
    ]
    pk = manuscript.build_evidence_pack(p, {"terminal_status": "completed", "rigor": rigor.status(p)}, catalog)
    if not cross:
        pk["cross_dataset"] = []
    return pk


def test_cross_dataset_claims_need_the_cross_dataset_test():
    pk = _multi_pack()
    test_id = pk["cross_dataset"][0]["id"]
    assert pk["cross_dataset"][0]["n"] == 3 and pk["cross_dataset"][0]["wins"] == 3
    prose = {
        "results": (
            f"A scored higher than B on all datasets [{test_id}] [A0]. "
            "A scored higher than B on most datasets [A0]. "
            "No cross-dataset test was performed for the remaining datasets [A0]."
        )
    }
    out = manuscript.compose(pk, prose)
    removed = [r["reason"] for r in out["validation"]["removed"]]
    assert removed == ["cross_dataset_claim_requires_test", "false_no_cross_dataset_test"]
    md = out["manuscript"]
    assert "first valid main trial" in md and "n = 3 datasets" in md and "Dataset d0" in md


def test_legacy_manuscript_has_no_multi_dataset_sections():
    p = program([trial("j1", "A"), trial("j2", "B")], rigor_min_ablation_trials=0)
    pk = manuscript.build_evidence_pack(
        p, {"terminal_status": "completed", "rigor": rigor.status(p)}, FakeRepo().catalog("pr1")
    )
    md = manuscript.compose(pk, {})["manuscript"]
    assert "Cross-dataset comparison" not in md and "n = 1 datasets" not in md


@pytest.mark.asyncio
async def test_exploratory_design_counts_once_across_datasets():
    ids = ["ds1", "ds2", "ds3", "ds4"]
    repo = FakeRepo()
    repo.dataset = lambda project, dataset_id: development_fixture()
    repo.catalog = lambda project: [{"dataset_id": d} for d in ids]
    # No rigor floor: these designs address no outstanding requirement, so each uses the free exploratory
    # budget (two designs per cycle); designs that address outstanding work do not (test_requirements_control).
    p = program(
        [],
        max_experiments=20,
        max_advisor_calls=10,
        experiments_per_question=12,
        experiment_rounds=1,
        min_improvement=0.02,
        allow_exploratory=True,
        experiment_schema_version="classification_split",
        rigor_min_method_families=0,
        rigor_min_seeds=0,
        rigor_min_ablation_trials=0,
    )
    p["state"]["usage"]["advisor_calls"] = 0
    p["state"]["cycles"][0].update(
        question="A scientific question", report_version_id="r1", literature_outcome={"fallback": "exploratory"}
    )

    def design(n):
        return ResearchPlan(
            action="experiment",
            reason="Evaluate one design on every dataset",
            evidence_ids=["ds1"],
            dataset_ids=ids,
            method_family=f"Family{n}",
            hypothesis=f"Design {n} changes accuracy",
            method_description=f"Design {n} with fixed settings and fixed seeds",
        )

    advisor = SimpleNamespace(plan=AsyncMock(side_effect=[design(1), design(2), design(3)]))
    service = ResearchProgramService(repo, literature=object(), advisor=advisor, experiments=object())
    for _ in range(8):
        await service.tick(p)
        assert p["state"]["phase"] == "experiment_dispatch", p["state"].get("policy_events")
        # Child completed: queued siblings are consumed from decide, a new design is planned.
        p["state"]["phase"] = "decide" if p["state"].get("pending_dataset_plans") else "plan"
    experiments = p["state"]["cycles"][0]["experiments"]
    assert len(experiments) == 8 and len({e["spec"]["plan_identity"] for e in experiments}) == 2
    await service.tick(p)  # a third exploratory design in the same cycle is still refused
    assert p["state"]["policy_events"][-1]["reason"] == "exploratory_not_permitted"
    assert len(p["state"]["cycles"][0]["experiments"]) == 8


@pytest.mark.asyncio
async def test_repeated_tuning_refusals_count_as_stagnation():
    trials = [trial(f"j{i}", "MLPClassifier") for i in range(3)]
    for t in trials:
        t["incumbent_comparison"] = {"candidate_score": 0.8, "beat_incumbent": False, "incumbent_job_id": "baseline"}
    p = program(trials, experiments_per_question=10, max_advisor_calls=None, max_stagnant_proposals=2)
    p["state"]["cycles"][0]["question"] = "A scientific question"
    p["state"]["usage"]["advisor_calls"] = 0
    advisor = SimpleNamespace(plan=AsyncMock(return_value=plan()))
    service = ResearchProgramService(FakeRepo(), literature=object(), advisor=advisor, experiments=object())
    await service.tick(p)
    assert p["state"]["phase"] == "plan"
    await service.tick(p)
    assert p["state"]["policy_events"][-1]["reason"] == "tuning_cap_repeated"
    assert p["state"]["phase"] == "scope" and p["state"]["usage"]["experiments"] == 3


@pytest.mark.asyncio
async def test_exploratory_enqueue_accepts_dataset_siblings_of_one_plan(postgres_test_url, monkeypatch):
    """A multi-dataset design shares one plan identity: each per-dataset sibling enqueues once."""
    from src.config import get_settings
    from src.db.session import session_scope
    from src.experiments.schemas import Dataset, ExperimentRequest
    from src.research_programs.models import ResearchProgram
    from src.workers.research_program_worker import ResearchProgramWorker
    from tests.test_services.test_research_programs import (
        ASSESSED_ZERO_DIRECT,
        Advisor,
        BlockedLiterature,
        due,
        setup_program,
    )

    repo, program, spec, dataset_id, experiments, actor = setup_program(
        postgres_test_url,
        completion_policy="budget",
        max_literature_retries=0,
        continue_on_failure=True,
        allow_exploratory=True,
    )
    monkeypatch.setattr(get_settings(), "research_programs_enabled", True)
    monkeypatch.setattr(get_settings(), "research_experiments_enabled", True)
    worker = ResearchProgramWorker(postgres_test_url)
    worker.service = ResearchProgramService(
        repo,
        advisor=Advisor(dataset_id, ["conclude"]),
        literature=BlockedLiterature("retryable_failure", diagnostics=ASSESSED_ZERO_DIRECT),
        experiments=experiments,
    )
    for _ in range(4):
        due(repo, program["program_id"])
        await worker.run_once()
    state = repo.get(program["project_id"], program["program_id"])["state"]
    first = state["cycles"][-1]["experiments"][-1]

    other = spec.dataset.model_dump(mode="json")
    for split in ("train", "validation", "test"):
        for row in other[split]:
            row["sample_id"] = f"other-{row['sample_id']}"
            row["features"] = [v + 1.0 for v in row["features"]]
    other_id = repo.register_dataset(program["project_id"], Dataset(**other))["dataset_id"]
    sibling = {**copy.deepcopy(first), "dataset_id": other_id, "key": first["key"] + ":sibling"}
    with session_scope(repo.database_url) as session:
        row = session.get(ResearchProgram, program["program_id"])
        new_state = copy.deepcopy(row.state_json)
        new_state["cycles"][-1]["experiments"].append(sibling)
        row.state_json = new_state

    def request(dataset):
        values = copy.deepcopy(first["spec"])
        values["dataset"] = {k: v for k, v in dataset.items() if k != "test"}
        return ExperimentRequest(**values)

    own = spec.dataset.model_dump(mode="json")
    queued = experiments.enqueue(
        project_id=program["project_id"], actor_id=actor["actor_id"], spec=request(own), idempotency_key=first["key"]
    )
    queued_sibling = experiments.enqueue(
        project_id=program["project_id"],
        actor_id=actor["actor_id"],
        spec=request(other),
        idempotency_key=sibling["key"],
    )
    assert queued["job_id"] != queued_sibling["job_id"]
    with pytest.raises(ValueError, match="already exists"):
        experiments.enqueue(
            project_id=program["project_id"],
            actor_id=actor["actor_id"],
            spec=request(other),
            idempotency_key="another-key",
        )
