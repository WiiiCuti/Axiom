"""Experiment control refactor: requirements.outstanding_work / admits as the single source of truth, and
deterministic requirement-driven planning. Offline simulations (no LLM, no sandbox, no database)."""

import copy
import random
import re
from types import SimpleNamespace

import pytest
from tests.test_services.test_step3a_multidataset import development_fixture

from src.research_programs import dataset_properties, requirements, rigor
from src.research_programs import service as service_module
from src.research_programs.schemas import QuestionProposal, ResearchDecision, ResearchPlan
from src.research_programs.service import ProgramBudgetError, ResearchProgramService
from tests.test_services.test_manuscript_and_rigor import program, trial

DATASETS = ["d0", "d1", "d2"]
FAMILIES = ["RandomForestClassifier", "MLPClassifier", "LogisticRegression"]
OFF_TARGET = "GaussianNB"
ASSESSED = {
    "reason": "insufficient_direct_coverage",
    "judge_decisions": [
        {"paper_id": "w1", "label": "supporting", "reason": "Related method"},
        {"paper_id": "w2", "label": "supporting", "reason": "Related dataset"},
    ],
    "direct": 0,
    "supporting": 2,
    "direct_paper_ids": [],
    "supporting_paper_ids": ["w1", "w2"],
    "required_supporting": 2,
}


def family_of_text(text):
    for name in sorted(requirements.TEMPLATES, key=len, reverse=True):
        if re.search(rf"\b{name}\b", text or ""):
            return name
    return None


class SimRepo:
    def __init__(self):
        self.saved = []

    def catalog(self, project_id):
        return [
            {
                "dataset_id": d,
                "name": d.upper(),
                "version": "1",
                "train_rows": 60,
                "validation_rows": 40,
                "features": 3,
                "holdout_available": True,
            }
            for d in DATASETS
        ]

    def dataset(self, project_id, dataset_id, *, program_id=None):
        assert program_id is None, "confirmation/holdout access"
        assert dataset_id in DATASETS
        return development_fixture()

    def reserve_holdout(self, *args, **kwargs):
        raise AssertionError("holdout reservation")

    def dispatch(self, program, callback):
        return callback()

    def save(self, program, status="running", release=False, delay=0):
        self.saved.append(status)

    def stop_children(self, program):
        pass


class SimLiterature:
    def submit(self, program, cycle):
        pass

    def result(self, program, cycle):
        return {
            "blocked": "no_suitable_papers",
            "outcome": "unproductive",
            "diagnostics": copy.deepcopy(ASSESSED),
            "category": "insufficient_evidence",
            "reason": "assessed, coverage gate unmet",
        }


class SimExperiments:
    """Completes every enqueued trial with a valid single-family result derived from its method text."""

    def __init__(self):
        self.jobs = {}

    def enqueue(self, *, project_id, actor_id, spec, idempotency_key):
        assert spec.mode == "explore" and not spec.confirmation_of
        job_id = f"job{len(self.jobs)}"
        self.jobs[job_id] = spec
        return {"job_id": job_id}

    def get(self, *, project_id, job_id):
        spec = self.jobs[job_id]
        family = family_of_text(spec.method_description) or "KNeighborsClassifier"
        rng = random.Random(f"{family}:{spec.hypothesis}:{len(self.jobs)}")
        mean = 0.62 + rng.random() * 0.3
        per_seed = [mean - 0.01, mean, mean + 0.01]
        folds = [mean + d for d in (-0.02, -0.01, 0.0, 0.01, 0.02)][: spec.cv_folds or 5]
        state = {
            "quality_status": "valid_exploration",
            "best_round": 1,
            "baseline_validation": 0.6,
            "rounds": [
                {
                    "round": 1,
                    "status": "valid",
                    "observed_design": {"estimators": [family]},
                    "fitted_model_classes": [family],
                    "metrics": {"mean": mean, "per_seed": per_seed, "seed_stddev": 0.01},
                }
            ],
            "cv_evaluation": {"status": "completed", "per_fold": folds},
        }
        return {"status": "completed", "state": state}


def evidence(packet):
    return packet["available_evidence_ids"][:1]


class Behaviour:
    """A fake advisor: question() always repeats one question; plan()/decide() follow ``mode``."""

    def __init__(self, mode, seed=0):
        self.mode, self.rng, self.calls = mode, random.Random(seed), 0

    async def question(self, packet):
        return QuestionProposal(
            question="Which classifier family is most accurate on these datasets?",
            rationale="Always the same question",
            within_mission=True,
        )

    def _off_target(self, packet):
        self.calls += 1
        return ResearchPlan(
            action="experiment",
            reason="Off-target exploratory design",
            evidence_ids=evidence(packet),
            dataset_id="d0",
            method_family=OFF_TARGET,
            trial_kind="main",
            hypothesis=f"{OFF_TARGET} variant {self.calls} changes accuracy",
            method_description=f"{OFF_TARGET}(var_smoothing=1e-{self.calls % 9 + 1}) variant {self.calls}",
        )

    async def plan(self, packet):
        if self.mode == "repeat_question":
            return ResearchPlan(action="pivot_question", reason="Prefer a new question", evidence_ids=evidence(packet))
        if self.mode == "conclude":
            return ResearchPlan(action="conclude", reason="Enough evidence was gathered", evidence_ids=evidence(packet))
        if self.mode == "off_target":
            return self._off_target(packet)
        return self._random_plan(packet)

    async def decide(self, packet):
        action = {"repeat_question": "pivot_question", "conclude": "conclude", "off_target": "refine_design"}.get(
            self.mode
        ) or self.rng.choice(["refine_design", "pivot_hypothesis", "pivot_question", "conclude", "confirm"])
        return ResearchDecision(action=action, reason="Simulated decision text", evidence_ids=evidence(packet))

    def _random_plan(self, packet):
        rng = self.rng
        self.calls += 1
        jobs = [t["job_id"] for c in packet["cycles"] for t in c["experiments"] if t.get("job_id")]
        choice = rng.choice(
            [
                "conclude",
                "pivot_question",
                "off_target",
                "on_target",
                "multi",
                "ablation",
                "analysis",
                "tuning",
                "oversized",
            ]
        )
        if choice in {"conclude", "pivot_question"}:
            return ResearchPlan(action=choice, reason="Simulated plan action", evidence_ids=evidence(packet))
        if choice == "off_target":
            return self._off_target(packet)
        family = rng.choice(FAMILIES + [OFF_TARGET])
        datasets = (
            rng.sample(DATASETS, rng.randint(1, 3)) if choice in {"multi", "oversized"} else [rng.choice(DATASETS)]
        )
        if choice == "oversized":
            datasets = DATASETS * 3  # deduplicated to 3, still bounded by the budgets
        kind = {"ablation": "ablation", "analysis": "analysis"}.get(choice, "main")
        control = rng.choice(jobs) if (jobs and kind == "ablation") else None
        text = f"{family}(random_state=seed) variant {self.calls if choice != 'tuning' else rng.randint(0, 99)}"
        return ResearchPlan(
            action="experiment",
            reason="Simulated design",
            evidence_ids=evidence(packet),
            dataset_id=datasets[0],
            dataset_ids=datasets if len(datasets) > 1 else [],
            method_family=None if kind == "analysis" else family,
            trial_kind=kind,
            control_reference=control,
            manipulated_factor="max_depth" if control else None,
            hypothesis=f"Simulated hypothesis {self.calls} on {family}",
            method_description=text,
        )


def mission(**overrides):
    return {
        "objective": "Compare classifier families across several numeric classification datasets",
        "scope": "Development data only",
        "completion_policy": "budget",
        "exploration_only": True,
        "allow_exploratory": True,
        "experiment_schema_version": "classification_split",
        "runtime_profile": "cpu_ml",
        "candidate_interface": "fit_predict_split",
        "baseline": "nearest_centroid",
        "baseline_dataset_ids": list(DATASETS),
        "compare_families": list(FAMILIES),
        "rigor_min_datasets": 3,
        "rigor_min_method_families": 2,
        "rigor_min_seeds": 3,
        "rigor_min_ablation_trials": 1,
        "max_tuning_trials_per_family": 3,
        "enable_rotation_probe": True,
        "max_experiments": 20,
        "experiments_per_question": 8,
        "max_questions": 6,
        "max_advisor_calls": 120,
        "max_stagnant_proposals": 5,
        "experiment_rounds": 1,
        "min_improvement": 0.02,
        "max_literature_retries": 0,
        "min_supporting_for_exploratory": 2,
        **overrides,
    }


def new_program(**overrides):
    base = {"validation_metrics": {"accuracy": 0.6}}
    return {
        "program_id": "prog1",
        "project_id": "proj1",
        "requested_by": "actor1",
        "mission": mission(**overrides),
        "state": {
            "phase": "scope",
            "cycles": [],
            "decisions": [],
            "errors": [],
            "policy_events": [],
            "usage": {"questions": 0, "experiments": 0, "advisor_calls": 0},
            "baseline_results": {d: copy.deepcopy(base) for d in DATASETS},
            "baseline_result": base,
            "per_dataset_incumbents": True,
            "incumbent_job_id": "baseline",
        },
    }


@pytest.fixture(autouse=True)
def cheap_analysis(monkeypatch):
    monkeypatch.setattr(
        service_module,
        "_safe_properties",
        lambda data: {"split": "train", "n_rows": len(data["train"]), "status": "completed"},
    )
    monkeypatch.setattr(dataset_properties, "rotation_probe", lambda data: {"status": "completed", "split": "train"})


def controls_on_same_dataset(p):
    trials = [t for c in p["state"]["cycles"] for t in c["experiments"]]
    by_id = {t.get("job_id"): t for t in trials if t.get("job_id")}
    for t in trials:
        control = (t.get("ablation") or {}).get("control_reference")
        if control in by_id:
            assert by_id[control]["dataset_id"] == t["dataset_id"], (t["job_id"], control)


def check_invariants(p, before):
    m, st = p["mission"], p["state"]
    assert st["usage"]["experiments"] <= m["max_experiments"]
    assert st["usage"]["advisor_calls"] <= m["max_advisor_calls"]
    for c in st["cycles"]:
        assert len(c["experiments"]) <= m["experiments_per_question"]
        assert requirements.free_designs_used(c) <= requirements.DEFAULT_FREE_DESIGNS
    controls_on_same_dataset(p)
    # one source of truth: rigor reports a missing item iff work is outstanding
    assert (rigor.status(p)["missing"] == []) == (requirements.outstanding_work(p) == [])
    # every newly planned design was admitted by requirements.admits() on the state before it
    old = {
        id_ for c in before["state"]["cycles"] for id_ in (t.get("key") or t.get("job_id") for t in c["experiments"])
    }
    queued_before = before["state"].get("pending_dataset_plans") or []
    for c in st["cycles"]:
        for t in c["experiments"]:
            if (t.get("key") or t.get("job_id")) in old:
                continue
            assert t["spec"].get("mode", "explore") == "explore"
            if queued_before:
                continue  # a per-dataset sibling of a design admitted earlier
            assert t.get("admission", {}).get("kind") in {"requirement", "free"}, t.get("admission")
            if t["admission"]["kind"] == "requirement":
                assert t["admission"]["addresses"]
            targets = [t["dataset_id"]] + [q["dataset_id"] for q in st.get("pending_dataset_plans") or []]
            view = SimpleNamespace(
                action="experiment",
                trial_kind=t.get("trial_kind"),
                dataset_id=t["dataset_id"],
                dataset_ids=targets if len(targets) > 1 else [],
                method_family=t.get("method_family"),
                gap_id=None,
                control_reference=(t.get("ablation") or {}).get("control_reference"),
            )
            allowed, reason = requirements.admits(before, view)
            assert allowed, reason


async def drive(p, advisor, max_ticks=400):
    repo = SimRepo()
    svc = ResearchProgramService(repo, literature=SimLiterature(), advisor=advisor, experiments=SimExperiments())
    for _ in range(max_ticks):
        if p["state"]["phase"] == "finished" or p["state"].get("blocked_reason"):
            break
        before = copy.deepcopy(p)
        try:
            await svc.tick(p)
        except ProgramBudgetError as exc:  # as the worker does
            svc.exhaust_budget(p, str(exc))
        check_invariants(p, before)
    return svc


def trials_of(p):
    return [t for c in p["state"]["cycles"] for t in c["experiments"]]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["repeat_question", "conclude", "off_target"])
async def test_unhelpful_advisor_still_completes_the_mission(mode):
    p = new_program()
    await drive(p, Behaviour(mode))
    st = p["state"]
    assert st["phase"] == "finished", (st["phase"], st.get("blocked_reason"), st["policy_events"][-5:])
    assert "stagnated" not in st["stop_reason"]
    assert st["stop_reason"] in {"advisor_conclusion", "requirements_complete"}
    assert requirements.outstanding_work(p) == [] and rigor.status(p)["met"]
    coverage = rigor.status(p)["comparison_coverage"]
    assert all(set(coverage[f]["covered"]) == set(DATASETS) for f in FAMILIES)
    trials = trials_of(p)
    assert rigor.status(p)["items"][2]["observed"] >= 1  # ablation_trials
    assert {t["dataset_id"] for t in trials if t.get("trial_kind") == "analysis"} == set(DATASETS)
    events = [e for e in st["policy_events"] if e["effective"] == "requirement_driven_plan"]
    assert events
    assert st["usage"]["experiments"] <= 20 and not st.get("confirmation_trial_job_id")
    assert st["report"]["final_test_performed"] is False and st["report"]["outstanding_work"] == []
    driven = [t for t in trials if t.get("requirement")]
    assert driven and all(
        t["spec"]["idea_provenance"] == "requirement_driven" for t in driven if t.get("trial_kind") != "analysis"
    )
    assert "planned by the program from its default template" in st["report"]["manuscript"]
    if mode == "off_target":
        assert any(t.get("method_family") == OFF_TARGET for t in trials)  # the free budget was still usable
        assert any(e["reason"].startswith("exploratory_not_permitted") for e in st["policy_events"])


@pytest.mark.asyncio
async def test_budget_exhaustion_reports_unmet_items():
    p = new_program(max_experiments=6, experiments_per_question=6)
    await drive(p, Behaviour("conclude"))
    st = p["state"]
    assert st["phase"] == "finished" and st["stop_reason"] == "experiments_budget_exhausted"
    assert st["usage"]["experiments"] == 6
    assert st["report"]["outstanding_work"] and st["report"]["rigor_unmet"]


@pytest.mark.asyncio
@pytest.mark.parametrize("seed", range(12))
async def test_random_advisor_behaviour_keeps_invariants(seed):
    p = new_program(max_experiments=random.Random(seed).choice([8, 14, 20]))
    await drive(p, Behaviour("random", seed))
    st = p["state"]
    assert st["phase"] == "finished" or st.get("blocked_reason"), st["phase"]
    if "stagnated" in (st.get("stop_reason") or st.get("blocked_reason") or ""):
        open_work = [i for i in requirements.outstanding_work(p) if not i.exhausted]
        assert not open_work or st["usage"]["experiments"] >= p["mission"]["max_experiments"]
    for t in trials_of(p):
        assert t["dataset_id"] in DATASETS and t["spec"].get("mode", "explore") == "explore"


# ---------------------------------------------------------------- tuning cap -> analysis item


def capped_program(**mission_overrides):
    trials = [
        dict(
            trial(f"m{i}", "MLPClassifier", mean=0.7),
            dataset_id="d0",
            method_family="MLPClassifier",
            trial_kind="main",
            trial_kind_declared=True,
        )
        for i in range(3)
    ]
    for t in trials:
        t["incumbent_comparison"] = {"candidate_score": 0.7, "beat_incumbent": False, "incumbent_job_id": "inc"}
        t["spec"].update(source_kind="exploratory", plan_identity=t["job_id"], cv_folds=5)
        t["identity"] = t["job_id"]
    p = program(
        trials,
        baseline_dataset_ids=["d0"],
        allow_exploratory=True,
        experiment_schema_version="classification_split",
        max_experiments=20,
        experiments_per_question=20,
        max_advisor_calls=20,
        experiment_rounds=1,
        min_improvement=0.02,
        rigor_min_method_families=1,
        rigor_min_ablation_trials=0,
        **mission_overrides,
    )
    p["state"].update(per_dataset_incumbents=True, incumbents={"d0": {"job_id": "inc", "score": 0.8}})
    p["state"]["usage"]["advisor_calls"] = 0
    p["state"]["cycles"][0].update(question="A scientific question", literature_outcome={"fallback": "exploratory"})
    return p


def test_tuning_cap_creates_an_analysis_item_until_an_analysis_runs():
    p = capped_program()
    items = requirements.outstanding_work(p)
    assert [(i.kind, i.family, i.dataset_id) for i in items] == [("analysis", "MLPClassifier", "d0")]
    assert not rigor.status(p)["met"] and any("analysis" in m for m in rigor.status(p)["missing"])
    p["state"]["cycles"][0]["experiments"].append(
        {
            "job_id": "a1",
            "dataset_id": "d0",
            "trial_kind": "analysis",
            "spec": {"mode": "explore"},
            "result": {"quality_status": "analysis_completed"},
        }
    )
    assert requirements.outstanding_work(p) == [] and rigor.status(p)["met"]


@pytest.mark.asyncio
async def test_fourth_tuning_trial_is_replaced_by_the_analysis_item():
    p = capped_program()
    repo = SimRepo()
    tuning = ResearchPlan(
        action="experiment",
        reason="Tune the network again",
        evidence_ids=["d0"],
        dataset_id="d0",
        method_family="MLPClassifier",
        trial_kind="main",
        hypothesis="A wider network beats the incumbent",
        method_description="MLPClassifier wider",
    )
    svc = ResearchProgramService(
        repo, literature=object(), experiments=object(), advisor=SimpleNamespace(plan=lambda packet: _value(tuning))
    )
    svc.repository.catalog = lambda project: [{"dataset_id": "d0"}]
    await svc.tick(p)
    st = p["state"]
    effective = [e["effective"] for e in st["policy_events"]]
    assert effective[-2:] == ["analysis_required", "requirement_driven_plan"]
    analysis = st["cycles"][0]["experiments"][-1]
    assert analysis["trial_kind"] == "analysis" and analysis["dataset_id"] == "d0"
    assert analysis["requirement"]["kind"] == "analysis" and st["usage"]["experiments"] == 4
    assert requirements.outstanding_work(p) == []


async def _value(v):
    return v


# ---------------------------------------------------------------- admission / single source of truth


def test_requirement_designs_do_not_consume_the_free_budget():
    p = new_program()
    cycle = {"number": 1, "experiments": [], "literature_outcome": {"fallback": "exploratory"}}
    p["state"]["cycles"].append(cycle)
    for n in range(2):
        cycle["experiments"].append(
            {
                "identity": f"free{n}",
                "dataset_id": "d0",
                "admission": {"kind": "free"},
                "spec": {"source_kind": "exploratory", "plan_identity": f"free{n}"},
            }
        )
    p["state"]["usage"]["experiments"] = 2
    on_target = SimpleNamespace(
        action="experiment",
        trial_kind="main",
        method_family="MLPClassifier",
        dataset_id="d0",
        dataset_ids=["d0", "d1"],
        gap_id=None,
    )
    off_target = SimpleNamespace(**{**vars(on_target), "method_family": OFF_TARGET})
    assert requirements.admits(p, on_target)[0] is True
    allowed, reason = requirements.admits(p, off_target)
    assert not allowed and reason.startswith("exploratory_not_permitted")
    p["mission"]["max_experiments"] = 3
    allowed, reason = requirements.admits(p, on_target)
    assert not allowed and reason.startswith("multi_dataset_budget_exceeded")


def test_status_missing_is_empty_iff_no_outstanding_work():
    rng = random.Random(7)
    for _ in range(200):
        trials = []
        for n in range(rng.randint(0, 7)):
            family = rng.choice(FAMILIES + [OFF_TARGET])
            t = dict(
                trial(
                    f"j{n}",
                    family,
                    kind=rng.choice([None, "main", "ablation"]),
                    control=rng.choice(["baseline", "j0", "j1"]),
                ),
                dataset_id=rng.choice(DATASETS),
            )
            if rng.random() < 0.3:
                t["result"]["rounds"][0]["metrics"]["per_seed"] = [0.8, 0.8, 0.8]  # deterministic, no CV
            if rng.random() < 0.2:
                t["result"]["quality_status"] = "invalid"
            trials.append(t)
        p = program(
            trials,
            baseline_dataset_ids=DATASETS,
            rigor_min_datasets=rng.choice([1, 2, 3]),
            compare_families=rng.choice([[], FAMILIES[:2]]),
            enable_rotation_probe=rng.random() < 0.5,
            rigor_min_ablation_trials=rng.choice([0, 1]),
        )
        assert (rigor.status(p)["missing"] == []) == (requirements.outstanding_work(p) == [])
        assert rigor.status(p)["met"] == (requirements.outstanding_work(p) == [])


def test_legacy_missions_have_no_outstanding_work():
    p = program([trial("j1", "A")])
    for key in rigor.RIGOR_KEYS:
        p["mission"].pop(key)
    assert requirements.outstanding_work(p) == []
    assert requirements.requirement_plan(p, ["ds1"]) is None


def test_templates_cover_known_estimators_with_valid_keywords():
    from src.experiments.design_analysis import KNOWN_ESTIMATORS
    from src.experiments.preflight import COMPONENT_KEYWORDS

    assert set(requirements.TEMPLATES) == set(KNOWN_ESTIMATORS)
    for name, template in requirements.TEMPLATES.items():
        if name in COMPONENT_KEYWORDS:
            assert set(template["params"]) | {template["ablation"][0]} <= COMPONENT_KEYWORDS[name], name
        assert template["ablation"][0] in template["params"] or template["ablation"][0] == "shrink_threshold"


def test_declared_ablation_needs_a_same_dataset_same_family_control():
    control = dict(trial("c0", "RandomForestClassifier"), dataset_id="d0")
    ok = dict(trial("a0", "RandomForestClassifier", kind="ablation", control="c0"), dataset_id="d0")
    other = dict(trial("a1", "RandomForestClassifier", kind="ablation", control="c0"), dataset_id="d1")
    vs_baseline = dict(trial("a2", "RandomForestClassifier", kind="ablation", control="baseline"), dataset_id="d0")
    assert rigor.is_ablation(ok, [control]) is True
    assert rigor.is_ablation(other, [control]) is False
    assert rigor.is_ablation(vs_baseline, [control]) is False


def test_deterministic_trial_is_resolved_by_a_repeated_trial_of_the_same_family():
    det = trial("j1", "SVC")
    det["result"]["rounds"][0]["metrics"]["per_seed"] = [0.8, 0.8, 0.8]
    p = program([det], rigor_min_method_families=1, rigor_min_ablation_trials=0)
    # the deterministic trial counts for nothing yet: the family floor and repeated evaluation are open
    assert [(i.kind, i.family) for i in requirements.outstanding_work(p)] == [
        ("coverage", None),
        ("repetition", "SVC"),
        ("repetition", None),
    ]
    rerun = trial("j2", "SVC")
    rerun["result"]["cv_evaluation"] = {"status": "completed", "per_fold": [0.8, 0.79, 0.81, 0.8, 0.8]}
    p["state"]["cycles"][0]["experiments"].append(rerun)
    assert requirements.outstanding_work(p) == [] and rigor.status(p)["met"]
