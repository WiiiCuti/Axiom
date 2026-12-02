"""Experiment control from one source of truth: outstanding mission work and plan admission.

``outstanding_work(program)`` lists, in priority order, the work the mission still requires, derived only from
the mission settings and the recorded trials (development data only; confirmation/holdout trials never count):

- ``coverage``   — mission.compare_families x rigor_min_datasets cells; without compare_families, every family
                   with valid evidence on rigor_min_datasets datasets; and rigor_min_method_families distinct
                   families (an item with ``family=None``: any family not yet counted);
- ``repetition`` — repeated evaluation (rigor_min_seeds seeds, or rigor_min_cv_folds CV folds for estimators
                   observed to be deterministic under seeds);
- ``ablation``   — rigor_min_ablation_trials same-family single-factor ablations on the dataset of their control;
- ``analysis``   — a train-only dataset analysis on a dataset where a family reached
                   max_tuning_trials_per_family unsuccessful trials, and (enable_rotation_probe) on every dataset in
                   use once coverage is complete.

``admits(program, plan)`` decides from the same data whether a proposed experiment may run: it is admitted when
it addresses an outstanding item, or while the cycle's free exploratory budget remains (mission
``exploratory_designs_per_cycle``, default 2, counting only designs that addressed no outstanding item); always
within experiments_per_question / max_experiments and the tuning cap.

``requirement_plan(program, ...)`` builds a templated plan for the top plannable item, used when the advisor
proposes nothing admissible. Missions persisted without rigor settings have no outstanding work.
"""

from dataclasses import asdict, dataclass
from types import SimpleNamespace

from src.research_programs import campaign, rigor, tuning

KIND_ORDER = ("coverage", "repetition", "ablation", "analysis")
# Requirement-driven attempts per item before the item is reported as unmet instead of re-planned.
MAX_ITEM_ATTEMPTS = 2
DEFAULT_FREE_DESIGNS = 2
REQUIREMENT_PROVENANCE = "requirement_driven"


@dataclass(frozen=True)
class WorkItem:
    kind: str
    family: str | None
    dataset_id: str | None
    reason: str
    rigor_item: str
    control_reference: str | None = None
    needed: int = 1
    attempts: int = 0
    exhausted: bool = False
    pending: bool = False

    @property
    def key(self):
        if self.kind == "ablation":
            return "ablation"
        return f"{self.kind}:{_key(self.family) or '*'}:{self.dataset_id or '*'}"

    @property
    def plannable(self):
        return not (self.exhausted or self.pending)

    def as_dict(self):
        return {**asdict(self), "key": self.key, "plannable": self.plannable}


def _key(name):
    return rigor._family_key(name)


def program_datasets(program, trials=None):
    mission = program["mission"]
    trials = campaign.trials(program) if trials is None else trials
    return list(
        dict.fromkeys(
            ([mission["baseline_dataset_id"]] if mission.get("baseline_dataset_id") else [])
            + list(mission.get("baseline_dataset_ids") or [])
            + [t["dataset_id"] for t in trials if t.get("dataset_id")]
        )
    )


def _kind(trial_or_plan):
    if isinstance(trial_or_plan, dict):
        return trial_or_plan.get("trial_kind") or "main"
    return getattr(trial_or_plan, "trial_kind", None) or "main"


def _completed(trial):
    return bool(trial.get("result"))


def _requirement_key(trial):
    return (trial.get("requirement") or {}).get("key")


def _pending(program, trials):
    """Work in flight: trials without a result and queued per-dataset siblings of an admitted design."""
    cells, families, kinds = set(), set(), set()
    queued = [p for p in program["state"].get("pending_dataset_plans") or [] if isinstance(p, dict)]
    for t in [t for t in trials if not _completed(t)] + queued:
        kind = _kind(t)
        kinds.add(kind)
        family = _key(t.get("method_family") or (rigor.method_family(t) if "spec" in t else None))
        if kind in {"main", "ablation"} and family:
            families.add(family)
            if t.get("dataset_id"):
                cells.add((family, t["dataset_id"]))
    return {"cells": cells, "families": families, "kinds": kinds}


def _attempts(trials, key):
    """Completed requirement-driven trials for this item (the item is still outstanding, so they failed)."""
    return sum(1 for t in trials if _completed(t) and _requirement_key(t) == key)


def _item(kind, family, dataset_id, reason, rigor_item, trials, *, pending=False, **extra):
    probe = WorkItem(kind, family, dataset_id, reason, rigor_item, **extra)
    attempts = _attempts(trials, probe.key)
    return WorkItem(
        kind,
        family,
        dataset_id,
        reason,
        rigor_item,
        attempts=attempts,
        exhausted=attempts >= MAX_ITEM_ATTEMPTS,
        pending=pending,
        **extra,
    )


def counted_trials(program, limits=None):
    limits = rigor.thresholds(program["mission"]) if limits is None else limits
    return [t for t in campaign.trials(program) if rigor.is_valid(t) and rigor.meets_repetition(t, limits)]


def counted_families(program, limits=None):
    return {_key(rigor.method_family(t)) for t in counted_trials(program, limits) if rigor.method_family(t)}


def _cells(family, missing, covered, floor, rigor_item, trials, pend, reason):
    in_flight = [d for d in missing if (_key(family), d) in pend["cells"]]
    needed = max(0, floor - len(covered) - len(in_flight))
    return [
        _item(
            "coverage",
            family,
            d,
            reason.format(dataset=d),
            rigor_item,
            trials,
            pending=needed == 0 or d in in_flight,
            needed=max(needed, 1),
        )
        for d in missing
    ]


def _coverage_items(program, trials, limits, datasets, counted, pend):
    items, floor = [], limits["min_datasets"]
    if limits["compare_families"]:
        coverage = rigor.comparison_coverage(program, trials, limits)
        # Prefer datasets the other compared families already cover, so the cross-dataset test pairs them.
        aligned = {d: sum(d in c["covered"] for c in coverage.values()) for d in datasets}
        for family in limits["compare_families"]:
            cell = coverage[family]
            if len(cell["covered"]) >= floor:
                continue
            missing = sorted(cell["missing"], key=lambda d: (-aligned.get(d, 0), datasets.index(d)))
            items += _cells(
                family,
                missing,
                cell["covered"],
                floor,
                "compare_families",
                trials,
                pend,
                f"{family} needs valid repeated single-family trials on >= {floor} datasets "
                f"(covered {len(cell['covered'])}); missing dataset {{dataset}}.",
            )
    elif floor > 1:
        coverage = {}
        for t in trials:
            family = rigor.method_family(t)
            if family and rigor.is_valid(t):
                coverage.setdefault(family, set())
                if rigor.meets_repetition(t, limits) and t.get("dataset_id"):
                    coverage[family].add(t["dataset_id"])
        for family, covered in coverage.items():
            if len(covered) >= floor:
                continue
            missing = [d for d in datasets if d not in covered]
            items += _cells(
                family,
                missing,
                covered,
                floor,
                "datasets",
                trials,
                pend,
                f"{family} has valid evidence and needs repeated trials on >= {floor} datasets "
                f"(covered {len(covered)}); missing dataset {{dataset}}.",
            )
    families = {_key(rigor.method_family(t)) for t in counted if rigor.method_family(t)}
    required = limits["min_method_families"]
    if len(families) < required:
        in_flight = pend["families"] - families
        # Outstanding compare_families cells already name enough families: their work satisfies this item.
        implied = bool(items) and len({_key(f) for f in limits["compare_families"]}) >= required
        items.append(
            _item(
                "coverage",
                None,
                None,
                f"Need valid trials from >= {required} distinct method families (counted {len(families)}).",
                "method_families",
                trials,
                pending=implied or len(families) + len(in_flight) >= required,
                needed=required - len(families),
            )
        )
    return items


def _repetition_items(program, trials, limits, counted, pend, coverage):
    if limits["min_seeds"] == 0:
        return []
    items = []
    for t in rigor.unresolved_deterministic(trials, limits):
        family = rigor.method_family(t)
        items.append(
            _item(
                "repetition",
                family,
                t.get("dataset_id"),
                f"Trial {t.get('job_id')} is deterministic under seeds; re-run {family} on "
                f"{t.get('dataset_id')} with cv_folds >= {limits['min_cv_folds']}.",
                "repeated_evaluation",
                trials,
                pending=(_key(family), t.get("dataset_id")) in pend["cells"],
            )
        )
    if not counted:
        items.append(
            _item(
                "repetition",
                None,
                None,
                f"Need >= 1 valid trial evaluated with >= {limits['min_seeds']} seeds or "
                f">= {limits['min_cv_folds']} CV folds.",
                "repeated_evaluation",
                trials,
                # Planned coverage trials use repeated evaluation, so they satisfy this item.
                pending=bool(pend["kinds"] & {"main", "ablation"}) or any(i.family is not None for i in coverage),
            )
        )
    return items


def ablation_trials(trials, limits):
    seen, out = [], []
    for t in trials:
        if rigor.is_valid(t) and rigor.meets_repetition(t, limits) and rigor.is_ablation(t, seen):
            out.append(t)
        seen.append(t)
    return out


def _ablation_control(counted):
    """A counted main trial to ablate: requirement-driven (known template) first, then trial order."""
    mains = [
        t
        for t in counted
        if _kind(t) == "main" and t.get("job_id") and rigor.method_family(t) and template_for(rigor.method_family(t))
    ]
    mains.sort(key=lambda t: 0 if (t.get("requirement") or {}).get("template") else 1)
    return mains[0] if mains else None


def _ablation_items(program, trials, limits, counted, pend):
    required = limits["min_ablation_trials"]
    observed = len(ablation_trials(trials, limits))
    if observed >= required:
        return []
    control = _ablation_control(counted)
    return [
        _item(
            "ablation",
            rigor.method_family(control) if control else None,
            control.get("dataset_id") if control else None,
            f"Need >= {required} same-family single-factor ablation(s) on the dataset of their control "
            f"(observed {observed}).",
            "ablation_trials",
            trials,
            pending="ablation" in pend["kinds"],
            needed=required - observed,
            control_reference=control.get("job_id") if control else None,
        )
    ]


def _analysis_items(program, trials, datasets, counted, coverage_done):
    mission = program["mission"]
    positions = {id(t): i for i, t in enumerate(trials)}
    analyses = [(positions[id(t)], t.get("dataset_id")) for t in trials if _kind(t) == "analysis"]
    items, done = [], set()
    for dataset_id, family, last in tuning.capped_cells(program):
        after = positions.get(id(last), -1)
        if dataset_id in done or any(d == dataset_id and i > after for i, d in analyses):
            continue
        done.add(dataset_id)
        items.append(
            _item(
                "analysis",
                family,
                dataset_id,
                f"{family} reached max_tuning_trials_per_family "
                f"({tuning.tuning_limit(program)}) unsuccessful trials on {dataset_id}; analyse "
                "train-only dataset properties before further tuning.",
                "analysis_trials",
                trials,
            )
        )
    if mission.get("enable_rotation_probe") and coverage_done:
        in_use = {t.get("dataset_id") for t in counted if _kind(t) in {"main", "ablation"}}
        analysed = {d for _, d in analyses}
        for dataset_id in datasets:
            if dataset_id in in_use and dataset_id not in analysed and dataset_id not in done:
                items.append(
                    _item(
                        "analysis",
                        None,
                        dataset_id,
                        f"Rotation probe enabled and comparison coverage complete: analyse train-only "
                        f"properties of {dataset_id}.",
                        "analysis_trials",
                        trials,
                    )
                )
    return items


def outstanding_work(program):
    """Ordered outstanding mission work (see module docstring). [] for missions without rigor settings."""
    limits = rigor.thresholds(program["mission"])
    if limits is None:
        return []
    trials = campaign.trials(program)
    datasets = program_datasets(program, trials)
    counted = [t for t in trials if rigor.is_valid(t) and rigor.meets_repetition(t, limits)]
    pend = _pending(program, trials)
    items = _coverage_items(program, trials, limits, datasets, counted, pend)
    items += _repetition_items(program, trials, limits, counted, pend, items)
    items += _ablation_items(program, trials, limits, counted, pend)
    coverage_done = not any(i.kind == "coverage" for i in items)
    items += _analysis_items(program, trials, datasets, counted, coverage_done)
    return items


# ---------------------------------------------------------------- admission


def plan_targets(plan):
    ids = list(dict.fromkeys(getattr(plan, "dataset_ids", None) or []))
    return ids or [getattr(plan, "dataset_id", None)]


def _view(plan, dataset_id):
    return SimpleNamespace(
        trial_kind=getattr(plan, "trial_kind", None),
        method_family=getattr(plan, "method_family", None),
        dataset_id=dataset_id,
    )


def _ablation_plan_ok(program, plan, targets):
    """A declared ablation needs a control trial of the same family on (one of) its dataset(s); a referenced
    trial on another dataset is replaced by its same-design sibling on the target dataset, as the service does."""
    trials = campaign.trials(program)
    control = rigor.control_trial({"ablation": {"control_reference": getattr(plan, "control_reference", None)}}, trials)
    if control is None:
        return False
    if "result" not in control:
        return True
    family = _key(getattr(plan, "method_family", None)) or _key(rigor.method_family(control))
    identity = control.get("spec", {}).get("plan_identity") or control.get("identity")
    for dataset_id in targets:
        local = (
            control
            if control.get("dataset_id") == dataset_id
            else next(
                (
                    t
                    for t in trials
                    if t.get("dataset_id") == dataset_id
                    and identity
                    and (t.get("spec", {}).get("plan_identity") or t.get("identity")) == identity
                ),
                None,
            )
        )
        if local is not None and _completed(local) and _key(rigor.method_family(local)) == family:
            return True
    return False


def addressed_items(program, plan, items=None):
    """Plannable outstanding items this plan would address."""
    items = outstanding_work(program) if items is None else items
    kind = _kind(plan)
    family = _key(getattr(plan, "method_family", None))
    targets = plan_targets(plan)
    counted = None
    out = []
    for item in items:
        if not item.plannable:
            continue
        if item.kind in {"coverage", "repetition"} and item.family is None:
            if kind != "main" or not family:
                continue
            if item.kind == "coverage":
                counted = counted_families(program) if counted is None else counted
                if family in counted:
                    continue
            out.append(item)
        elif item.kind in {"coverage", "repetition"}:
            if kind in {"main", "ablation"} and family == _key(item.family) and item.dataset_id in targets:
                out.append(item)
        elif item.kind == "ablation":
            if kind == "ablation" and _ablation_plan_ok(program, plan, targets):
                out.append(item)
        elif item.kind == "analysis" and kind == "analysis" and item.dataset_id in targets:
            out.append(item)
    return out


def free_designs_used(cycle):
    """Designs of this cycle admitted on the free exploratory budget (legacy exploratory trials count)."""
    designs = set()
    for e in (cycle or {}).get("experiments", []):
        admission = (e.get("admission") or {}).get("kind") if isinstance(e.get("admission"), dict) else None
        if admission == "free" or (admission is None and e.get("spec", {}).get("source_kind") == "exploratory"):
            designs.add(e.get("spec", {}).get("plan_identity") or e.get("identity") or e.get("job_id"))
    return len(designs)


def free_designs_remaining(program, cycle):
    allowance = int(program["mission"].get("exploratory_designs_per_cycle", DEFAULT_FREE_DESIGNS))
    return max(0, allowance - free_designs_used(cycle))


def _current_cycle(program):
    cycles = program.get("state", {}).get("cycles") or []
    return cycles[-1] if cycles else {"experiments": []}


def budget_room(program, cycle=None):
    """Experiments still allowed in this cycle (None = unbounded)."""
    mission, state = program["mission"], program.get("state", {})
    cycle = _current_cycle(program) if cycle is None else cycle
    rooms = []
    if mission.get("max_experiments") is not None:
        rooms.append(mission["max_experiments"] - state.get("usage", {}).get("experiments", 0))
    if mission.get("experiments_per_question") is not None:
        rooms.append(mission["experiments_per_question"] - len(cycle.get("experiments", [])))
    return min(rooms) if rooms else None


def admits(program, plan, cycle=None, items=None):
    """(allowed, reason) for a proposed experiment; reason is '<code>: <detail>'."""
    if getattr(plan, "action", "experiment") != "experiment":
        return True, "not_an_experiment: no experiment is run"
    cycle = _current_cycle(program) if cycle is None else cycle
    targets = plan_targets(plan)
    room = budget_room(program, cycle)
    if room is not None and len(targets) > room:
        return False, (
            f"multi_dataset_budget_exceeded: {len(targets)} experiment(s) requested, {max(room, 0)} "
            "left within experiments_per_question / max_experiments"
        )
    for dataset_id in targets:
        refusal = tuning.tuning_refusal(program, _view(plan, dataset_id))
        if refusal:
            return False, refusal if refusal.startswith("tuning_cap") else f"method_family_required: {refusal}"
    if getattr(plan, "gap_id", None):
        return True, "gap_backed: literature-grounded design"
    hit = addressed_items(program, plan, items)
    if hit:
        return True, "requirement: " + ", ".join(i.key for i in hit)
    if free_designs_remaining(program, cycle) > 0:
        return True, "free_exploratory_design: within the cycle's free exploratory budget"
    return False, (
        "exploratory_not_permitted: the cycle's free exploratory designs are used and the plan addresses "
        "no outstanding requirement"
    )


def admission_kind(reason):
    code = reason.split(":", 1)[0]
    return {"requirement": "requirement", "free_exploratory_design": "free", "gap_backed": "gap_backed"}.get(code)


def describe(items):
    return "; ".join(
        f"{i.kind} {i.family or 'any family'} on {i.dataset_id or 'any dataset'}"
        + (" (in progress)" if i.pending else "")
        + (" (attempts exhausted)" if i.exhausted else "")
        for i in items
    )


# ---------------------------------------------------------------- deterministic requirement plans

# Default single-family designs for the estimators in design_analysis.KNOWN_ESTIMATORS (keyword arguments valid
# for scikit-learn 1.7.0 / xgboost-cpu 3.0.2). "ablation" is the ONE factor a requirement-driven ablation changes.
SEED = "seed"
TEMPLATES = {
    "RandomForestClassifier": {
        "params": {"n_estimators": 200, "max_depth": None, "random_state": SEED, "n_jobs": 1},
        "ablation": ("max_depth", 4),
    },
    "ExtraTreesClassifier": {
        "params": {"n_estimators": 200, "max_depth": None, "random_state": SEED, "n_jobs": 1},
        "ablation": ("max_depth", 4),
    },
    "XGBClassifier": {
        "params": {
            "n_estimators": 200,
            "max_depth": 6,
            "learning_rate": 0.1,
            "tree_method": "hist",
            "random_state": SEED,
            "n_jobs": 1,
        },
        "ablation": ("max_depth", 2),
    },
    "GradientBoostingClassifier": {
        "params": {"n_estimators": 100, "max_depth": 3, "learning_rate": 0.1, "random_state": SEED},
        "ablation": ("max_depth", 1),
    },
    "HistGradientBoostingClassifier": {
        "params": {"max_iter": 200, "max_depth": None, "learning_rate": 0.1, "random_state": SEED},
        "ablation": ("max_depth", 2),
    },
    "AdaBoostClassifier": {
        "params": {"n_estimators": 100, "learning_rate": 1.0, "random_state": SEED},
        "ablation": ("n_estimators", 10),
    },
    "DecisionTreeClassifier": {"params": {"max_depth": None, "random_state": SEED}, "ablation": ("max_depth", 4)},
    "MLPClassifier": {
        "scale": True,
        "params": {
            "hidden_layer_sizes": (100,),
            "alpha": 0.0001,
            "max_iter": 300,
            "early_stopping": True,
            "random_state": SEED,
        },
        "ablation": ("hidden_layer_sizes", (10,)),
    },
    "LogisticRegression": {"scale": True, "params": {"C": 1.0, "max_iter": 1000}, "ablation": ("C", 0.01)},
    "SVC": {"scale": True, "params": {"C": 1.0, "kernel": "rbf", "gamma": "scale"}, "ablation": ("C", 0.1)},
    "LinearSVC": {"scale": True, "params": {"C": 1.0, "max_iter": 5000}, "ablation": ("C", 0.01)},
    "KNeighborsClassifier": {"scale": True, "params": {"n_neighbors": 5}, "ablation": ("n_neighbors", 25)},
    "SGDClassifier": {
        "scale": True,
        "params": {"loss": "hinge", "alpha": 0.0001, "max_iter": 1000, "random_state": SEED},
        "ablation": ("alpha", 0.01),
    },
    "GaussianNB": {"params": {"var_smoothing": 1e-9}, "ablation": ("var_smoothing", 1e-3)},
    "BernoulliNB": {"scale": True, "params": {"alpha": 1.0}, "ablation": ("alpha", 0.01)},
    "NearestCentroid": {"scale": True, "params": {"metric": "euclidean"}, "ablation": ("shrink_threshold", 0.5)},
}


def template_for(family):
    key = _key(family)
    return next((name for name in TEMPLATES if _key(name) == key), None) if key else None


def _value(v):
    return "seed" if v == SEED else repr(v)


def render(name, params):
    args = ", ".join(f"{k}={_value(v)}" for k, v in params.items())
    estimator = f"{name}({args})"
    if TEMPLATES[name].get("scale"):
        return f"Pipeline of StandardScaler() then {estimator}"
    return f"{estimator} on the raw numeric features"


def _method(name, params, cv_folds, note=""):
    return (
        f"Single-family trial: {render(name, params)}. Fixed hyperparameters; no tuning, no internal model "
        "selection, no other estimator family. Every component is fit on train_x only inside fit(); random_state "
        f"is the seed argument where the estimator supports it. Repeated evaluation: the mission seeds and "
        f"{cv_folds}-fold stratified CV on the training split.{note}"
    )


def _limits(program):
    return rigor.thresholds(program["mission"]) or {}


def _cv(program):
    return min(10, max(3, int(_limits(program).get("min_cv_folds") or 5)))


def _attempt_note(item):
    return f" Requirement attempt {item.attempts + 1}." if item.attempts else ""


def _choose_new_family(program, trials):
    counted = counted_families(program)
    tried = {_key(rigor.method_family(t)) for t in trials if rigor.method_family(t)}
    preferred = [template_for(f) for f in _limits(program).get("compare_families") or []]
    for name in [n for n in preferred if n] + list(TEMPLATES):
        if _key(name) not in counted and _key(name) not in tried:
            return name
    return next((n for n in [p for p in preferred if p] + list(TEMPLATES) if _key(n) not in counted), None)


def _main_plan(program, item, name, datasets):
    params = dict(TEMPLATES[name]["params"])
    cv = _cv(program)
    where = datasets[0] if len(datasets) == 1 else ", ".join(datasets)
    return dict(
        action="experiment",
        trial_kind="main",
        method_family=name,
        dataset_id=datasets[0],
        dataset_ids=datasets if len(datasets) > 1 else [],
        cv_folds=cv,
        control_reference="baseline",
        evidence_ids=list(datasets),
        reason=f"Requirement-driven plan for outstanding {item.kind} work: {item.reason}"[:3000],
        hypothesis=(
            f"{name} with a fixed default configuration reaches a mean validation accuracy above the "
            f"registered baseline on {where}; the trial fills required {item.kind} evidence for the "
            f"mission.{_attempt_note(item)}"
        ),
        method_description=_method(name, params, cv, _attempt_note(item)),
        expected_observation=f"A valid single-family {name} result with repeated evaluation on {where}.",
        manipulated_factor=None,
        controlled_factors=["seeds", f"{cv}-fold CV on the training split"],
        falsification_criteria="Mean validation accuracy not above the registered baseline of the dataset.",
    ), {"template": name, "params": {k: _value(v) for k, v in params.items()}}


def _ablation_plan(program, item, trials):
    control = next((t for t in trials if t.get("job_id") == item.control_reference), None)
    name = template_for(rigor.method_family(control)) if control else None
    if not name:
        return None
    param, value = TEMPLATES[name]["ablation"]
    cv = _cv(program)
    template = (control.get("requirement") or {}).get("template")
    params = dict(TEMPLATES[name]["params"])
    old = params.get(param)
    if template == name:
        params[param] = value
        method = _method(
            name,
            params,
            cv,
            f" Ablation of {control['job_id']}: only {param} changes "
            f"({_value(old)} -> {_value(value)}).{_attempt_note(item)}",
        )
    else:
        method = (
            f"Reproduce exactly the single-family design of control trial {control['job_id']} "
            f"({control.get('spec', {}).get('method_description', '')[:900]}) and change only ONE factor: set "
            f"{name} {param}={_value(value)}. Every other setting, the preprocessing, the seeds and "
            f"{cv}-fold stratified CV on the training split stay identical; everything is fit on train_x only."
            f"{_attempt_note(item)}"
        )
    dataset_id = control["dataset_id"]
    return dict(
        action="experiment",
        trial_kind="ablation",
        method_family=name,
        dataset_id=dataset_id,
        cv_folds=cv,
        control_reference=control["job_id"],
        evidence_ids=[dataset_id, control["job_id"]],
        reason=f"Requirement-driven plan for outstanding ablation work: {item.reason}"[:3000],
        hypothesis=(
            f"Changing only {param} of {name} (control {control['job_id']}) to {_value(value)} changes the "
            f"mean validation accuracy on {dataset_id} relative to the control.{_attempt_note(item)}"
        ),
        method_description=method,
        expected_observation=f"A same-family single-factor comparison against {control['job_id']} on {dataset_id}.",
        manipulated_factor=f"{param}: {_value(old)} -> {_value(value)}",
        controlled_factors=[name, "all other hyperparameters", "preprocessing", "seeds", f"{cv}-fold CV"],
        falsification_criteria=f"|accuracy difference vs {control['job_id']}| below the seed standard deviation.",
    ), {
        "template": name if template == name else None,
        "params": {k: _value(v) for k, v in params.items()},
        "ablates": control["job_id"],
    }


def _analysis_plan(program, item):
    probe = (
        " plus a rotation probe (random orthogonal rotation, RF and MLP refit, 3-fold CV on train)"
        if program["mission"].get("enable_rotation_probe")
        else ""
    )
    return dict(
        action="experiment",
        trial_kind="analysis",
        dataset_id=item.dataset_id,
        evidence_ids=[item.dataset_id],
        reason=f"Requirement-driven plan for outstanding analysis work: {item.reason}"[:3000],
        hypothesis=(
            f"Train-only properties of {item.dataset_id} (feature informativeness, correlation"
            f"{', rotation sensitivity' if probe else ''}) help explain the differences between the "
            "evaluated families on this dataset."
        ),
        method_description=(
            f"Host-side analysis of the training split only: mutual information with the label, "
            f"feature-correlation summary, class balance{probe}. No validation or test rows are read."
        ),
    ), {"template": None}


def build_plan(program, item, available, room=None, items=None):
    """(plan dict, requirement record) for one item, or None when it cannot be planned now."""
    trials = campaign.trials(program)
    available = list(available)
    if item.kind == "analysis":
        return _analysis_plan(program, item) if item.dataset_id in available else None
    if item.kind == "ablation":
        return _ablation_plan(program, item, trials) if item.control_reference else None
    if item.family is None:
        name = _choose_new_family(program, trials)
        datasets = [d for d in program_datasets(program, trials) if d in available][:1]
        return _main_plan(program, item, name, datasets) if name and datasets else None
    name = template_for(item.family)
    if not name or item.dataset_id not in available:
        return None
    same = [
        i.dataset_id
        for i in (items or [item])
        if i.kind == item.kind
        and _key(i.family) == _key(item.family)
        and i.rigor_item == item.rigor_item
        and i.plannable
        and i.dataset_id in available
    ]
    datasets = list(dict.fromkeys([item.dataset_id] + same))[: max(1, item.needed)]
    if room is not None:
        datasets = datasets[: max(0, room)]
    return _main_plan(program, item, name, datasets) if datasets else None


def requirement_plan(program, available, *, prefer=None, cycle=None, room=None):
    """Templated plan for the first plannable outstanding item (``prefer`` items first), or None.

    Returns (plan dict, item, requirement record). Only classification_split missions (sklearn sandbox) are planned."""
    if program["mission"].get("experiment_schema_version") != "classification_split":
        return None
    items = outstanding_work(program)
    cycle = _current_cycle(program) if cycle is None else cycle
    room = budget_room(program, cycle) if room is None else room
    if room is not None and room <= 0:
        return None
    candidates = [i for i in items if i.plannable]
    if prefer is not None:
        candidates.sort(key=lambda i: 0 if prefer(i) else 1)
    for item in candidates:
        built = build_plan(program, item, available, room, items)
        if built is None:
            continue
        plan, record = built
        view = SimpleNamespace(**plan)
        if item not in addressed_items(program, view, items):
            continue
        if any(tuning.tuning_refusal(program, _view(view, d)) for d in plan_targets(view)):
            continue
        return (
            plan,
            item,
            {**record, "key": item.key, "kind": item.kind, "family": item.family, "dataset_id": item.dataset_id},
        )
    return None
