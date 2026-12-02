"""Deterministic rigor floor a campaign must meet before an advisor conclusion is honoured.

Thresholds are mission settings. Missions persisted before these settings existed
carry none of the keys and keep their old semantics (no rigor floor).
Only development-data trials are inspected; confirmation/holdout results are never read.
"""

import re

from src.research_programs import campaign, facts

RIGOR_KEYS = ("rigor_min_method_families", "rigor_min_seeds", "rigor_min_ablation_trials")
MIN_CV_FOLDS = 3
VALID_QUALITIES = frozenset({"valid", "valid_exploration"})


def thresholds(mission):
    if (
        not any(k in mission for k in RIGOR_KEYS)
        and mission.get("rigor_min_datasets", 1) == 1
        and not mission.get("compare_families")
    ):
        return None
    return {
        "min_datasets": int(mission.get("rigor_min_datasets", 1)),
        "compare_families": [str(f) for f in mission.get("compare_families") or [] if str(f).strip()],
        "min_method_families": int(mission.get("rigor_min_method_families", 2) or 0),
        "min_seeds": int(mission.get("rigor_min_seeds", 3) or 0),
        "min_ablation_trials": int(mission.get("rigor_min_ablation_trials", 1) or 0),
        "min_cv_folds": max(MIN_CV_FOLDS, int(mission.get("rigor_min_cv_folds", 5) or 0)),
    }


def planned_cv_folds(program, plan):
    """CV folds for a new trial: the advisor's request, raised to the rigor floor (classification_split only)."""
    mission = program["mission"]
    if mission.get("experiment_schema_version") != "classification_split":
        return None
    requested = getattr(plan, "cv_folds", None)
    limits = thresholds(mission)
    if limits is None:
        return requested
    return min(10, max(int(requested or 0), limits["min_cv_folds"]))


def _norm(text):
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def _best_round(trial):
    result = trial.get("result", {})
    return next(
        (r for r in result.get("rounds", []) if r.get("round") == result.get("best_round")),
        None,
    )


# Meta-estimators whose observed base learner is part of the same model, not a second family.
META_ESTIMATOR_BASES = {"AdaBoostClassifier": frozenset({"DecisionTreeClassifier"})}
# A declared method_family naming an explicit ensemble makes a multi-estimator model its own family.
ENSEMBLE_FAMILY_RE = re.compile(r"\b(voting|stacking|stacked|ensemble)\b", re.I)
MULTI_FAMILY_QUALITY = "invalid_multi_family_selection"


def _observed_estimators(trial):
    result = trial.get("result", {})
    best = _best_round(trial) or {}
    for design in (best.get("observed_design"), result.get("observed_design")):
        if isinstance(design, dict) and design.get("estimators"):
            return [str(e) for e in design["estimators"]]
    return []


def estimator_families(trial):
    """Distinct estimator families of the final (best-round) model; preprocessing is not a family."""
    names = set(_observed_estimators(trial))
    for meta, bases in META_ESTIMATOR_BASES.items():
        if meta in names:
            names -= bases
    return sorted(names)


def declared_ensemble(trial):
    declared = trial.get("method_family") or trial.get("spec", {}).get("method_family") or ""
    return bool(ENSEMBLE_FAMILY_RE.search(str(declared)))


def multi_family_selection(trial):
    """A main/ablation trial whose final model spans > 1 estimator family (e.g. an internal select-best).

    Returns None for single-family trials, analysis trials and declared voting/stacking ensembles;
    otherwise the observed families and, when the sandbox recorded the fitted model class, which won.
    """
    if trial.get("trial_kind", "main") not in {"main", "ablation"}:
        return None
    families = estimator_families(trial)
    best = _best_round(trial) or {}
    fitted = sorted({str(c) for c in best.get("fitted_model_classes") or [] if c})
    if len(families) <= 1 and len(set(fitted) & _known_estimators()) <= 1:
        return None
    if declared_ensemble(trial):
        return None
    selected = [c for c in fitted if c in families] or fitted
    return {
        "observed_families": families or fitted,
        "fitted_model_classes": fitted,
        "selected_family": selected[0] if len(selected) == 1 else None,
    }


def _known_estimators():
    from src.experiments.design_analysis import KNOWN_ESTIMATORS  # lazy: keeps this module light

    return set(KNOWN_ESTIMATORS)


def method_family(trial):
    """Family of the evaluated model: code-observed estimators first, then the advisor's declared family."""
    result = trial.get("result", {})
    if len(estimator_families(trial)) > 1 and declared_ensemble(trial):
        return _norm(trial.get("method_family") or trial.get("spec", {}).get("method_family"))
    families = estimator_families(trial)
    if families:
        return "+".join(families)
    declared = trial.get("method_family") or trial.get("spec", {}).get("method_family")
    if declared:
        return _norm(declared)
    planned = result.get("planned_design") or {}
    if planned.get("estimators"):
        return "+".join(sorted(str(e) for e in planned["estimators"]))
    return None


def is_valid(trial):
    result = trial.get("result", {})
    if result.get("quality_status") not in VALID_QUALITIES:
        return False
    if trial.get("protocol_violation") or result.get("protocol_violation"):
        return False
    # Never count confirmation/holdout trials toward the development rigor floor.
    spec = trial.get("spec", {})
    return spec.get("mode", "explore") == "explore" and not spec.get("confirmation_of")


def per_seed_scores(trial):
    best = _best_round(trial) or {}
    return [v for v in (best.get("metrics") or {}).get("per_seed") or [] if isinstance(v, (int, float))]


def is_deterministic_under_seeds(trial):
    """Observed: >= 2 seeds produced identical development scores, so seeds measure no variability."""
    return facts.seed_determinism(per_seed_scores(trial)) == "deterministic_under_seeds"


def observed_cv_folds(trial):
    """Completed training-split k-fold CV recorded by the experiment (not merely requested)."""
    cv = trial.get("result", {}).get("cv_evaluation") or {}
    if cv.get("status") != "completed":
        return 0
    return len(cv.get("per_fold") or [])


def repeated_evaluation(trial):
    """Number of independent development evaluations: observed CV folds, or seeds unless the
    estimator was observed to be deterministic under seeds (then seeds measure nothing)."""
    spec = trial.get("spec", {})
    folds = observed_cv_folds(trial) or int(trial.get("cv_folds") or 0)
    per_seed = per_seed_scores(trial)
    seeds = len(spec.get("seeds") or [])
    seed_reps = min(seeds, len(per_seed)) if per_seed else seeds
    if is_deterministic_under_seeds(trial):
        seed_reps = 0
    return max(folds, seed_reps)


def meets_repetition(trial, limits):
    if limits is None or limits["min_seeds"] == 0:
        return True
    folds = observed_cv_folds(trial) or int(trial.get("cv_folds") or 0)
    if folds >= limits["min_cv_folds"]:
        return True
    if is_deterministic_under_seeds(trial):
        return False
    return repeated_evaluation(trial) >= limits["min_seeds"]


def control_trial(trial, prior_trials):
    """The earlier program trial whose job id appears in the trial's control_reference (None = baseline)."""
    ablation = trial.get("ablation") or {}
    control = (ablation.get("control_reference") or trial.get("spec", {}).get("control_reference") or "").strip()
    if not control:
        return None
    return next((p for p in prior_trials if p.get("job_id") and p["job_id"] in control), None)


def changes_family(trial, control):
    """A different estimator family than the control's is a different method, not a single-factor change."""
    a, b = _family_key(method_family(trial)), _family_key(method_family(control))
    return bool(a and b and a != b)


def is_ablation(trial, prior_trials):
    """Ablation = a same-family single-factor sensitivity trial of an earlier trial on the SAME dataset.

    - trial_kind 'ablation' counts when its control is an earlier trial of the same estimator family on the same
      dataset (the registered baseline is not a control; a different family is a different method);
    - a trial explicitly declared 'main' (or 'analysis') never counts;
    - an undeclared kind counts only for a declared factor changed within the SAME family against an earlier
      trial on the SAME dataset.
    ``prior_trials`` are the earlier trial dicts (job ids alone are accepted for legacy callers: a control known
    only by its id is trusted)."""
    prior = [p if isinstance(p, dict) else {"job_id": p} for p in prior_trials]
    control = control_trial(trial, prior)
    if (
        control is not None
        and "result" in control
        and (changes_family(trial, control) or control.get("dataset_id") != trial.get("dataset_id"))
    ):
        return False
    kind = trial.get("trial_kind")
    if kind == "ablation":
        return control is not None
    if kind == "analysis" or (kind == "main" and trial.get("trial_kind_declared")):
        return False
    ablation = trial.get("ablation") or {}
    factor = ablation.get("manipulated_factor") or trial.get("spec", {}).get("manipulated_factor")
    return bool(factor) and control is not None


def unresolved_deterministic(trials, limits):
    """Valid trials observed deterministic under seeds without enough CV folds, unless a later-or-earlier
    counted trial of the same family on the same dataset already provides the repeated evaluation."""
    if limits is None or limits["min_seeds"] == 0:
        return []
    counted = [t for t in trials if is_valid(t) and meets_repetition(t, limits)]
    out = []
    for t in trials:
        if not (is_valid(t) and not meets_repetition(t, limits) and is_deterministic_under_seeds(t)):
            continue
        family = _family_key(method_family(t))
        if not any(
            c.get("dataset_id") == t.get("dataset_id") and _family_key(method_family(c)) == family for c in counted
        ):
            out.append(t)
    return out


def status(program):
    """Reporting view of the rigor floor. Whether an item is met comes from requirements.outstanding_work, the
    single source of truth for experiment control: missing is empty iff no work is outstanding."""
    from src.research_programs import requirements  # lazy: requirements builds on this module

    limits = thresholds(program["mission"])
    trials = campaign.trials(program)
    seen = []
    families, ablations, counted = {}, [], []
    for t in trials:
        if is_valid(t) and meets_repetition(t, limits):
            counted.append(t.get("job_id"))
            fam = method_family(t)
            if fam:
                families.setdefault(fam, []).append(t.get("job_id"))
            if is_ablation(t, seen):
                ablations.append(t.get("job_id"))
        seen.append(t)
    if limits is None:
        return {"enforced": False, "met": True, "items": [], "missing": [], "families": families}
    work = requirements.outstanding_work(program)
    unmet = {w.rigor_item for w in work}
    items = [
        {
            "item": "method_families",
            "required": limits["min_method_families"],
            "observed": len(families),
            "detail": families,
        },
        {
            "item": "repeated_evaluation",
            "required": limits["min_seeds"],
            "observed": len(counted),
            "detail": "valid trials evaluated with >= required seeds (seed-sensitive estimators) or k-fold CV on development data",
            "required_cv_folds": limits["min_cv_folds"],
            "deterministic_without_cv": [t.get("job_id") for t in unresolved_deterministic(trials, limits)],
        },
        {
            "item": "ablation_trials",
            "required": limits["min_ablation_trials"],
            "observed": len(ablations),
            "detail": ablations,
        },
    ]
    if limits["min_datasets"] > 1 and not limits["compare_families"]:
        # Without compare_families, every family with valid evidence needs repeated valid trials on
        # >= min_datasets datasets. Analysis trials (no family) are not compared.
        coverage = {}
        for trial in trials:
            family = method_family(trial)
            if family and is_valid(trial):
                coverage.setdefault(family, set())
                if meets_repetition(trial, limits) and trial.get("dataset_id"):
                    coverage[family].add(trial["dataset_id"])
        items.append(
            {
                "item": "datasets",
                "required": limits["min_datasets"],
                "observed": min(map(len, coverage.values()), default=0),
                "detail": {f: sorted(ds) for f, ds in coverage.items()},
            }
        )
    coverage = None
    if limits["compare_families"]:
        coverage = comparison_coverage(program, trials, limits)
        items.append(
            {
                "item": "compare_families",
                "required": limits["min_datasets"],
                "observed": min((len(c["covered"]) for c in coverage.values()), default=0),
                "detail": coverage,
            }
        )
    analysis = [w for w in work if w.rigor_item == "analysis_trials"]
    if analysis:
        items.append(
            {
                "item": "analysis_trials",
                "required": len(analysis),
                "observed": sum(1 for t in trials if t.get("trial_kind") == "analysis"),
                "detail": [w.reason for w in analysis],
            }
        )
    for item in items:
        item["met"] = item["item"] not in unmet
    missing = [describe(i) for i in items if not i["met"]]
    out = {
        "enforced": True,
        "met": not missing,
        "items": items,
        "missing": missing,
        "families": families,
        "outstanding_work": [w.as_dict() for w in work],
    }
    if coverage is not None:
        out["comparison_coverage"] = coverage
    return out


def _family_key(name):
    return re.sub(r"[^a-z0-9]", "", str(name or "").lower())


def comparison_coverage(program, trials, limits):
    """Family x dataset cells of mission.compare_families: datasets with a valid, repeated,
    single-family main/ablation trial of that family, and the program datasets still missing."""
    mission = program["mission"]
    datasets = list(
        dict.fromkeys(
            ([mission["baseline_dataset_id"]] if mission.get("baseline_dataset_id") else [])
            + list(mission.get("baseline_dataset_ids") or [])
            + [t["dataset_id"] for t in trials if t.get("dataset_id")]
        )
    )
    out = {}
    for family in limits["compare_families"]:
        covered = []
        for t in trials:
            if (
                t.get("trial_kind", "main") in {"main", "ablation"}
                and is_valid(t)
                and meets_repetition(t, limits)
                and t.get("dataset_id")
                and _family_key(method_family(t)) == _family_key(family)
            ):
                covered.append(t["dataset_id"])
        covered = list(dict.fromkeys(covered))
        out[family] = {
            "covered": covered,
            "missing": [d for d in datasets if d not in covered],
            "required_datasets": limits["min_datasets"],
        }
    return out


def describe(item):
    if item["item"] == "compare_families":
        cells = "; ".join(
            f"{family}: covered {len(c['covered'])}/{item['required']}, missing datasets {', '.join(c['missing']) or 'none'}"
            for family, c in item["detail"].items()
            if len(c["covered"]) < item["required"]
        )
        return (
            f"Each family in mission.compare_families needs valid single-family trials (repeated evaluation) on "
            f">= {item['required']} datasets; uncovered: {cells}."
        )
    if item["item"] == "analysis_trials":
        return "Need a train-only dataset analysis (trial_kind='analysis') where required: " + " ".join(item["detail"])
    if item["item"] == "datasets":
        return f"Every compared family needs valid repeated trials on >= {item['required']} datasets; coverage: {item['detail']}."
    if item["item"] == "method_families":
        return (
            f"Need valid trials from >= {item['required']} distinct method families "
            f"(observed {item['observed']}: {', '.join(item['detail']) or 'none'}); plan a trial of a different model family."
        )
    if item["item"] == "repeated_evaluation":
        text = (
            f"Each counted trial must use >= {item['required']} seeds or k-fold CV on development data "
            f"(qualifying trials: {item['observed']})."
        )
        if item.get("deterministic_without_cv"):
            text += (
                f" Trials {', '.join(item['deterministic_without_cv'])} are deterministic under seeds (identical "
                f"per-seed scores), so seeds do not count: re-run them with cv_folds >= {item['required_cv_folds']} "
                "(stratified k-fold CV on the training split)."
            )
        return text
    return (
        f"Need >= {item['required']} ablation/sensitivity trial(s) (observed {item['observed']}): change ONE factor "
        "(a key hyperparameter or preprocessing toggle) of an earlier trial, set trial_kind='ablation' and "
        "control_reference to that trial's job_id."
    )
