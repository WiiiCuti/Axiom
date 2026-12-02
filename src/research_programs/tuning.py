"""A bounded retry policy based on completed development comparisons."""

import re

from src.research_programs import campaign, rigor


def _family(value):
    return re.sub(r"[^a-z0-9]", "", value.lower())


def current_incumbent_id(program, dataset_id):
    state = program["state"]
    incumbent = state.get("incumbents", {}).get(dataset_id, {})
    return incumbent.get(
        "job_id", "baseline" if state.get("per_dataset_incumbents") else state.get("incumbent_job_id", "baseline")
    )


def failed_tuning_trials(program, dataset_id, family):
    """Valid main trials of ``family`` on ``dataset_id`` that did not beat the dataset's current incumbent."""
    family = _family(family or "")
    incumbent_id = current_incumbent_id(program, dataset_id)
    failed = []
    for trial in campaign.trials(program):
        comparison = trial.get("incumbent_comparison") or {}
        if (
            trial.get("dataset_id") == dataset_id
            and trial.get("trial_kind", "main") == "main"
            and _family(rigor.method_family(trial) or "") == family
            and comparison.get("incumbent_job_id") == incumbent_id
            and comparison.get("candidate_score") is not None
            and not comparison.get("beat_incumbent")
            and rigor.is_valid(trial)
        ):
            failed.append(trial)
    return failed


def tuning_limit(program):
    return program["mission"].get("max_tuning_trials_per_family", 3)


def capped_cells(program):
    """(dataset_id, family, last failed trial) for every family that reached the tuning cap on a dataset."""
    cells = {}
    for trial in campaign.trials(program):
        family = rigor.method_family(trial)
        if trial.get("trial_kind", "main") != "main" or not family or not trial.get("dataset_id"):
            continue
        cells.setdefault((trial["dataset_id"], _family(family)), family)
    out = []
    for (dataset_id, _key), family in cells.items():
        failed = failed_tuning_trials(program, dataset_id, family)
        if len(failed) >= tuning_limit(program):
            out.append((dataset_id, family, failed[-1]))
    return out


def tuning_refusal(program, plan):
    if plan.trial_kind in {"ablation", "analysis"}:
        return None
    family = _family(plan.method_family or "")
    if not family:
        return (
            "Declare method_family before running a model trial."
            if program["mission"].get("baseline_dataset_ids")
            else None
        )
    failed = failed_tuning_trials(program, plan.dataset_id, plan.method_family)
    if len(failed) >= tuning_limit(program):
        incumbent_id = current_incumbent_id(program, plan.dataset_id)
        return (
            f"tuning_cap: {plan.method_family} has {len(failed)} unsuccessful trials against "
            f"{incumbent_id} on {plan.dataset_id}. Run a dataset-property analysis or a single-factor "
            "ablation explaining the failure before proposing further tuning."
        )
    return None
