"""Deterministic campaign policy; suggestions cannot open the holdout early."""

import math

from src.research_programs import facts


def enabled(program):
    # Persisted missions created before this policy keep their old semantics.
    return program["mission"].get("completion_policy", "advisor") == "budget"


def trials(program):
    return [trial for cycle in program["state"]["cycles"] for trial in cycle["experiments"]]


def valid_score(trial):
    """Return validation score of a valid trial.

    Note: `best.get('protocol_status') in (None, 'passed')` allows legacy trials
    recorded prior to protocol probing for database compatibility. Missing
    `protocol_status` does NOT imply protocol verification was passed.
    """
    result = trial.get("result", {})
    if result.get("quality_status") != "valid_exploration" or trial.get("protocol_violation"):
        return None
    best = next(
        (
            r
            for r in result.get("rounds", [])
            if r.get("round") == result.get("best_round") and r.get("status") == "valid"
        ),
        None,
    )
    if (
        not best
        or best.get("protocol_violation")
        or result.get("protocol_violation")
        or best.get("protocol_status") not in (None, "passed")
    ):
        return None
    score = best.get("metrics", {}).get("mean")
    return score if isinstance(score, (int, float)) and math.isfinite(score) and 0 <= score <= 1 else None


def confirmation_candidate(program):
    candidates = [t for t in trials(program) if valid_score(t) is not None]
    if not candidates:
        return None
    nominated = program["state"].get("nominated_job_id")
    anchor = next((t for t in candidates if t["job_id"] == nominated), candidates[-1])

    # Accuracy on different datasets/protocols is not a ranking. Select within
    # the last nominated protocol, or the latest valid protocol if none was nominated.
    def protocol(t):
        return (
            t["dataset_id"],
            t["spec"]["metric"],
            t["spec"]["baseline"],
            tuple(t["spec"]["seeds"]),
            t["spec"]["timeout_seconds"],
        )

    comparable = [t for t in candidates if protocol(t) == protocol(anchor)]
    return max(comparable, key=valid_score)


def compact_result(result):
    # Detailed source, code and per-row predictions remain in ExperimentRepository.
    # Do not duplicate large data/code blobs across every program checkpoint.
    return {
        **{k: v for k, v in result.items() if k != "rounds"},
        "rounds": [
            {
                **{k: v for k, v in r.items() if k not in {"code", "executions"}},
                **({"code_facts": facts.code_facts(r["code"])} if r.get("code") else {}),
            }
            for r in result.get("rounds", [])
        ],
    }
