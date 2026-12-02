"""Fixed experiment stopping rules; negative results are valid outcomes."""


def decide(
    *, score: float | None, baseline: float, min_improvement: float, rounds: int, limit: int | None = None
) -> str:
    if score is not None and score - baseline >= min_improvement:
        return "validation_target_met"
    if limit is not None and rounds >= limit:
        return "round_limit"
    return "repair" if score is None else "refine"
