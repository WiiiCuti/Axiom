"""Stratified k-fold cross-validation on the development TRAIN split only.

Fold assignment depends only on the training labels, k and a fixed fold seed, so
trials evaluated on the same training split share identical folds and their
per-fold scores can be compared pairwise. Validation, confirmation, holdout and
final-test rows are never used here.
"""

from __future__ import annotations

import hashlib
import random

CV_FOLD_SEED = 0
CV_VERSION = "stratified_kfold_v1"


def stratified_folds(labels: list[int], k: int, fold_seed: int = CV_FOLD_SEED) -> list[int]:
    """Return a fold index (0..k-1) for every training row, stratified by label."""
    if k < 2:
        raise ValueError("k-fold CV requires k >= 2")
    by_class: dict[int, list[int]] = {}
    for i, y in enumerate(labels):
        by_class.setdefault(y, []).append(i)
    rng = random.Random(fold_seed)
    assignment = [0] * len(labels)
    offset = 0
    for label in sorted(by_class):
        idx = by_class[label][:]
        rng.shuffle(idx)
        for j, i in enumerate(idx):
            assignment[i] = (offset + j) % k
        offset += len(idx)
    if any(sum(1 for a in assignment if a == f) == 0 for f in range(k)):
        raise ValueError("Too few training rows for the requested number of folds")
    return assignment


def fold_fingerprint(assignment: list[int]) -> str:
    return hashlib.sha256(",".join(map(str, assignment)).encode()).hexdigest()


async def run_cv(runner, code, train_rows, k, seed, classes, *, image_id, run_kwargs, diagnostics_fn):
    """Fit on k-1 training folds and score the held-out training fold, for each fold."""
    assignment = stratified_folds([r.label for r in train_rows], k)
    per_fold = []
    for fold in range(k):
        fit_rows = [r for r, a in zip(train_rows, assignment, strict=True) if a != fold]
        held = [r for r, a in zip(train_rows, assignment, strict=True) if a == fold]
        output = await runner.run(
            code=code,
            train_x=[r.features for r in fit_rows],
            train_y=[r.label for r in fit_rows],
            eval_x=[r.features for r in held],
            seed=seed,
            image_id=image_id,
            **run_kwargs,
        )
        if output.get("protocol_status") != "passed":
            raise RuntimeError(f"CV fold {fold} protocol status {output.get('protocol_status')}")
        per_fold.append(diagnostics_fn(output["predictions"], held, classes)["accuracy"])
    return per_fold, fold_fingerprint(assignment)
