"""Training-split k-fold CV used for paired comparisons."""

import asyncio

from src.experiments.cv import fold_fingerprint, run_cv, stratified_folds


class Row:
    def __init__(self, i, label):
        self.features = [float(i)]
        self.label = label


def test_stratified_folds_are_deterministic_and_balanced():
    labels = [0] * 10 + [1] * 5
    a, b = stratified_folds(labels, 5), stratified_folds(labels, 5)
    assert a == b and fold_fingerprint(a) == fold_fingerprint(b)
    for f in range(5):
        members = [labels[i] for i, x in enumerate(a) if x == f]
        assert members.count(0) == 2 and members.count(1) == 1


def test_run_cv_fits_only_on_training_folds():
    rows = [Row(i, i % 2) for i in range(12)]
    seen = []

    class Runner:
        async def run(self, *, code, train_x, train_y, eval_x, seed, image_id, **kw):
            seen.append((len(train_x), len(eval_x)))
            assert not set(map(tuple, train_x)) & set(map(tuple, eval_x))
            return {"protocol_status": "passed", "predictions": [0] * len(eval_x)}

    def diag(pred, held, classes):
        return {"accuracy": sum(p == r.label for p, r in zip(pred, held)) / len(held)}

    per_fold, fp = asyncio.run(
        run_cv(Runner(), "code", rows, 3, 11, {0, 1}, image_id="img", run_kwargs={}, diagnostics_fn=diag)
    )
    assert len(per_fold) == 3 and all(abs(v - 0.5) < 1e-9 for v in per_fold)
    assert seen == [(8, 4)] * 3 and fp
