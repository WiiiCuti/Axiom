"""Paired comparisons on development scores (CV folds of the training split, or shared seeds).

Pure standard library. Validation folds from k-fold CV share training rows, so the
p-value is optimistic; the comparison records that caveat.
"""

import itertools
import math

# Two-sided 95% Student t quantiles, df 1..30.
_T975 = [
    12.706,
    4.303,
    3.182,
    2.776,
    2.571,
    2.447,
    2.365,
    2.306,
    2.262,
    2.228,
    2.201,
    2.179,
    2.160,
    2.145,
    2.131,
    2.120,
    2.110,
    2.101,
    2.093,
    2.086,
    2.080,
    2.074,
    2.069,
    2.064,
    2.060,
    2.056,
    2.052,
    2.048,
    2.045,
    2.042,
]
MAX_EXACT = 16


def _t975(df):
    return _T975[df - 1] if df <= len(_T975) else 1.96


def _betacf(a, b, x):
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c if abs(c) > 1e-300 else 1e300
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c if abs(c) > 1e-300 else 1e300
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-12:
            break
    return h


def _betai(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    if x < (a + 1) / (a + b + 2):
        return math.exp(lbeta) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lbeta) * _betacf(b, a, 1 - x) / b


def t_test_p(t, df):
    """Two-sided p-value of Student's t with df degrees of freedom."""
    if math.isinf(t):
        return 0.0
    return _betai(df / 2.0, 0.5, df / (df + t * t))


def sign_flip_p(diffs):
    """Exact two-sided paired sign-flip permutation p-value (Monte-Carlo-free; n <= MAX_EXACT)."""
    n = len(diffs)
    observed = abs(sum(diffs))
    if observed == 0:
        return 1.0
    hits = 0
    for signs in itertools.product((1, -1), repeat=n):
        if abs(sum(s * d for s, d in zip(signs, diffs))) >= observed - 1e-12:
            hits += 1
    return hits / 2**n


def paired_comparison(a, b, *, unit, a_id, b_id):
    """Mean of a-b over paired units with a 95% t interval and an exact sign-flip p-value."""
    if len(a) != len(b) or len(a) < 3 or len(a) > MAX_EXACT:
        return None
    diffs = [x - y for x, y in zip(a, b)]
    n = len(diffs)
    mean = sum(diffs) / n
    sd = math.sqrt(sum((d - mean) ** 2 for d in diffs) / (n - 1))
    half = _t975(n - 1) * sd / math.sqrt(n)
    if sd == 0:
        t_p = None  # zero variance of differences: the t statistic is undefined
    else:
        t_p = t_test_p(mean / (sd / math.sqrt(n)), n - 1)
    return {
        "a": a_id,
        "b": b_id,
        "unit": unit,
        "n": n,
        "mean_diff": mean,
        "sd_diff": sd,
        "ci95_low": mean - half,
        "ci95_high": mean + half,
        "p_value": t_p,
        "test": "paired t-test (two-sided)",
        "sign_flip_p_value": sign_flip_p(diffs),
        "caveat": (
            "CV folds share training rows; the test treats folds as independent and is optimistic."
            if unit == "cv_fold"
            else "Seeds re-run the same split; this measures seed variability only, not data variability."
        ),
    }


def cross_dataset_comparisons(trials):
    """One score per family/dataset: first valid main design, selected without scores.

    Avoid counting seeds, tuning trials, or folds as independent datasets.
    The exact two-sided sign test excludes ties from its binomial denominator.
    """
    scores = {}
    for trial in trials:
        if (
            not trial.get("valid")
            or trial.get("trial_kind", "main") != "main"
            or not trial.get("dataset_id")
            or not isinstance(trial.get("mean"), (int, float))
            or not math.isfinite(trial["mean"])
        ):
            continue
        scores.setdefault(trial["method_family"], {}).setdefault(trial["dataset_id"], trial["mean"])
    comparisons = []
    for a, b in itertools.combinations(sorted(scores), 2):
        datasets = sorted(scores[a].keys() & scores[b].keys())
        if not datasets:
            continue
        diffs = [scores[a][d] - scores[b][d] for d in datasets]
        wins, losses = sum(d > 1e-12 for d in diffs), sum(d < -1e-12 for d in diffs)
        n = wins + losses
        p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n) if n else 1.0
        comparisons.append(
            {
                "id": f"cross-dataset-{len(comparisons) + 1}",
                "a": a,
                "b": b,
                "dataset_ids": datasets,
                "n": len(datasets),
                "n_non_ties": n,
                "wins": wins,
                "losses": losses,
                "ties": len(datasets) - n,
                "mean_diff": sum(diffs) / len(diffs),
                "p_value": p,
                "test": "exact two-sided sign test",
                "selection": "first valid main trial per family and dataset; validation accuracy",
                "caveat": "Small convenience sample of datasets; no population-level representativeness claimed.",
            }
        )
    return comparisons
