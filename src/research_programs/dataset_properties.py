"""Deterministic host analysis. Only the train key is ever accessed."""


def _arrays(dataset):
    import numpy as np

    rows = dataset["train"]
    return np.asarray([r["features"] for r in rows], dtype=float), np.asarray([r["label"] for r in rows])


def describe_dataset(dataset):
    import numpy as np
    from sklearn.feature_selection import mutual_info_classif

    x, y = _arrays(dataset)
    labels, counts = np.unique(y, return_counts=True)
    varying = np.std(x, axis=0) > 1e-12
    mi = np.zeros(x.shape[1])
    if varying.any():
        mi[varying] = mutual_info_classif(x[:, varying], y, random_state=42, n_neighbors=min(3, len(y) - 1))
    correlation = np.corrcoef(x[:, varying], rowvar=False) if varying.sum() > 1 else np.eye(1)
    pairs = np.abs(correlation[np.triu_indices(len(correlation), k=1)])
    return {
        "split": "train",
        "n_rows": len(y),
        "n_features": x.shape[1],
        "class_balance": {str(k): int(v) / len(y) for k, v in zip(labels, counts)},
        "near_zero_mi_threshold": 0.01,
        "near_zero_mi_fraction": float(np.mean(mi <= 0.01)),
        "mean_abs_correlation": float(pairs.mean()) if len(pairs) else 0.0,
        "max_abs_correlation": float(pairs.max()) if len(pairs) else 0.0,
    }


def rotation_probe(dataset):
    """Three identical stratified folds; scaling fitted within each fold before rotation.

    Fixed model settings, seeds and a random orthogonal matrix. No tuning or
    evaluation against the registered validation or test split is performed.
    """
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import StratifiedKFold
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits

    x, y = _arrays(dataset)
    if min(np.unique(y, return_counts=True)[1]) < 3:
        return {"status": "unavailable", "reason": "fewer than three training rows in a class", "split": "train"}
    q, _ = np.linalg.qr(np.random.default_rng(42).normal(size=(x.shape[1], x.shape[1])))
    scores = {name: {"original": [], "rotated": []} for name in ("RandomForestClassifier", "MLPClassifier")}
    with threadpool_limits(limits=1):
        for train, evaluate in StratifiedKFold(3, shuffle=True, random_state=42).split(x, y):
            scaler = StandardScaler().fit(x[train])
            a, b = scaler.transform(x[train]), scaler.transform(x[evaluate])
            for variant in ("original", "rotated"):
                aa, bb = (a, b) if variant == "original" else (a @ q, b @ q)
                for name in scores:
                    model = (
                        RandomForestClassifier(n_estimators=50, max_depth=10, random_state=42, n_jobs=1)
                        if name == "RandomForestClassifier"
                        else MLPClassifier(hidden_layer_sizes=(32,), max_iter=100, random_state=42)
                    )
                    model.fit(aa, y[train])
                    scores[name][variant].append(float(model.score(bb, y[evaluate])))
    return {
        "status": "completed",
        "split": "train",
        "folds": 3,
        "seed": 42,
        "scores": scores,
        "mean_rotation_delta": {
            name: float(np.mean(v["rotated"]) - np.mean(v["original"])) for name, v in scores.items()
        },
    }
