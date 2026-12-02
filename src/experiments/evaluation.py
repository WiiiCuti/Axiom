"""Trusted metrics. Generated code returns predictions, never authoritative scores."""

from collections import Counter
from statistics import mean, pstdev
from typing import Any

from src.experiments.schemas import PredictionOutput, Sample


def accuracy(predictions: list[int], rows: list[Sample], classes: set[int]) -> float:
    parsed = PredictionOutput(predictions=predictions)
    if len(parsed.predictions) != len(rows):
        raise ValueError("Prediction count does not match the evaluation split")
    if any(p not in classes for p in parsed.predictions):
        raise ValueError("Predicted label is outside the training classes")
    return sum(p == row.label for p, row in zip(parsed.predictions, rows, strict=True)) / len(rows)


def majority_label(train: list[Sample]) -> int:
    counts = Counter(row.label for row in train)
    return min(counts, key=lambda label: (-counts[label], label))


def classification_diagnostics(predictions: list[int], rows: list[Sample], classes: set[int]) -> dict:
    """Macro-F1 averages over fixed training classes; absent classes score zero.

    Group membership and ground truth stay with the trusted evaluator, never
    in the generated-code payload. Accuracy remains the selection metric.
    """
    score = accuracy(predictions, rows, classes)
    truth = Counter(row.label for row in rows)
    predicted = Counter(predictions)
    correct = Counter(row.label for p, row in zip(predictions, rows, strict=True) if p == row.label)
    result = {
        "count": len(rows),
        "accuracy": score,
        "macro_f1": mean(
            2 * correct[c] / (truth[c] + predicted[c]) if truth[c] + predicted[c] else 0.0 for c in sorted(classes)
        ),
    }
    if rows[0].evaluation_group is not None:
        groups = sorted({row.evaluation_group for row in rows})
        result["by_group"] = {}
        for group in groups:
            pairs = [
                (p, row.model_copy(update={"evaluation_group": None}))
                for p, row in zip(predictions, rows, strict=True)
                if row.evaluation_group == group
            ]
            result["by_group"][group] = classification_diagnostics(
                [p for p, _ in pairs], [row for _, row in pairs], classes
            )
    return result


def summarize_diagnostics(executions: list[dict]) -> dict:
    result = {
        "accuracy": summarize([e["accuracy"] for e in executions]),
        "macro_f1": summarize([e["macro_f1"] for e in executions]),
    }
    if executions[0].get("by_group"):
        result["by_group"] = {
            group: {
                "count": values["count"],
                **{
                    metric: summarize([e["by_group"][group][metric] for e in executions])
                    for metric in ("accuracy", "macro_f1")
                },
            }
            for group, values in executions[0]["by_group"].items()
        }
    durations = [e["duration_seconds"] for e in executions if "duration_seconds" in e]
    if len(durations) == len(executions):
        result["duration_seconds"] = summarize(durations)
    return result


def summarize(scores: list[float]) -> dict:
    return {"per_seed": scores, "mean": mean(scores), "seed_stddev": pstdev(scores)}


# Baseline predictions


def baseline_predictions(train: list[Sample], rows: list[Sample], method: str) -> list[int]:
    if method == "majority_class":
        return [majority_label(train)] * len(rows)
    if method == "nearest_centroid":
        return _nearest_centroid_predictions(train, rows)
    if method == "logistic_regression":
        return _sklearn_baseline_predictions(train, rows, "logistic_regression")
    if method == "rbf_svm":
        return _sklearn_baseline_predictions(train, rows, "rbf_svm")
    raise ValueError(f"Unsupported baseline: {method}")


def _sklearn_baseline_predictions(train: list[Sample], rows: list[Sample], method: str) -> list[int]:
    """Library baselines using scikit-learn.

    Uses in-process scikit-learn if installed on the host; otherwise runs inside
    the pinned axiom-ml-sandbox container.
    """
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC

        x_train = [r.features for r in train]
        y_train = [r.label for r in train]
        x_eval = [r.features for r in rows]

        if method == "logistic_regression":
            model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))
        elif method == "rbf_svm":
            model = make_pipeline(StandardScaler(), SVC(kernel="rbf", random_state=42))
        else:
            raise ValueError(f"Unknown sklearn baseline: {method}")

        model.fit(x_train, y_train)
        return [int(p) for p in model.predict(x_eval)]
    except ImportError:
        import json
        import subprocess

        payload = json.dumps(
            {
                "method": method,
                "train_x": [r.features for r in train],
                "train_y": [r.label for r in train],
                "eval_x": [r.features for r in rows],
            }
        )
        script = (
            "import json, sys\n"
            "from sklearn.linear_model import LogisticRegression\n"
            "from sklearn.pipeline import make_pipeline\n"
            "from sklearn.preprocessing import StandardScaler\n"
            "from sklearn.svm import SVC\n"
            "p = json.load(sys.stdin)\n"
            "method, X_train, y_train, X_eval = p['method'], p['train_x'], p['train_y'], p['eval_x']\n"
            "if method == 'logistic_regression':\n"
            "    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))\n"
            "elif method == 'rbf_svm':\n"
            "    m = make_pipeline(StandardScaler(), SVC(kernel='rbf', random_state=42))\n"
            "else:\n"
            "    raise ValueError(f'Unknown method: {method}')\n"
            "m.fit(X_train, y_train)\n"
            "print(json.dumps([int(x) for x in m.predict(X_eval)]))\n"
        )
        try:
            proc = subprocess.run(
                ["docker", "run", "--rm", "--network=none", "-i", "axiom-ml-sandbox:latest", "python", "-c", script],
                input=payload.encode(),
                capture_output=True,
                check=True,
                timeout=60,
            )
            return json.loads(proc.stdout)
        except Exception as exc:
            raise RuntimeError(f"scikit-learn is not installed on host and Docker fallback failed: {exc}") from exc


def _nearest_centroid_predictions(train: list[Sample], rows: list[Sample]) -> list[int]:
    width = len(train[0].features)
    means = [mean(r.features[j] for r in train) for j in range(width)]
    scales = [pstdev(r.features[j] for r in train) or 1.0 for j in range(width)]
    centers = {
        label: [mean((r.features[j] - means[j]) / scales[j] for r in train if r.label == label) for j in range(width)]
        for label in sorted({r.label for r in train})
    }
    return [
        min(
            centers,
            key=lambda label: sum(
                ((r.features[j] - means[j]) / scales[j] - centers[label][j]) ** 2 for j in range(width)
            ),
        )
        for r in rows
    ]


# Baseline specifications (for codegen prompt context)

BASELINE_SPECIFICATIONS: dict[str, dict[str, Any]] = {
    "nearest_centroid": {
        "baseline_type": "nearest_centroid",
        "description": "Standardized Nearest Centroid classifier with z-score normalization",
        "preprocessing": {
            "normalization": "z-score standard standardization: (x_j - mean_j) / pstdev_j",
            "feature_centering": True,
            "feature_scaling": "population standard deviation (fallback to 1.0 if std=0)",
        },
        "algorithm": {
            "training": "Computes mean standardized feature vector (centroid) per class on training split",
            "inference": "Assigns label of closest class centroid using squared Euclidean distance on standardized features",
            "distance_metric": "squared_euclidean",
            "weighting": "unweighted (uniform)",
        },
        "assumptions": [
            "Features are standardized to zero mean and unit variance prior to centroid calculation and distance evaluation.",
            "Each class is represented by a single centroid in the standardized feature space.",
        ],
    },
    "majority_class": {
        "baseline_type": "majority_class",
        "description": "Majority class baseline classifier",
        "preprocessing": {"normalization": "none"},
        "algorithm": {
            "training": "Finds most frequent class label in training split",
            "inference": "Predicts majority class label for all samples",
        },
        "assumptions": ["No feature normalization or feature information is used."],
    },
    "logistic_regression": {
        "baseline_type": "logistic_regression",
        "description": "Logistic Regression with StandardScaler (sklearn)",
        "preprocessing": {
            "normalization": "StandardScaler: (x - mean) / std, fit on train only",
        },
        "algorithm": {
            "training": "L2-regularized logistic regression, max_iter=1000",
            "inference": "Linear decision boundary in standardized feature space",
        },
        "assumptions": [
            "Linear decision boundary may underfit non-linear class boundaries.",
            "Provides a linear reference point for candidate comparison.",
        ],
    },
    "rbf_svm": {
        "baseline_type": "rbf_svm",
        "description": "RBF-kernel SVM with StandardScaler (sklearn)",
        "preprocessing": {
            "normalization": "StandardScaler: (x - mean) / std, fit on train only",
        },
        "algorithm": {
            "training": "SVM with RBF kernel, default gamma, C=1.0",
            "inference": "Non-linear decision boundary via kernel trick",
        },
        "assumptions": [
            "Non-linear baseline; candidates should demonstrate improvement beyond kernel methods.",
            "Default hyperparameters — not tuned.",
        ],
    },
}


def get_baseline_specification(method: str) -> dict[str, Any]:
    """Return explicit mathematical and preprocessing specification for a baseline method."""
    if method in BASELINE_SPECIFICATIONS:
        return dict(BASELINE_SPECIFICATIONS[method])
    return {
        "baseline_type": method,
        "description": f"Baseline classifier: {method}",
        "preprocessing": {"normalization": "unknown"},
        "algorithm": {"inference": method},
        "assumptions": [],
    }


# Protocol checks


class ProtocolViolationError(ValueError):
    """Raised when generated code violates experimental protocol (e.g. transductive test adaptation)."""

    pass


class ProtocolInconclusiveError(ValueError):
    """Raised when protocol checks cannot be completed within budget or timeout."""

    pass


def check_source_only_ast(code: str) -> tuple[bool, str | None]:
    """Strict static check to detect unambiguous transductive aggregations over eval_x."""
    import ast

    try:
        tree = ast.parse(code)
    except Exception:
        return True, None
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            # 1. Direct method calls on eval_x: eval_x.mean(), eval_x.median(), etc.
            if (
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "eval_x"
                and node.func.attr in {"mean", "median", "std", "var", "quantile", "cov", "corr"}
            ):
                return False, f"Static analysis detected transductive method 'eval_x.{node.func.attr}()'"

            # 2. Known library functions on eval_x: np.mean(eval_x), statistics.median(eval_x)
            if (
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in {"np", "numpy", "statistics", "scipy", "stats"}
                and node.func.attr in {"mean", "median", "std", "var", "quantile", "percentile", "cov", "corrcoef"}
            ):
                for arg in node.args:
                    if isinstance(arg, ast.Name) and arg.id == "eval_x":
                        return (
                            False,
                            f"Static analysis detected transductive call '{node.func.value.id}.{node.func.attr}(eval_x)'",
                        )

            # 3. Fitting transformers or estimators on eval_x: .fit(eval_x) or .fit_transform(eval_x)
            if isinstance(node.func, ast.Attribute) and node.func.attr in {"fit", "fit_transform"}:
                if node.args and isinstance(node.args[0], ast.Name) and node.args[0].id == "eval_x":
                    return False, f"Static analysis detected estimator fitting on eval_x ('{node.func.attr}(eval_x)')"
    return True, None
