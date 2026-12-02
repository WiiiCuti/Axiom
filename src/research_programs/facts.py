"""Code-derived facts about an executed trial.

Facts come from the final selected round's executed source (static AST inspection) and from
observed per-seed development metrics, never from the advisor's or writer's description.
"""

import ast
import math

SEARCH_CALLS = frozenset(
    {"GridSearchCV", "RandomizedSearchCV", "HalvingGridSearchCV", "HalvingRandomSearchCV", "BayesSearchCV"}
)
CV_CALLS = frozenset(
    {
        "cross_val_score",
        "cross_validate",
        "cross_val_predict",
        "KFold",
        "StratifiedKFold",
        "RepeatedKFold",
        "RepeatedStratifiedKFold",
        "ShuffleSplit",
        "StratifiedShuffleSplit",
        "GroupKFold",
        "LeaveOneOut",
        "validation_curve",
        "learning_curve",
    }
)
PREPROCESSING_MODULES = (
    "sklearn.preprocessing",
    "sklearn.decomposition",
    "sklearn.feature_selection",
    "sklearn.impute",
    "sklearn.kernel_approximation",
    "sklearn.random_projection",
    "sklearn.manifold",
)
CONTAINERS = frozenset({"Pipeline", "FeatureUnion", "ColumnTransformer", "TransformedTargetRegressor"})
PARAM_GRID_KWARGS = ("param_grid", "param_distributions", "search_spaces")


def _name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _literal(node):
    try:
        value = ast.literal_eval(node)
    except Exception:
        return None
    return value if isinstance(value, (int, float, str, bool, list, tuple, dict)) or value is None else None


def code_facts(code):
    """Static facts about one round's source; ``{"parsed": False}`` when it cannot be parsed."""
    try:
        tree = ast.parse(code or "")
    except SyntaxError:
        return {"parsed": False}
    sklearn_names, preprocessing_names = {}, set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith(("sklearn", "xgboost")):
            for alias in node.names:
                sklearn_names[alias.asname or alias.name] = node.module
                if node.module.startswith(PREPROCESSING_MODULES):
                    preprocessing_names.add(alias.asname or alias.name)
    # Module-level dict assignments, so a grid passed by variable name is still recovered.
    assigned = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            value = _literal(node.value)
            if isinstance(value, (dict, list)):
                assigned[node.targets[0].id] = value
    search, cv_calls, preprocessing, grids, params, cv_kwarg = [], [], [], [], {}, False
    internal_folds = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = _name(node.func)
        if not name:
            continue
        if name in SEARCH_CALLS:
            search.append(name)
            for kw in node.keywords:
                if kw.arg in PARAM_GRID_KWARGS:
                    grid = _literal(kw.value)
                    if grid is None and isinstance(kw.value, ast.Name):
                        grid = assigned.get(kw.value.id)
                    if grid is not None:
                        grids.append(grid)
            if len(node.args) > 1 and not grids:
                grid = _literal(node.args[1])
                if grid is None and isinstance(node.args[1], ast.Name):
                    grid = assigned.get(node.args[1].id)
                if grid is not None:
                    grids.append(grid)
        if name in CV_CALLS:
            cv_calls.append(name)
        if name.endswith("CV") and name not in SEARCH_CALLS and name in sklearn_names:
            cv_calls.append(name)  # built-in CV estimators such as LogisticRegressionCV
        for kw in node.keywords:
            if kw.arg == "cv":
                cv_kwarg = True
                value = _literal(kw.value)
                if isinstance(value, int) and not isinstance(value, bool):
                    internal_folds.append(value)
        if name in preprocessing_names:
            preprocessing.append(name)
        elif name in sklearn_names and name not in SEARCH_CALLS and name not in CV_CALLS:
            literal_kwargs = {}
            for kw in node.keywords:
                if kw.arg and kw.arg not in ("random_state", "n_jobs", "verbose"):
                    value = _literal(kw.value)
                    if value is not None:
                        literal_kwargs[kw.arg] = value
            if name[:1].isupper() and name not in CONTAINERS:
                params.setdefault(name, {}).update(literal_kwargs)
    return {
        "parsed": True,
        "hyperparameter_search": bool(search),
        "search_methods": sorted(set(search)),
        "search_grids": grids,
        "cross_validation_in_code": bool(search or cv_calls or cv_kwarg),
        "cv_methods": sorted(set(cv_calls)),
        "internal_cv_folds": sorted(set(internal_folds)),
        "preprocessing_steps": list(dict.fromkeys(preprocessing)),
        "estimator_params": params,
    }


def seed_determinism(per_seed):
    """'deterministic_under_seeds' when >= 2 seeds produced identical scores, else 'seed_sensitive'."""
    values = [v for v in per_seed or [] if isinstance(v, (int, float)) and math.isfinite(v)]
    if len(values) < 2:
        return "unknown"
    return "deterministic_under_seeds" if max(values) - min(values) == 0 else "seed_sensitive"
