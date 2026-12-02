"""Static regressions for constructor binding and loop target invalidation."""

import pytest

from src.experiments.design_analysis import KNOWN_ESTIMATORS, KNOWN_SCALERS, KNOWN_TRANSFORMERS
from src.experiments.preflight import (
    COMPONENT_ARG_NAMES,
    ERR_INVALID_CONSTRUCTOR_ARGUMENTS,
    ERR_LDA_LSQR_TRANSFORM,
    WARN_DYNAMIC_CONSTRUCT,
    check_preflight_compatibility,
)


def check_constructor(expression):
    code = f"""
from sklearn.decomposition import PCA, TruncatedSVD, KernelPCA, FastICA, FactorAnalysis, NMF
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, MaxAbsScaler, Normalizer
from sklearn.neighbors import NearestCentroid, KNeighborsClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC, LinearSVC
from sklearn.naive_bayes import GaussianNB, BernoulliNB, MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.manifold import Isomap, SpectralEmbedding, LocallyLinearEmbedding, MDS
def fit(train_x, train_y, seed):
    unused = {expression}
    return NearestCentroid().fit(train_x, train_y)
def predict(model, eval_x):
    return model.predict(eval_x)
"""
    return check_preflight_compatibility(code, {"input_dim": 10})


@pytest.mark.parametrize("name,arg_names", list(COMPONENT_ARG_NAMES.items()))
def test_constructor_rejects_excess_positional_arguments(name, arg_names):
    # All values are literals: failure must be argument binding, not dynamic analysis.
    expression = f"{name}({', '.join(['None'] * (len(arg_names) + 1))})"
    result = check_constructor(expression)
    if name not in {*KNOWN_ESTIMATORS, *KNOWN_SCALERS, *KNOWN_TRANSFORMERS}:
        assert result["status"] == "unknown"
        return
    assert result["status"] == "invalid"
    assert any(d["code"] == ERR_INVALID_CONSTRUCTOR_ARGUMENTS for d in result["diagnostics"])


@pytest.mark.parametrize(
    "expression",
    [
        'PCA(2, True, False, "full")',
        "PCA(2, n_components=3)",
        'LDA("svd", solver="lsqr")',
    ],
)
def test_constructor_reports_binding_error_without_inventing_parameters(expression):
    result = check_constructor(expression)
    assert result["status"] == "invalid"
    assert any(d["code"] == ERR_INVALID_CONSTRUCTOR_ARGUMENTS for d in result["diagnostics"])
    assert not any(d["code"] == ERR_LDA_LSQR_TRANSFORM for d in result["diagnostics"])


@pytest.mark.parametrize(
    "expression",
    [
        "PCA(2)",
        'PCA(2, copy=True, whiten=False, svd_solver="full")',
        'LDA("lsqr")',
        'LDA("svd", None, None, None, False, 0.0001, None)',
        'LinearSVC("l2", "squared_hinge")',
        'MLPClassifier((10,), "relu")',
        "StandardScaler(copy=False)",
        "SVC(C=1.0)",
    ],
)
def test_legal_constructor_binding_stays_valid(expression):
    result = check_constructor(expression)
    assert result["status"] == "valid", result


@pytest.mark.parametrize("expression", ["PCA(*args)", 'LDA(*args, solver="lsqr")', "PCA(2, *args)"])
def test_dynamic_positional_unpacking_is_unknown(expression):
    result = check_constructor(expression)
    assert result["status"] == "unknown", result
    assert any(d["code"] == WARN_DYNAMIC_CONSTRUCT for d in result["diagnostics"])


def test_unmapped_constructor_signature_is_unknown(monkeypatch):
    monkeypatch.delitem(COMPONENT_ARG_NAMES, "PCA")
    result = check_constructor("PCA(2)")
    assert result["status"] == "unknown"


@pytest.mark.parametrize(
    "target,access",
    [
        ("model", "model"),
        ("(model, extra)", "model"),
        ("[model, *extra]", "model"),
        ('holder["model"]', 'holder["model"]'),
        ('holder["model"]', "model"),
        ("model", 'holder["model"]'),
    ],
)
def test_for_target_invalidates_model_and_container_aliases(target, access):
    code = f"""
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
def fit(train_x, train_y, seed):
    model = LDA(solver="lsqr")
    holder = {{"model": model}}
    for {target} in replacements:
        pass
    chosen = {access}
    chosen.fit_transform(train_x, train_y)
    return chosen
def predict(model, eval_x):
    return model.predict(eval_x)
"""
    result = check_preflight_compatibility(code, {"input_dim": 10})
    assert result["status"] == "unknown", result
    assert not any(d["code"] == ERR_LDA_LSQR_TRANSFORM for d in result["diagnostics"])


def test_literal_for_rebinding_does_not_use_old_solver():
    code = """
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
def fit(train_x, train_y, seed):
    model = LDA(solver="lsqr")
    for model in [LDA(solver="svd")]:
        pass
    model.fit_transform(train_x, train_y)
    return model
def predict(model, eval_x):
    return model.predict(eval_x)
"""
    result = check_preflight_compatibility(code, {"input_dim": 10})
    assert result["status"] == "unknown", result


def test_nested_for_target_is_invalidated():
    code = """
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
def fit(train_x, train_y, seed):
    model = LDA(solver="lsqr")
    if seed:
        for model in replacements:
            pass
    model.fit_transform(train_x, train_y)
    return model
def predict(model, eval_x):
    return model.predict(eval_x)
"""
    result = check_preflight_compatibility(code, {"input_dim": 10})
    assert result["status"] == "unknown", result


def test_for_target_does_not_hide_independent_invalid_model():
    code = """
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
def fit(train_x, train_y, seed):
    model = LDA(solver="lsqr")
    other = LDA(solver="lsqr")
    for model in replacements:
        pass
    other.fit_transform(train_x, train_y)
    return other
def predict(model, eval_x):
    return model.predict(eval_x)
"""
    result = check_preflight_compatibility(code, {"input_dim": 10})
    assert result["status"] == "invalid"
    assert any(d["code"] == ERR_LDA_LSQR_TRANSFORM for d in result["diagnostics"])
