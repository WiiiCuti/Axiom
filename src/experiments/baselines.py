"""Axiom baselines module."""

_ESTIMATORS = {
    "majority_class": "DummyClassifier(strategy='most_frequent')",
    "nearest_centroid": "make_pipeline(StandardScaler(), NearestCentroid())",
    "logistic_regression": "make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=seed))",
    "rbf_svm": "make_pipeline(StandardScaler(), SVC(kernel='rbf', C=1.0, gamma='scale', random_state=seed))",
}


def baseline_code(method: str) -> str:
    """Return fixed source; never interpolate caller-supplied executable code."""
    estimator = _ESTIMATORS[method]
    return f"""from sklearn.dummy import DummyClassifier
from sklearn.neighbors import NearestCentroid
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def fit(train_x, train_y, seed):
    model = {estimator}
    model.fit(train_x, train_y)
    return model

def predict(model, eval_x):
    return [int(label) for label in model.predict(eval_x)]
"""
