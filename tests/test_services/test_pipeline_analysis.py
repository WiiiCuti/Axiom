"""Step-local AST evidence and bounded pipeline data-flow regressions."""

import pytest

from src.experiments.control_verifier import verify_control
from src.experiments.design_analysis import classify_repair, extract_design_fingerprint
from tests.test_services.test_design_management import _base_valid_control_and_spec


def pipeline(steps):
    return f"""
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA, KernelPCA
from sklearn.svm import SVC
def fit(train_x, train_y, seed):
    model = make_pipeline({steps})
    return model.fit(train_x, train_y)
def predict(model, eval_x):
    return list(model.predict(eval_x))
"""


def verify(before, after, factor, controlled=()):
    spec, ctrl = _base_valid_control_and_spec()
    spec.update(manipulated_factor=factor, controlled_factors=list(controlled))
    ctrl["observed_design"] = extract_design_fingerprint(before)
    observed = extract_design_fingerprint(after)
    return verify_control(
        spec=spec, control_info=ctrl, planned_design=observed, observed_design=observed, protocol_passed=True
    )


def test_parameter_names_are_scoped_to_component_instances():
    fp = extract_design_fingerprint(pipeline("KernelPCA(kernel='rbf'), SVC(kernel='linear')"))
    assert fp["pipeline_status"] == "known"
    assert fp["step_hyperparameters"] == {"KernelPCA[0].kernel": "rbf", "SVC[0].kernel": "linear"}
    assert all(s["source"]["line"] > 0 for s in fp["pipeline_steps"])
    before = pipeline("KernelPCA(kernel='rbf'), SVC(kernel='linear', C=1)")
    after = pipeline("KernelPCA(kernel='rbf'), SVC(kernel='linear', C=2)")
    assert verify(before, after, "C", ["SVC[0].kernel='linear'"]).status == "verified"
    assert verify(before, after, "C", ["kernel"]).status == "unverified"


def test_repeated_components_preserve_parameters_and_order():
    before = extract_design_fingerprint(pipeline("PCA(n_components=4), PCA(n_components=2), SVC()"))
    after = extract_design_fingerprint(pipeline("PCA(n_components=2), PCA(n_components=4), SVC()"))
    assert before["pipeline_order"] == ["PCA", "PCA", "SVC"]
    assert before["step_hyperparameters"]["PCA[1].n_components"] == 2
    assert classify_repair(before, after)[0] == "design_revision"


def test_pipeline_order_is_a_separate_controlled_factor():
    before = pipeline("StandardScaler(), MinMaxScaler(), SVC(C=1)")
    after = pipeline("MinMaxScaler(), StandardScaler(), SVC(C=1)")
    assert verify(before, after, "pipeline order").status == "verified"
    assert verify(before, after.replace("C=1", "C=2"), "C").status == "unverified"


def test_added_step_does_not_hide_reordering_existing_steps():
    before = pipeline("PCA(n_components=2), StandardScaler(), SVC()")
    after = pipeline("StandardScaler(), MinMaxScaler(), PCA(n_components=2), SVC()")
    assert verify(before, after, "scaling").status == "unverified"


def test_manual_data_flow_ignores_constructor_order_and_unused_components():
    code = """
def fit(train_x, train_y, seed):
    unused = PCA(n_components=90)
    clf = SVC(C=1)
    second = PCA(n_components=2)
    first = StandardScaler()
    x = first.fit_transform(train_x)
    x = second.fit_transform(x)
    clf.fit(x, train_y)
    return first, second, clf
def predict(model, eval_x):
    first, second, clf = model
    return list(clf.predict(second.transform(first.transform(eval_x))))
"""
    fp = extract_design_fingerprint(code)
    assert fp["pipeline_status"] == "known"
    assert fp["pipeline_order"] == ["StandardScaler", "PCA", "SVC"]
    assert fp["projection_dims"] == [2]
    renamed = extract_design_fingerprint(code.replace("clf", "classifier"))
    assert classify_repair(fp, renamed)[0] == "implementation_repair"


def test_named_pipeline_alias_and_constant_resolution():
    code = (
        pipeline("PCA(n_components=D), SVC(C=2)")
        .replace("from sklearn.pipeline import make_pipeline", "from sklearn.pipeline import Pipeline as Chain\nD = 2")
        .replace(
            "make_pipeline(PCA(n_components=D), SVC(C=2))",
            "Chain([('projection', PCA(n_components=D)), ('classifier', SVC(C=2))])",
        )
    )
    fp = extract_design_fingerprint(code)
    assert fp["pipeline_status"] == "known"
    assert [s["name"] for s in fp["pipeline_steps"]] == ["projection", "classifier"]
    assert fp["step_hyperparameters"]["PCA[0].n_components"] == 2


@pytest.mark.parametrize(
    "steps",
    [
        "PCA(n_components=choose()), SVC()",
        "PCA(**params), SVC()",
        "CustomTransformer(), SVC()",
        "SVC(2)",
    ],
)
def test_dynamic_or_unsupported_components_are_unverified(steps):
    fp = extract_design_fingerprint(pipeline(steps))
    assert fp["pipeline_status"] == "unknown"
    assert fp["design_status"] == "unknown"
    assert verify(pipeline("SVC()"), pipeline(steps), "PCA projection").status == "unverified"


def test_inference_must_use_the_returned_fitted_pipeline():
    code = pipeline("PCA(n_components=2), SVC()")
    fp = extract_design_fingerprint(code.replace("list(model.predict(eval_x))", "[0] * len(eval_x)"))
    assert fp["pipeline_status"] == "unknown"


def test_unchanged_pipeline_is_not_an_ablation():
    code = pipeline("PCA(n_components=2), SVC(C=1)")
    assert verify(code, code, "PCA projection").status == "unverified"


def test_unobservable_qualified_control_is_rejected():
    before = pipeline("SVC(C=1)")
    after = pipeline("SVC(C=2)")
    assert verify(before, after, "C", ["SVC[0].gamma"]).status == "unverified"


def test_runtime_seed_is_recorded_symbolically():
    fp = extract_design_fingerprint(pipeline("SVC(random_state=seed)"))
    assert fp["pipeline_status"] == "known"
    assert fp["step_hyperparameters"]["SVC[0].random_state"] == {"runtime_parameter": "seed"}


@pytest.mark.parametrize(
    "statement",
    [
        "if seed: model = make_pipeline(SVC(C=3))",
        "for i in range(2): model.fit(train_x, train_y)",
        "model.set_params(svc__C=3)",
    ],
)
def test_control_flow_and_post_constructor_mutation_are_unknown(statement):
    code = pipeline("SVC(C=1)").replace("    return model.fit", f"    {statement}\n    return model.fit")
    assert extract_design_fingerprint(code)["pipeline_status"] == "unknown"


def test_repeated_instance_is_not_confused_with_distinct_steps():
    code = pipeline("SVC()").replace(
        "model = make_pipeline(SVC())",
        "scaler = StandardScaler()\n    model = make_pipeline(scaler, scaler, SVC())",
    )
    assert extract_design_fingerprint(code)["pipeline_status"] == "unknown"


def test_fit_options_cannot_hide_an_extra_factor():
    code = pipeline("SVC()").replace(
        "model.fit(train_x, train_y)", "model.fit(train_x, train_y, sample_weight=weights)"
    )
    assert extract_design_fingerprint(code)["pipeline_status"] == "unknown"
