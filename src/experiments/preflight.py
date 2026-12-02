"""Bounded AST and data-flow preflight API compatibility checker for Axiom.

Validates candidate experiment code before executing Docker containers:
1. Blocks invalid scikit-learn API configurations (such as LinearDiscriminantAnalysis with
   solver='lsqr' invoking transform() or fit_transform(), including intermediate Pipeline steps)
   targeting scikit-learn 1.7.0 in the execution sandbox.
2. Performs bounded object-identity feature dimension propagation and checks consistency
   between fitting and inference for identical component instances.
3. Explicit 3-state contract: 'valid', 'invalid', 'unknown'.
   - 'invalid': Definite static proof of invalid API call or dimension mismatch.
   - 'unknown': Dynamic constructs, unresolved solvers, or unsupported components.
   - 'valid': Fully supported and statically compliant (does NOT guarantee runtime success
     or self-certify scientific protocol pass).
   - If both invalid violations and unknown constructs exist, result is 'invalid' and
     retains all diagnostics.
4. Strictly non-executing: Never calls exec(), eval(), importlib, or instantiates candidate code.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Any

from src.experiments.design_analysis import (
    KNOWN_ESTIMATORS,
    KNOWN_SCALERS,
    KNOWN_TRANSFORMERS,
)

PREFLIGHT_VERSION = "preflight_v3.1"

# Diagnostics stable error codes
ERR_LDA_LSQR_TRANSFORM = "ERR_LDA_LSQR_TRANSFORM"
ERR_DIMENSION_MISMATCH = "ERR_DIMENSION_MISMATCH"
WARN_UNFITTED_OPERATION = "WARN_UNFITTED_OPERATION"
ERR_PARSE_ERROR = "ERR_PARSE_ERROR"
ERR_ENTRYPOINT_MISSING = "ERR_ENTRYPOINT_MISSING"
ERR_INVALID_CONSTRUCTOR_ARGUMENTS = "ERR_INVALID_CONSTRUCTOR_ARGUMENTS"

WARN_DYNAMIC_SOLVER = "WARN_DYNAMIC_SOLVER"
WARN_DYNAMIC_CONSTRUCT = "WARN_DYNAMIC_CONSTRUCT"
WARN_UNKNOWN_DIMENSION = "WARN_UNKNOWN_DIMENSION"
UNKNOWN_UNSUPPORTED_COMPONENT = "UNKNOWN_UNSUPPORTED_COMPONENT"

COMPONENT_CANONICAL: dict[str, str] = {
    "LDA": "LinearDiscriminantAnalysis",
}

# Positional-or-keyword parameters only, verified against sandbox scikit-learn 1.7.0.
# Missing entries are unsupported signatures, not constructors with zero parameters.
COMPONENT_ARG_NAMES: dict[str, list[str]] = {
    "LinearDiscriminantAnalysis": [
        "solver",
        "shrinkage",
        "priors",
        "n_components",
        "store_covariance",
        "tol",
        "covariance_estimator",
    ],
    "PCA": ["n_components"],
    "TruncatedSVD": ["n_components"],
    "KernelPCA": ["n_components"],
    "StandardScaler": [],
    "MinMaxScaler": ["feature_range"],
    "RobustScaler": [],
    "MaxAbsScaler": [],
    "Normalizer": ["norm"],
    "NearestCentroid": ["metric"],
    "LogisticRegression": ["penalty"],
    "RandomForestClassifier": ["n_estimators"],
    "SVC": [],
    "LinearSVC": ["penalty", "loss"],
    "GaussianNB": [],
    "KNeighborsClassifier": ["n_neighbors"],
    "DecisionTreeClassifier": [],
    "GradientBoostingClassifier": [],
    "MLPClassifier": ["hidden_layer_sizes", "activation"],
    "XGBClassifier": [],  # xgboost-cpu 3.0.2: keyword-only objective plus XGBModel kwargs.
    "SGDClassifier": ["loss"],
    "BernoulliNB": [],
    "MultinomialNB": [],
    "FastICA": ["n_components"],
    "FactorAnalysis": ["n_components"],
    "Isomap": [],
    "SpectralEmbedding": ["n_components"],
    "LocallyLinearEmbedding": [],
    "MDS": ["n_components"],
    "NMF": ["n_components"],
}


# The wrapper accepts **kwargs; unknown booster parameters are deliberately refused.
COMPONENT_KEYWORDS = {
    "XGBClassifier": set(
        "max_depth max_leaves max_bin grow_policy learning_rate n_estimators verbosity "
        "objective booster tree_method n_jobs nthread gamma min_child_weight max_delta_step "
        "subsample sampling_method colsample_bytree colsample_bylevel colsample_bynode "
        "reg_alpha reg_lambda scale_pos_weight base_score random_state missing num_parallel_tree "
        "monotone_constraints interaction_constraints importance_type device validate_parameters "
        "enable_categorical feature_types feature_weights max_cat_to_onehot max_cat_threshold "
        "multi_strategy eval_metric early_stopping_rounds callbacks".split()
    ),
    "MLPClassifier": set(
        "hidden_layer_sizes activation solver alpha batch_size learning_rate learning_rate_init "
        "power_t max_iter shuffle random_state tol verbose warm_start momentum nesterovs_momentum "
        "early_stopping validation_fraction beta_1 beta_2 epsilon n_iter_no_change max_fun".split()
    ),
}


@dataclass
class PreflightDiagnostic:
    code: str
    message: str
    severity: str  # 'error', 'warning', 'info'
    line: int | None = None
    column: int | None = None
    pipeline_step: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "reason": self.message,
            "severity": self.severity,
            "line": self.line,
            "column": self.column,
            "pipeline_step": self.pipeline_step,
        }


@dataclass
class PreflightResult:
    status: str  # 'valid', 'invalid', 'unknown'
    version: str
    diagnostics: list[dict[str, Any]]
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "version": self.version,
            "diagnostics": self.diagnostics,
            "summary": self.summary,
        }


@dataclass
class _ComponentStep:
    instance_id: int
    component: str
    kind: str  # 'scaler', 'transformer', 'estimator'
    parameters: dict[str, Any]
    source: dict[str, int]
    fit_dim: int | None = None
    name: str | None = None


@dataclass
class _Model:
    steps: list[_ComponentStep]
    fitted: list[_ComponentStep] | None = None
    fit_dim: int | None = None


@dataclass
class _Data:
    steps: list[dict[str, Any]]
    dim: int | None = None


class _Unresolved:
    def __repr__(self):
        return "<UNRESOLVED>"


UNRESOLVED = _Unresolved()


def _compute_component_output_dim(
    component: str,
    params: dict[str, Any],
    input_dim: int | None,
) -> int | None:
    """Compute output feature dimension for supported scikit-learn components."""
    if component in KNOWN_SCALERS:
        return input_dim

    if component == "PCA":
        n_comp = params.get("n_components")
        if isinstance(n_comp, int):
            return n_comp
        return None

    if component in {"TruncatedSVD", "Isomap", "SpectralEmbedding", "MDS", "LocallyLinearEmbedding"}:
        n_comp = params.get("n_components", 2)
        if isinstance(n_comp, int):
            return n_comp
        return None

    if component == "FactorAnalysis":
        n_comp = params.get("n_components")
        if isinstance(n_comp, int):
            if input_dim is not None:
                return min(n_comp, input_dim)
            return n_comp
        if n_comp is None and input_dim is not None:
            return input_dim
        return None

    if component in {"KernelPCA", "LinearDiscriminantAnalysis", "NMF"}:
        n_comp = params.get("n_components")
        if isinstance(n_comp, int):
            return n_comp
        return None

    if component == "FastICA":
        n_comp = params.get("n_components")
        if isinstance(n_comp, int):
            return n_comp
        if n_comp is None:
            return input_dim
        return None

    return None


def check_preflight_compatibility(
    code: str | None,
    train_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute non-evaluating static preflight API compatibility analysis on candidate code."""
    if not code or not code.strip():
        diag = PreflightDiagnostic(
            code=ERR_ENTRYPOINT_MISSING,
            message="Candidate code is empty",
            severity="warning",
        )
        return PreflightResult(
            status="unknown",
            version=PREFLIGHT_VERSION,
            diagnostics=[diag.to_dict()],
            summary="Empty code",
        ).to_dict()

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        diag = PreflightDiagnostic(
            code=ERR_PARSE_ERROR,
            message=f"Syntax error in candidate code: {exc}",
            severity="error",
            line=exc.lineno,
            column=exc.offset,
        )
        return PreflightResult(
            status="invalid",
            version=PREFLIGHT_VERSION,
            diagnostics=[diag.to_dict()],
            summary=f"SyntaxError: {exc}",
        ).to_dict()

    # Step 1: Build import alias map
    alias_map: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                asname = alias.asname or alias.name
                canonical = name.split(".")[-1]
                alias_map[asname] = canonical
                alias_map[name] = canonical
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                name = alias.name
                asname = alias.asname or alias.name
                alias_map[asname] = name

    # Step 2: Build variable assignment map for literal constants
    var_map: dict[str, Any] = {}
    assignments: dict[str, list[ast.AST]] = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            assignments.setdefault(n.id, []).append(n)
        elif isinstance(n, ast.arg):
            assignments.setdefault(n.arg, []).append(n)

    for n in ast.walk(tree):
        if isinstance(n, ast.Assign):
            for target in n.targets:
                if isinstance(target, ast.Name) and len(assignments.get(target.id, [])) == 1:
                    try:
                        var_map[target.id] = ast.literal_eval(n.value)
                    except (ValueError, TypeError):
                        pass

    def resolve_name(node_func: ast.AST) -> str:
        if isinstance(node_func, ast.Name):
            return alias_map.get(node_func.id, node_func.id)
        if isinstance(node_func, ast.Attribute):
            attr = node_func.attr
            if isinstance(node_func.value, ast.Name):
                full = f"{node_func.value.id}.{attr}"
                if full in alias_map:
                    return alias_map[full]
                val_resolved = alias_map.get(node_func.value.id, node_func.value.id)
                return alias_map.get(attr, f"{val_resolved}.{attr}")
            return alias_map.get(attr, attr)
        return ""

    def resolve_kwarg_value(val_node: ast.AST) -> Any:
        if isinstance(val_node, ast.Name):
            return var_map.get(val_node.id, UNRESOLVED)
        try:
            return ast.literal_eval(val_node)
        except (ValueError, TypeError):
            return UNRESOLVED

    components: dict[str, str] = {
        **dict.fromkeys(KNOWN_SCALERS, "scaler"),
        **dict.fromkeys(KNOWN_TRANSFORMERS, "transformer"),
        **dict.fromkeys(KNOWN_ESTIMATORS, "estimator"),
    }

    diagnostics: list[PreflightDiagnostic] = []
    env: dict[str, Any] = {}
    functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    entry = functions.get("fit") or functions.get("predict")

    if entry is None:
        diag = PreflightDiagnostic(
            code=ERR_ENTRYPOINT_MISSING,
            message="No supported entrypoint found (fit or predict)",
            severity="warning",
        )
        return PreflightResult(
            status="unknown",
            version=PREFLIGHT_VERSION,
            diagnostics=[diag.to_dict()],
            summary="No entrypoint",
        ).to_dict()

    input_dim: int | None = None
    if train_metadata and isinstance(train_metadata, dict):
        if "input_dim" in train_metadata and isinstance(train_metadata["input_dim"], int):
            input_dim = train_metadata["input_dim"]

    if input_dim is None:
        diagnostics.append(
            PreflightDiagnostic(
                code=WARN_UNKNOWN_DIMENSION,
                message="Train input dimension not provided in metadata; dimension flow cannot be statically verified",
                severity="warning",
            )
        )

    instance_counter = 0

    def check_lda_intermediate_step(step: _ComponentStep, node_line: int | None, node_col: int | None):
        if step.component == "LinearDiscriminantAnalysis":
            solver = step.parameters.get("solver", "svd")
            if solver == "lsqr":
                diagnostics.append(
                    PreflightDiagnostic(
                        code=ERR_LDA_LSQR_TRANSFORM,
                        message=(
                            "LinearDiscriminantAnalysis with solver='lsqr' does not support transform() "
                            "or fit_transform() in scikit-learn 1.7.0 (solver='lsqr' is only valid for predict())."
                        ),
                        severity="error",
                        line=step.source.get("line") or node_line,
                        column=step.source.get("column") or node_col,
                        pipeline_step=step.name or step.component,
                    )
                )
            elif solver is UNRESOLVED:
                diagnostics.append(
                    PreflightDiagnostic(
                        code=WARN_DYNAMIC_SOLVER,
                        message="LinearDiscriminantAnalysis solver is dynamic or unresolved in Pipeline transformer step.",
                        severity="warning",
                        line=step.source.get("line") or node_line,
                        column=step.source.get("column") or node_col,
                        pipeline_step=step.name or step.component,
                    )
                )

    def check_dynamic_solvers(step: _ComponentStep, op_name: str, node_line: int | None, node_col: int | None):
        solver = step.parameters.get("solver")
        if solver is UNRESOLVED:
            diagnostics.append(
                PreflightDiagnostic(
                    code=WARN_DYNAMIC_SOLVER,
                    message=f"{step.component} solver is dynamic or unresolved during {op_name}().",
                    severity="warning",
                    line=step.source.get("line") or node_line,
                    column=step.source.get("column") or node_col,
                    pipeline_step=step.name or step.component,
                )
            )

    def check_step_dimension_bounds(
        step: _ComponentStep,
        step_in_dim: int | None,
        op_name: str,
        node_line: int | None,
        node_col: int | None,
        is_terminal: bool = False,
    ) -> int | None:
        if step_in_dim is None:
            return _compute_component_output_dim(step.component, step.parameters, None)

        if step.component == "PCA":
            n_c = step.parameters.get("n_components")
            if isinstance(n_c, int) and n_c > step_in_dim:
                diagnostics.append(
                    PreflightDiagnostic(
                        code=ERR_DIMENSION_MISMATCH,
                        message=f"PCA n_components={n_c} exceeds input dimension {step_in_dim} during {op_name}().",
                        severity="error",
                        line=step.source.get("line") or node_line,
                        column=step.source.get("column") or node_col,
                        pipeline_step=step.name or step.component,
                    )
                )
        elif step.component == "TruncatedSVD":
            n_c = step.parameters.get("n_components", 2)
            algo = step.parameters.get("algorithm", "randomized")
            if algo is UNRESOLVED:
                diagnostics.append(
                    PreflightDiagnostic(
                        code=WARN_DYNAMIC_SOLVER,
                        message=f"TruncatedSVD algorithm parameter is unresolved during {op_name}().",
                        severity="warning",
                        line=step.source.get("line") or node_line,
                        column=step.source.get("column") or node_col,
                        pipeline_step=step.name or step.component,
                    )
                )
            elif isinstance(n_c, int) and step_in_dim is not None:
                if algo == "arpack" and n_c >= step_in_dim:
                    diagnostics.append(
                        PreflightDiagnostic(
                            code=ERR_DIMENSION_MISMATCH,
                            message=f"TruncatedSVD(algorithm='arpack') n_components={n_c} must be strictly less than input dimension {step_in_dim} during {op_name}().",
                            severity="error",
                            line=step.source.get("line") or node_line,
                            column=step.source.get("column") or node_col,
                            pipeline_step=step.name or step.component,
                        )
                    )
                elif algo != "arpack" and n_c > step_in_dim:
                    diagnostics.append(
                        PreflightDiagnostic(
                            code=ERR_DIMENSION_MISMATCH,
                            message=f"TruncatedSVD n_components={n_c} exceeds input dimension {step_in_dim} during {op_name}().",
                            severity="error",
                            line=step.source.get("line") or node_line,
                            column=step.source.get("column") or node_col,
                            pipeline_step=step.name or step.component,
                        )
                    )

        out_dim = _compute_component_output_dim(step.component, step.parameters, step_in_dim)
        if not is_terminal and out_dim is None and step_in_dim is not None and step.kind == "transformer":
            diagnostics.append(
                PreflightDiagnostic(
                    code=WARN_UNKNOWN_DIMENSION,
                    message=f"Output dimension for {step.component} is data-dependent or unresolved",
                    severity="warning",
                    line=step.source.get("line") or node_line,
                    column=step.source.get("column") or node_col,
                    pipeline_step=step.name or step.component,
                )
            )
        return out_dim

    def evaluate_node(node: ast.AST) -> Any:
        nonlocal instance_counter
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            if node.id in var_map:
                return var_map[node.id]
            diagnostics.append(
                PreflightDiagnostic(
                    code=WARN_DYNAMIC_CONSTRUCT,
                    message=f"Unresolved variable identifier: {node.id}",
                    severity="warning",
                    line=getattr(node, "lineno", None),
                    column=getattr(node, "col_offset", None),
                )
            )
            return UNRESOLVED

        if isinstance(node, (ast.List, ast.Tuple)):
            return [evaluate_node(x) for x in node.elts]

        if isinstance(node, ast.Dict):
            return {evaluate_node(k): evaluate_node(v) for k, v in zip(node.keys, node.values)}

        if isinstance(node, ast.ListComp):
            if len(node.generators) == 1:
                gen = node.generators[0]
                if not gen.ifs and not gen.is_async and isinstance(gen.target, ast.Name):
                    data = evaluate_node(gen.iter)
                    elt = node.elt
                    if (
                        isinstance(elt, ast.Call)
                        and isinstance(elt.func, ast.Name)
                        and elt.func.id in {"int", "float"}
                        and len(elt.args) == 1
                        and not elt.keywords
                    ):
                        elt = elt.args[0]
                    if isinstance(data, _Data) and isinstance(elt, ast.Name) and elt.id == gen.target.id:
                        return data
            diagnostics.append(
                PreflightDiagnostic(
                    code=WARN_DYNAMIC_CONSTRUCT,
                    message="Unsupported list comprehension construct",
                    severity="warning",
                    line=getattr(node, "lineno", None),
                    column=getattr(node, "col_offset", None),
                )
            )
            return UNRESOLVED

        if isinstance(node, ast.Subscript):
            obj = evaluate_node(node.value)
            key = evaluate_node(node.slice)
            if isinstance(obj, (dict, list)) and not isinstance(key, _Unresolved):
                try:
                    return obj[key]
                except Exception:
                    pass
            diagnostics.append(
                PreflightDiagnostic(
                    code=WARN_DYNAMIC_CONSTRUCT,
                    message="Unsupported subscript indexing",
                    severity="warning",
                    line=getattr(node, "lineno", None),
                    column=getattr(node, "col_offset", None),
                )
            )
            return UNRESOLVED

        if not isinstance(node, ast.Call):
            try:
                return ast.literal_eval(node)
            except (ValueError, TypeError):
                diagnostics.append(
                    PreflightDiagnostic(
                        code=WARN_DYNAMIC_CONSTRUCT,
                        message="Non-literal expression encountered",
                        severity="warning",
                        line=getattr(node, "lineno", None),
                        column=getattr(node, "col_offset", None),
                    )
                )
                return UNRESOLVED

        # Handle Call
        raw_name = resolve_name(node.func)
        name = raw_name.split(".")[-1]
        canonical_name = COMPONENT_CANONICAL.get(name, name)

        # 1. Recognized component instantiation
        if canonical_name in components:
            name = canonical_name
            instance_counter += 1
            params: dict[str, Any] = {}
            arg_names = COMPONENT_ARG_NAMES.get(name)
            if any(isinstance(arg, ast.Starred) for arg in node.args) or (node.args and arg_names is None):
                diagnostics.append(
                    PreflightDiagnostic(
                        code=WARN_DYNAMIC_CONSTRUCT,
                        message=f"Unresolved positional argument binding in {name} constructor",
                        severity="warning",
                        line=node.lineno,
                        column=node.col_offset,
                        pipeline_step=name,
                    )
                )
                return UNRESOLVED
            if arg_names is not None and len(node.args) > len(arg_names):
                diagnostics.append(
                    PreflightDiagnostic(
                        code=ERR_INVALID_CONSTRUCTOR_ARGUMENTS,
                        message=(
                            f"{name} accepts at most {len(arg_names)} positional arguments in scikit-learn 1.7.0; "
                            f"received {len(node.args)}. Remaining parameters must be passed by keyword."
                        ),
                        severity="error",
                        line=node.lineno,
                        column=node.col_offset,
                        pipeline_step=name,
                    )
                )
                return UNRESOLVED
            for i, arg in enumerate(node.args):
                params[arg_names[i]] = resolve_kwarg_value(arg)

            for kw in node.keywords:
                if kw.arg is None:
                    diagnostics.append(
                        PreflightDiagnostic(
                            code=WARN_DYNAMIC_CONSTRUCT,
                            message=f"Dynamic kwargs in {name} constructor",
                            severity="warning",
                            line=node.lineno,
                            column=node.col_offset,
                            pipeline_step=name,
                        )
                    )
                else:
                    if name in COMPONENT_KEYWORDS and kw.arg not in COMPONENT_KEYWORDS[name]:
                        diagnostics.append(
                            PreflightDiagnostic(
                                code=ERR_INVALID_CONSTRUCTOR_ARGUMENTS,
                                message=f"Unknown keyword '{kw.arg}' for {name}",
                                severity="error",
                                line=node.lineno,
                                column=node.col_offset,
                                pipeline_step=name,
                            )
                        )
                        return UNRESOLVED
                    if kw.arg in params:
                        diagnostics.append(
                            PreflightDiagnostic(
                                code=ERR_INVALID_CONSTRUCTOR_ARGUMENTS,
                                message=f"{name} received multiple values for argument '{kw.arg}'",
                                severity="error",
                                line=node.lineno,
                                column=node.col_offset,
                                pipeline_step=name,
                            )
                        )
                        return UNRESOLVED
                    val = resolve_kwarg_value(kw.value)
                    params[kw.arg] = val

            step = _ComponentStep(
                instance_id=instance_counter,
                component=name,
                kind=components[name],
                parameters=params,
                source={"line": node.lineno, "column": node.col_offset},
            )
            return _Model([step])

        # 2. Pipeline / make_pipeline
        if name in {"Pipeline", "make_pipeline"}:
            models: list[_Model] = []
            if name == "Pipeline":
                steps_arg = (
                    node.args[0] if node.args else next((kw.value for kw in node.keywords if kw.arg == "steps"), None)
                )
                if steps_arg is None:
                    diagnostics.append(
                        PreflightDiagnostic(
                            code=WARN_DYNAMIC_CONSTRUCT,
                            message="Pipeline missing steps argument",
                            severity="warning",
                            line=node.lineno,
                            column=node.col_offset,
                        )
                    )
                    return UNRESOLVED
                raw_items = evaluate_node(steps_arg)
                if not isinstance(raw_items, list):
                    diagnostics.append(
                        PreflightDiagnostic(
                            code=WARN_DYNAMIC_CONSTRUCT,
                            message="Pipeline steps is not a static list",
                            severity="warning",
                            line=node.lineno,
                            column=node.col_offset,
                        )
                    )
                    return UNRESOLVED
                for item in raw_items:
                    if isinstance(item, (list, tuple)) and len(item) == 2 and isinstance(item[0], str):
                        lbl, m = item
                        if isinstance(m, _Model):
                            for s in m.steps:
                                s.name = lbl
                            models.append(m)
                        else:
                            diagnostics.append(
                                PreflightDiagnostic(
                                    code=UNKNOWN_UNSUPPORTED_COMPONENT,
                                    message=f"Pipeline step '{lbl}' is not a recognized model",
                                    severity="warning",
                                    line=node.lineno,
                                    column=node.col_offset,
                                    pipeline_step=lbl,
                                )
                            )
                            return UNRESOLVED
                    else:
                        diagnostics.append(
                            PreflightDiagnostic(
                                code=WARN_DYNAMIC_CONSTRUCT,
                                message="Invalid named pipeline step format",
                                severity="warning",
                                line=node.lineno,
                                column=node.col_offset,
                            )
                        )
                        return UNRESOLVED
            else:
                for arg in node.args:
                    m = evaluate_node(arg)
                    if isinstance(m, _Model):
                        models.append(m)
                    else:
                        diagnostics.append(
                            PreflightDiagnostic(
                                code=UNKNOWN_UNSUPPORTED_COMPONENT,
                                message="make_pipeline element is not a recognized model",
                                severity="warning",
                                line=node.lineno,
                                column=node.col_offset,
                            )
                        )
                        return UNRESOLVED

            flattened_steps: list[_ComponentStep] = [s for m in models for s in m.steps]
            return _Model(flattened_steps)

        # 3. Model method operations: fit, fit_transform, transform, predict
        if isinstance(node.func, ast.Attribute) and node.func.attr in {
            "fit",
            "fit_transform",
            "transform",
            "predict",
        }:
            op = node.func.attr
            model_obj = evaluate_node(node.func.value)
            if not isinstance(model_obj, _Model):
                diagnostics.append(
                    PreflightDiagnostic(
                        code=WARN_DYNAMIC_CONSTRUCT,
                        message=f"Operation '{op}' on non-model object",
                        severity="warning",
                        line=node.lineno,
                        column=node.col_offset,
                    )
                )
                return UNRESOLVED

            if not node.args:
                diagnostics.append(
                    PreflightDiagnostic(
                        code=WARN_DYNAMIC_CONSTRUCT,
                        message=f"Operation '{op}' called without data argument",
                        severity="warning",
                        line=node.lineno,
                        column=node.col_offset,
                    )
                )
                return UNRESOLVED

            data_obj = evaluate_node(node.args[0])
            if not isinstance(data_obj, _Data):
                diagnostics.append(
                    PreflightDiagnostic(
                        code=WARN_DYNAMIC_CONSTRUCT,
                        message=f"Operation '{op}' input is not recognized data-flow",
                        severity="warning",
                        line=node.lineno,
                        column=node.col_offset,
                    )
                )
                return UNRESOLVED

            current_dim = data_obj.dim
            chain = data_obj.steps + [{"step": s.component, "source": s.source} for s in model_obj.steps]

            if op == "fit":
                model_obj.fitted = list(model_obj.steps)
                model_obj.fit_dim = current_dim
                step_in_dim = current_dim
                for s in model_obj.steps:
                    check_dynamic_solvers(s, "fit", node.lineno, node.col_offset)

                if len(model_obj.steps) >= 2:
                    for s in model_obj.steps[:-1]:
                        check_lda_intermediate_step(s, node.lineno, node.col_offset)
                        s.fit_dim = step_in_dim
                        out_dim = check_step_dimension_bounds(s, step_in_dim, "fit", node.lineno, node.col_offset)
                        step_in_dim = out_dim
                if model_obj.steps:
                    terminal_step = model_obj.steps[-1]
                    terminal_step.fit_dim = step_in_dim
                    check_step_dimension_bounds(
                        terminal_step, step_in_dim, "fit", node.lineno, node.col_offset, is_terminal=True
                    )
                return model_obj

            if op == "fit_transform":
                model_obj.fitted = list(model_obj.steps)
                model_obj.fit_dim = current_dim
                step_in_dim = current_dim
                for s in model_obj.steps:
                    check_dynamic_solvers(s, "fit_transform", node.lineno, node.col_offset)
                    check_lda_intermediate_step(s, node.lineno, node.col_offset)
                    s.fit_dim = step_in_dim
                    out_dim = check_step_dimension_bounds(s, step_in_dim, "fit_transform", node.lineno, node.col_offset)
                    step_in_dim = out_dim
                return _Data(chain, dim=step_in_dim)

            if op == "transform":
                if model_obj.fitted is None:
                    diagnostics.append(
                        PreflightDiagnostic(
                            code=WARN_UNFITTED_OPERATION,
                            message="transform() called on unfitted model component",
                            severity="warning",
                            line=node.lineno,
                            column=node.col_offset,
                        )
                    )
                step_in_dim = current_dim
                for s in model_obj.steps:
                    check_dynamic_solvers(s, "transform", node.lineno, node.col_offset)
                    check_lda_intermediate_step(s, node.lineno, node.col_offset)
                    if s.fit_dim is not None and step_in_dim is not None and s.fit_dim != step_in_dim:
                        diagnostics.append(
                            PreflightDiagnostic(
                                code=ERR_DIMENSION_MISMATCH,
                                message=(
                                    f"Component '{s.component}' was fitted on {s.fit_dim} dimensions, "
                                    f"but received {step_in_dim} dimensions during transform()."
                                ),
                                severity="error",
                                line=node.lineno,
                                column=node.col_offset,
                                pipeline_step=s.name or s.component,
                            )
                        )
                    out_dim = check_step_dimension_bounds(s, step_in_dim, "transform", node.lineno, node.col_offset)
                    step_in_dim = out_dim
                return _Data(chain, dim=step_in_dim)

            if op == "predict":
                if model_obj.fitted is None:
                    diagnostics.append(
                        PreflightDiagnostic(
                            code=WARN_UNFITTED_OPERATION,
                            message="predict() called on unfitted model component",
                            severity="warning",
                            line=node.lineno,
                            column=node.col_offset,
                        )
                    )
                step_in_dim = current_dim
                for s in model_obj.steps:
                    check_dynamic_solvers(s, "predict", node.lineno, node.col_offset)

                if len(model_obj.steps) >= 2:
                    for s in model_obj.steps[:-1]:
                        check_lda_intermediate_step(s, node.lineno, node.col_offset)
                        if s.fit_dim is not None and step_in_dim is not None and s.fit_dim != step_in_dim:
                            diagnostics.append(
                                PreflightDiagnostic(
                                    code=ERR_DIMENSION_MISMATCH,
                                    message=(
                                        f"Pipeline transformer '{s.component}' was fitted on {s.fit_dim} dimensions, "
                                        f"but received {step_in_dim} dimensions during inference."
                                    ),
                                    severity="error",
                                    line=node.lineno,
                                    column=node.col_offset,
                                    pipeline_step=s.name or s.component,
                                )
                            )
                        step_in_dim = check_step_dimension_bounds(
                            s, step_in_dim, "predict", node.lineno, node.col_offset
                        )

                if model_obj.steps:
                    terminal_step = model_obj.steps[-1]
                    if (
                        terminal_step.fit_dim is not None
                        and step_in_dim is not None
                        and terminal_step.fit_dim != step_in_dim
                    ):
                        diagnostics.append(
                            PreflightDiagnostic(
                                code=ERR_DIMENSION_MISMATCH,
                                message=(
                                    f"Component '{terminal_step.component}' was fitted on {terminal_step.fit_dim} dimensions, "
                                    f"but received {step_in_dim} dimensions during inference."
                                ),
                                severity="error",
                                line=node.lineno,
                                column=node.col_offset,
                                pipeline_step=terminal_step.name or terminal_step.component,
                            )
                        )
                return _Data(chain, dim=None)

        if name in {"list", "tuple", "int", "float"} and len(node.args) == 1:
            return evaluate_node(node.args[0])

        if isinstance(node.func, ast.Attribute) and node.func.attr == "tolist" and not node.args:
            return evaluate_node(node.func.value)

        # Unrecognized function call
        diagnostics.append(
            PreflightDiagnostic(
                code=UNKNOWN_UNSUPPORTED_COMPONENT,
                message=f"Unsupported call: {name}",
                severity="warning",
                line=getattr(node, "lineno", None),
                column=getattr(node, "col_offset", None),
            )
        )
        return UNRESOLVED

    def assign(target: ast.AST, val: Any):
        if isinstance(target, ast.Name):
            env[target.id] = val
        elif isinstance(target, (ast.Tuple, ast.List)) and isinstance(val, list) and len(target.elts) == len(val):
            for t, v in zip(target.elts, val):
                assign(t, v)
        else:
            diagnostics.append(
                PreflightDiagnostic(
                    code=WARN_DYNAMIC_CONSTRUCT,
                    message="Unsupported assignment unpacking structure",
                    severity="warning",
                    line=getattr(target, "lineno", None),
                    column=getattr(target, "col_offset", None),
                )
            )

    def execute_stmts(stmts: list[ast.stmt]) -> Any:
        ret_val = None
        for stmt in stmts:
            if isinstance(stmt, ast.Assign):
                res = evaluate_node(stmt.value)
                for t in stmt.targets:
                    assign(t, res)
            elif isinstance(stmt, ast.Expr):
                evaluate_node(stmt.value)
            elif isinstance(stmt, (ast.Import, ast.ImportFrom, ast.Pass)):
                continue
            elif isinstance(stmt, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try)):
                diagnostics.append(
                    PreflightDiagnostic(
                        code=WARN_DYNAMIC_CONSTRUCT,
                        message=f"Control flow outside straight-line scope: {type(stmt).__name__}",
                        severity="warning",
                        line=stmt.lineno,
                        column=stmt.col_offset,
                    )
                )

                def _get_root_id(target_node: ast.AST) -> str | None:
                    curr = target_node
                    while isinstance(curr, (ast.Attribute, ast.Subscript, ast.Starred)):
                        curr = curr.value
                    if isinstance(curr, ast.Name):
                        return curr.id
                    return None

                def _collect_target(target_node: ast.AST, out_set: set[str]) -> None:
                    if isinstance(target_node, (ast.Tuple, ast.List)):
                        for elt in target_node.elts:
                            _collect_target(elt, out_set)
                    else:
                        root_id = _get_root_id(target_node)
                        if root_id:
                            out_set.add(root_id)

                affected_vars: set[str] = set()
                for n in ast.walk(stmt):
                    if isinstance(n, ast.Assign):
                        for t in n.targets:
                            _collect_target(t, affected_vars)
                    elif isinstance(n, (ast.AnnAssign, ast.AugAssign, ast.For, ast.AsyncFor)):
                        _collect_target(n.target, affected_vars)
                    elif isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
                        root_id = _get_root_id(n.func.value)
                        if root_id:
                            affected_vars.add(root_id)

                def _collect_aliases(vars_to_invalidate: set[str]) -> set[str]:
                    def references(value: Any) -> tuple[set[int], set[int]]:
                        objects: set[int] = set()
                        steps: set[int] = set()
                        pending = [value]
                        while pending:
                            obj = pending.pop()
                            if not isinstance(obj, (_Model, dict, list, tuple)) or id(obj) in objects:
                                continue
                            objects.add(id(obj))
                            if isinstance(obj, _Model):
                                steps.update(s.instance_id for s in obj.steps)
                            elif isinstance(obj, dict):
                                pending.extend(obj.values())
                            else:
                                pending.extend(obj)
                        return objects, steps

                    # Compare reachable identities in both directions: model ->
                    # container and container -> model, including shared pipeline steps.
                    reachable = {name: references(value) for name, value in env.items()}
                    target_objects: set[int] = set()
                    target_steps: set[int] = set()
                    for name in vars_to_invalidate:
                        objects, steps = reachable.get(name, (set(), set()))
                        target_objects.update(objects)
                        target_steps.update(steps)
                    return vars_to_invalidate | {
                        name
                        for name, (objects, steps) in reachable.items()
                        if objects & target_objects or steps & target_steps
                    }

                for var_name in _collect_aliases(affected_vars):
                    env[var_name] = UNRESOLVED
            elif isinstance(stmt, ast.Return):
                ret_val = evaluate_node(stmt.value) if stmt.value else None
                return ret_val
            else:
                diagnostics.append(
                    PreflightDiagnostic(
                        code=WARN_DYNAMIC_CONSTRUCT,
                        message=f"Control flow outside straight-line scope: {type(stmt).__name__}",
                        severity="warning",
                        line=getattr(stmt, "lineno", None),
                        column=getattr(stmt, "col_offset", None),
                    )
                )
        return ret_val

    # Populate module level statements
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            res = evaluate_node(stmt.value)
            for t in stmt.targets:
                assign(t, res)

    globals_env = env.copy()

    # Execute entrypoint
    if entry.name == "fit":
        for arg in entry.args.args:
            if arg.arg == "seed":
                env[arg.arg] = {"runtime_parameter": "seed"}
            elif arg.arg == "train_x":
                env[arg.arg] = _Data([], dim=input_dim)
            else:
                env[arg.arg] = _Data([])

        fit_result = execute_stmts(entry.body)

        predict_fn = functions.get("predict")
        if predict_fn is None or len(predict_fn.args.args) < 2:
            diagnostics.append(
                PreflightDiagnostic(
                    code=ERR_ENTRYPOINT_MISSING,
                    message="Missing or incompatible predict(model, eval_x) entrypoint",
                    severity="warning",
                )
            )
        else:
            env.clear()
            env.update(globals_env)
            model_arg_name = predict_fn.args.args[0].arg
            eval_arg_name = predict_fn.args.args[1].arg
            env[model_arg_name] = fit_result
            env[eval_arg_name] = _Data([], dim=input_dim)
            execute_stmts(predict_fn.body)

    elif entry.name == "predict":
        for arg in entry.args.args:
            if arg.arg == "seed":
                env[arg.arg] = {"runtime_parameter": "seed"}
            elif arg.arg in {"train_x", "eval_x"}:
                env[arg.arg] = _Data([], dim=input_dim)
            else:
                env[arg.arg] = _Data([])
        execute_stmts(entry.body)

    has_errors = any(d.severity == "error" for d in diagnostics)
    has_warnings = any(d.severity == "warning" for d in diagnostics)

    if has_errors:
        status = "invalid"
        err_msgs = [d.message for d in diagnostics if d.severity == "error"]
        summary = f"Preflight API compatibility failed: {'; '.join(err_msgs)}"
    elif has_warnings:
        status = "unknown"
        warn_msgs = [d.message for d in diagnostics if d.severity == "warning"]
        summary = f"Preflight inconclusive (unknown construct): {'; '.join(warn_msgs)}"
    else:
        status = "valid"
        summary = "Static preflight compatibility checks passed (API configurations and dimensions verified)"

    return PreflightResult(
        status=status,
        version=PREFLIGHT_VERSION,
        diagnostics=[d.to_dict() for d in diagnostics],
        summary=summary,
    ).to_dict()
