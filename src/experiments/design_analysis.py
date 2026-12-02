"""AST-based design fingerprinting, planned design registration, and repair classification.

Follows the strict rules:
1. Bounded AST analysis: recognizes standard scikit-learn transformers, estimators, scalers,
   kernels, depths, subsampling, and pipeline order.
2. Alias resolution: recognizes imported aliases and variable assignments so renaming does
   not trigger false design revision.
3. Explicit 'unknown' handling: if code uses dynamic constructs or unrecognized pipelines,
   design_status is 'unknown'. Unknown code is not 'wrong', but cannot be certified as controlled.
4. Independent planned design vs observed design comparison.
"""

from __future__ import annotations

import ast
import re
from typing import Any

from src.experiments.pipeline_analysis import extract_pipeline

KNOWN_SCALERS = {
    "StandardScaler",
    "MinMaxScaler",
    "RobustScaler",
    "Normalizer",
    "MaxAbsScaler",
}

KNOWN_TRANSFORMERS = {
    "Isomap",
    "KernelPCA",
    "PCA",
    "LinearDiscriminantAnalysis",
    "SpectralEmbedding",
    "TSNE",
    "TruncatedSVD",
    "FastICA",
    "FactorAnalysis",
    "NMF",
    "MDS",
    "LocallyLinearEmbedding",
}

KNOWN_ESTIMATORS = {
    "XGBClassifier",
    "NearestCentroid",
    "RandomForestClassifier",
    "SVC",
    "LinearSVC",
    "LogisticRegression",
    "GradientBoostingClassifier",
    "HistGradientBoostingClassifier",
    "KNeighborsClassifier",
    "GaussianNB",
    "BernoulliNB",
    "DecisionTreeClassifier",
    "ExtraTreesClassifier",
    "AdaBoostClassifier",
    "MLPClassifier",
    "SGDClassifier",
}


def parse_planned_design(spec: Any) -> dict[str, Any]:
    """Extract registered design expectations from experiment spec before codegen."""
    method_desc = (
        getattr(spec, "method_description", None)
        or (spec.get("method_description") if isinstance(spec, dict) else "")
        or ""
    ).lower()
    hypothesis = (
        getattr(spec, "hypothesis", None) or (spec.get("hypothesis") if isinstance(spec, dict) else "") or ""
    ).lower()
    manipulated = (
        getattr(spec, "manipulated_factor", None)
        or (spec.get("manipulated_factor") if isinstance(spec, dict) else "")
        or ""
    ).lower()
    full_text = f"{method_desc} {hypothesis} {manipulated}"

    if isinstance(spec, dict) and "planned_design" in spec and isinstance(spec["planned_design"], dict):
        p = dict(spec["planned_design"])
        p.setdefault("scalers", [])
        p.setdefault("transformers", [])
        p.setdefault("estimators", [])
        p.setdefault("projection_dims", [])
        p.setdefault("kernel", None)
        p.setdefault("max_depth", None)
        p.setdefault("has_subsampling", False)
        p.setdefault("supervised_projection", False)
        p.setdefault("raw_description", method_desc)
        return p

    planned: dict[str, Any] = {
        "scalers": [],
        "transformers": [],
        "estimators": [],
        "projection_dims": [],
        "kernel": None,
        "max_depth": None,
        "has_subsampling": False,
        "supervised_projection": False,
        "raw_description": method_desc,
    }

    if isinstance(spec, dict):
        for key in ["scalers", "transformers", "estimators", "projection_dims"]:
            if key in spec and isinstance(spec[key], list):
                planned[key] = list(spec[key])
        if "max_depth" in spec and spec["max_depth"] is not None:
            planned["max_depth"] = int(spec["max_depth"])
        if "kernel" in spec and spec["kernel"] is not None:
            planned["kernel"] = str(spec["kernel"])

    # Detect scalers: check method_desc first, then full_text if empty
    # Use word boundaries so adjectives like 'robust' in 'robust baseline' do not falsely trigger RobustScaler
    scaler_texts = [method_desc, full_text] if method_desc else [full_text]
    for stext in scaler_texts:
        if not planned["scalers"]:
            if re.search(r"\bmin-?max\s*scaler\b|\bminmaxscaler\b|\bmin-?max\b", stext):
                planned["scalers"].append("MinMaxScaler")
            if re.search(r"\brobust\s*scaler\b|\brobustscaler\b", stext):
                planned["scalers"].append("RobustScaler")
            if re.search(r"\bstandard\s*scal(?:er|ing)\b|\bstandardscaler\b|\bz-?score\b|\bunit\s*variance\b", stext):
                planned["scalers"].append("StandardScaler")
        if planned["scalers"]:
            break

    # Detect transformers
    if "isomap" in full_text:
        if "Isomap" not in planned["transformers"]:
            planned["transformers"].append("Isomap")
    if "kernelpca" in full_text or "kernel pca" in full_text or "kpca" in full_text:
        if "KernelPCA" not in planned["transformers"]:
            planned["transformers"].append("KernelPCA")
    if "pca" in full_text and "kernel" not in full_text and "isomap" not in full_text:
        if "PCA" not in planned["transformers"]:
            planned["transformers"].append("PCA")
    if "t-sne" in full_text or "tsne" in full_text:
        if "TSNE" not in planned["transformers"]:
            planned["transformers"].append("TSNE")
    if "spectral" in full_text:
        if "SpectralEmbedding" not in planned["transformers"]:
            planned["transformers"].append("SpectralEmbedding")
    if "lda" in full_text or "linear discriminant" in full_text:
        if "LinearDiscriminantAnalysis" not in planned["transformers"]:
            planned["transformers"].append("LinearDiscriminantAnalysis")
        planned["supervised_projection"] = True

    # Detect estimators:
    # method_desc is the primary specification of the proposed candidate implementation.
    # We prioritize method_desc to avoid confusing comparison baselines in hypothesis or manipulated_factor.
    def _extract_estimators(text: str) -> list[str]:
        found = []
        if re.search(r"\bsvc\b|\bsvm\b|\bsupport\s*vector\b", text):
            found.append("SVC")
        if re.search(r"\brandom\s*forest\b|\brandomforest\b", text):
            found.append("RandomForestClassifier")
        if re.search(r"\bxgboost\b|\bxgb(?:classifier)?\b", text):
            found.append("XGBClassifier")
        elif re.search(r"\bgradient\s*boost(?:ing)?\b|\bgbm\b", text):
            found.append("GradientBoostingClassifier")
        if re.search(r"\bextra\s*trees\b|\bextratrees\b", text):
            found.append("ExtraTreesClassifier")
        if re.search(r"\blogistic\s*regression\b|\blogistic\b", text):
            found.append("LogisticRegression")
        if re.search(r"\bdecision\s*tree\b|\bdecisiontree\b", text):
            found.append("DecisionTreeClassifier")
        if re.search(r"\bnearest\s*centroid\b|\bnearestcentroid\b", text):
            if not re.search(
                r"(?:baseline|unlike|outperform|compared to|against|vs\.?)\s+(?:the\s+)?nearest\s*centroid", text
            ):
                found.append("NearestCentroid")
            elif not found:
                found.append("NearestCentroid")
        return found

    if not planned["estimators"]:
        est_from_desc = _extract_estimators(method_desc) if method_desc else []
        if est_from_desc:
            for e in est_from_desc:
                if e not in planned["estimators"]:
                    planned["estimators"].append(e)
        else:
            manip_target = manipulated
            if " vs" in manipulated:
                parts = re.split(r"\s+vs\.?\s+", manipulated)
                if len(parts) >= 2:
                    manip_target = parts[-1]
            est_from_manip = _extract_estimators(manip_target)
            if est_from_manip:
                for e in est_from_manip:
                    if e not in planned["estimators"]:
                        planned["estimators"].append(e)
            else:
                est_from_full = _extract_estimators(full_text)
                for e in est_from_full:
                    if e not in planned["estimators"]:
                        planned["estimators"].append(e)

    # Detect max_depth e.g. max_depth=20, depth=20, depth 20
    depth_m = re.search(r"(?:max_depth\s*=\s*(\d+)|\bdepth\s*=\s*(\d+)|\bdepth\s+(\d+)\b)", full_text)
    if depth_m and planned["max_depth"] is None:
        val = next(v for v in depth_m.groups() if v is not None)
        planned["max_depth"] = int(val)

    # Detect projection dimensions e.g. n_components=10, 10-dimensional, 5D
    dim_matches = re.findall(r"(?:n_components\s*=\s*(\d+)|(\d+)\s*(?:-| )?dim|\b(\d+)d\b)", full_text)
    for m in dim_matches:
        for val in m:
            if val and val.isdigit():
                dim = int(val)
                if dim not in planned["projection_dims"] and dim <= 128:
                    planned["projection_dims"].append(dim)

    # Detect kernel
    if "rbf" in full_text:
        planned["kernel"] = "rbf"
    elif (
        "linear" in full_text
        and "lda" not in full_text
        and "linear discriminant" not in full_text
        and "logistic" not in full_text
    ):
        planned["kernel"] = "linear"

    # Detect subsampling
    if "subsample" in full_text or "resample" in full_text:
        planned["has_subsampling"] = True

    return planned


def extract_design_fingerprint(code: str | None) -> dict[str, Any]:
    """Extract substantive algorithmic properties from candidate code via AST with alias resolution."""
    info: dict[str, Any] = {
        "design_status": "known",
        "scalers": [],
        "transformers": [],
        "estimators": [],
        "pipeline_order": [],
        "projection_dims": [],
        "kernel": None,
        "max_depth": None,
        "n_estimators": None,
        "hyperparameters": {},
        "hyperparameter_components": {},
        "unobservable_hyperparameters": [],
        "has_subsampling": False,
        "subsample_size": None,
        "supervised_projection": False,
        "has_dynamic_kwargs": False,
        "summary": "",
        "divergence_reasons": [],
    }
    if not code or not code.strip():
        info["design_status"] = "unknown"
        info["summary"] = "Empty"
        return info

    try:
        tree = ast.parse(code)
    except Exception:
        info["design_status"] = "unknown"
        info["summary"] = "ParseError"
        return info

    # Step 1: Build import alias map (local_name -> canonical_name)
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

    # Step 2: Build variable assignment map for constants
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
                if isinstance(target, ast.Name) and len(assignments[target.id]) == 1:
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

    unresolved = object()

    def resolve_kwarg_value(val_node: ast.AST) -> Any:
        if isinstance(val_node, ast.Name):
            return var_map.get(val_node.id, unresolved)
        try:
            return ast.literal_eval(val_node)
        except (ValueError, TypeError):
            return unresolved

    # Step 3: Walk calls in order of appearance
    ordered_calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
    ordered_calls.sort(key=lambda n: getattr(n, "lineno", 0))

    info.update(
        extract_pipeline(
            tree,
            {
                **dict.fromkeys(KNOWN_SCALERS, "scaler"),
                **dict.fromkeys(KNOWN_TRANSFORMERS, "transformer"),
                **dict.fromkeys(KNOWN_ESTIMATORS, "estimator"),
            },
            resolve_name,
        )
    )
    active_sources = {(s["source"]["line"], s["source"]["column"]) for s in info["pipeline_steps"]}

    has_dynamic_kwargs = False
    for node in ordered_calls:
        canonical_name = resolve_name(node.func).split(".")[-1]
        if (
            info["pipeline_status"] == "known"
            and canonical_name in (KNOWN_SCALERS | KNOWN_TRANSFORMERS | KNOWN_ESTIMATORS)
            and (node.lineno, node.col_offset) not in active_sources
        ):
            continue
        # Check for dynamic kwargs e.g. **kwargs or **params that hide hyperparameters
        for kw in node.keywords:
            if kw.arg is None:
                has_dynamic_kwargs = True

        raw_name = resolve_name(node.func)
        canonical_name = raw_name.split(".")[-1]

        # Extract generic hyperparameters for recognized ML components
        if canonical_name in (KNOWN_SCALERS | KNOWN_TRANSFORMERS | KNOWN_ESTIMATORS):
            for kw in node.keywords:
                if kw.arg is not None:
                    parsed_val = resolve_kwarg_value(kw.value)
                    sources = info["hyperparameter_components"].setdefault(kw.arg, [])
                    if canonical_name not in sources:
                        sources.append(canonical_name)
                    params = info["hyperparameters"]
                    if parsed_val is unresolved or (kw.arg in params and params[kw.arg] != parsed_val):
                        if kw.arg not in info["unobservable_hyperparameters"]:
                            info["unobservable_hyperparameters"].append(kw.arg)
                        params.pop(kw.arg, None)
                    elif kw.arg not in info["unobservable_hyperparameters"]:
                        params[kw.arg] = parsed_val

        # Scalers
        if canonical_name in KNOWN_SCALERS:
            if canonical_name not in info["scalers"]:
                info["scalers"].append(canonical_name)
            if canonical_name not in info["pipeline_order"]:
                info["pipeline_order"].append(canonical_name)

        # Transformers
        if canonical_name in KNOWN_TRANSFORMERS:
            if canonical_name not in info["transformers"]:
                info["transformers"].append(canonical_name)
            if canonical_name not in info["pipeline_order"]:
                info["pipeline_order"].append(canonical_name)

            for kw in node.keywords:
                if kw.arg == "n_components":
                    val = resolve_kwarg_value(kw.value)
                    if isinstance(val, int) and val not in info["projection_dims"]:
                        info["projection_dims"].append(val)
                elif kw.arg == "kernel":
                    val = resolve_kwarg_value(kw.value)
                    if isinstance(val, str):
                        info["kernel"] = val

        # Estimators
        if canonical_name in KNOWN_ESTIMATORS:
            if canonical_name not in info["estimators"]:
                info["estimators"].append(canonical_name)
            if canonical_name not in info["pipeline_order"]:
                info["pipeline_order"].append(canonical_name)

            for kw in node.keywords:
                val = resolve_kwarg_value(kw.value)
                if kw.arg == "max_depth" and isinstance(val, int):
                    info["max_depth"] = val
                elif kw.arg == "n_estimators" and isinstance(val, int):
                    info["n_estimators"] = val
                elif kw.arg == "kernel" and isinstance(val, str):
                    info["kernel"] = val

        # Subsampling calls
        if canonical_name in {"resample", "choice", "permutation", "sample"}:
            info["has_subsampling"] = True
            for kw in node.keywords:
                if kw.arg in {"n_samples", "size"}:
                    val = (
                        kw.value.value
                        if isinstance(kw.value, ast.Constant)
                        else var_map.get(getattr(kw.value, "id", None))
                    )
                    if isinstance(val, int):
                        info["subsample_size"] = val

        # Supervised fit checks
        if canonical_name in {"fit", "fit_transform"} and len(node.args) >= 2:
            arg2 = node.args[1]
            if isinstance(arg2, ast.Name) and "y" in arg2.id.lower():
                if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                    caller = node.func.value.id.lower()
                    if any(t.lower() in caller for t in ["lda", "isomap", "kpca", "pca", "spectral"]):
                        info["supervised_projection"] = True

    # Slicing check for subsampling (e.g. train_x[:500])
    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript):
            if isinstance(node.slice, ast.Slice):
                upper = node.slice.upper
                if isinstance(upper, ast.Constant) and isinstance(upper.value, int):
                    if upper.value < 1000:
                        info["has_subsampling"] = True
                        if info["subsample_size"] is None:
                            info["subsample_size"] = upper.value

    # If no estimator could be detected at all or heavily obscured by dynamic kwargs
    if not info["estimators"] and not info["transformers"]:
        info["design_status"] = "unknown"
    elif has_dynamic_kwargs:
        info["design_status"] = "unknown"
    info["has_dynamic_kwargs"] = has_dynamic_kwargs

    if info["pipeline_status"] == "known":
        info["pipeline_order"] = [s["component"] for s in info["pipeline_steps"]]
        info["step_hyperparameters"] = {}
        info["step_hyperparameter_components"] = {}
        counts: dict[str, int] = {}
        for step in info["pipeline_steps"]:
            component = step["component"]
            index = counts.get(component, 0)
            counts[component] = index + 1
            step["parameter_prefix"] = f"{component}[{index}]"
            for key, val in step["parameters"].items():
                qualified = f"{step['parameter_prefix']}.{key}"
                info["step_hyperparameters"][qualified] = val
                info["step_hyperparameter_components"][qualified] = [component]
    elif info["pipeline_status"] == "unknown":
        info["design_status"] = "unknown"

    # Build human-readable summary
    parts = []
    if info["scalers"]:
        parts.append("+".join(info["scalers"]))
    if info["transformers"]:
        t_strs = []
        for t in info["transformers"]:
            params = []
            if info["projection_dims"]:
                params.append(f"{info['projection_dims'][0]}D")
            if info["kernel"]:
                params.append(f"kernel={info['kernel']}")
            if info["has_subsampling"]:
                params.append(f"subsample={info['subsample_size'] or 'yes'}")
            if info["supervised_projection"]:
                params.append("supervised")
            p_str = f"({', '.join(params)})" if params else ""
            t_strs.append(f"{t}{p_str}")
        parts.append("+".join(t_strs))
    if info["estimators"]:
        e_strs = []
        for e in info["estimators"]:
            e_params = []
            if info["max_depth"] is not None:
                e_params.append(f"depth={info['max_depth']}")
            if info["kernel"] and not info["transformers"]:
                e_params.append(f"kernel={info['kernel']}")
            e_str = f"({', '.join(e_params)})" if e_params else ""
            e_strs.append(f"{e}{e_str}")
        parts.append("+".join(e_strs))

    info["summary"] = " -> ".join(parts) if parts else ("Unknown" if info["design_status"] == "unknown" else "None")
    return info


def match_planned_vs_observed(
    planned: dict[str, Any] | None,
    observed: dict[str, Any] | None,
) -> tuple[str, list[str]]:
    """Compare registered planned design with executed observed design.

    Returns:
        status: 'matched' | 'diverged' | 'unknown'
        reasons: list of detailed differences
    """
    if not planned or not observed:
        return "unknown", ["Missing planned or observed design specification"]

    if observed.get("design_status") == "unknown":
        return "unknown", [observed.get("pipeline_reason") or "Observed design structure cannot be statically verified"]

    diffs: list[str] = []

    # 1. Scalers check
    planned_s = set(planned.get("scalers", []))
    observed_s = set(observed.get("scalers", []))
    if planned_s != observed_s:
        if planned_s and not observed_s:
            diffs.append(f"Planned scaler {sorted(planned_s)} but executed none")
        elif not planned_s and observed_s:
            diffs.append(f"Planned no scaler but executed {sorted(observed_s)}")
        else:
            diffs.append(f"Scaler mismatch: planned {sorted(planned_s)} but executed {sorted(observed_s)}")

    # 2. Transformers check (check both missing and unannounced additions)
    planned_t = set(planned.get("transformers", []))
    observed_t = set(observed.get("transformers", []))
    if planned_t != observed_t:
        if observed_t - planned_t:
            diffs.append(f"Unannounced transformer added: {sorted(observed_t - planned_t)}")
        if planned_t - observed_t:
            diffs.append(f"Missing planned transformer: {sorted(planned_t - observed_t)}")

    # 3. Estimators check
    planned_e = set(planned.get("estimators", []))
    observed_e = set(observed.get("estimators", []))
    if planned_e:
        if planned_e != observed_e:
            if observed_e - planned_e:
                diffs.append(f"Unannounced estimator added: {sorted(observed_e - planned_e)}")
            if planned_e - observed_e:
                diffs.append(f"Missing planned estimator: {sorted(planned_e - observed_e)}")
    elif len(observed_e) > 1:
        diffs.append(f"Multiple estimators executed when none planned: {sorted(observed_e)}")

    # 4. Hyperparameter (max_depth) check
    p_depth = planned.get("max_depth")
    o_depth = observed.get("max_depth")
    if p_depth is not None and o_depth != p_depth:
        diffs.append(f"Planned max_depth {p_depth} but executed {o_depth}")

    # 5. Projection dimensions check
    planned_dims = planned.get("projection_dims", [])
    observed_dims = observed.get("projection_dims", [])
    if planned_dims and observed_dims and set(planned_dims) != set(observed_dims):
        diffs.append(f"Planned projection dims {planned_dims} but executed {observed_dims}")

    # 6. Kernel check
    if planned.get("kernel") and observed.get("kernel"):
        if planned["kernel"] != observed["kernel"]:
            diffs.append(f"Planned kernel '{planned['kernel']}' but executed '{observed['kernel']}'")

    # 7. Supervision check
    if "supervised_projection" in observed and observed["supervised_projection"] is not None:
        if bool(planned.get("supervised_projection")) != bool(observed.get("supervised_projection")):
            diffs.append(
                f"Supervision mismatch: planned={planned.get('supervised_projection')}, executed={observed.get('supervised_projection')}"
            )

    # 8. Subsampling check
    if planned.get("has_subsampling") is False and observed.get("has_subsampling") is True:
        diffs.append(f"Executed unannounced subsampling ({observed.get('subsample_size')} samples)")

    if diffs:
        return "diverged", diffs
    return "matched", []


def classify_repair(
    prev_design: dict[str, Any] | None,
    curr_design: dict[str, Any],
) -> tuple[str, str | None]:
    """Classify a subsequent round as implementation_repair or design_revision."""
    if not prev_design:
        return "initial_design", None

    if prev_design.get("design_status") == "unknown" or curr_design.get("design_status") == "unknown":
        return "unknown", "Code structure is unknown or outside static verification scope"

    diffs = []
    # Transformers
    if set(prev_design.get("transformers", [])) != set(curr_design.get("transformers", [])):
        diffs.append(f"transformers changed ({prev_design.get('transformers')} -> {curr_design.get('transformers')})")
    # Estimators
    if set(prev_design.get("estimators", [])) != set(curr_design.get("estimators", [])):
        diffs.append(f"estimators changed ({prev_design.get('estimators')} -> {curr_design.get('estimators')})")
    # Scalers
    if set(prev_design.get("scalers", [])) != set(curr_design.get("scalers", [])):
        diffs.append(f"scalers changed ({prev_design.get('scalers')} -> {curr_design.get('scalers')})")
    # Pipeline order
    if prev_design.get("pipeline_order", []) != curr_design.get("pipeline_order", []):
        diffs.append(
            f"pipeline order changed ({prev_design.get('pipeline_order')} -> {curr_design.get('pipeline_order')})"
        )
    # Projection dims
    if set(prev_design.get("projection_dims", [])) != set(curr_design.get("projection_dims", [])):
        diffs.append(
            f"projection dims changed ({prev_design.get('projection_dims')} -> {curr_design.get('projection_dims')})"
        )
    # Kernel
    if prev_design.get("kernel") != curr_design.get("kernel"):
        diffs.append(f"kernel changed ({prev_design.get('kernel')} -> {curr_design.get('kernel')})")
    # Max depth
    if prev_design.get("max_depth") != curr_design.get("max_depth"):
        diffs.append(f"max_depth changed ({prev_design.get('max_depth')} -> {curr_design.get('max_depth')})")
    if prev_design.get("hyperparameters", {}) != curr_design.get("hyperparameters", {}):
        diffs.append("hyperparameters changed")
    if prev_design.get("step_hyperparameters", {}) != curr_design.get("step_hyperparameters", {}):
        diffs.append("step hyperparameters changed")
    if any(d.get("unobservable_hyperparameters") and not d.get("pipeline_steps") for d in (prev_design, curr_design)):
        return "unknown", "Hyperparameters are outside static verification scope"
    # Subsampling
    if bool(prev_design.get("has_subsampling")) != bool(curr_design.get("has_subsampling")):
        diffs.append(
            f"subsampling changed ({prev_design.get('has_subsampling')} -> {curr_design.get('has_subsampling')})"
        )
    elif prev_design.get("subsample_size") != curr_design.get("subsample_size"):
        diffs.append(
            f"subsample size changed ({prev_design.get('subsample_size')} -> {curr_design.get('subsample_size')})"
        )
    # Supervision
    if bool(prev_design.get("supervised_projection")) != bool(curr_design.get("supervised_projection")):
        diffs.append(
            f"supervision changed ({prev_design.get('supervised_projection')} -> {curr_design.get('supervised_projection')})"
        )

    if diffs:
        return "design_revision", "; ".join(diffs)
    return "implementation_repair", None


def check_intended_vs_executed(intended_method: str | None, design_fp: dict[str, Any]) -> tuple[bool, str | None]:
    """Check if executed transformers match the intended method description."""
    if not intended_method:
        return True, None
    planned = parse_planned_design({"method_description": intended_method})
    status, diffs = match_planned_vs_observed(planned, design_fp)
    if status == "diverged":
        return False, "; ".join(diffs)
    if status == "unknown":
        return True, None
    return True, None
