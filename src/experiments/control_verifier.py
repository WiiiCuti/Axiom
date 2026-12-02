"""Control verifier for controlled ablations and empirical comparisons.

Determines whether an experiment run meets the strict conditions for a verified
controlled ablation vs unverified exploratory comparison vs violated conditions.
"""

from __future__ import annotations

import ast
import hashlib
import re
from typing import Any, Literal

from pydantic import BaseModel, Field

ControlVerificationStatus = Literal["unverified", "verified", "violated"]


class ControlVerificationResult(BaseModel):
    status: ControlVerificationStatus = "unverified"
    reason: str = "No control verification performed."
    control_reference: str | None = None
    control_job_id: str | None = None
    control_code_hash: str | None = None
    manipulated_factor: str | None = None
    controlled_factors: list[str] = Field(default_factory=list)


def _lossless_feat_repr(feat: Any) -> str:
    """Exact IEEE 754 hexadecimal float representation without precision loss or truncation."""
    try:
        return float(feat).hex()
    except Exception:
        return str(feat)


def compute_split_fingerprint(samples: Any) -> str:
    """Deterministic, lossless hash of split content across samples."""
    if not samples:
        return "empty"
    hasher = hashlib.sha256()
    for s in samples:
        if isinstance(s, dict):
            sid = str(s.get("sample_id", ""))
            feats = (
                tuple(_lossless_feat_repr(x) for x in s.get("features", []))
                if isinstance(s.get("features"), list)
                else ()
            )
            lbl = int(s.get("label", 0)) if s.get("label") is not None else 0
            eg = str(s.get("evaluation_group") or "")
        elif hasattr(s, "sample_id"):
            sid = str(getattr(s, "sample_id", ""))
            feats = (
                tuple(_lossless_feat_repr(x) for x in getattr(s, "features", []))
                if isinstance(getattr(s, "features"), list)
                else ()
            )
            lbl = int(getattr(s, "label", 0)) if getattr(s, "label") is not None else 0
            eg = str(getattr(s, "evaluation_group", "") or "")
        else:
            sid = str(s)
            feats = ()
            lbl = 0
            eg = ""
        row_repr = f"{sid}:{lbl}:{eg}:{feats}\n"
        hasher.update(row_repr.encode("utf-8"))
    return hasher.hexdigest()


def _matches_factor(dimension: str, text: str) -> bool:
    """Check whether a natural language factor declaration semantically corresponds to an architectural dimension."""
    t = text.lower()
    keywords = {
        "scaler": [
            "scale",
            "scaler",
            "scaling",
            "standardscaler",
            "minmax",
            "robust",
            "preprocessor",
            "normalize",
            "normalization",
            "standardize",
            "z-score",
        ],
        "transformer": [
            "transform",
            "transformer",
            "projection",
            "pca",
            "isomap",
            "kernelpca",
            "kpca",
            "tsne",
            "spectral",
            "lda",
            "dimension",
            "reduction",
            "embedding",
            "prun",
            "feature",
        ],
        "estimator": [
            "estimator",
            "classifier",
            "model",
            "nearest",
            "centroid",
            "nearestcentroid",
            "forest",
            "randomforest",
            "logistic",
            "svm",
            "svc",
            "linear",
        ],
        "max_depth": ["depth", "max_depth", "tree depth", "hyperparameter"],
        "n_estimators": ["n_estimators", "n_trees", "estimators", "hyperparameter"],
        "kernel": ["kernel", "rbf", "poly", "sigmoid", "hyperparameter"],
        "subsampling": ["subsample", "resample", "sampling", "sample size"],
        "pipeline_order": ["pipeline order", "step order", "reorder"],
    }
    if dimension.startswith("param_"):
        parameter = dimension.removeprefix("param_").lower()
        return any(
            re.search(rf"(?<!\w){re.escape(p)}(?!\w)", t) is not None for p in (parameter, parameter.rsplit(".", 1)[-1])
        ) or any(kw in t for kw in keywords.get(parameter.rsplit(".", 1)[-1], []))
    return any(kw in t for kw in keywords.get(dimension, []))


def verify_control(
    *,
    spec: Any,
    planned_design: dict[str, Any] | None,
    observed_design: dict[str, Any] | None,
    control_info: dict[str, Any] | None = None,
    split_matches: bool = True,
    protocol_passed: bool | None = None,
    candidate_image_digest: str | None = None,
) -> ControlVerificationResult:
    """Evaluate whether candidate execution satisfies controlled ablation conditions.

    Strict Rules:
    1. If protocol failed or split boundaries mismatched: 'violated'
    2. If no control reference is specified: 'unverified'
    3. If control reference cannot be resolved or hash mismatches: 'unverified'
    4. Prerequisites: All mandatory metadata evidence must be present in both candidate
       and control; missing required evidence -> 'unverified'.
    5. If any evidence fields differ between candidate and control: 'violated'.
    6. If control reference protocol check failed: 'violated'.
    7. If control design is missing or 'unknown': 'unverified'.
    8. If candidate observed design is 'unknown' or diverges from planned design: 'unverified'.
    9. If 0 factors changed (candidate identical to control): 'unverified'.
    10. If >1 factors changed: 'unverified'.
    11. If the single changed factor mismatches spec.manipulated_factor: 'unverified'.
    12. If any declared controlled factor cannot be verified from AST or was altered: 'unverified'.
    13. Only when all strict conditions are satisfied: 'verified'.
    """
    control_ref = getattr(spec, "control_reference", None) or (
        spec.get("control_reference") if isinstance(spec, dict) else None
    )
    manipulated = getattr(spec, "manipulated_factor", None) or (
        spec.get("manipulated_factor") if isinstance(spec, dict) else None
    )
    controlled = getattr(spec, "controlled_factors", None) or (
        spec.get("controlled_factors", []) if isinstance(spec, dict) else []
    )

    if protocol_passed is False:
        return ControlVerificationResult(
            status="violated",
            reason="Protocol check failed or violated transductive barrier.",
            control_reference=control_ref,
            manipulated_factor=manipulated,
            controlled_factors=controlled,
        )

    if not split_matches:
        return ControlVerificationResult(
            status="violated",
            reason="Comparison split does not match the registered control split.",
            control_reference=control_ref,
            manipulated_factor=manipulated,
            controlled_factors=controlled,
        )

    if not control_ref:
        return ControlVerificationResult(
            status="unverified",
            reason="No control reference registered.",
            control_reference=None,
            manipulated_factor=manipulated,
            controlled_factors=controlled,
        )

    if not control_info:
        return ControlVerificationResult(
            status="unverified",
            reason=f"Registered control reference '{control_ref}' could not be resolved or was not executed.",
            control_reference=control_ref,
            manipulated_factor=manipulated,
            controlled_factors=controlled,
        )

    if not control_info.get("job_id") or not control_info.get("code_hash"):
        return ControlVerificationResult(
            status="unverified",
            reason=f"Control reference '{control_ref}' lacks execution verification (job_id or code_hash missing).",
            control_reference=control_ref,
            control_job_id=control_info.get("job_id"),
            control_code_hash=control_info.get("code_hash"),
            manipulated_factor=manipulated,
            controlled_factors=controlled,
        )

    # --------------------------------------------------------------------------
    # 1. Prerequisite Gate: Extract and verify mandatory metadata evidence
    # --------------------------------------------------------------------------
    ctrl_protocol = control_info.get("protocol_status")
    ctrl_ds_name = control_info.get("dataset_name")
    ctrl_ds_version = control_info.get("dataset_version")
    ctrl_val_count = control_info.get("validation_count")
    ctrl_train_fp = control_info.get("train_fingerprint") or (
        compute_split_fingerprint(control_info.get("train")) if control_info.get("train") is not None else None
    )
    ctrl_val_fp = control_info.get("validation_fingerprint") or (
        compute_split_fingerprint(control_info.get("validation"))
        if control_info.get("validation") is not None
        else None
    )
    ctrl_runtime = control_info.get("runtime_profile")
    ctrl_seeds = control_info.get("seeds")
    ctrl_image = control_info.get("image_digest") or control_info.get("image_id")

    cand_ds = (
        getattr(spec, "dataset", None)
        if hasattr(spec, "dataset")
        else (spec.get("dataset") if isinstance(spec, dict) else None)
    )
    cand_ds_name = (
        getattr(cand_ds, "name", None)
        if hasattr(cand_ds, "name")
        else (cand_ds.get("name") if isinstance(cand_ds, dict) else None)
    )
    cand_ds_version = (
        getattr(cand_ds, "version", None)
        if hasattr(cand_ds, "version")
        else (cand_ds.get("version") if isinstance(cand_ds, dict) else None)
    )
    cand_train = (
        getattr(cand_ds, "train", None)
        if hasattr(cand_ds, "train")
        else (cand_ds.get("train") if isinstance(cand_ds, dict) else None)
    )
    cand_val = (
        getattr(cand_ds, "validation", None)
        if hasattr(cand_ds, "validation")
        else (cand_ds.get("validation") if isinstance(cand_ds, dict) else None)
    )
    cand_val_count = len(cand_val) if cand_val is not None else None
    cand_train_fp = (
        getattr(spec, "train_fingerprint", None)
        or (spec.get("train_fingerprint") if isinstance(spec, dict) else None)
        or (compute_split_fingerprint(cand_train) if cand_train is not None else None)
    )
    cand_val_fp = (
        getattr(spec, "validation_fingerprint", None)
        or (spec.get("validation_fingerprint") if isinstance(spec, dict) else None)
        or (compute_split_fingerprint(cand_val) if cand_val is not None else None)
    )
    cand_runtime = getattr(spec, "runtime_profile", None) or (
        spec.get("runtime_profile") if isinstance(spec, dict) else None
    )
    cand_seeds = getattr(spec, "seeds", None) or (spec.get("seeds") if isinstance(spec, dict) else None)
    cand_image = (
        candidate_image_digest
        or getattr(spec, "image_digest", None)
        or getattr(spec, "image_id", None)
        or (spec.get("image_digest") or spec.get("image_id") if isinstance(spec, dict) else None)
    )

    if ctrl_protocol == "violated":
        return ControlVerificationResult(
            status="violated",
            reason="Control reference execution violated protocol; comparison is invalid.",
            control_reference=control_ref,
            control_job_id=control_info.get("job_id"),
            control_code_hash=control_info.get("code_hash"),
            manipulated_factor=manipulated,
            controlled_factors=controlled,
        )

    if ctrl_protocol is not None and ctrl_protocol != "passed":
        return ControlVerificationResult(
            status="unverified",
            reason=f"Control reference protocol status is '{ctrl_protocol}', expected 'passed'.",
            control_reference=control_ref,
            control_job_id=control_info.get("job_id"),
            control_code_hash=control_info.get("code_hash"),
            manipulated_factor=manipulated,
            controlled_factors=controlled,
        )

    # --------------------------------------------------------------------------
    # 2. Prerequisite Gate: Extract and verify mandatory metadata evidence
    # (Missing required evidence -> unverified)
    # --------------------------------------------------------------------------
    required_ctrl_evidence = [
        ("protocol_status", ctrl_protocol, "Protocol status"),
        ("dataset_name", ctrl_ds_name, "Dataset name"),
        ("dataset_version", ctrl_ds_version, "Dataset version"),
        ("validation_count", ctrl_val_count, "Validation split count"),
        ("train_fingerprint", ctrl_train_fp, "Train split fingerprint"),
        ("validation_fingerprint", ctrl_val_fp, "Validation split fingerprint"),
        ("runtime_profile", ctrl_runtime, "Runtime profile"),
        ("seeds", ctrl_seeds, "Random seeds"),
        ("image_digest", ctrl_image, "Execution image digest"),
    ]
    for key, val, desc in required_ctrl_evidence:
        if val is None or (isinstance(val, (list, str)) and len(val) == 0):
            return ControlVerificationResult(
                status="unverified",
                reason=f"Missing required control evidence: {desc} ({key}) must be provided to certify a controlled ablation.",
                control_reference=control_ref,
                control_job_id=control_info.get("job_id"),
                control_code_hash=control_info.get("code_hash"),
                manipulated_factor=manipulated,
                controlled_factors=controlled,
            )

    required_cand_evidence = [
        ("protocol_status", protocol_passed, "Candidate passed protocol check"),
        ("dataset_name", cand_ds_name, "Candidate dataset name"),
        ("dataset_version", cand_ds_version, "Candidate dataset version"),
        ("validation_count", cand_val_count, "Candidate validation count"),
        ("train_fingerprint", cand_train_fp, "Candidate train fingerprint"),
        ("validation_fingerprint", cand_val_fp, "Candidate validation fingerprint"),
        ("runtime_profile", cand_runtime, "Candidate runtime profile"),
        ("seeds", cand_seeds, "Candidate random seeds"),
        ("image_digest", cand_image, "Candidate execution image digest"),
    ]
    for key, val, desc in required_cand_evidence:
        if val is None or (isinstance(val, (list, str)) and len(val) == 0):
            return ControlVerificationResult(
                status="unverified",
                reason=f"Missing required candidate evidence: {desc} ({key}) must be provided to certify a controlled ablation.",
                control_reference=control_ref,
                control_job_id=control_info.get("job_id"),
                control_code_hash=control_info.get("code_hash"),
                manipulated_factor=manipulated,
                controlled_factors=controlled,
            )

    if not planned_design or not observed_design:
        return ControlVerificationResult(
            status="unverified",
            reason="Design specifications missing or incomplete.",
            control_reference=control_ref,
            control_job_id=control_info.get("job_id"),
            control_code_hash=control_info.get("code_hash"),
            manipulated_factor=manipulated,
            controlled_factors=controlled,
        )

    # Check alignment between planned and observed candidate design
    if observed_design.get("design_status") == "diverged" or observed_design.get("divergence_reasons"):
        reasons = observed_design.get("divergence_reasons", [])
        return ControlVerificationResult(
            status="unverified",
            reason=f"Executed mechanism diverged from planned design: {'; '.join(reasons)}",
            control_reference=control_ref,
            control_job_id=control_info.get("job_id"),
            control_code_hash=control_info.get("code_hash"),
            manipulated_factor=manipulated,
            controlled_factors=controlled,
        )

    if observed_design.get("design_status") != "known":
        return ControlVerificationResult(
            status="unverified",
            reason="Code structure is beyond static AST verification scope (unknown design).",
            control_reference=control_ref,
            control_job_id=control_info.get("job_id"),
            control_code_hash=control_info.get("code_hash"),
            manipulated_factor=manipulated,
            controlled_factors=controlled,
        )

    # Check control design validity
    ctrl_design = control_info.get("observed_design")
    if not ctrl_design or not isinstance(ctrl_design, dict) or ctrl_design.get("design_status") != "known":
        return ControlVerificationResult(
            status="unverified",
            reason="Control design is missing or unknown; cannot verify factor changes against control.",
            control_reference=control_ref,
            control_job_id=control_info.get("job_id"),
            control_code_hash=control_info.get("code_hash"),
            manipulated_factor=manipulated,
            controlled_factors=controlled,
        )

    if cand_ds_name and ctrl_ds_name and cand_ds_name != ctrl_ds_name:
        return ControlVerificationResult(
            status="violated",
            reason=f"Dataset mismatch: candidate uses '{cand_ds_name}' while control uses '{ctrl_ds_name}'.",
            control_reference=control_ref,
            control_job_id=control_info.get("job_id"),
            control_code_hash=control_info.get("code_hash"),
            manipulated_factor=manipulated,
            controlled_factors=controlled,
        )

    if cand_ds_version and ctrl_ds_version and cand_ds_version != ctrl_ds_version:
        return ControlVerificationResult(
            status="violated",
            reason=f"Dataset version mismatch: candidate '{cand_ds_version}' vs control '{ctrl_ds_version}'.",
            control_reference=control_ref,
            control_job_id=control_info.get("job_id"),
            control_code_hash=control_info.get("code_hash"),
            manipulated_factor=manipulated,
            controlled_factors=controlled,
        )

    if cand_val_count is not None and ctrl_val_count is not None and cand_val_count != ctrl_val_count:
        return ControlVerificationResult(
            status="violated",
            reason=f"Validation split size mismatch: candidate has {cand_val_count} samples while control has {ctrl_val_count} samples.",
            control_reference=control_ref,
            control_job_id=control_info.get("job_id"),
            control_code_hash=control_info.get("code_hash"),
            manipulated_factor=manipulated,
            controlled_factors=controlled,
        )

    if cand_train_fp and ctrl_train_fp and cand_train_fp != ctrl_train_fp:
        return ControlVerificationResult(
            status="violated",
            reason="Train split content mismatch between candidate and control.",
            control_reference=control_ref,
            control_job_id=control_info.get("job_id"),
            control_code_hash=control_info.get("code_hash"),
            manipulated_factor=manipulated,
            controlled_factors=controlled,
        )

    if cand_val_fp and ctrl_val_fp and cand_val_fp != ctrl_val_fp:
        return ControlVerificationResult(
            status="violated",
            reason="Validation split content mismatch between candidate and control.",
            control_reference=control_ref,
            control_job_id=control_info.get("job_id"),
            control_code_hash=control_info.get("code_hash"),
            manipulated_factor=manipulated,
            controlled_factors=controlled,
        )

    if cand_runtime and ctrl_runtime and cand_runtime != ctrl_runtime:
        return ControlVerificationResult(
            status="violated",
            reason=f"Runtime profile mismatch: candidate '{cand_runtime}' vs control '{ctrl_runtime}'.",
            control_reference=control_ref,
            control_job_id=control_info.get("job_id"),
            control_code_hash=control_info.get("code_hash"),
            manipulated_factor=manipulated,
            controlled_factors=controlled,
        )

    if cand_seeds is not None and ctrl_seeds is not None and cand_seeds != ctrl_seeds:
        return ControlVerificationResult(
            status="violated",
            reason=f"Seeds mismatch: candidate {cand_seeds} vs control {ctrl_seeds}.",
            control_reference=control_ref,
            control_job_id=control_info.get("job_id"),
            control_code_hash=control_info.get("code_hash"),
            manipulated_factor=manipulated,
            controlled_factors=controlled,
        )

    if cand_image and ctrl_image and cand_image != ctrl_image:
        return ControlVerificationResult(
            status="violated",
            reason=f"Execution environment image digest mismatch: candidate '{cand_image}' vs control '{ctrl_image}'.",
            control_reference=control_ref,
            control_job_id=control_info.get("job_id"),
            control_code_hash=control_info.get("code_hash"),
            manipulated_factor=manipulated,
            controlled_factors=controlled,
        )

    # --------------------------------------------------------------------------
    # 4. Planned Design Alignment
    # --------------------------------------------------------------------------
    from src.experiments.design_analysis import match_planned_vs_observed

    match_status, diffs = match_planned_vs_observed(planned_design, observed_design)
    if match_status == "diverged":
        return ControlVerificationResult(
            status="unverified",
            reason=f"Executed mechanism diverged from planned design: {'; '.join(diffs)}",
            control_reference=control_ref,
            control_job_id=control_info.get("job_id"),
            control_code_hash=control_info.get("code_hash"),
            manipulated_factor=manipulated,
            controlled_factors=controlled,
        )
    elif match_status == "unknown":
        return ControlVerificationResult(
            status="unverified",
            reason=f"Code structure is beyond static AST verification scope (unknown design): {'; '.join(diffs)}",
            control_reference=control_ref,
            control_job_id=control_info.get("job_id"),
            control_code_hash=control_info.get("code_hash"),
            manipulated_factor=manipulated,
            controlled_factors=controlled,
        )
    # Check single manipulated factor declaration
    if not manipulated:
        return ControlVerificationResult(
            status="unverified",
            reason="No single manipulated factor declared for ablation comparison.",
            control_reference=control_ref,
            control_job_id=control_info.get("job_id"),
            control_code_hash=control_info.get("code_hash"),
            manipulated_factor=None,
            controlled_factors=controlled,
        )

    # --------------------------------------------------------------------------
    # 5. Factor and Hyperparameter Differences Tracking
    # --------------------------------------------------------------------------
    changed_factors: dict[str, str] = {}
    ctrl_steps = ctrl_design.get("pipeline_steps") or []
    obs_steps = observed_design.get("pipeline_steps") or []
    if ctrl_steps and obs_steps:
        before = [s["component"] for s in ctrl_steps]
        after = [s["component"] for s in obs_steps]
        left_ids = [s["parameter_prefix"] for s in ctrl_steps]
        right_ids = [s["parameter_prefix"] for s in obs_steps]
        shared = set(left_ids) & set(right_ids)
        if [s for s in left_ids if s in shared] != [s for s in right_ids if s in shared]:
            changed_factors["pipeline_order"] = f"pipeline order changed ({before} -> {after})"
        for kind in ("scaler", "transformer", "estimator"):
            left = [s["component"] for s in ctrl_steps if s["kind"] == kind]
            right = [s["component"] for s in obs_steps if s["kind"] == kind]
            if sorted(left) != sorted(right):
                changed_factors[kind] = f"{kind} steps changed ({left} -> {right})"
    if set(ctrl_design.get("scalers") or []) != set(observed_design.get("scalers") or []):
        changed_factors["scaler"] = (
            f"scalers changed ({ctrl_design.get('scalers', [])} -> {observed_design.get('scalers', [])})"
        )
    if (
        set(ctrl_design.get("transformers") or []) != set(observed_design.get("transformers") or [])
        or ((ctrl_design.get("projection_dims") or []) != (observed_design.get("projection_dims") or []))
        or (
            bool(ctrl_design.get("supervised_projection", False))
            != bool(observed_design.get("supervised_projection", False))
        )
    ):
        changed_factors["transformer"] = (
            f"transformers/projections changed ({ctrl_design.get('transformers', [])} -> {observed_design.get('transformers', [])})"
        )
    if set(ctrl_design.get("estimators") or []) != set(observed_design.get("estimators") or []):
        changed_factors["estimator"] = (
            f"estimators changed ({ctrl_design.get('estimators', [])} -> {observed_design.get('estimators', [])})"
        )

    # Hyperparameter differences: max_depth, n_estimators, kernel, etc.
    ctrl_params = dict(ctrl_design.get("step_hyperparameters" if ctrl_steps else "hyperparameters") or {})
    obs_params = dict(observed_design.get("step_hyperparameters" if obs_steps else "hyperparameters") or {})

    # Top-level fallback for extracted hyperparameters
    if not ctrl_steps and ctrl_design.get("max_depth") is not None:
        ctrl_params.setdefault("max_depth", ctrl_design["max_depth"])
    if not obs_steps and observed_design.get("max_depth") is not None:
        obs_params.setdefault("max_depth", observed_design["max_depth"])

    if not ctrl_steps and ctrl_design.get("n_estimators") is not None:
        ctrl_params.setdefault("n_estimators", ctrl_design["n_estimators"])
    if not obs_steps and observed_design.get("n_estimators") is not None:
        obs_params.setdefault("n_estimators", observed_design["n_estimators"])

    if not ctrl_steps and ctrl_design.get("kernel") is not None:
        ctrl_params.setdefault("kernel", ctrl_design["kernel"])
    if not obs_steps and observed_design.get("kernel") is not None:
        obs_params.setdefault("kernel", observed_design["kernel"])
    # Include additions/removals; parameters of a new component belong to that change.
    all_param_keys = set(ctrl_params.keys()) | set(obs_params.keys())
    missing = object()
    for k in sorted(all_param_keys):
        c_v = ctrl_params.get(k, missing)
        o_v = obs_params.get(k, missing)
        if c_v != o_v:
            factor = k if k in {"max_depth", "n_estimators", "kernel"} else f"param_{k}"
            if ctrl_steps and obs_steps:
                prefix = k.rsplit(".", 1)[0]
                left_steps = {s["parameter_prefix"]: s for s in ctrl_steps}
                right_steps = {s["parameter_prefix"]: s for s in obs_steps}
                if prefix in (left_steps.keys() ^ right_steps.keys()):
                    factor = (left_steps.get(prefix) or right_steps[prefix])["kind"]
            for field, dimension in [
                ("scalers", "scaler"),
                ("transformers", "transformer"),
                ("estimators", "estimator"),
            ]:
                ctrl_components = set(ctrl_design.get(field) or [])
                obs_components = set(observed_design.get(field) or [])
                sources = set(
                    ctrl_design.get(
                        "step_hyperparameter_components" if ctrl_steps else "hyperparameter_components", {}
                    ).get(k, [])
                ) | set(
                    observed_design.get(
                        "step_hyperparameter_components" if obs_steps else "hyperparameter_components", {}
                    ).get(k, [])
                )
                if sources and sources <= (ctrl_components ^ obs_components):
                    factor = dimension
            if k.rsplit(".", 1)[-1] == "n_components" and "transformer" in changed_factors:
                factor = "transformer"
            before = "<omitted>" if c_v is missing else repr(c_v)
            after = "<omitted>" if o_v is missing else repr(o_v)
            detail = f"hyperparameter '{k}' changed ({before} -> {after})"
            changed_factors[factor] = "; ".join(filter(None, [changed_factors.get(factor), detail]))

    ctrl_sub = bool(ctrl_design.get("has_subsampling", False))
    obs_sub = bool(observed_design.get("has_subsampling", False))
    if ctrl_sub != obs_sub or (ctrl_sub and ctrl_design.get("subsample_size") != observed_design.get("subsample_size")):
        changed_factors["subsampling"] = f"subsampling changed ({ctrl_sub} -> {obs_sub})"

    # --------------------------------------------------------------------------
    # 5. Controlled Factors Verification (Must be observable and invariant)
    # --------------------------------------------------------------------------
    for ctrl_item in controlled:
        ctrl_str = str(ctrl_item).strip()
        component_names = set().union(
            *(
                set(design.get(field) or [])
                for design in (ctrl_design, observed_design)
                for field in ("scalers", "transformers", "estimators")
            )
        )
        if (
            "=" in ctrl_str
            or ctrl_str in obs_params
            or re.fullmatch(r"\w+\[\d+\]\.\w+", ctrl_str)
            or (ctrl_str.isidentifier() and ctrl_str not in component_names)
        ):
            p_name, separator, expected_val_str = ctrl_str.partition("=")
            p_name = p_name.strip()
            expected_val_str = expected_val_str.strip()

            # Bare names are aliases only when exactly one component owns them.
            if "." not in p_name and (ctrl_steps or obs_steps):
                matches = {key for key in set(ctrl_params) | set(obs_params) if key.rsplit(".", 1)[-1] == p_name}
                if len(matches) == 1:
                    p_name = next(iter(matches))

            cand_val = obs_params.get(p_name)
            ctrl_val = ctrl_params.get(p_name)

            if p_name not in obs_params or p_name in observed_design.get("unobservable_hyperparameters", []):
                return ControlVerificationResult(
                    status="unverified",
                    reason=f"Controlled factor '{ctrl_str}' cannot be verified: parameter '{p_name}' is not observable from candidate AST.",
                    control_reference=control_ref,
                    control_job_id=control_info.get("job_id"),
                    control_code_hash=control_info.get("code_hash"),
                    manipulated_factor=manipulated,
                    controlled_factors=controlled,
                )
            if p_name not in ctrl_params or p_name in ctrl_design.get("unobservable_hyperparameters", []):
                return ControlVerificationResult(
                    status="unverified",
                    reason=f"Controlled factor '{ctrl_str}' cannot be verified: parameter '{p_name}' is not observable from control AST.",
                    control_reference=control_ref,
                    control_job_id=control_info.get("job_id"),
                    control_code_hash=control_info.get("code_hash"),
                    manipulated_factor=manipulated,
                    controlled_factors=controlled,
                )

            if cand_val != ctrl_val:
                return ControlVerificationResult(
                    status="unverified",
                    reason=f"Controlled factor '{ctrl_str}' altered: parameter '{p_name}' had {ctrl_val} in control, candidate has {cand_val}.",
                    control_reference=control_ref,
                    control_job_id=control_info.get("job_id"),
                    control_code_hash=control_info.get("code_hash"),
                    manipulated_factor=manipulated,
                    controlled_factors=controlled,
                )

            if separator:
                try:
                    expected_val = ast.literal_eval(expected_val_str)
                except (ValueError, SyntaxError):
                    expected_val = expected_val_str
                if cand_val != expected_val:
                    return ControlVerificationResult(
                        status="unverified",
                        reason=f"Controlled parameter '{p_name}' mismatch: expected {expected_val_str} but candidate executed {cand_val}.",
                        control_reference=control_ref,
                        control_job_id=control_info.get("job_id"),
                        control_code_hash=control_info.get("code_hash"),
                        manipulated_factor=manipulated,
                        controlled_factors=controlled,
                    )
        else:
            for factor_key, factor_desc in changed_factors.items():
                if _matches_factor(factor_key, ctrl_str):
                    return ControlVerificationResult(
                        status="unverified",
                        reason=f"Controlled factor altered: '{ctrl_str}' was declared constant but observed change was in {factor_key} ({factor_desc}).",
                        control_reference=control_ref,
                        control_job_id=control_info.get("job_id"),
                        control_code_hash=control_info.get("code_hash"),
                        manipulated_factor=manipulated,
                        controlled_factors=controlled,
                    )

    unobservable = sorted(
        set([] if ctrl_steps else ctrl_design.get("unobservable_hyperparameters", []))
        | set([] if obs_steps else observed_design.get("unobservable_hyperparameters", []))
    )
    if unobservable:
        return ControlVerificationResult(
            status="unverified",
            reason=f"Hyperparameters could not be verified from AST: {', '.join(unobservable)}.",
            control_reference=control_ref,
            control_job_id=control_info.get("job_id"),
            control_code_hash=control_info.get("code_hash"),
            manipulated_factor=manipulated,
            controlled_factors=controlled,
        )

    # --------------------------------------------------------------------------
    # 6. Factor Diff Analysis (Single manipulated factor required)
    # --------------------------------------------------------------------------
    # Zero factor changes: structurally identical
    if len(changed_factors) == 0:
        return ControlVerificationResult(
            status="unverified",
            reason="Candidate is structurally identical to control; no factor was manipulated.",
            control_reference=control_ref,
            control_job_id=control_info.get("job_id"),
            control_code_hash=control_info.get("code_hash"),
            manipulated_factor=manipulated,
            controlled_factors=controlled,
        )

    # Multiple factor changes
    if len(changed_factors) > 1:
        details = "; ".join(changed_factors.values())
        return ControlVerificationResult(
            status="unverified",
            reason=f"Multiple factors manipulated ({len(changed_factors)} changes detected: {details}); not a single-factor ablation.",
            control_reference=control_ref,
            control_job_id=control_info.get("job_id"),
            control_code_hash=control_info.get("code_hash"),
            manipulated_factor=manipulated,
            controlled_factors=controlled,
        )

    single_factor, single_desc = next(iter(changed_factors.items()))
    if not _matches_factor(single_factor, manipulated):
        return ControlVerificationResult(
            status="unverified",
            reason=f"Manipulated factor mismatch: declared '{manipulated}' but observed change was in {single_factor} ({single_desc}).",
            control_reference=control_ref,
            control_job_id=control_info.get("job_id"),
            control_code_hash=control_info.get("code_hash"),
            manipulated_factor=manipulated,
            controlled_factors=controlled,
        )

    # All criteria met: verified controlled ablation!
    return ControlVerificationResult(
        status="verified",
        reason="Controlled ablation conditions verified: single manipulated factor, matching split and protocol.",
        control_reference=control_ref,
        control_job_id=control_info.get("job_id"),
        control_code_hash=control_info.get("code_hash"),
        manipulated_factor=manipulated,
        controlled_factors=controlled,
    )
