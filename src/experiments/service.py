"""Bounded generate → execute → evaluate → refine loop with durable checkpoints."""

from __future__ import annotations

import ast
import asyncio
import copy
import hashlib
import logging
from time import monotonic
from typing import Any

from src.experiments.baselines import baseline_code
from src.experiments.codegen import CodeGenerator
from src.experiments.control_verifier import compute_split_fingerprint, verify_control
from src.experiments.cv import CV_FOLD_SEED, CV_VERSION, run_cv
from src.experiments.decision import decide
from src.experiments.design_analysis import (
    classify_repair,
    extract_design_fingerprint,
    match_planned_vs_observed,
    parse_planned_design,
)
from src.experiments.evaluation import (
    ProtocolInconclusiveError,
    ProtocolViolationError,
    baseline_predictions,
    check_source_only_ast,
    classification_diagnostics,
    summarize,
    summarize_diagnostics,
)
from src.experiments.preflight import check_preflight_compatibility
from src.experiments.repository import ExperimentRepository
from src.experiments.runner import DockerRunner
from src.experiments.schemas import ExperimentRequest
from src.services.observability import log_trace

logger = logging.getLogger(__name__)


def compute_ast_fingerprint(code: str) -> str:
    try:
        tree = ast.parse(code)
        dumped = ast.dump(tree, include_attributes=False)
        return hashlib.sha256(dumped.encode()).hexdigest()
    except Exception:
        return hashlib.sha256(code.strip().encode()).hexdigest()


VERIFIER_VERSION = "2.2.0"


def _has_complete_seed_evidence(
    executions: list[dict[str, Any]] | None,
    required_seeds: list[int] | None,
) -> bool:
    if not executions or not required_seeds:
        return False
    passed_seeds = {
        ex.get("seed") for ex in executions if ex.get("protocol_status") == "passed" and ex.get("seed") is not None
    }
    return set(required_seeds).issubset(passed_seeds)


def _validate_execution_context(
    ctx: dict[str, Any] | None,
    *,
    expected_image: str | None = None,
    expected_code_hash: str | None = None,
    expected_train_fp: str | None = None,
    expected_val_fp: str | None = None,
    expected_seeds: list[int] | None = None,
    expected_runtime: str | None = None,
    require_all_fields: bool = True,
) -> tuple[bool, str | None]:
    """Validate that execution_context is complete and matches expected environment/dataset/code."""
    if not ctx or not isinstance(ctx, dict):
        return False, "Missing execution context"

    if ctx.get("verifier_version") != VERIFIER_VERSION:
        return False, f"Verifier version mismatch: {ctx.get('verifier_version')} != {VERIFIER_VERSION}"

    if require_all_fields:
        required_keys = [
            "train_fingerprint",
            "validation_fingerprint",
            "validation_count",
            "seeds",
            "code_hash",
            "verifier_version",
        ]
        missing = [k for k in required_keys if ctx.get(k) is None]
        if not ctx.get("image_id") and not ctx.get("image_digest"):
            missing.append("image_id")
        if missing:
            return False, f"Execution context missing mandatory fields: {', '.join(missing)}"

    ctx_image = ctx.get("image_digest") or ctx.get("image_id")
    if expected_image is not None and ctx_image != expected_image:
        return False, f"Image digest mismatch: {ctx_image} != {expected_image}"

    if expected_code_hash is not None and ctx.get("code_hash") != expected_code_hash:
        return False, f"Code hash mismatch: {ctx.get('code_hash')} != {expected_code_hash}"

    if expected_train_fp is not None and ctx.get("train_fingerprint") != expected_train_fp:
        return False, f"Train fingerprint mismatch: {ctx.get('train_fingerprint')} != {expected_train_fp}"

    if expected_val_fp is not None and ctx.get("validation_fingerprint") != expected_val_fp:
        return False, f"Validation fingerprint mismatch: {ctx.get('validation_fingerprint')} != {expected_val_fp}"

    if expected_seeds is not None:
        if list(ctx.get("seeds") or []) != list(expected_seeds):
            return False, f"Seeds mismatch: {ctx.get('seeds')} != {expected_seeds}"

    if expected_runtime is not None and ctx.get("runtime_profile") != expected_runtime:
        return False, f"Runtime profile mismatch: {ctx.get('runtime_profile')} != {expected_runtime}"

    return True, None


def _create_execution_context(
    spec: Any,
    image_id: str | None,
    code_hash: str | None = None,
) -> dict[str, Any]:
    cand_ds = (
        getattr(spec, "dataset", None)
        if hasattr(spec, "dataset")
        else (spec.get("dataset") if isinstance(spec, dict) else None)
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
    cand_ds_ver = (
        getattr(cand_ds, "version", None)
        if hasattr(cand_ds, "version")
        else (cand_ds.get("version") if isinstance(cand_ds, dict) else None)
    )
    cand_ds_name = (
        getattr(cand_ds, "name", None)
        if hasattr(cand_ds, "name")
        else (cand_ds.get("name") if isinstance(cand_ds, dict) else None)
    )
    seeds = (
        list(getattr(spec, "seeds", []))
        if hasattr(spec, "seeds")
        else list(spec.get("seeds", []))
        if isinstance(spec, dict)
        else []
    )
    runtime = (
        getattr(spec, "runtime_profile", None)
        if hasattr(spec, "runtime_profile")
        else (spec.get("runtime_profile") if isinstance(spec, dict) else None)
    )

    return {
        "verifier_version": VERIFIER_VERSION,
        "image_id": image_id,
        "image_digest": image_id,
        "runtime_profile": runtime,
        "dataset_name": cand_ds_name,
        "dataset_version": cand_ds_ver,
        "train_fingerprint": compute_split_fingerprint(cand_train) if cand_train is not None else None,
        "validation_fingerprint": compute_split_fingerprint(cand_val) if cand_val is not None else None,
        "validation_count": len(cand_val) if cand_val is not None else 0,
        "seeds": seeds,
        "code_hash": code_hash,
    }


def _extract_train_metadata(spec: Any) -> dict[str, Any] | None:
    cand_ds = (
        getattr(spec, "dataset", None)
        if hasattr(spec, "dataset")
        else (spec.get("dataset") if isinstance(spec, dict) else None)
    )
    if not cand_ds:
        return None
    cand_train = (
        getattr(cand_ds, "train", None)
        if hasattr(cand_ds, "train")
        else (cand_ds.get("train") if isinstance(cand_ds, dict) else None)
    )
    if cand_train and len(cand_train) > 0:
        first_row = cand_train[0]
        features = (
            getattr(first_row, "features", None)
            if hasattr(first_row, "features")
            else (first_row.get("features") if isinstance(first_row, dict) else None)
        )
        if features is not None:
            return {"input_dim": len(features)}
    return None


def _is_round_compatible_with_context(
    r: dict[str, Any],
    spec: Any,
    state: dict[str, Any],
) -> tuple[bool, str | None]:
    if not r or r.get("status") != "valid":
        return False, "Round status is not valid"
    if not r.get("metrics") or not isinstance(r.get("metrics"), dict) or "mean" not in r.get("metrics", {}):
        return False, "Round missing valid metrics"

    # Preflight compatibility gate: Re-verify code against current preflight verifier.
    # A round whose code is statically invalid under current rules must never be considered
    # compatible or selected as best round (including upon resuming from snapshots).
    if r.get("code"):
        train_meta = _extract_train_metadata(spec)
        current_pf = check_preflight_compatibility(r["code"], train_metadata=train_meta)
        if "reverified_preflight" not in state:
            state["reverified_preflight"] = {}
        round_key = str(r.get("round", "unknown"))
        state["reverified_preflight"][round_key] = current_pf

        if current_pf.get("status") == "invalid":
            return False, f"Preflight API compatibility failed under current verifier: {current_pf.get('summary')}"
    elif r.get("preflight_status") == "invalid":
        return False, "Round preflight status is invalid"

    # Context snapshot validation (container image digest, random seed evidence, execution context)
    # without containerized execution contexts or probe verifiers, maintaining backward compatibility.
    if not getattr(spec, "is_split_runner", False):
        return True, None

    cand_ds = (
        getattr(spec, "dataset", None)
        if hasattr(spec, "dataset")
        else (spec.get("dataset") if isinstance(spec, dict) else None)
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
    curr_train_fp = compute_split_fingerprint(cand_train) if cand_train is not None else None
    curr_val_fp = compute_split_fingerprint(cand_val) if cand_val is not None else None
    required_seeds = list(getattr(spec, "seeds", []))
    curr_image = state.get("image_id")
    curr_runtime = getattr(spec, "runtime_profile", None)

    dup_of = r.get("duplicate_of")
    dup_orig = None
    if dup_of:
        dup_orig = next((prev for prev in state.get("rounds", []) if prev.get("round") == dup_of), None)
        if not dup_orig:
            return False, f"Duplicate origin round {dup_of} not found"
        orig_ok, orig_err = _is_round_compatible_with_context(dup_orig, spec, state)
        if not orig_ok:
            return False, f"Duplicate origin round {dup_of} incompatible: {orig_err}"

    r_execs = r.get("executions", [])
    if not r_execs and dup_orig:
        r_execs = dup_orig.get("executions", [])

    if not _has_complete_seed_evidence(r_execs, required_seeds):
        return False, "Incomplete seed evidence"
    if any(ex.get("protocol_status") == "violated" for ex in r_execs):
        return False, "Execution protocol violation"
    if not all(ex.get("protocol_status") == "passed" for ex in r_execs):
        return False, "Executions not all passed"
    if r.get("protocol_status") != "passed":
        return False, "Round protocol status is not passed"

    r_ctx = r.get("execution_context")
    if not r_ctx and dup_orig:
        r_ctx = dup_orig.get("execution_context")

    r_code = r.get("code") or (dup_orig.get("code") if dup_orig else "")
    if not r_code:
        return False, "Round missing code"
    r_code_h = hashlib.sha256(r_code.encode("utf-8")).hexdigest()

    ctx_valid, ctx_err = _validate_execution_context(
        r_ctx,
        expected_image=curr_image,
        expected_code_hash=r_code_h,
        expected_train_fp=curr_train_fp,
        expected_val_fp=curr_val_fp,
        expected_seeds=required_seeds,
        expected_runtime=curr_runtime,
        require_all_fields=True,
    )
    if not ctx_valid:
        return False, f"Context validation failed: {ctx_err}"

    return True, None


def _reverify_round_record(
    r: dict[str, Any],
    spec: Any,
    state: dict[str, Any],
    c_info: dict[str, Any] | None,
) -> None:
    if not getattr(spec, "is_split_runner", False):
        return
    # If the round was already marked violated, preserve its violated status and reason
    if r.get("control_verification_status") == "violated":
        r["verified_control"] = False
        return

    cand_ds = (
        getattr(spec, "dataset", None)
        if hasattr(spec, "dataset")
        else (spec.get("dataset") if isinstance(spec, dict) else None)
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
    curr_train_fp = compute_split_fingerprint(cand_train) if cand_train is not None else None
    curr_val_fp = compute_split_fingerprint(cand_val) if cand_val is not None else None
    required_seeds = list(getattr(spec, "seeds", []))
    curr_image = state.get("image_id")
    curr_runtime = getattr(spec, "runtime_profile", None)

    dup_of = r.get("duplicate_of")
    dup_orig = None
    if dup_of:
        dup_orig = next((prev for prev in state.get("rounds", []) if prev.get("round") == dup_of), None)
        if not dup_orig:
            r["control_verification_status"] = "unverified"
            r["control_verification_reason"] = f"Duplicate origin round {dup_of} not found"
            r["verified_control"] = False
            return
        if dup_orig.get("control_verification_status") == "violated":
            r["control_verification_status"] = "violated"
            r["control_verification_reason"] = (
                f"Duplicate origin round {dup_of} protocol violated: {dup_orig.get('control_verification_reason')}"
            )
            r["verified_control"] = False
            return

    r_ctx = r.get("execution_context")
    if not r_ctx and dup_orig:
        r_ctx = dup_orig.get("execution_context")

    r_code = r.get("code") or (dup_orig.get("code") if dup_orig else "")
    r_code_h = hashlib.sha256(r_code.encode("utf-8")).hexdigest() if r_code else None
    expected_img = (r_ctx.get("image_digest") or r_ctx.get("image_id")) if r_ctx else curr_image

    ctx_valid, ctx_err = _validate_execution_context(
        r_ctx,
        expected_image=expected_img,
        expected_code_hash=r_code_h,
        expected_train_fp=curr_train_fp,
        expected_val_fp=curr_val_fp,
        expected_seeds=required_seeds,
        expected_runtime=curr_runtime,
        require_all_fields=True,
    )
    if not ctx_valid:
        r["control_verification_status"] = "unverified"
        r["control_verification_reason"] = f"Snapshot context invalid: {ctx_err}"
        r["verified_control"] = False
        return

    if dup_orig:
        orig_ctx = dup_orig.get("execution_context")
        orig_code = dup_orig.get("code", "")
        orig_code_h = hashlib.sha256(orig_code.encode("utf-8")).hexdigest() if orig_code else None
        orig_valid, orig_err = _validate_execution_context(
            orig_ctx,
            expected_image=expected_img,
            expected_code_hash=orig_code_h,
            expected_train_fp=curr_train_fp,
            expected_val_fp=curr_val_fp,
            expected_seeds=required_seeds,
            expected_runtime=curr_runtime,
            require_all_fields=True,
        )
        if not orig_valid:
            r["control_verification_status"] = "unverified"
            r["control_verification_reason"] = f"Duplicate origin snapshot invalid: {orig_err}"
            r["verified_control"] = False
            return

    if not c_info or c_info.get("protocol_status") != "passed":
        r["control_verification_status"] = "unverified"
        r["control_verification_reason"] = (
            f"Control reference protocol not passed: {c_info.get('protocol_reason') if c_info else 'missing'}"
        )
        r["verified_control"] = False
        return

    r_execs = r.get("executions", [])
    if not r_execs and dup_orig:
        r_execs = dup_orig.get("executions", [])
    if not _has_complete_seed_evidence(r_execs, required_seeds):
        r["control_verification_status"] = "unverified"
        r["control_verification_reason"] = "Incomplete seed execution evidence"
        r["verified_control"] = False
        return
    if any(ex.get("protocol_status") == "violated" for ex in r_execs) or r.get("protocol_status") == "violated":
        r["control_verification_status"] = "violated"
        r["control_verification_reason"] = "Execution protocol violation detected"
        r["verified_control"] = False
        return
    if not all(ex.get("protocol_status") == "passed" for ex in r_execs) or r.get("protocol_status") != "passed":
        r["control_verification_status"] = "unverified"
        r["control_verification_reason"] = "Non-passed executions detected"
        r["verified_control"] = False
        return


class ExperimentService:
    def __init__(
        self, repository: ExperimentRepository, *, generator=None, runner=None, stdlib_image: str | None = None
    ):
        self.repository = repository
        self.generator = generator or CodeGenerator()
        self.runner = runner
        self.stdlib_image = stdlib_image

    def _resolve_control_info(
        self,
        spec: ExperimentRequest,
        state: dict[str, Any],
        job_id: str,
        project_id: str | None = None,
    ) -> dict[str, Any] | None:
        if spec.control_reference == "baseline":
            b_code = baseline_code(spec.baseline)
            b_code_hash = hashlib.sha256(b_code.encode()).hexdigest()
            b_design = extract_design_fingerprint(b_code)
            cand_ds = (
                getattr(spec, "dataset", None)
                if hasattr(spec, "dataset")
                else (spec.get("dataset") if isinstance(spec, dict) else None)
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

            b_eval = state.get("baseline_evaluation", {})
            b_execs = b_eval.get("executions", [])
            b_ctx = b_eval.get("execution_context")

            required_seeds = list(getattr(spec, "seeds", []))
            curr_image = state.get("image_id")
            curr_train_fp = compute_split_fingerprint(cand_train) if cand_train is not None else None
            curr_val_fp = compute_split_fingerprint(cand_val) if cand_val is not None else None
            curr_runtime = getattr(spec, "runtime_profile", None)

            ctx_valid, _ = _validate_execution_context(
                b_ctx,
                expected_image=curr_image,
                expected_code_hash=b_code_hash,
                expected_train_fp=curr_train_fp,
                expected_val_fp=curr_val_fp,
                expected_seeds=required_seeds,
                expected_runtime=curr_runtime,
                require_all_fields=True,
            )

            seeds_ok = _has_complete_seed_evidence(b_execs, required_seeds)
            execs_all_passed = bool(b_execs) and all(ex.get("protocol_status") == "passed" for ex in b_execs)

            if not seeds_ok or not execs_all_passed or not ctx_valid:
                if (
                    any(ex.get("protocol_status") == "violated" for ex in b_execs)
                    or b_eval.get("protocol_status") == "violated"
                ):
                    b_proto = "violated"
                else:
                    b_proto = "unverified"
            else:
                b_proto = "passed"

            ctrl_image = (b_ctx.get("image_digest") or b_ctx.get("image_id")) if b_ctx else None
            ctrl_train_fp = b_ctx.get("train_fingerprint") if b_ctx else None
            ctrl_val_fp = b_ctx.get("validation_fingerprint") if b_ctx else None
            ctrl_val_count = b_ctx.get("validation_count") if b_ctx else 0
            ctrl_seeds = list(b_ctx.get("seeds") or []) if b_ctx else []
            ctrl_runtime = b_ctx.get("runtime_profile") if b_ctx else None

            return {
                "reference": "baseline",
                "job_id": job_id,
                "round": 0,
                "code_hash": b_code_hash,
                "runtime_profile": ctrl_runtime or spec.runtime_profile,
                "image_id": ctrl_image,
                "image_digest": ctrl_image,
                "dataset_name": b_ctx.get("dataset_name") if b_ctx else None,
                "dataset_version": b_ctx.get("dataset_version") if b_ctx else None,
                "train_fingerprint": ctrl_train_fp,
                "validation_fingerprint": ctrl_val_fp,
                "validation_count": ctrl_val_count,
                "seeds": ctrl_seeds,
                "observed_design": b_design,
                "protocol_status": b_proto,
                "verifier_version": b_ctx.get("verifier_version") if b_ctx else None,
            }
        elif spec.control_reference:
            ctrl_job = None
            if hasattr(self.repository, "get"):
                try:
                    ctrl_job = self.repository.get(project_id=project_id, job_id=spec.control_reference)
                except TypeError:
                    ctrl_job = self.repository.get(project_id, spec.control_reference)
            if ctrl_job and ctrl_job.get("status") == "completed":
                ctrl_state = ctrl_job.get("state", {})
                ctrl_spec = ctrl_job.get("spec", {})
                best_r = ctrl_state.get("best_round")
                valid_rounds = [
                    r for r in ctrl_state.get("rounds", []) if r.get("round") == best_r and r.get("status") == "valid"
                ]
                if valid_rounds:
                    v_round = valid_rounds[0]
                    dup_orig = None
                    if v_round.get("duplicate_of"):
                        dup_orig = next(
                            (r for r in ctrl_state.get("rounds", []) if r.get("round") == v_round.get("duplicate_of")),
                            None,
                        )
                        if not dup_orig or dup_orig.get("status") != "valid":
                            return {
                                "reference": spec.control_reference,
                                "job_id": ctrl_job.get("job_id"),
                                "round": v_round.get("round"),
                                "code_hash": None,
                                "protocol_status": "unverified",
                                "protocol_reason": (
                                    f"External duplicate round {v_round.get('round')} references "
                                    f"missing or invalid origin round {v_round.get('duplicate_of')}"
                                ),
                            }

                    exec_round = dup_orig if dup_orig else v_round
                    raw_code = exec_round.get("code") or v_round.get("code")
                    if not raw_code:
                        return {
                            "reference": spec.control_reference,
                            "job_id": ctrl_job.get("job_id"),
                            "round": v_round.get("round"),
                            "code_hash": v_round.get("code_hash"),
                            "observed_design": v_round.get("observed_design") or v_round.get("design_fingerprint"),
                            "protocol_status": None if v_round.get("protocol_status") is None else "unverified",
                            "protocol_reason": f"External control round {v_round.get('round')} missing saved code",
                        }

                    actual_code_hash = hashlib.sha256(raw_code.encode("utf-8")).hexdigest()

                    v_ctx = v_round.get("execution_context") or (
                        dup_orig.get("execution_context") if dup_orig else None
                    )
                    ctrl_execs = v_round.get("executions", []) or (dup_orig.get("executions", []) if dup_orig else [])

                    if not v_ctx:
                        return {
                            "reference": spec.control_reference,
                            "job_id": ctrl_job.get("job_id"),
                            "round": v_round.get("round"),
                            "code_hash": actual_code_hash,
                            "observed_design": v_round.get("observed_design") or v_round.get("design_fingerprint"),
                            "protocol_status": None if v_round.get("protocol_status") is None else "unverified",
                            "protocol_reason": f"External control round {v_round.get('round')} missing execution context",
                        }

                    ctrl_image = v_ctx.get("image_digest") or v_ctx.get("image_id")
                    ctrl_runtime = v_ctx.get("runtime_profile") or ctrl_spec.get("runtime_profile")
                    ctrl_ds_name = v_ctx.get("dataset_name")
                    ctrl_ds_ver = v_ctx.get("dataset_version")
                    ctrl_train_fp = v_ctx.get("train_fingerprint")
                    ctrl_val_fp = v_ctx.get("validation_fingerprint")
                    ctrl_val_count = v_ctx.get("validation_count") if v_ctx.get("validation_count") is not None else 0
                    ctrl_seeds = list(v_ctx.get("seeds") or [])

                    dup_ok = True
                    dup_reason = None
                    if dup_orig:
                        orig_ctx = dup_orig.get("execution_context")
                        orig_code = dup_orig.get("code")
                        orig_code_hash = hashlib.sha256(orig_code.encode("utf-8")).hexdigest() if orig_code else None
                        orig_execs = dup_orig.get("executions", [])
                        if not orig_code or not orig_ctx or not orig_execs:
                            dup_ok = False
                            dup_reason = (
                                f"Duplicate origin round {v_round.get('duplicate_of')} "
                                "missing code, context, or executions"
                            )
                        else:
                            orig_ctx_ok, orig_ctx_err = _validate_execution_context(
                                orig_ctx,
                                expected_code_hash=orig_code_hash,
                                require_all_fields=True,
                            )
                            if not orig_ctx_ok:
                                dup_ok = False
                                dup_reason = f"Duplicate origin context invalid: {orig_ctx_err}"
                            elif not _has_complete_seed_evidence(orig_execs, ctrl_seeds):
                                dup_ok = False
                                dup_reason = "Duplicate origin missing complete seed evidence"
                            elif (
                                any(ex.get("protocol_status") == "violated" for ex in orig_execs)
                                or dup_orig.get("protocol_status") == "violated"
                            ):
                                dup_ok = False
                                dup_reason = "Duplicate origin protocol violated"
                            elif (
                                not all(ex.get("protocol_status") == "passed" for ex in orig_execs)
                                or dup_orig.get("protocol_status") != "passed"
                            ):
                                dup_ok = False
                                dup_reason = "Duplicate origin executions not all passed"

                    ctx_valid, ctx_err = _validate_execution_context(
                        v_ctx,
                        expected_code_hash=actual_code_hash,
                        require_all_fields=True,
                    )
                    seeds_ok = _has_complete_seed_evidence(ctrl_execs, ctrl_seeds)

                    c_proto_reason = None
                    if not dup_ok:
                        c_proto = "violated" if (dup_reason and "violated" in dup_reason) else "unverified"
                        c_proto_reason = dup_reason
                    elif v_round.get("protocol_status") is None:
                        c_proto = None
                    elif (
                        any(ex.get("protocol_status") == "violated" for ex in ctrl_execs)
                        or v_round.get("protocol_status") == "violated"
                    ):
                        c_proto = "violated"
                        c_proto_reason = "External control execution protocol violated"
                    elif (
                        v_ctx
                        and ctx_valid
                        and ctrl_execs
                        and seeds_ok
                        and all(ex.get("protocol_status") == "passed" for ex in ctrl_execs)
                        and v_round.get("protocol_status") == "passed"
                    ):
                        c_proto = "passed"
                    else:
                        c_proto = "unverified"
                        c_proto_reason = (
                            ctx_err
                            if not ctx_valid
                            else ("Incomplete seed evidence" if not seeds_ok else "External control not verified")
                        )

                    return {
                        "reference": spec.control_reference,
                        "job_id": ctrl_job.get("job_id"),
                        "round": v_round.get("round"),
                        "code_hash": actual_code_hash,
                        "observed_design": v_round.get("observed_design") or v_round.get("design_fingerprint"),
                        "runtime_profile": ctrl_runtime,
                        "image_id": ctrl_image,
                        "image_digest": ctrl_image,
                        "dataset_name": ctrl_ds_name,
                        "dataset_version": ctrl_ds_ver,
                        "train_fingerprint": ctrl_train_fp,
                        "validation_fingerprint": ctrl_val_fp,
                        "validation_count": ctrl_val_count,
                        "seeds": ctrl_seeds,
                        "protocol_status": c_proto,
                        "protocol_reason": c_proto_reason,
                        "verifier_version": v_ctx.get("verifier_version") if v_ctx else None,
                    }
        return None

    async def _cross_validate(self, spec, state, code, runner, classes, save):
        """k-fold CV of the selected code and the registered baseline on the TRAIN split only.

        Supplementary evidence: a failure is recorded and never changes the trial's quality.
        """
        code_hash = hashlib.sha256(code.encode()).hexdigest()
        prior = state.get("cv_evaluation") or {}
        if (
            prior.get("status") == "completed"
            and prior.get("code_hash") == code_hash
            and prior.get("folds") == spec.cv_folds
        ):
            return
        train = list(spec.dataset.train)
        run_kwargs = {
            "timeout_seconds": spec.timeout_seconds,
            "fit_timeout": spec.effective_fit_timeout,
            "predict_timeout": spec.effective_predict_timeout,
            "probe_budget": float(spec.effective_probe_timeout),
        }
        record = {
            "version": CV_VERSION,
            "split": "development_train_only",
            "folds": spec.cv_folds,
            "fold_seed": CV_FOLD_SEED,
            "model_seed": spec.seeds[0],
            "code_hash": code_hash,
            "train_fingerprint": compute_split_fingerprint(train),
            "baseline": spec.baseline,
        }
        try:
            per_fold, fold_fp = await run_cv(
                runner,
                code,
                train,
                spec.cv_folds,
                spec.seeds[0],
                classes,
                image_id=state["image_id"],
                run_kwargs=run_kwargs,
                diagnostics_fn=classification_diagnostics,
            )
            base_per_fold, _ = await run_cv(
                runner,
                baseline_code(spec.baseline),
                train,
                spec.cv_folds,
                spec.seeds[0],
                classes,
                image_id=state["image_id"],
                run_kwargs=run_kwargs,
                diagnostics_fn=classification_diagnostics,
            )
            record.update(
                status="completed",
                fold_fingerprint=fold_fp,
                per_fold=per_fold,
                mean=sum(per_fold) / len(per_fold),
                baseline_per_fold=base_per_fold,
            )
        except Exception as exc:  # CV is supplementary; keep the validated trial result
            record.update(status="failed", error=f"{type(exc).__name__}: {str(exc)[:300]}")
        state["cv_evaluation"] = record
        save()

    async def run_job(self, job: dict, worker_id: str) -> dict:
        run = self.repository.get(project_id=job["project_id"], job_id=job["job_id"])
        if run is None:
            raise ValueError("Experiment job was not found")
        spec = ExperimentRequest.model_validate(run["spec"])
        runner = self.runner or DockerRunner(
            image=self.stdlib_image if not spec.is_split_runner else None,
            runtime_profile=spec.runtime_profile,
        )
        if isinstance(runner, DockerRunner) and runner.runtime_profile != spec.runtime_profile:
            raise ValueError("Runner runtime profile does not match the experiment spec")
        state = run["state"]
        job_id = job["job_id"]
        project_id = job["project_id"]

        log_trace("experiment_job", "started", job_id=job_id, project_id=project_id, max_rounds=spec.max_rounds)
        logger.info("Experiment job started job_id=%s project_id=%s max_rounds=%s", job_id, project_id, spec.max_rounds)

        def save(completed=False):
            self.repository.checkpoint(job=job, worker_id=worker_id, state=state, completed=completed)

        def finish(reason):
            state["phase"] = "finished"
            state["stop_reason"] = reason
            state.setdefault("quality_status", "inconclusive")
            state["source_kind"] = getattr(spec, "source_kind", "gap_backed")
            state["novelty_status"] = (
                "unverified" if getattr(spec, "source_kind", "gap_backed") == "exploratory" else "candidate"
            )
            state["limitations"] = [
                "The configured baseline is not a comparison with state-of-the-art methods.",
                "Seed variation on a fixed split is not a generalization confidence interval.",
                "Counter-search and experiment results do not establish global novelty.",
                "Dataset provenance and hypothesis relevance require domain assessment.",
            ]
            save(completed=True)
            log_trace(
                "experiment_job",
                "completed",
                job_id=job_id,
                stop_reason=reason,
                quality_status=state["quality_status"],
                rounds=len(state["rounds"]),
            )
            logger.info(
                "Experiment job finished job_id=%s stop_reason=%s quality_status=%s rounds=%d",
                job_id,
                reason,
                state["quality_status"],
                len(state["rounds"]),
            )
            return state

        save()  # Fence stale attempts before doing any generation or execution.

        if spec.is_split_runner:
            c_info = None
            if spec.control_reference:
                c_info = self._resolve_control_info(spec, state, job_id, project_id)
                if not c_info:
                    c_info = state.get("control_info")
                else:
                    state["control_info"] = c_info
            if c_info and c_info.get("verifier_version") and c_info.get("verifier_version") != VERIFIER_VERSION:
                c_info["protocol_status"] = "unverified"
                c_info["protocol_reason"] = (
                    f"Control verifier version mismatch: {c_info.get('verifier_version')} != {VERIFIER_VERSION}"
                )

            for r in state.get("rounds", []):
                _reverify_round_record(r, spec, state, c_info)

            best_num = state.get("best_round")
            best_round = (
                next((r for r in state.get("rounds", []) if r.get("round") == best_num), None) if best_num else None
            )
            if best_round:
                if not best_round.get("verified_control"):
                    state["verified_control"] = False
                    state["control_verification_status"] = best_round.get("control_verification_status", "unverified")
                    state["control_verification_reason"] = best_round.get("control_verification_reason")
                else:
                    state["verified_control"] = True
                    state["control_verification_status"] = "verified"
            else:
                state["verified_control"] = False
                if state.get("control_verification_status") == "verified":
                    state["control_verification_status"] = "unverified"

        if state["phase"] == "test_started":
            return finish("final_test_interrupted")
        if state["phase"] == "finished":
            return finish(state["stop_reason"])
        if "image_id" not in state:
            state["image_id"] = await runner.resolve_image()
            save()
        if "planned_design" not in state:
            state["planned_design"] = parse_planned_design(spec)
        if state.get("control_verification_status") not in ("unverified", "verified", "violated"):
            state["control_verification_status"] = "unverified"
            state["verified_control"] = False
        else:
            state["verified_control"] = state["control_verification_status"] == "verified"
        for trial in state["rounds"]:
            if trial["status"] == "running":
                trial.update(status="interrupted", error="Worker interrupted; attempt remains consumed")
        classes = {r.label for r in spec.dataset.train}

        async def evaluate(code, rows, trial):
            ast_ok, ast_msg = check_source_only_ast(code)
            if not ast_ok:
                raise ProtocolViolationError(ast_msg)

            scores = []
            trial["executions"] = []
            for seed in spec.seeds:
                try:
                    output = await runner.run(
                        code=code,
                        train_x=[r.features for r in spec.dataset.train],
                        train_y=[r.label for r in spec.dataset.train],
                        eval_x=[r.features for r in rows],
                        seed=seed,
                        image_id=state["image_id"],
                        timeout_seconds=spec.timeout_seconds,
                        fit_timeout=spec.effective_fit_timeout if spec.is_split_runner else None,
                        predict_timeout=spec.effective_predict_timeout if spec.is_split_runner else None,
                        probe_budget=float(spec.effective_probe_timeout) if spec.is_split_runner else None,
                    )
                except Exception as exc:
                    if "Protocol violation" in str(exc):
                        raise ProtocolViolationError(str(exc))
                    raise
                if output.get("protocol_status") == "violated":
                    raise ProtocolViolationError(
                        output.get("protocol_reason") or "Protocol violation: batch dependency detected"
                    )
                if output.get("protocol_status") == "inconclusive":
                    raise ProtocolInconclusiveError(
                        output.get("protocol_reason")
                        or "Protocol check inconclusive: probe budget exhausted before verification completed"
                    )
                diagnostics = classification_diagnostics(output["predictions"], rows, classes)
                score = diagnostics["accuracy"]
                execution_record = {"seed": seed, **output, **diagnostics}
                if spec.is_split_runner:
                    execution_record["fit_seconds"] = output.get("fit_seconds")
                    execution_record["predict_seconds"] = output.get("predict_seconds")
                    # Never default missing, None, or empty status to "passed".
                    execution_record["protocol_status"] = output.get("protocol_status")
                else:
                    execution_record["protocol_status"] = output.get("protocol_status") or "passed"
                trial["executions"].append(execution_record)
                scores.append(score)
                save()
            trial["execution_context"] = _create_execution_context(
                spec,
                state.get("image_id"),
                code_hash=hashlib.sha256(code.encode()).hexdigest(),
            )
            trial["diagnostics"] = summarize_diagnostics(trial["executions"])
            fitted = sorted({c for ex in trial["executions"] for c in ex.get("fitted_model_classes") or []})
            if fitted:
                trial["fitted_model_classes"] = fitted
            return summarize(scores)

        async def evaluate_baseline(rows, state_key):
            if not spec.is_split_runner:
                return classification_diagnostics(
                    baseline_predictions(spec.dataset.train, rows, spec.baseline), rows, classes
                )
            trial = state.setdefault(state_key, {})
            b_code = baseline_code(spec.baseline)
            code_h = hashlib.sha256(b_code.encode()).hexdigest()
            curr_img = state.get("image_id")
            cand_ds = (
                getattr(spec, "dataset", None)
                if hasattr(spec, "dataset")
                else (spec.get("dataset") if isinstance(spec, dict) else None)
            )
            cand_train = (
                getattr(cand_ds, "train", None)
                if hasattr(cand_ds, "train")
                else (cand_ds.get("train") if isinstance(cand_ds, dict) else None)
            )
            curr_train_fp = compute_split_fingerprint(cand_train) if cand_train is not None else None
            curr_val_fp = compute_split_fingerprint(rows) if rows is not None else None
            required_seeds = list(getattr(spec, "seeds", []))
            curr_runtime = getattr(spec, "runtime_profile", None)

            if "metrics" in trial:
                ctx = trial.get("execution_context")
                execs = trial.get("executions", [])
                ctx_valid, _ = _validate_execution_context(
                    ctx,
                    expected_image=curr_img,
                    expected_code_hash=code_h,
                    expected_train_fp=curr_train_fp,
                    expected_val_fp=curr_val_fp,
                    expected_seeds=required_seeds,
                    expected_runtime=curr_runtime,
                    require_all_fields=True,
                )
                seeds_ok = _has_complete_seed_evidence(execs, required_seeds)
                if not ctx_valid or not seeds_ok:
                    trial["protocol_status"] = "unverified"

            if "metrics" not in trial:
                trial["code"] = b_code
                trial["code_hash"] = code_h
                trial["metrics"] = await evaluate(trial["code"], rows, trial)
                trial["execution_context"] = _create_execution_context(spec, state.get("image_id"), code_hash=code_h)
                execs = trial.get("executions", [])
                if _has_complete_seed_evidence(execs, spec.seeds) and all(
                    ex.get("protocol_status") == "passed" for ex in execs
                ):
                    trial["protocol_status"] = "passed"
                elif any(ex.get("protocol_status") == "violated" for ex in execs):
                    trial["protocol_status"] = "violated"
                else:
                    trial["protocol_status"] = "unverified"
                save()
            diagnostics = {metric: trial["diagnostics"][metric]["mean"] for metric in ("accuracy", "macro_f1")}
            diagnostics["by_group"] = {
                group: {
                    "count": values["count"],
                    "accuracy": values["accuracy"]["mean"],
                    "macro_f1": values["macro_f1"]["mean"],
                }
                for group, values in trial["diagnostics"].get("by_group", {}).items()
            }
            return diagnostics

        baseline_diagnostics = await evaluate_baseline(spec.dataset.validation, "baseline_evaluation")
        baseline = baseline_diagnostics["accuracy"]
        state["baseline_validation"] = baseline
        state["baseline_validation_diagnostics"] = baseline_diagnostics
        state["selection_metric"] = "accuracy"
        state["macro_f1_policy"] = "Fixed training classes; zero for classes with no true or predicted examples"
        state["control_info"] = self._resolve_control_info(spec, state, job_id, run.get("project_id"))
        save()

        b_eval = state.get("baseline_evaluation", {}) or {}
        baseline_is_compatible = not spec.is_split_runner or b_eval.get("protocol_status") == "passed"
        compatible_rounds = [t for t in state["rounds"] if _is_round_compatible_with_context(t, spec, state)[0]]
        best = max(compatible_rounds, key=lambda t: t["metrics"]["mean"], default=None)
        while spec.mode != "confirm" and (spec.max_rounds is None or len(state["rounds"]) < spec.max_rounds):
            if best and baseline_is_compatible and (best["metrics"]["mean"] - baseline >= spec.min_improvement):
                break
            trial = {"round": len(state["rounds"]) + 1, "status": "running"}
            state["rounds"].append(trial)
            save()  # Reserve budget before LLM calls or subprocesses.
            log_trace("experiment_round", "started", job_id=job_id, round=trial["round"])
            logger.info("Experiment round %d started job_id=%s", trial["round"], job_id)
            gen_start = monotonic()
            try:
                source_gap = run["source"].get("gap") or {
                    "source_kind": run["source"].get("source_kind", "exploratory"),
                    "hypothesis": spec.hypothesis,
                    "method": spec.method_description,
                }
                proposal = await asyncio.wait_for(self.generator.propose(spec, source_gap, state["rounds"][:-1]), 120)
                code_hash = hashlib.sha256(proposal.code.encode()).hexdigest()
                ast_fp = compute_ast_fingerprint(proposal.code)
                observed_design = extract_design_fingerprint(proposal.code)

                train_meta = _extract_train_metadata(spec)
                preflight_result = check_preflight_compatibility(proposal.code, train_metadata=train_meta)

                # Compare planned vs observed
                plan_match_status, plan_diffs = match_planned_vs_observed(state.get("planned_design"), observed_design)
                if plan_match_status == "diverged":
                    observed_design["design_status"] = "diverged"
                    observed_design["divergence_reasons"] = plan_diffs

                if trial["round"] == 1:
                    repair_type = "initial_design"
                    drift_reason = "; ".join(plan_diffs) if plan_diffs else None
                    rev_index = 1
                    ctrl_status = "unverified"
                    ctrl_reason = "Pending execution and protocol verification in sandbox"
                else:
                    prev_round = state["rounds"][-2]
                    prev_fp = (
                        prev_round.get("observed_design")
                        or prev_round.get("design_fingerprint")
                        or state.get("planned_design")
                    )
                    repair_type, drift_reason = classify_repair(prev_fp, observed_design)
                    if observed_design.get("design_status") == "unknown" or repair_type == "unknown":
                        rev_index = prev_round.get("design_revision_index", 1)
                        ctrl_status = "unverified"
                        ctrl_reason = f"Round {trial['round']} code structure is beyond static AST verification scope (unknown design)"
                    elif repair_type == "design_revision":
                        rev_index = prev_round.get("design_revision_index", 1) + 1
                        ctrl_status = "unverified"
                        ctrl_reason = f"Design revision in round {trial['round']}: {drift_reason}"
                        logger.warning(
                            "Design revision detected in job %s round %d: %s. Controlled ablation compromised.",
                            job_id,
                            trial["round"],
                            drift_reason,
                        )
                    else:
                        rev_index = prev_round.get("design_revision_index", 1)
                        ctrl_status = "unverified"
                        ctrl_reason = "Pending execution and protocol verification in sandbox"

                trial.update(
                    code=proposal.code,
                    rationale=proposal.rationale,
                    code_hash=code_hash,
                    ast_fingerprint=ast_fp,
                    core_mechanism=proposal.core_mechanism,
                    auxiliary_techniques=proposal.auxiliary_techniques,
                    baseline_differentiation=proposal.baseline_differentiation,
                    prior_round_delta=proposal.prior_round_delta,
                    design_fingerprint=observed_design,
                    observed_design=observed_design,
                    planned_design=state.get("planned_design"),
                    repair_type=repair_type,
                    design_revision_index=rev_index,
                    design_drift_reason=drift_reason,
                    control_verification_status=ctrl_status,
                    verified_control=(ctrl_status == "verified"),
                    preflight_status=preflight_result["status"],
                    preflight_version=preflight_result["version"],
                    preflight_diagnostics=preflight_result["diagnostics"],
                    preflight=preflight_result,
                )
                gen_ms = (monotonic() - gen_start) * 1000
                log_trace(
                    "experiment_codegen",
                    "completed",
                    job_id=job_id,
                    round=trial["round"],
                    code_hash=code_hash[:16],
                    latency_ms=gen_ms,
                )
                logger.info(
                    "Experiment round %d codegen succeeded hash=%s in %.2fs",
                    trial["round"],
                    code_hash[:12],
                    gen_ms / 1000,
                )
            except Exception as exc:
                gen_ms = (monotonic() - gen_start) * 1000
                trial.update(status="invalid", error=f"Code generation failed: {type(exc).__name__}")
                log_trace(
                    "experiment_codegen",
                    "failed",
                    status="error",
                    job_id=job_id,
                    round=trial["round"],
                    error_type=type(exc).__name__,
                    latency_ms=gen_ms,
                )
                logger.warning("Experiment round %d codegen failed: %s", trial["round"], type(exc).__name__)
            else:
                save()
                if preflight_result["status"] == "invalid":
                    trial.update(
                        status="invalid",
                        error=f"Preflight API compatibility failed: {preflight_result['summary']}",
                        protocol_status="unverified",
                        control_verification_status="unverified",
                        verified_control=False,
                    )
                    trial.setdefault("diagnostics", {})["preflight"] = preflight_result
                    log_trace(
                        "experiment_preflight",
                        "failed",
                        job_id=job_id,
                        round=trial["round"],
                        code_hash=code_hash[:16],
                        diagnostics=preflight_result["diagnostics"],
                    )
                    logger.warning(
                        "Experiment round %d preflight failed (invalid): %s",
                        trial["round"],
                        preflight_result["summary"],
                    )
                else:
                    if preflight_result["status"] == "unknown":
                        logger.info(
                            "Experiment round %d preflight status unknown: %s",
                            trial["round"],
                            preflight_result["summary"],
                        )
                    duplicate_round = None
                    curr_stripped_hash = hashlib.sha256(proposal.code.strip().encode()).hexdigest()
                    curr_ast_fp = trial.get("ast_fingerprint") or compute_ast_fingerprint(proposal.code)
                    curr_img = state.get("image_id")
                    cand_ds = (
                        getattr(spec, "dataset", None)
                        if hasattr(spec, "dataset")
                        else (spec.get("dataset") if isinstance(spec, dict) else None)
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
                    curr_train_fp = compute_split_fingerprint(cand_train) if cand_train is not None else None
                    curr_val_fp = compute_split_fingerprint(cand_val) if cand_val is not None else None
                    required_seeds = list(getattr(spec, "seeds", []))
                    curr_runtime = getattr(spec, "runtime_profile", None)

                    for prev in state["rounds"][:-1]:
                        if prev.get("status") == "valid" and prev.get("code"):
                            prev_stripped_hash = hashlib.sha256(prev["code"].strip().encode()).hexdigest()
                            prev_ast_fp = prev.get("ast_fingerprint") or compute_ast_fingerprint(prev["code"])
                            if curr_stripped_hash == prev_stripped_hash or curr_ast_fp == prev_ast_fp:
                                if not spec.is_split_runner:
                                    duplicate_round = prev
                                    break
                                prev_ctx = prev.get("execution_context")
                                prev_execs = prev.get("executions", [])
                                if not prev_execs and prev.get("duplicate_of"):
                                    dup_orig = next(
                                        (r for r in state["rounds"] if r.get("round") == prev.get("duplicate_of")), None
                                    )
                                    if dup_orig:
                                        prev_execs = dup_orig.get("executions", [])
                                        if not prev_ctx:
                                            prev_ctx = dup_orig.get("execution_context")

                                ctx_ok, _ = _validate_execution_context(
                                    prev_ctx,
                                    expected_image=curr_img,
                                    expected_code_hash=hashlib.sha256(prev.get("code", "").encode()).hexdigest()
                                    if prev.get("code")
                                    else None,
                                    expected_train_fp=curr_train_fp,
                                    expected_val_fp=curr_val_fp,
                                    expected_seeds=required_seeds,
                                    expected_runtime=curr_runtime,
                                    require_all_fields=True,
                                )
                                seeds_ok = _has_complete_seed_evidence(prev_execs, required_seeds)
                                if ctx_ok and seeds_ok:
                                    duplicate_round = prev
                                    break

                    if duplicate_round is not None:
                        trial["duplicate_of"] = duplicate_round["round"]
                        trial["metrics"] = copy.deepcopy(duplicate_round.get("metrics"))
                        trial["status"] = "valid"
                        trial["protocol_status"] = duplicate_round.get(
                            "protocol_status", "passed" if not spec.is_split_runner else "unverified"
                        )
                        trial["executions"] = []
                        trial["execution_context"] = copy.deepcopy(duplicate_round.get("execution_context", {}))
                        trial["diagnostics"] = copy.deepcopy(duplicate_round.get("diagnostics", {}))
                        trial["diagnostics"]["redundancy"] = (
                            f"Candidate code matches round {duplicate_round['round']} structure; execution skipped"
                        )
                        log_trace(
                            "experiment_round",
                            "duplicate_skipped",
                            job_id=job_id,
                            round=trial["round"],
                            duplicate_of=duplicate_round["round"],
                        )
                        logger.info(
                            "Experiment round %d is duplicate of round %d; skipping execution",
                            trial["round"],
                            duplicate_round["round"],
                        )
                    else:
                        try:
                            trial["metrics"] = await evaluate(proposal.code, spec.dataset.validation, trial)
                            trial["status"] = "valid"
                            if not spec.is_split_runner:
                                trial["protocol_status"] = "passed"
                            else:
                                cand_execs = trial.get("executions", [])
                                if _has_complete_seed_evidence(cand_execs, spec.seeds) and all(
                                    ex.get("protocol_status") == "passed" for ex in cand_execs
                                ):
                                    trial["protocol_status"] = "passed"
                                elif any(ex.get("protocol_status") == "violated" for ex in cand_execs):
                                    trial["protocol_status"] = "violated"
                                elif any(ex.get("protocol_status") == "inconclusive" for ex in cand_execs):
                                    trial["protocol_status"] = "inconclusive"
                                else:
                                    trial["protocol_status"] = "unverified"
                        except ProtocolViolationError as exc:
                            trial.update(
                                status="invalid",
                                error=f"Protocol violation: {exc}",
                                protocol_violation=True,
                                protocol_status="violated",
                                control_verification_status="violated",
                                verified_control=False,
                            )
                            state.setdefault("protocol_violation_rounds", []).append(trial["round"])
                            logger.warning("Experiment round %d protocol violation: %s", trial["round"], str(exc))
                        except ProtocolInconclusiveError as exc:
                            trial.update(
                                status="invalid",
                                error=f"Protocol check inconclusive: {exc}",
                                protocol_status="inconclusive",
                                control_verification_status="unverified",
                                verified_control=False,
                            )
                            state.setdefault("protocol_inconclusive_rounds", []).append(trial["round"])
                            logger.warning(
                                "Experiment round %d protocol check inconclusive: %s", trial["round"], str(exc)
                            )
                        except Exception as exc:
                            from src.experiments.repository import LeaseLostError

                            if isinstance(exc, LeaseLostError):
                                raise
                            trial.update(
                                status="invalid",
                                error=str(exc)[:4000],
                                protocol_status="failed",
                                control_verification_status="unverified",
                                verified_control=False,
                            )
                            logger.warning(
                                "Experiment round %d validation evaluation failed: %s", trial["round"], str(exc)[:200]
                            )
                    # Post-execution control verification
                    if trial.get("status") == "valid":
                        dup_ref = duplicate_round
                        if dup_ref is None and trial.get("duplicate_of"):
                            dup_ref = next(
                                (r for r in state["rounds"] if r.get("round") == trial.get("duplicate_of")), None
                            )

                        exec_records = trial.get("executions") or (dup_ref.get("executions", []) if dup_ref else [])
                        if (
                            any(ex.get("protocol_status") == "violated" for ex in exec_records)
                            or trial.get("protocol_status") == "violated"
                        ):
                            actual_passed = False
                        elif (
                            trial.get("protocol_status") == "passed"
                            and bool(exec_records)
                            and _has_complete_seed_evidence(exec_records, spec.seeds)
                            and all(ex.get("protocol_status") == "passed" for ex in exec_records)
                        ):
                            actual_passed = True
                        else:
                            actual_passed = None

                        c_info = state.get("control_info")
                        if not c_info:
                            c_info = self._resolve_control_info(spec, state, job_id, run.get("project_id"))
                            state["control_info"] = c_info

                        cand_ds = (
                            spec.dataset
                            if hasattr(spec, "dataset")
                            else (spec.get("dataset") if isinstance(spec, dict) else {})
                        )
                        cand_ds_name = (
                            getattr(cand_ds, "name", None)
                            if hasattr(cand_ds, "name")
                            else (cand_ds.get("name") if isinstance(cand_ds, dict) else None)
                        )
                        ctrl_ds_name = c_info.get("dataset_name") if c_info else None
                        cand_val = (
                            getattr(cand_ds, "validation", None)
                            if hasattr(cand_ds, "validation")
                            else (cand_ds.get("validation") if isinstance(cand_ds, dict) else None)
                        )
                        cand_val_count = len(cand_val) if cand_val is not None else 0
                        ctrl_val_count = c_info.get("validation_count") if c_info else None

                        split_ok = True
                        if cand_ds_name and ctrl_ds_name:
                            split_ok = split_ok and (cand_ds_name == ctrl_ds_name)
                        if cand_val_count and ctrl_val_count:
                            split_ok = split_ok and (cand_val_count == ctrl_val_count)

                        curr_observed_design = trial.get("observed_design") or extract_design_fingerprint(
                            trial.get("code", "")
                        )

                        ctrl_res = verify_control(
                            spec=spec,
                            planned_design=state.get("planned_design"),
                            observed_design=curr_observed_design,
                            control_info=c_info,
                            split_matches=split_ok,
                            protocol_passed=actual_passed,
                            candidate_image_digest=state.get("image_id"),
                        )
                        ctrl_status = ctrl_res.status
                        ctrl_reason = ctrl_res.reason
                        trial["control_verification_status"] = ctrl_status
                        trial["control_verification_reason"] = ctrl_reason
                        trial["verified_control"] = ctrl_status == "verified"
                        state["control_verification_status"] = ctrl_status
                        state["control_verification_reason"] = ctrl_reason
                        state["verified_control"] = ctrl_status == "verified"
                    else:
                        trial["control_verification_status"] = "unverified"
                        trial["verified_control"] = False
                        state["control_verification_status"] = "unverified"
                        state["verified_control"] = False

            score = trial.get("metrics", {}).get("mean") if trial["status"] == "valid" else None
            trial_compat, _ = _is_round_compatible_with_context(trial, spec, state)
            if trial_compat and baseline_is_compatible:
                trial["decision"] = decide(
                    score=score,
                    baseline=baseline,
                    min_improvement=spec.min_improvement,
                    rounds=len(state["rounds"]),
                    limit=spec.max_rounds,
                )
            else:
                if spec.max_rounds is not None and len(state["rounds"]) >= spec.max_rounds:
                    trial["decision"] = "round_limit"
                else:
                    trial["decision"] = "repair" if score is None else "refine"
            log_trace(
                "experiment_round",
                "evaluated",
                job_id=job_id,
                round=trial["round"],
                status=trial["status"],
                score=round(score, 4) if score is not None else None,
                baseline=round(baseline, 4),
                decision=trial["decision"],
            )
            logger.info(
                "Experiment round %d finished status=%s score=%s decision=%s",
                trial["round"],
                trial["status"],
                round(score, 4) if score is not None else "None",
                trial["decision"],
            )
            if score is not None and trial_compat and (best is None or score > best["metrics"]["mean"]):
                best = trial
            save()
            if trial["decision"] in {"validation_target_met", "round_limit"}:
                break
        compatible_rounds = [t for t in state["rounds"] if _is_round_compatible_with_context(t, spec, state)[0]]
        best = max(compatible_rounds, key=lambda t: t["metrics"]["mean"], default=None)
        if best is None:
            state["best_round"] = None
            state["control_verification_status"] = "unverified"
            state["verified_control"] = False
            for r in state.get("rounds", []):
                _reverify_round_record(r, spec, state, state.get("control_info"))
            if state.get("protocol_violation_rounds") or any(
                r.get("protocol_violation") for r in state.get("rounds", [])
            ):
                state["protocol_violation"] = True
                state["quality_status"] = "protocol_violation"
                return finish("protocol_violation")
            if state.get("protocol_inconclusive_rounds") or any(
                r.get("protocol_status") == "inconclusive" for r in state.get("rounds", [])
            ):
                state["quality_status"] = "inconclusive"
                return finish("inconclusive")
            if any(r.get("status") == "valid" for r in state.get("rounds", [])):
                return finish("no_compatible_measurement")
            return finish("no_valid_experiment")
        state["best_round"] = best["round"]
        state["protocol_violation"] = bool(best.get("protocol_violation"))

        # Re-verify best round against current control_info before concluding
        c_info = state.get("control_info")
        b_execs = best.get("executions", [])
        if not b_execs and best.get("duplicate_of"):
            dup_r = next((r for r in state["rounds"] if r.get("round") == best.get("duplicate_of")), None)
            if dup_r:
                b_execs = dup_r.get("executions", [])

        cand_ds = spec.dataset if hasattr(spec, "dataset") else (spec.get("dataset") if isinstance(spec, dict) else {})
        cand_ds_name = (
            getattr(cand_ds, "name", None)
            if hasattr(cand_ds, "name")
            else (cand_ds.get("name") if isinstance(cand_ds, dict) else None)
        )
        ctrl_ds_name = c_info.get("dataset_name") if c_info else None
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
        cand_val_count = len(cand_val) if cand_val is not None else 0
        ctrl_val_count = c_info.get("validation_count") if c_info else None
        curr_train_fp = compute_split_fingerprint(cand_train) if cand_train is not None else None
        curr_val_fp = compute_split_fingerprint(cand_val) if cand_val is not None else None
        required_seeds = list(getattr(spec, "seeds", []))

        split_ok = True
        if cand_ds_name and ctrl_ds_name:
            split_ok = split_ok and (cand_ds_name == ctrl_ds_name)
        if cand_val_count and ctrl_val_count:
            split_ok = split_ok and (cand_val_count == ctrl_val_count)

        if any(ex.get("protocol_status") == "violated" for ex in b_execs) or best.get("protocol_status") == "violated":
            best_passed = False
        elif (
            best.get("protocol_status") == "passed"
            and bool(b_execs)
            and _has_complete_seed_evidence(b_execs, spec.seeds)
            and all(ex.get("protocol_status") == "passed" for ex in b_execs)
        ):
            best_passed = True
        else:
            best_passed = None

        curr_observed_design = best.get("observed_design") or extract_design_fingerprint(best.get("code", ""))

        best_ctx = best.get("execution_context")
        if not best_ctx and best.get("duplicate_of"):
            dup_r = next((r for r in state["rounds"] if r.get("round") == best.get("duplicate_of")), None)
            if dup_r:
                best_ctx = dup_r.get("execution_context")

        best_image = ((best_ctx.get("image_digest") or best_ctx.get("image_id")) if best_ctx else None) or state.get(
            "image_id"
        )

        best_code = best.get("code", "")
        best_code_h = hashlib.sha256(best_code.encode()).hexdigest() if best_code else None

        best_ctx_valid, best_ctx_reason = _validate_execution_context(
            best_ctx,
            expected_image=best_image,
            expected_code_hash=best_code_h,
            expected_train_fp=curr_train_fp,
            expected_val_fp=curr_val_fp,
            expected_seeds=required_seeds,
            expected_runtime=getattr(spec, "runtime_profile", None),
            require_all_fields=True,
        )

        if best.get("duplicate_of"):
            dup_r = next((r for r in state["rounds"] if r.get("round") == best.get("duplicate_of")), None)
            if dup_r:
                dup_ctx = dup_r.get("execution_context")
                dup_code = dup_r.get("code", "")
                dup_code_h = hashlib.sha256(dup_code.encode()).hexdigest() if dup_code else None
                dup_ctx_valid, dup_reason = _validate_execution_context(
                    dup_ctx,
                    expected_image=best_image,
                    expected_code_hash=dup_code_h,
                    expected_train_fp=curr_train_fp,
                    expected_val_fp=curr_val_fp,
                    expected_seeds=required_seeds,
                    expected_runtime=getattr(spec, "runtime_profile", None),
                    require_all_fields=True,
                )
                if not dup_ctx_valid:
                    best_ctx_valid = False
                    best_ctx_reason = f"Duplicate origin round {best['duplicate_of']} context invalid: {dup_reason}"

        ctrl_res = verify_control(
            spec=spec,
            planned_design=state.get("planned_design"),
            observed_design=curr_observed_design,
            control_info=c_info,
            split_matches=split_ok,
            protocol_passed=best_passed,
            candidate_image_digest=best_image,
        )
        ctrl_status = ctrl_res.status
        ctrl_reason = ctrl_res.reason

        if not best_ctx_valid and ctrl_status == "verified":
            ctrl_status = "unverified"
            ctrl_reason = f"Candidate snapshot validation failed: {best_ctx_reason}"

        best["control_verification_status"] = ctrl_status
        best["control_verification_reason"] = ctrl_reason
        best["verified_control"] = ctrl_status == "verified"

        state["control_verification_status"] = ctrl_status
        state["control_verification_reason"] = ctrl_reason
        state["verified_control"] = ctrl_status == "verified"

        for r in state.get("rounds", []):
            if r.get("round") == best["round"]:
                continue
            _reverify_round_record(r, spec, state, c_info)

        state["executed_mechanism_summary"] = (best.get("observed_design") or best.get("design_fingerprint") or {}).get(
            "summary"
        )
        state["observed_design"] = best.get("observed_design") or best.get("design_fingerprint")
        state["validation_stop_reason"] = (
            "validation_target_met"
            if (baseline_is_compatible and best["metrics"]["mean"] - baseline >= spec.min_improvement)
            else "round_limit"
        )
        if spec.mode == "explore":
            best_code = best.get("code")
            best_pf = check_preflight_compatibility(best_code, train_metadata=_extract_train_metadata(spec))
            if best_pf.get("status") == "invalid":
                state["quality_status"] = "inconclusive"
                return finish("no_compatible_measurement")
            if spec.is_split_runner and spec.cv_folds:
                await self._cross_validate(spec, state, best_code, runner, classes, save)
            state["quality_status"] = "valid_exploration"
            return finish(state["validation_stop_reason"])
        state["phase"] = "test_started"
        state["final_test"] = {}
        save()  # Crash after this point must never trigger another selection/test cycle.
        log_trace(
            "experiment_final_test",
            "started",
            job_id=job_id,
            best_round=best["round"],
        )
        logger.info(
            "Experiment final test started job_id=%s selecting best_round=%d",
            job_id,
            best["round"],
        )
        best_code = best.get("code")
        best_pf = check_preflight_compatibility(best_code, train_metadata=_extract_train_metadata(spec))
        if best_pf.get("status") == "invalid":
            state["final_test"]["error"] = f"Preflight API compatibility failed: {best_pf.get('summary')}"
            state["final_test"]["preflight"] = best_pf
            log_trace(
                "experiment_final_test",
                "failed",
                status="error",
                job_id=job_id,
                error_type="PreflightInvalidError",
                diagnostics=best_pf.get("diagnostics", []),
            )
            logger.warning(
                "Experiment final test aborted job_id=%s selecting best_round=%d preflight invalid: %s",
                job_id,
                best["round"],
                best_pf.get("summary"),
            )
            return finish("final_test_failed")

        try:
            state["final_test"]["metrics"] = await evaluate(best["code"], spec.dataset.test, state["final_test"])
        except Exception as exc:
            from src.experiments.repository import LeaseLostError

            if isinstance(exc, LeaseLostError):
                raise
            state["final_test"]["error"] = str(exc)[:4000]
            log_trace(
                "experiment_final_test",
                "failed",
                status="error",
                job_id=job_id,
                error_type=type(exc).__name__,
            )
            logger.warning("Experiment final test failed job_id=%s error=%s", job_id, type(exc).__name__)
            return finish("final_test_failed")
        test_baseline_diagnostics = await evaluate_baseline(spec.dataset.test, "baseline_test_evaluation")
        test_baseline = test_baseline_diagnostics["accuracy"]
        state["final_test"]["baseline_diagnostics"] = test_baseline_diagnostics
        delta = state["final_test"]["metrics"]["mean"] - test_baseline
        target_met = delta >= spec.min_improvement
        state["final_test"].update(baseline_accuracy=test_baseline, improvement=delta, target_met=target_met)
        state["quality_status"] = "valid_result"
        log_trace(
            "experiment_final_test",
            "completed",
            job_id=job_id,
            test_accuracy=round(state["final_test"]["metrics"]["mean"], 4),
            test_baseline=round(test_baseline, 4),
            improvement=round(delta, 4),
            target_met=target_met,
        )
        logger.info(
            "Experiment final test completed test_accuracy=%.4f baseline=%.4f improvement=%.4f target_met=%s",
            state["final_test"]["metrics"]["mean"],
            test_baseline,
            delta,
            target_met,
        )
        return finish(state["validation_stop_reason"])
