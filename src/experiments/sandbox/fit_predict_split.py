import contextlib
import copy
import json
import signal
import sys
import time


def _to_list(obj):
    if hasattr(obj, "tolist"):
        return obj.tolist()
    res = []
    for x in obj:
        if hasattr(x, "tolist"):
            res.append(x.tolist())
        elif hasattr(x, "item"):
            res.append(x.item())
        else:
            res.append(x)
    return res


# CPU-only, single-threaded XGBoost even if candidate kwargs request more threads.
try:
    from xgboost import XGBModel
except ImportError:
    pass  # Legacy sandbox images do not contain this optional estimator.
else:
    _xgb_params = XGBModel.get_xgb_params

    def _single_thread_xgb_params(self):
        self.n_jobs = 1
        params = _xgb_params(self)
        params.update(n_jobs=1, nthread=1, device="cpu")
        return params

    XGBModel.get_xgb_params = _single_thread_xgb_params

payload = json.load(sys.stdin)
code = payload.pop("code")
compiled_code = compile(code, "<experiment>", "exec")
train_x = payload.get("train_x", [])
train_y = payload.get("train_y", [])
eval_x = payload.get("eval_x", [])
seed = payload.get("seed", 0)
fit_timeout = float(payload.get("fit_timeout", 60))
predict_timeout = float(payload.get("predict_timeout", 30))
probe_budget = float(payload.get("probe_budget", 15))


class PhaseTimeoutError(Exception):
    pass


def _alarm_handler(signum, frame):
    raise PhaseTimeoutError("Phase timed out")


signal.signal(signal.SIGALRM, _alarm_handler)

# Execute candidate code to define fit() and predict()
ns = {}
with contextlib.redirect_stdout(sys.stderr):
    exec(compiled_code, ns)

if "fit" not in ns or "predict" not in ns:
    print(
        json.dumps(
            {
                "predictions": [],
                "fit_seconds": 0,
                "predict_seconds": 0,
                "duration_seconds": 0,
                "protocol_status": "violated",
                "protocol_reason": "Candidate must define fit(train_x, train_y, seed) and predict(model, eval_x)",
            }
        )
    )
    sys.exit(0)

# 1. FIT — once per seed, only training data passed as arguments
t_fit = time.monotonic()
signal.setitimer(signal.ITIMER_REAL, max(0.001, fit_timeout))
try:
    with contextlib.redirect_stdout(sys.stderr):
        model = ns["fit"](train_x=[list(r) for r in train_x], train_y=list(train_y), seed=seed)
except PhaseTimeoutError:
    raise TimeoutError(f"fit() exceeded timeout ({fit_timeout}s)")
finally:
    signal.setitimer(signal.ITIMER_REAL, 0)
fit_seconds = round(time.monotonic() - t_fit, 3)


def _fitted_model_classes(obj, depth=0):
    """Class names of the fitted predictor(s): pipeline final step, search best estimator, or the
    predictors held in a returned dict/list/tuple. Names only; no data leaves the sandbox."""
    if depth > 4 or obj is None:
        return []
    steps = getattr(obj, "steps", None)
    if isinstance(steps, list) and steps and isinstance(steps[-1], tuple) and len(steps[-1]) == 2:
        return _fitted_model_classes(steps[-1][1], depth + 1)
    best = getattr(obj, "best_estimator_", None)
    if best is not None:
        return _fitted_model_classes(best, depth + 1)
    if isinstance(obj, dict):
        items = list(obj.values())
    elif isinstance(obj, (list, tuple)):
        items = list(obj)
    else:
        return [type(obj).__name__] if callable(getattr(obj, "predict", None)) else []
    names = []
    for item in items[:20]:
        if callable(getattr(item, "predict", None)) or isinstance(item, (dict, list, tuple)):
            names.extend(_fitted_model_classes(item, depth + 1))
    return names


try:
    fitted_model_classes = sorted(set(_fitted_model_classes(model)))[:10]
except Exception:
    fitted_model_classes = []


# 2. PREDICT — model + eval_x only, no train data
def _predict_with_timeout(fitted_model, features, timeout_seconds):
    signal.setitimer(signal.ITIMER_REAL, max(0.001, timeout_seconds))
    try:
        with contextlib.redirect_stdout(sys.stderr):
            prediction_namespace = {}
            exec(compiled_code, prediction_namespace)
            model_copy = copy.deepcopy(fitted_model)
            return _to_list(prediction_namespace["predict"](model=model_copy, eval_x=[list(row) for row in features]))
    except PhaseTimeoutError:
        raise TimeoutError(f"predict() exceeded timeout ({timeout_seconds}s)")
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


t_pred = time.monotonic()
predictions = _predict_with_timeout(model, eval_x, predict_timeout)
predict_seconds = round(time.monotonic() - t_pred, 3)

n = len(eval_x)
protocol_status = "passed"
protocol_reason = None

# 3. PROBES — each call copies the pristine fitted model and input
if n > 1:
    probe_start = time.monotonic()
    probe_indices = [0]
    first_label = predictions[0]
    for idx in range(1, n):
        if predictions[idx] != first_label:
            probe_indices.append(idx)
            break
    if len(probe_indices) == 1 and n > 1:
        probe_indices.append(n - 1)

    checks = []
    for idx in probe_indices:
        checks.append(("single", idx, [eval_x[idx]], [predictions[idx]]))
    if n >= 4:
        mid = n // 2
        checks.append(("subbatch_1", None, eval_x[:mid], predictions[:mid]))
        checks.append(("subbatch_2", None, eval_x[mid:], predictions[mid:]))
    if n >= 3:
        checks.append(("reversal", None, eval_x[::-1], predictions[::-1]))

    for check_type, idx, probe_ex, expected in checks:
        remaining = probe_budget - (time.monotonic() - probe_start)
        if remaining <= 0.05:
            protocol_status = "inconclusive"
            protocol_reason = f"Probe budget exhausted ({probe_budget}s)"
            break
        try:
            probe_res = _predict_with_timeout(model, probe_ex, remaining)
        except TimeoutError:
            protocol_status = "inconclusive"
            protocol_reason = f"Probe timed out (budget {probe_budget}s)"
            break
        except Exception as exc:
            protocol_status = "violated"
            protocol_reason = f"predict() crashed on probe input: {type(exc).__name__}: {exc}"
            break

        if check_type == "single":
            if not probe_res or probe_res[0] != expected[0]:
                protocol_status = "violated"
                protocol_reason = f"Batch dependency: single-sample at {idx} differs ({probe_res[0] if probe_res else None} != {expected[0]})"
                break
        elif check_type in ("subbatch_1", "subbatch_2"):
            if probe_res != expected:
                protocol_status = "violated"
                protocol_reason = f"Batch dependency: {check_type} sub-batch differs"
                break
        elif check_type == "reversal":
            if probe_res[::-1] != expected[::-1]:
                protocol_status = "violated"
                protocol_reason = "Batch dependency: reversed predictions mismatch"
                break

if protocol_status != "passed" and protocol_reason:
    sys.stderr.write(f"[{protocol_status.upper()}] {protocol_reason}\n")

print(
    json.dumps(
        {
            "predictions": predictions,
            "fit_seconds": fit_seconds,
            "predict_seconds": predict_seconds,
            "duration_seconds": round(fit_seconds + predict_seconds, 3),
            "protocol_status": protocol_status,
            "protocol_reason": protocol_reason,
            "fitted_model_classes": [str(name)[:100] for name in fitted_model_classes],
        },
        allow_nan=False,
    )
)
