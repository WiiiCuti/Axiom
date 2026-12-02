import contextlib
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


payload = json.load(sys.stdin)
code = payload.pop("code")
compiled_code = compile(code, "<experiment>", "exec")
eval_x = payload.get("eval_x", [])
train_x = payload.get("train_x", [])
train_y = payload.get("train_y", [])
seed = payload.get("seed", 0)
timeout_seconds = float(payload.get("timeout_seconds", 30))
probe_budget = float(payload.get("probe_budget", min(15.0, max(5.0, timeout_seconds / 2.0))))


class ProbeTimeoutError(Exception):
    pass


def _alarm_handler(signum, frame):
    raise ProbeTimeoutError("Probe execution timed out")


signal.signal(signal.SIGALRM, _alarm_handler)


def _invoke(tx, ty, ex):
    # Decouple state: fresh copies and fresh namespace so in-place mutations or globals cannot leak
    fresh_tx = [list(r) for r in tx]
    fresh_ty = list(ty)
    fresh_ex = [list(r) for r in ex]
    ns = {}
    with contextlib.redirect_stdout(sys.stderr):
        exec(compiled_code, ns)
        return _to_list(ns["predict"](train_x=fresh_tx, train_y=fresh_ty, eval_x=fresh_ex, seed=seed))


def _invoke_with_timeout(tx, ty, ex, seconds):
    signal.setitimer(signal.ITIMER_REAL, max(0.001, seconds))
    try:
        return _invoke(tx, ty, ex)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


# 1. Main candidate evaluation (isolated timing)
t0 = time.monotonic()
try:
    raw_predictions = _invoke_with_timeout(train_x, train_y, eval_x, timeout_seconds)
except ProbeTimeoutError:
    raise TimeoutError(f"Candidate execution exceeded timeout ({timeout_seconds}s)")
main_duration = round(time.monotonic() - t0, 3)

predictions = _to_list(raw_predictions)
n = len(eval_x)
protocol_status = "passed"
protocol_reason = None

# 2. Protocol invariance probe (bounded calls and unified probe budget)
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
            protocol_reason = (
                f"Protocol check inconclusive: probe budget exhausted ({probe_budget}s) before completing all checks"
            )
            break

        try:
            probe_res = _invoke_with_timeout(train_x, train_y, probe_ex, remaining)
        except ProbeTimeoutError:
            protocol_status = "inconclusive"
            protocol_reason = f"Protocol check inconclusive: probe step timed out (budget {probe_budget}s, elapsed {round(time.monotonic() - probe_start, 2)}s)"
            break
        except Exception as exc:
            protocol_status = "violated"
            protocol_reason = f"Protocol violation: candidate crashed on probe input: {type(exc).__name__}: {exc}"
            break

        if check_type == "single":
            if not probe_res or probe_res[0] != expected[0]:
                protocol_status = "violated"
                protocol_reason = f"Protocol violation: batch dependency detected on eval_x (single-sample prediction at index {idx} differs from batch prediction: {probe_res[0] if probe_res else None} != {expected[0]})"
                break
        elif check_type in ("subbatch_1", "subbatch_2"):
            part_name = "first-half" if check_type == "subbatch_1" else "second-half"
            if probe_res != expected:
                protocol_status = "violated"
                protocol_reason = f"Protocol violation: batch dependency detected on eval_x ({part_name} sub-batch prediction differs from full batch)"
                break
        elif check_type == "reversal":
            if probe_res[::-1] != expected[::-1]:
                protocol_status = "violated"
                protocol_reason = "Protocol violation: batch dependency detected on eval_x (reversed eval_x predictions do not match reversed batch predictions)"
                break

if protocol_status != "passed" and protocol_reason:
    sys.stderr.write(f"[{protocol_status.upper()}] {protocol_reason}\n")

print(
    json.dumps(
        {
            "predictions": predictions,
            "duration_seconds": main_duration,
            "protocol_status": protocol_status,
            "protocol_reason": protocol_reason,
        },
        allow_nan=False,
    )
)
