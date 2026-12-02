"""Launch or monitor autonomous research campaigns.

Subcommands
-----------
launch   Create (or replay) a campaign and optionally monitor it.
monitor  Read-only: poll an existing program without creating anything.

Database selection follows the same rule as ResearchProgramWorker:
  primary = product_database_url or database_url
  execution = database_url
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import get_settings  # noqa: E402
from src.research_programs.datasets.gas_sensor_drift import mission  # noqa: E402
from src.research_programs.repository import ProgramRepository  # noqa: E402
from src.research_programs.schemas import ProgramRequest  # noqa: E402

PROJECT_ID = "prj_b02348246b8a4192873a783038632bbe"
ACTOR_ID = "campaign_lead"


def get_program_repository() -> ProgramRepository:
    """Use the same database resolution as ResearchProgramWorker."""
    settings = get_settings()
    database_url = settings.product_database_url or settings.database_url
    execution_database_url = settings.database_url
    return ProgramRepository(database_url, execution_database_url)


def format_experiment(i: int, exp: dict) -> str:
    """Format a single experiment entry with correct metric extraction."""
    res = exp.get("result") or {}
    quality_status = res.get("quality_status") or exp.get("status") or "pending"
    best_round = res.get("best_round")
    rounds = res.get("rounds") or []

    # Find the exact best round data — never fall back to the last round
    best_round_data = None
    if best_round is not None:
        best_round_data = next((r for r in rounds if r.get("round") == best_round), None)

    if best_round_data:
        val_acc = best_round_data.get("metrics", {}).get("mean")
        val_f1 = best_round_data.get("diagnostics", {}).get("macro_f1", {}).get("mean")
        val_acc_str = f"{val_acc:.4f}" if isinstance(val_acc, (int, float)) else "N/A"
        val_f1_str = f"{val_f1:.4f}" if isinstance(val_f1, (int, float)) else "N/A"
        val_str = f"Val Acc={val_acc_str} F1={val_f1_str} (Round {best_round})"
    else:
        val_str = "Val Acc=N/A (no valid best round)"

    # Show latest round separately if it differs from best
    latest_str = ""
    if rounds and (best_round_data is None or best_round != rounds[-1].get("round")):
        latest = rounds[-1]
        l_acc = latest.get("metrics", {}).get("mean")
        if isinstance(l_acc, (int, float)):
            latest_str = f" [Latest Round {latest.get('round')}: Acc={l_acc:.4f}]"

    # Separate final-test (holdout confirmation) if present
    final_test = res.get("final_test") or {}
    test_str = ""
    if final_test:
        t_acc = (final_test.get("metrics") or {}).get("mean")
        if isinstance(t_acc, (int, float)):
            test_str = f" Test Acc={t_acc:.4f}"

    source_kind = (exp.get("spec") or {}).get("source_kind") or res.get("source_kind")
    kind_str = f" [{source_kind}]" if source_kind else ""
    return f"      Exp #{i}{kind_str}: Status={quality_status} {val_str}{latest_str}{test_str}"


class LoggerTee:
    """Tee output to stdout and an optional log file."""

    def __init__(self, log_path: str | Path | None = None):
        self.log_path = Path(log_path).resolve() if log_path else None
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, *args, **kwargs):
        print(*args, **kwargs)
        if self.log_path:
            sep = kwargs.get("sep", " ")
            end = kwargs.get("end", "\n")
            text = sep.join(str(a) for a in args) + end
            try:
                with self.log_path.open("a", encoding="utf-8") as f:
                    f.write(text)
            except OSError:
                pass


def export_campaign_artifacts(program_id: str, project_id: str, output_dir: Path | str) -> dict:
    """Extract complete campaign results from DB and write campaign_summary.json and report.md."""
    from statistics import pstdev, stdev

    from src.experiments.design_analysis import (
        check_intended_vs_executed,
        classify_repair,
        extract_design_fingerprint,
    )
    from src.experiments.repository import ExperimentRepository

    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    settings = get_settings()
    repo = ProgramRepository(settings.product_database_url or settings.database_url)
    erepo = ExperimentRepository(settings.database_url)

    prog = repo.get(project_id, program_id)
    if not prog:
        return {}

    state = prog["state"]
    summary = {
        "program_id": prog["program_id"],
        "project_id": project_id,
        "status": prog["status"],
        "phase": state.get("phase"),
        "stop_reason": state.get("stop_reason"),
        "usage": state.get("usage"),
        "policy_events": state.get("policy_events", []),
        "baseline": state.get("baseline_result") or state.get("baseline_evaluation"),
        "cycles": [],
    }

    all_predictions = {}
    base_res = summary.get("baseline")
    if base_res and base_res.get("predictions"):
        all_predictions["baseline_nearest_centroid"] = base_res["predictions"]

    for i, c in enumerate(state.get("cycles", [])):
        cyc_data = {
            "cycle_index": i + 1,
            "question": c.get("question"),
            "literature_outcome": c.get("literature_outcome"),
            "experiments": [],
        }
        for exp_meta in c.get("experiments", []):
            job_id = exp_meta.get("job_id")
            if job_id:
                job = erepo.get(project_id=project_id, job_id=job_id)
                if job:
                    jstate = job.get("state", {})
                    spec = job.get("spec", {})
                    rounds_data = []
                    for r in jstate.get("rounds", []):
                        diag = r.get("diagnostics", {})
                        metrics = r.get("metrics", {})
                        round_num = r.get("round")
                        execs_data = []
                        valid_scores = []
                        for ex in r.get("executions", []):
                            seed_val = ex.get("seed")
                            acc = ex.get("accuracy")
                            if acc is not None:
                                valid_scores.append(acc)
                            execs_data.append(
                                {
                                    "seed": seed_val,
                                    "accuracy": acc,
                                    "macro_f1": ex.get("macro_f1"),
                                    "by_group": ex.get("by_group"),
                                    "fit_seconds": ex.get("fit_seconds"),
                                    "predict_seconds": ex.get("predict_seconds"),
                                    "duration_seconds": ex.get("duration_seconds"),
                                    "protocol_status": ex.get("protocol_status"),
                                    "protocol_reason": ex.get("protocol_reason"),
                                }
                            )
                            if ex.get("predictions") and seed_val is not None:
                                all_predictions[f"{job_id}_round{round_num}_seed{seed_val}"] = ex["predictions"]

                        acc_val = (metrics or {}).get("mean") if metrics else diag.get("accuracy", {}).get("mean")
                        f1_val = diag.get("macro_f1", {}).get("mean")
                        pop_std = pstdev(valid_scores) if len(valid_scores) >= 2 else 0.0
                        sample_std = stdev(valid_scores) if len(valid_scores) >= 2 else 0.0

                        code_str = r.get("code") or ""
                        design_fp = r.get("design_fingerprint") or extract_design_fingerprint(code_str)

                        ctrl_status = r.get("control_verification_status", "unverified")
                        verified_ctrl = ctrl_status == "verified"

                        if round_num == 1:
                            repair_type = r.get("repair_type", "initial_design")
                            drift_reason = r.get("design_drift_reason")
                            intended_desc = spec.get("method_description")
                            matches, mismatch_reason = check_intended_vs_executed(intended_desc, design_fp)
                            if not matches:
                                ctrl_status = "unverified"
                                verified_ctrl = False
                                if not drift_reason:
                                    drift_reason = mismatch_reason
                        else:
                            prev_fp = rounds_data[-1]["design_fingerprint"] if rounds_data else {}
                            calc_repair, calc_reason = classify_repair(prev_fp, design_fp)
                            repair_type = r.get("repair_type") or calc_repair
                            drift_reason = r.get("design_drift_reason") or calc_reason
                            if repair_type == "design_revision":
                                ctrl_status = "unverified"
                                verified_ctrl = False
                            else:
                                ctrl_status = r.get(
                                    "control_verification_status",
                                    rounds_data[-1].get("control_verification_status", "unverified")
                                    if rounds_data
                                    else "unverified",
                                )
                                verified_ctrl = ctrl_status == "verified"

                        rounds_data.append(
                            {
                                "round": round_num,
                                "status": r.get("status"),
                                "decision": r.get("decision"),
                                "protocol_status": r.get("protocol_status"),
                                "error": r.get("error"),
                                "accuracy": acc_val,
                                "macro_f1": f1_val,
                                "seed_pstdev": pop_std,
                                "seed_stdev": sample_std,
                                "by_group": {
                                    g: v.get("accuracy", {}).get("mean") for g, v in diag.get("by_group", {}).items()
                                }
                                if diag.get("by_group")
                                else {},
                                "duration_seconds": diag.get("duration_seconds", {}).get("mean"),
                                "repair_type": repair_type,
                                "design_revision_index": r.get("design_revision_index", 1),
                                "design_drift_reason": drift_reason,
                                "control_verification_status": ctrl_status,
                                "verified_control": verified_ctrl,
                                "design_fingerprint": design_fp,
                                "executed_mechanism": design_fp.get("summary") or r.get("core_mechanism"),
                                "core_mechanism": r.get("core_mechanism"),
                                "auxiliary_techniques": r.get("auxiliary_techniques"),
                                "baseline_differentiation": r.get("baseline_differentiation"),
                                "code_hash": r.get("code_hash"),
                                "ast_fingerprint": r.get("ast_fingerprint"),
                                "code": code_str,
                                "executions": execs_data,
                            }
                        )

                    raw_best_rnd = jstate.get("best_round")
                    best_rnd = int(raw_best_rnd) if raw_best_rnd is not None else None

                    if best_rnd is not None:
                        best_rnd_data = next((rnd for rnd in rounds_data if rnd["round"] == best_rnd), {})
                        has_design_revision = any(
                            rnd.get("repair_type") == "design_revision"
                            for rnd in rounds_data
                            if rnd.get("round", 1) <= best_rnd
                        )
                        executed_mechanism_summary = best_rnd_data.get("executed_mechanism")
                        ctrl_status_exp = (
                            "unverified"
                            if has_design_revision
                            else jstate.get(
                                "control_verification_status",
                                best_rnd_data.get("control_verification_status", "unverified"),
                            )
                        )
                    else:
                        best_rnd_data = {}
                        has_design_revision = any(rnd.get("repair_type") == "design_revision" for rnd in rounds_data)
                        executed_mechanism_summary = "No valid round completed (All rounds failed)"
                        ctrl_status_exp = "unverified"

                    verified_control_exp = ctrl_status_exp == "verified"

                    cyc_data["experiments"].append(
                        {
                            "job_id": job_id,
                            "status": job.get("status"),
                            "stop_reason": jstate.get("stop_reason"),
                            "source_kind": spec.get("source_kind", "exploratory"),
                            "intended_hypothesis": spec.get("hypothesis"),
                            "intended_method": spec.get("method_description"),
                            "ablation": exp_meta.get("ablation"),
                            "incumbent_comparison": exp_meta.get("incumbent_comparison"),
                            "control_verification_status": ctrl_status_exp,
                            "verified_control": verified_control_exp,
                            "has_design_revision": has_design_revision,
                            "best_round": best_rnd,
                            "executed_mechanism_summary": executed_mechanism_summary,
                            "rounds": rounds_data,
                        }
                    )
        summary["cycles"].append(cyc_data)

    summary["incumbent_model"] = state.get("incumbent_model")
    summary["nominated_job_id"] = state.get("nominated_job_id")
    summary["retrospective_analysis"] = {
        "provenance": "retrospective_ast_audit",
        "version": "1.0",
        "timestamp": datetime.now().isoformat(),
        "generated_at": datetime.now().isoformat(),
    }

    summary_file = out_dir / "campaign_summary.json"
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    if all_predictions:
        pred_file = out_dir / "predictions.json"
        with open(pred_file, "w", encoding="utf-8") as f:
            json.dump(all_predictions, f, indent=2)

    report_lines = [
        f"# Báo Cáo Nghiên Cứu Tự Động: Campaign {program_id}",
        "",
        f"- **Project ID**: `{project_id}`",
        f"- **Status**: `{prog['status']}`",
        f"- **Stop Reason**: `{state.get('stop_reason')}`",
        f"- **Usage**: {summary['usage']}",
        f"- **Nominated Job ID**: `{state.get('nominated_job_id') or 'None'}`",
        "",
        "## 1. Baseline Đã Đăng Ký & Incumbent",
    ]
    base = summary.get("baseline")
    if base:
        bm = base.get("validation_metrics", {})
        report_lines.extend(
            [
                f"- **Baseline Type**: `{base.get('baseline_type')}`",
                f"- **Baseline Accuracy**: `{bm.get('accuracy'):.4f}`",
                f"- **Baseline Macro-F1**: `{bm.get('macro_f1'):.4f}`",
                f"- **Baseline Protocol**: `{base.get('protocol_status')}`",
            ]
        )
    else:
        report_lines.append("- *Chưa ghi nhận dữ liệu baseline.*")

    inc = state.get("incumbent_model")
    if inc:
        report_lines.extend(
            [
                f"- **Incumbent Model**: `{inc.get('job_id')}` (Score: `{inc.get('score')}`)",
                f"  - *Hypothesis*: {inc.get('hypothesis')}",
                f"  - *Method*: {inc.get('method_description')}",
            ]
        )

    report_lines.extend(["", "## 2. Diễn Biến Các Chu Kỳ Nghiên Cứu"])
    for cyc in summary["cycles"]:
        lit = cyc.get("literature_outcome") or {}
        lit_str = f"Outcome={lit.get('outcome')}" if isinstance(lit, dict) else str(lit)
        if isinstance(lit, dict) and lit.get("category"):
            lit_str += f", Category={lit.get('category')}"
        if isinstance(lit, dict) and lit.get("reason"):
            lit_str += f" ({lit.get('reason')})"
        report_lines.extend(
            [
                f"\n### Chu kỳ #{cyc['cycle_index']}",
                f"- **Câu hỏi**: {cyc.get('question')}",
                f"- **Literature Outcome**: `{lit_str}`",
            ]
        )
        for exp in cyc["experiments"]:
            v_ctrl = exp.get("verified_control", True)
            if not v_ctrl:
                v_str = "Exploratory Pipeline Comparison (Design Shift Detected)"
            elif exp.get("source_kind") == "gap_backed":
                v_str = "Verified Controlled Ablation"
            else:
                v_str = "Exploratory Pipeline Comparison"
            report_lines.append(
                f"\n#### Experiment `{exp['job_id']}` (Status: `{exp['status']}`, Stop: `{exp['stop_reason']}`)"
            )
            report_lines.append(f"- **Experiment Type**: `{v_str}` [{exp.get('source_kind', 'exploratory')}]")
            if exp.get("best_round") is not None:
                report_lines.append(
                    f"- **Executed Mechanism (Best Round {exp.get('best_round')})**: `{exp.get('executed_mechanism_summary')}`"
                )
            else:
                report_lines.append(
                    f"- **Executed Mechanism**: *{exp.get('executed_mechanism_summary', 'No valid round completed')}*"
                )

            if exp.get("ablation") and any(exp["ablation"].values()):
                abl = exp["ablation"]
                report_lines.append(
                    f"- *Ablation Spec*: Control=`{abl.get('control_reference')}`, Manipulated=`{abl.get('manipulated_factor')}`, Falsification=`{abl.get('falsification_criteria')}`"
                )
            if exp.get("incumbent_comparison"):
                ic = exp["incumbent_comparison"]
                delta_str = (
                    f"{ic.get('delta_vs_incumbent'):+.4f}" if ic.get("delta_vs_incumbent") is not None else "N/A"
                )
                report_lines.append(
                    f"- *Incumbent Comparison*: Score=`{ic.get('candidate_score')}` vs Incumbent `{ic.get('incumbent_score')}` (Delta: `{delta_str}`), Status=`{ic.get('hypothesis_status')}`"
                )

            report_lines.append("\n##### Chi Tiết Từng Round Thực Nghiệm:")
            for r in exp["rounds"]:
                repair_tag = f" [{r.get('repair_type')}]" if r.get("repair_type") else ""
                acc_str = f"{r['accuracy']:.4f}" if r.get("accuracy") is not None else "N/A"
                f1_str = f"{r['macro_f1']:.4f}" if r.get("macro_f1") is not None else "N/A"
                std_str = (
                    f" (pstdev=±{r['seed_pstdev']:.2%}, sdev=±{r['seed_stdev']:.2%})"
                    if r.get("accuracy") is not None and r.get("seed_pstdev")
                    else ""
                )
                report_lines.append(
                    f"- **Round {r.get('round')}{repair_tag}**: Status=`{r.get('status')}`, Decision=`{r.get('decision')}`, Acc=`{acc_str}`{std_str}, F1=`{f1_str}`"
                )
                report_lines.append(f"  - *Executed Mechanism*: `{r.get('executed_mechanism')}`")
                if r.get("core_mechanism"):
                    report_lines.append(f"  - *Core*: {r.get('core_mechanism')}")
                if r.get("error"):
                    err_clean = r["error"].replace("\n", " ")[:200]
                    report_lines.append(f"  - *Error*: `{err_clean}`")
                if r.get("design_drift_reason"):
                    report_lines.append(f"  - *Design Drift Reason*: `{r['design_drift_reason']}`")
                if r.get("code_hash"):
                    report_lines.append(f"  - *Code Hash*: `{r['code_hash'][:16]}`")

                if r.get("executions"):
                    report_lines.append("  - *Executions per seed*:")
                    for ex in r["executions"]:
                        report_lines.append(
                            f"    - Seed {ex.get('seed')}: Acc={ex.get('accuracy')}, F1={ex.get('macro_f1')}, Fit={ex.get('fit_seconds')}s, Pred={ex.get('predict_seconds')}s, Protocol={ex.get('protocol_status')}"
                        )

    report_file = out_dir / "report.md"
    with open(report_file, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines) + "\n")

    return summary


def monitor_loop(
    program_id: str,
    duration_seconds: int = 180,
    *,
    project_id: str = PROJECT_ID,
    log_file: str | None = None,
    output_dir: Path | str | None = None,
):
    tee = LoggerTee(log_file)
    log = tee.write
    repo = get_program_repository()
    log(f"\n👀 Monitoring program {program_id} (project {project_id}) for up to {duration_seconds}s...")
    if log_file:
        log(f"📝 Logging monitor output to: {log_file}")

    start_time = time.time()
    last_phase = None
    last_cycle_len = 0
    last_status = None
    last_retry_count = 0
    last_lit_retries = 0
    last_review_job_id = None
    last_policy_events_count = 0
    last_exp_count = 0

    while time.time() - start_time < duration_seconds:
        prog = repo.get(project_id, program_id)
        if not prog:
            log("❌ Program not found!")
            break

        status = prog["status"]
        state = prog["state"]
        phase = state.get("phase")
        cycles = state.get("cycles", [])
        usage = state.get("usage", {})
        errors = state.get("errors", [])
        retry_count = sum(1 for e in errors if e.get("phase") == phase)
        policy_events = state.get("policy_events", [])

        # Compute current_cycle before checking changed condition
        current_cycle = cycles[-1] if cycles else None
        lit_retries = current_cycle.get("literature_retries", 0) if current_cycle else 0
        review_job_id = current_cycle.get("review_job_id") if current_cycle else None
        exp_count = len(current_cycle.get("experiments", [])) if current_cycle else 0

        # Detect changes — phase, cycles, status, error count, literature retry, review job ID, policy events, or experiments
        changed = (
            phase != last_phase
            or len(cycles) != last_cycle_len
            or status != last_status
            or retry_count != last_retry_count
            or lit_retries != last_lit_retries
            or review_job_id != last_review_job_id
            or len(policy_events) != last_policy_events_count
            or exp_count != last_exp_count
        )
        if changed:
            last_phase = phase
            last_cycle_len = len(cycles)
            last_status = status
            last_retry_count = retry_count
            last_lit_retries = lit_retries
            last_review_job_id = review_job_id
            last_policy_events_count = len(policy_events)
            last_exp_count = exp_count

            log("\n" + "=" * 75)
            log(
                f"⏱️  [{datetime.now().strftime('%H:%M:%S')}] Program {program_id} "
                f"| Status: {status.upper()} | Phase: {phase.upper()}"
            )
            log(
                f"📊 Usage: Questions={usage.get('questions', 0)}, "
                f"Experiments={usage.get('experiments', 0)}, "
                f"AdvisorCalls={usage.get('advisor_calls', 0)}"
            )

            if policy_events:
                log("📜 Policy Events Timeline:")
                for pe in policy_events[-3:]:
                    eff = pe.get("effective", "N/A")
                    rsn = pe.get("reason", "N/A")
                    c_info = f" (cycle #{pe['cycle']})" if "cycle" in pe else ""
                    d_val = pe.get("delay_seconds")
                    d_info = f", delay={d_val}s" if d_val is not None else ""
                    r_info = f" [retry #{pe['retry']}{d_info}]" if "retry" in pe else ""
                    log(f"   - {eff}: {rsn}{c_info}{r_info}")

            baseline_res = state.get("baseline_result") or state.get("baseline_evaluation")
            if baseline_res:
                b_metrics = baseline_res.get("validation_metrics", {})
                b_acc = b_metrics.get("accuracy")
                b_f1 = b_metrics.get("macro_f1")
                b_type = baseline_res.get("baseline_type", "nearest_centroid")
                b_acc_str = f"{b_acc:.4f}" if isinstance(b_acc, (int, float)) else "N/A"
                b_f1_str = f"{b_f1:.4f}" if isinstance(b_f1, (int, float)) else "N/A"
                fit_sec = baseline_res.get("fit_seconds")
                pred_sec = baseline_res.get("predict_seconds")
                time_str = f", Fit={fit_sec:.3f}s, Predict={pred_sec:.3f}s" if isinstance(fit_sec, (int, float)) else ""
                log(
                    f"📌 Registered Baseline [{b_type}]: Val Acc={b_acc_str} F1={b_f1_str}{time_str} Protocol={baseline_res.get('protocol_status', 'N/A')}"
                )

            if current_cycle:
                c_num = current_cycle.get("number")
                q = current_cycle.get("question", "N/A")
                domain = current_cycle.get("literature_context", {}).get("domain_terms", [])
                policy_score = current_cycle.get("literature_context", {}).get("min_embedding_score")
                policy_supporting = current_cycle.get("literature_context", {}).get("required_supporting")
                log(f"📌 Cycle #{c_num}:")
                log(f"   Question: {q}")
                log(f"   Domain terms: {domain}")
                if policy_score is not None or policy_supporting is not None:
                    log(f"   Policy: min_embedding={policy_score} required_supporting={policy_supporting}")
                if review_job_id:
                    log(f"   Review Job ID: {review_job_id}")
                if lit_retries > 0:
                    log(f"   Literature Retries: {lit_retries}")

                lit_outcome = current_cycle.get("literature_outcome")
                if lit_outcome:
                    if isinstance(lit_outcome, dict):
                        out_str = lit_outcome.get("outcome", "unknown")
                        blk_str = f" (blocked: {lit_outcome['blocked']})" if lit_outcome.get("blocked") else ""
                        log(f"   Literature Outcome: {out_str}{blk_str}")
                        diag = lit_outcome.get("diagnostics")
                        if isinstance(diag, dict) and diag:
                            log("   Screening Diagnostics:")
                            log(f"      - Reason: {diag.get('reason')}")
                            log(
                                f"      - Papers: {diag.get('received', 0)} received, "
                                f"{diag.get('embedding_passed', 0)} passed embedding threshold "
                                f"(min_score={diag.get('min_embedding_score')})"
                            )
                            log(
                                f"      - Coverage: {diag.get('direct', 0)} direct, "
                                f"{diag.get('supporting', 0)} supporting "
                                f"(required_supporting={diag.get('required_supporting')})"
                            )
                    else:
                        log(f"   Literature Outcome: {lit_outcome}")

                gaps = current_cycle.get("gaps", [])
                if gaps:
                    log(f"   🔬 Research Gaps Found: {len(gaps)}")
                    for g in gaps:
                        log(f"      - [{g.get('gap_id')}] {g.get('title')}")

                exps = current_cycle.get("experiments", [])
                if exps:
                    log(f"   🧪 Experiments: {len(exps)}")
                    for i, exp in enumerate(exps, 1):
                        log(format_experiment(i, exp))

            if errors:
                log(f"⚠️  Recorded Errors: {len(errors)}")
                for err in errors[-2:]:
                    log(f"   - {err.get('type')}: {err.get('message', '')[:120]}")
            log("=" * 75)

        if status in ("completed", "stopped", "resource_blocked", "failed", "paused", "cancelled"):
            log(f"\n🏁 Program finished with status: {status}")
            if state.get("stop_reason"):
                log(f"   Stop reason: {state.get('stop_reason')}")
            if state.get("blocked_reason"):
                log(f"   Blocked reason: {state.get('blocked_reason')}")
            if output_dir:
                try:
                    export_campaign_artifacts(program_id, project_id, output_dir)
                    log(f"📦 Artifacts exported successfully to: {output_dir}")
                except Exception as e:
                    log(f"⚠️ Failed to export artifacts: {e}")
            break

        time.sleep(3)


def cmd_launch(args):
    repo = get_program_repository()
    if getattr(args, "mission_file", None):
        mission_path = Path(args.mission_file).resolve()
        if not mission_path.is_file():
            print(f"❌ Mission file not found: {mission_path}", file=sys.stderr)
            sys.exit(1)
        req = ProgramRequest.model_validate_json(mission_path.read_text(encoding="utf-8"))
    else:
        req = mission()
    print("📋 Launching Autonomous Research Campaign with Mission:")
    print(f"   Objective: {req.objective}")
    print(f"   Domain terms: {req.literature_domain_terms}")
    print(f"   Completion policy: {req.completion_policy}")
    print(f"   Continue on failure: {req.continue_on_failure}")
    print(f"   Max literature retries: {req.max_literature_retries}")
    print(f"   Max questions: {req.max_questions}")
    print(f"   Max experiments: {req.max_experiments}")
    print(
        f"   Literature policy: min_embedding={req.literature_min_embedding_score}, "
        f"required_supporting={req.literature_required_supporting}"
    )
    print(f"   Allow exploratory: {req.allow_exploratory}")
    print(f"   Idempotency key: {args.idempotency_key}")

    program = repo.create(args.project_id, ACTOR_ID, req, args.idempotency_key)
    print(f"\n🚀 Program Active: {program['program_id']} (status={program['status']})")

    if not args.no_monitor:
        kwargs = {}
        if getattr(args, "log_file", None):
            kwargs["log_file"] = args.log_file
        output_dir = getattr(args, "output_dir", None)
        if not output_dir and getattr(args, "mission_file", None):
            output_dir = Path(args.mission_file).parent
        if output_dir:
            kwargs["output_dir"] = output_dir
        monitor_loop(
            program["program_id"],
            duration_seconds=args.duration,
            project_id=program["project_id"],
            **kwargs,
        )


def cmd_monitor(args):
    repo = get_program_repository()
    prog = repo.get(args.project_id, args.program_id)
    if not prog:
        print(f"❌ Program {args.program_id} not found in project {args.project_id}.", file=sys.stderr)
        sys.exit(1)
    kwargs = {}
    if getattr(args, "log_file", None):
        kwargs["log_file"] = args.log_file
    output_dir = getattr(args, "output_dir", None)
    if output_dir:
        kwargs["output_dir"] = output_dir
    monitor_loop(
        args.program_id,
        duration_seconds=args.duration,
        project_id=args.project_id,
        **kwargs,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Launch or monitor autonomous research campaigns.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # launch
    launch_parser = subparsers.add_parser("launch", help="Create (or replay) a campaign and optionally monitor it.")
    launch_parser.add_argument("--project-id", default=PROJECT_ID, help="Project ID (default: Gas pilot project)")
    launch_parser.add_argument(
        "--mission-file",
        default=None,
        help="Path to custom mission JSON file (e.g. data/research/.../mission.pilot.json). Defaults to built-in gas mission.",
    )
    launch_parser.add_argument(
        "--idempotency-key",
        default="gas-drift-pilot-recovery",
        help="Idempotency key for campaign creation (default: gas-drift-pilot-recovery)",
    )
    launch_parser.add_argument("--duration", type=int, default=180, help="Monitor duration in seconds (default: 180)")
    launch_parser.add_argument("--no-monitor", action="store_true", help="Create only, do not monitor afterwards")
    launch_parser.add_argument(
        "--log-file",
        default=None,
        help="Save monitor output to log file (e.g. logs/campaign_monitor.log)",
    )
    launch_parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory to save exported campaign artifacts (defaults to mission file parent dir)",
    )
    launch_parser.set_defaults(func=cmd_launch)

    # monitor
    monitor_parser = subparsers.add_parser("monitor", help="Read-only: poll an existing program status.")
    monitor_parser.add_argument("--program-id", required=True, help="Program ID to monitor")
    monitor_parser.add_argument("--project-id", default=PROJECT_ID, help="Project ID (default: Gas pilot project)")
    monitor_parser.add_argument("--duration", type=int, default=180, help="Monitor duration in seconds (default: 180)")
    monitor_parser.add_argument(
        "--log-file",
        default=None,
        help="Save monitor output to log file (e.g. logs/campaign_monitor.log)",
    )
    monitor_parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory to save exported campaign artifacts",
    )
    monitor_parser.set_defaults(func=cmd_monitor)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
