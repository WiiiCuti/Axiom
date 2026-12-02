"""Axiom   main   module."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.e2e_suite.harness import ApiClient, FeatureDisabledError, Recorder  # noqa: E402
from tests.e2e_suite.scenarios import SCENARIOS, Ctx  # noqa: E402
from tests.e2e_suite.tracker import Tracker, print_timing_summary, timing_tables  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-5s  %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stdout,
)
for noisy in ("httpx", "httpcore", "urllib3", "asyncio"):
    logging.getLogger(noisy).setLevel(logging.WARNING)
log = logging.getLogger("e2e")


async def run_suite(args: argparse.Namespace) -> dict[str, Any]:
    tracker = Tracker()
    recorder = Recorder()
    client = ApiClient(args.base_url, tracker, recorder)
    ctx = Ctx(
        client=client,
        recorder=recorder,
        tracker=tracker,
        topic=args.topic,
        max_results=args.papers,
        execution_mode=args.mode,
        poll_timeout=args.poll_timeout,
    )

    only = {value.strip().upper() for value in args.only.split(",") if value.strip()} if args.only else set()
    skip = {value.strip().upper() for value in args.skip.split(",") if value.strip()} if args.skip else set()

    log.info("=" * 92)
    log.info("  E2E SUITE — %s", args.base_url)
    log.info("  topic=%r papers=%s mode=%s run=%s", args.topic, args.papers, args.mode, ctx.run_id)
    log.info("=" * 92)

    scenario_results: list[dict[str, Any]] = []
    try:
        for title, function in SCENARIOS:
            scenario_id = title.split()[0].upper()
            if (only and scenario_id not in only) or scenario_id in skip:
                recorder.skip(title, "bị lọc bởi --only/--skip")
                continue
            recorder.scenario = title
            log.info("")
            log.info("▶ %s", title)
            started = time.perf_counter()
            failure = ""
            try:
                with tracker.span(f"scenario:{scenario_id}", "scenario"):
                    await function(ctx)
            except FeatureDisabledError as exc:
                recorder.skip(title, f"feature flag đang tắt ({exc})")
            except Exception as exc:  # noqa: BLE001 — một kịch bản hỏng không được giết cả lượt
                failure = f"{type(exc).__name__}: {exc}"
                log.exception("Kịch bản %s vỡ", title)
                recorder.bug(
                    f"Kịch bản {title} ném exception",
                    severity="blocker",
                    where=title,
                    evidence=failure,
                    hint="Exception không bắt được ở tầng E2E thường là hợp đồng API đã đổi mà client chưa theo.",
                )
            scenario_results.append(
                {
                    "id": scenario_id,
                    "title": title,
                    "seconds": round(time.perf_counter() - started, 2),
                    "failure": failure,
                }
            )
    finally:
        await client.aclose()

    return {
        "base_url": args.base_url,
        "topic": args.topic,
        "run_id": ctx.run_id,
        "project_id": ctx.project_id,
        "job_id": ctx.job_id,
        "graph_version_id": ctx.graph_version_id,
        "corpus_version_id": ctx.corpus_version_id,
        "scenarios": scenario_results,
        "checks": [
            {
                "scenario": check.scenario,
                "name": check.name,
                "ok": check.ok,
                "detail": check.detail,
                "severity": check.severity,
            }
            for check in recorder.checks
        ],
        "bugs": [
            {
                "title": bug.title,
                "scenario": bug.scenario,
                "severity": bug.severity,
                "where": bug.where,
                "evidence": bug.evidence,
                "hint": bug.hint,
            }
            for bug in recorder.bugs
        ],
        "skipped": recorder.skipped,
        "slow_routes": client.slowest_routes(),
        "_tracker": tracker,
        "_recorder": recorder,
    }


def build_report(outcome: dict[str, Any], wall_clock: float) -> str:
    tracker: Tracker = outcome["_tracker"]
    checks = outcome["checks"]
    bugs = outcome["bugs"]
    passed = sum(1 for check in checks if check["ok"])
    blocking = [check for check in checks if not check["ok"] and check["severity"] in {"blocker", "major"}]

    lines = [
        "# E2E Suite — toàn hệ thống",
        "",
        f"- **Thời điểm**: {datetime.now(UTC).isoformat(timespec='seconds')}",
        f"- **Backend**: {outcome['base_url']}",
        f"- **Wall clock**: {wall_clock:.1f}s",
        f"- **Checks**: {passed}/{len(checks)} đạt · {len(blocking)} lỗi chặn/nghiêm trọng",
        f"- **Bug ghi nhận**: {len(bugs)}",
        f"- **Project**: `{outcome.get('project_id')}` · **Job**: `{outcome.get('job_id')}`",
        "",
        "## 1. Bug phát hiện",
        "",
    ]
    if bugs:
        lines += ["| Mức | Bug | Ở đâu | Bằng chứng |", "|---|---|---|---|"]
        order = {"blocker": 0, "major": 1, "minor": 2}
        for bug in sorted(bugs, key=lambda item: order.get(item["severity"], 3)):
            evidence = bug["evidence"].replace("\n", " ")[:200].replace("|", "\\|")
            lines.append(f"| {bug['severity']} | {bug['title']} | `{bug['where']}` | {evidence} |")
        lines += ["", "### Gợi ý xử lý", ""]
        for bug in bugs:
            if bug["hint"]:
                lines.append(f"- **{bug['title']}** — {bug['hint']}")
    else:
        lines.append("Không phát hiện bug nào trong lượt chạy này.")

    lines += ["", "## 2. Kết quả từng kịch bản", "", "| Kịch bản | Thời gian (s) | Kết quả |", "|---|---:|---|"]
    for scenario in outcome["scenarios"]:
        failed_here = [
            check
            for check in checks
            if check["scenario"].startswith(scenario["id"])
            and not check["ok"]
            and check["severity"] in {"blocker", "major"}
        ]
        verdict = scenario["failure"] or (f"{len(failed_here)} check hỏng" if failed_here else "OK")
        lines.append(f"| {scenario['title']} | {scenario['seconds']:.1f} | {verdict[:120]} |")

    lines += ["", "## 3. Chi tiết checks", "", "| | Kịch bản | Bước | Chi tiết |", "|---|---|---|---|"]
    for check in checks:
        icon = "✅" if check["ok"] else ("⚠️" if check["severity"] == "minor" else "❌")
        detail = check["detail"].replace("\n", " ")[:160].replace("|", "\\|")
        lines.append(f"| {icon} | {check['scenario']} | {check['name']} | {detail} |")

    if outcome["skipped"]:
        lines += ["", "## 4. Bị bỏ qua", ""]
        lines += [f"- {name} — {reason}" for name, reason in outcome["skipped"]]

    lines += ["", "## 5. Timing", ""] + timing_tables(tracker)

    lines += ["", "### Route chậm nhất", "", "| Route | Calls | Avg (s) | Max (s) | Lỗi |", "|---|---:|---:|---:|---:|"]
    for row in outcome["slow_routes"]:
        lines.append(
            f"| `{row['route']}` | {row['calls']} | {row['avg']:.2f} | {row['max']:.2f} | {row['errors'] or ''} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", default="http://localhost:8000/api/v1")
    parser.add_argument("--topic", default="federated learning non-IID data heterogeneity")
    parser.add_argument("--papers", type=int, default=10)
    parser.add_argument(
        "--mode",
        choices=("review", "autonomous"),
        default="review",
        help="review = đi qua mọi chốt HITL, autonomous = chạy thẳng",
    )
    parser.add_argument("--poll-timeout", type=float, default=900.0)
    parser.add_argument("--only", default="", help="Chỉ chạy các kịch bản này, vd: S01,S04")
    parser.add_argument("--skip", default="", help="Bỏ qua các kịch bản này, vd: S03,S06")
    parser.add_argument("--output", default="tests/e2e_results")
    args = parser.parse_args()

    started = time.perf_counter()
    outcome = asyncio.run(run_suite(args))
    wall_clock = time.perf_counter() - started

    tracker: Tracker = outcome["_tracker"]
    print_timing_summary(tracker, wall_clock)

    bugs = outcome["bugs"]
    blocking = [check for check in outcome["checks"] if not check["ok"] and check["severity"] in {"blocker", "major"}]
    log.info(
        "  Checks: %d/%d đạt · %d lỗi chặn · %d bug",
        sum(1 for check in outcome["checks"] if check["ok"]),
        len(outcome["checks"]),
        len(blocking),
        len(bugs),
    )
    for bug in bugs:
        log.error("  🐞 [%s] %s (%s)", bug["severity"], bug["title"], bug["where"])

    output_dir = Path(args.output) / f"suite-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "report.md").write_text(build_report(outcome, wall_clock), encoding="utf-8")
    (output_dir / "trace.json").write_text(
        json.dumps({"wall_clock": wall_clock, "spans": tracker.to_json()}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    payload = {key: value for key, value in outcome.items() if not key.startswith("_")}
    (output_dir / "result.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    log.info("  📁 Báo cáo: %s", output_dir / "report.md")

    return 1 if (blocking or any(bug["severity"] == "blocker" for bug in bugs)) else 0


if __name__ == "__main__":
    raise SystemExit(main())
