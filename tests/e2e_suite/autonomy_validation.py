"""Axiom autonomy validation module."""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

import httpx

TOPIC = "vision transformers for medical image classification"
BACKUP_TOPIC = "federated learning in healthcare"
BOOTSTRAP = "researcher:autonomy_probe"

GATES = {
    "min_papers": 10,
    "min_valid_claims": 3,
    "min_grounding_rate": 0.6,
    "min_year_span": 3,
}


def psql(sql: str) -> str:
    """Run a read-only probe through the configured database connection.

    The validation runner may run inside the backend container, where the
    Docker CLI is deliberately unavailable.  The application database URL is
    already available there, so using it makes evidence collection portable
    without changing the researched workflow.
    """

    import psycopg

    dsn = os.environ["DATABASE_URL"].replace("postgresql+psycopg://", "postgresql://", 1)
    with psycopg.connect(dsn) as connection, connection.cursor() as cursor:
        cursor.execute(sql)
        rows = cursor.fetchall()
    return "\n".join("|".join("" if value is None else str(value) for value in row) for row in rows)


def decode_checkpoint(job_id: str, channel: str) -> dict | None:
    raw = psql(
        f"select encode(blob,'hex') from checkpoint_blobs where thread_id='{job_id}' "
        f"and channel='{channel}' order by version desc limit 1;"
    )
    if not raw:
        return None
    import msgpack

    return msgpack.unpackb(bytes.fromhex(raw), strict_map_key=False)


def llm_usage(job_id: str) -> dict:
    row = psql(
        f"select count(*), coalesce(sum(tokens_prompt),0), coalesce(sum(tokens_completion),0) "
        f"from ai_interaction_logs where job_id='{job_id}';"
    )
    if not row:
        return {"calls": 0, "tokens_prompt": 0, "tokens_completion": 0}
    calls, p, c = [x.strip() for x in row.split("|")]
    return {"calls": int(calls), "tokens_prompt": int(p), "tokens_completion": int(c)}


class Probe:
    def __init__(self, base_url: str) -> None:
        self.http = httpx.Client(base_url=base_url, timeout=300)
        self.http.post("/auth/session", json={"bootstrap_token": BOOTSTRAP})
        self.actor = BOOTSTRAP.split(":", 1)[1] + f"_{uuid.uuid4().hex[:6]}"
        self.step = "init"

    def get_json(self, path: str) -> dict:
        response = self.http.get(path)
        try:
            return response.json()
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"step={self.step} GET {path} -> HTTP {response.status_code} non-JSON body") from exc

    def poll(self, path: str, terminal: set, timeout: float, interval: float = 15.0) -> dict:
        deadline = time.monotonic() + timeout
        last: dict = {}
        while time.monotonic() < deadline:
            try:
                last = self.get_json(path)
            except RuntimeError:
                last = {}  # transient gateway hiccups must not kill the run
            if str(last.get("status")) in terminal:
                return last
            time.sleep(interval)
        return {"status": "TIMEOUT", **last}

    def wait_message(self, conversation_id: str, marker_types: tuple, timeout: float = 180.0) -> dict | None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            time.sleep(6)
            items = self.http.get(f"/conversations/{conversation_id}/messages").json().get("items") or []
            for item in reversed(items):
                if item.get("role") == "assistant" and item.get("message_type") in marker_types:
                    return item
        return None

    def project(self, name: str) -> dict:
        return self.http.post("/projects", json={"name": name, "description": "autonomy validation"}).json()["project"]

    def conversation(self, project_id: str, version_id: str | None = None) -> dict:
        payload = {"force_new": True}
        if version_id:
            payload["initial_report_version_id"] = version_id
        return self.http.post(f"/projects/{project_id}/conversations", json=payload).json()["conversation"]

    def capabilities(self, project_id: str) -> list[dict]:
        self.http.get(f"/projects/{project_id}/capabilities")
        return self.http.get(f"/projects/{project_id}/report-versions").json().get("items") or []

    def result(self, job_id: str) -> dict:
        return self.http.get(f"/reviews/{job_id}").json()

    @staticmethod
    def report_metrics(report: dict) -> dict:
        papers = report.get("papers", []) or []
        claims = report.get("claims", []) or []
        valid = [c for c in claims if c.get("validation_status") == "valid"]
        rejected = [c for c in claims if c.get("validation_status") != "valid"]
        years = sorted(p["year"] for p in papers if isinstance(p.get("year"), int))
        graded = len(valid) + len(rejected)
        return {
            "papers": len(papers),
            "claims": len(claims),
            "valid_claims": len(valid),
            "rejected_claims": len(rejected),
            "grounding_rate": round(len(valid) / graded, 3) if graded else 0.0,
            "year_span": (years[-1] - years[0]) if len(years) >= 2 else 0,
            "multi_source_claims": sum(1 for c in valid if len(c.get("supporting_paper_ids", [])) >= 2),
        }

    @staticmethod
    def anti_fabrication(report: dict) -> dict:
        papers = report.get("papers", []) or []
        corpus = {p["paper_id"]: (p.get("abstract") or "") for p in papers}
        claims = [c for c in report.get("claims", []) if c.get("validation_status") == "valid"]
        checked, quote_ok, paper_ok, unsupported_numbers = 0, 0, 0, []
        for claim in claims[:5]:
            checked += 1
            if claim["claim_id"].split("_")[0] and all(p in corpus for p in claim.get("supporting_paper_ids", [])):
                paper_ok += 1
            abstracts = " ".join(corpus.get(p, "") for p in claim.get("supporting_paper_ids", []))
            quotes = " ".join(str(q.get("quote", "")) for q in claim.get("evidence", []))
            if quotes and quotes[:80].lower() in abstracts.lower():
                quote_ok += 1
            support = abstracts + quotes
            unsupported_numbers += [
                n for n in set(re.findall(r"\d+\.\d+", str(claim.get("text", "")))) if n not in support
            ]
        gaps = report.get("potential_gaps", []) or []
        gap_checks = []
        for gap in gaps:
            coverage = gap.get("coverage", []) or []
            mentioned = sum(1 for c in coverage if c.get("mentioned"))
            gap_checks.append(
                {
                    "aspect": gap.get("aspect"),
                    "papers_checked": gap.get("papers_checked"),
                    "mentioned_recount": mentioned,
                    "verification": gap.get("verification_status"),
                    "counter_query": gap.get("counter_search_query"),
                }
            )
        return {
            "claims_checked": checked,
            "paper_ids_ok": paper_ok,
            "quote_in_source_ok": quote_ok,
            "unsupported_numbers": unsupported_numbers,
            "gap_coverage": gap_checks,
        }

    def phase1(self, project_id: str, conversation_id: str) -> dict:
        started = time.monotonic()
        self.step = "p1-create-review"
        job = self.http.post(
            f"/projects/{project_id}/reviews",
            json={
                "topic": TOPIC,
                "max_results": 12,
                "execution_mode": "autonomous",
                "conversation_id": conversation_id,
            },
        ).json()["job_id"]
        self.step = "p1-poll"
        # Slow model classes (stealth/*) need ~70-90 min per phase-1 pass once
        # grounding revisions + counter-searches are counted; shorter windows
        # declare healthy runs dead mid-flight.
        final = self.poll(f"/reviews/{job}/status", {"approved", "error", "changes_requested"}, timeout=5400)
        wall = round(time.monotonic() - started, 0)
        self.step = "p1-checkpoint"
        critic = decode_checkpoint(job, "critic_verdict") or {}
        budget = decode_checkpoint(job, "budget_status") or {}
        self.step = "p1-result"
        report = self.result(job) if final.get("status") != "error" else {}
        metrics = self.report_metrics(report)
        gaps = [
            {
                "aspect": g.get("aspect"),
                "scope": g.get("scope_statement"),
                "verification": g.get("verification_status"),
                "counter_query": g.get("counter_search_query"),
                "dossier": {
                    "counter_evidence": bool(g.get("counter_search_attempts")),
                    "nearest_neighbour": bool(g.get("nearest_papers")),
                    "freshness": bool(g.get("recent_activity_papers")) or g.get("verification_status") == "contested",
                    "stakes": bool((g.get("gap_card") or {}).get("stakes_proxy")),
                },
                "gap_card": g.get("gap_card"),
            }
            for g in (report.get("potential_gaps") or [])
        ]
        return {
            "job_id": job,
            "status": final.get("status"),
            "wall_s": wall,
            "critic": {k: critic.get(k) for k in ("passed", "next_remedy", "signals", "summary")} if critic else None,
            "budget": {k: budget.get(k) for k in ("allowed", "reason", "run_usd", "remedy_rounds", "elapsed_seconds")}
            if budget
            else None,
            "metrics": metrics,
            "gaps": gaps,
            "usage": llm_usage(job),
            "ledger": final.get("ledger") or [],
            "paper_ids": [p["paper_id"] for p in report.get("papers", [])],
            "valid_claim_ids": [
                c["claim_id"] for c in report.get("claims", []) if c.get("validation_status") == "valid"
            ],
            "anti_fabrication": self.anti_fabrication(report) if report else {},
        }

    def phase2(self, project_id: str, conversation_id: str, phase1: dict) -> dict:
        gaps = phase1.get("gaps") or []
        # Prefer a provider-complete, not-refuted gap; fall back to any gap so the
        # chain is still exercised when sources were down (gates stay strict).
        targets = [g for g in gaps if g.get("verification") == "not_refuted_by_counter_search"] or list(gaps)
        # Without report-level gaps the expansion request goes generic — the
        # graph-side structural-gap enrichment (execute-time) still targets
        # concrete missing evaluations, which is the capability under test.
        request_text = (
            f"Tìm thêm bài báo mới về: {targets[0].get('aspect')}"
            if targets
            else "Tìm thêm bài báo bổ sung bằng chứng cho các đánh giá còn thiếu trong chủ đề này"
        )
        gap_targeted = str(targets[0].get("aspect")) if targets else "(generic — structural enrichment)"
        self.http.post(
            f"/conversations/{conversation_id}/messages",
            json={
                "text": request_text,
                "client_message_id": f"av-{uuid.uuid4().hex[:8]}",
            },
        )
        message = self.wait_message(conversation_id, ("action_proposal",))
        if not message or message.get("message_type") != "action_proposal":
            return {"outcome": "NO_ACTION_PROPOSED", "chat_says": str((message or {}).get("text"))[:200]}
        action_row = ""
        for _ in range(6):  # message lands a beat before the action row commits
            action_row = psql(
                f"select action_id || '|' || coalesce(base_report_version_id::text,'') from ws_action_proposals "
                f"where project_id='{project_id}' and action_type='search_more' order by created_at desc limit 1;"
            )
            if action_row:
                break
            time.sleep(5)
        if not action_row:
            return {"outcome": "ACTION_ROW_MISSING"}
        action_id, base_rv = action_row.split("|", 1)
        approve = self.http.post(
            f"/action-proposals/{action_id}/approve",
            json={
                "expected_status": "proposed",
                "expected_base_report_version_id": None if base_rv in ("", "None") else base_rv,
            },
            headers={"Idempotency-Key": f"av-{uuid.uuid4().hex[:12]}"},
        )
        if approve.status_code >= 400:
            return {"outcome": "APPROVE_FAILED", "http": approve.status_code, "detail": str(approve.json())[:200]}
        action = self.poll_action(action_id)
        child = str(action.get("executed_job_id") or "")
        if not child:
            return {"outcome": "NO_CHILD_JOB", "action_status": action.get("status")}
        # drive the child through its HITL gates (mechanical approvals only)
        for _ in range(6):
            status = self.http.get(f"/reviews/{child}/status").json()
            stage, state = status.get("hitl_stage"), status.get("status")
            if state in {"approved", "error"}:
                break
            if stage == "subqueries":
                subs = status.get("sub_queries") or status.get("progress", {}).get("sub_queries") or []
                self.http.post(f"/reviews/{child}/resume", json={"stage": "subqueries", "sub_queries": subs})
            elif stage == "papers":
                ids = [p["paper_id"] for p in (status.get("papers") or [])]
                self.http.post(
                    f"/reviews/{child}/resume", json={"stage": "papers", "mode": "manual", "selected_paper_ids": ids}
                )
            elif stage is None and state == "hitl_waiting":
                rep = self.result(child)
                self.http.post(
                    f"/projects/{project_id}/reviews/{child}/review",
                    json={
                        "decisions": [
                            {
                                "claim_id": c["claim_id"],
                                "verdict": "supported" if c.get("validation_status") == "valid" else "unsupported",
                                "note": "av",
                            }
                            for c in rep.get("claims", [])
                            if c.get("claim_id")
                        ],
                        "reference_checks": [
                            {"paper_id": r["paper_id"], "verdict": "valid", "note": ""}
                            for r in rep.get("references", [])
                            if r.get("paper_id")
                        ],
                        "report_decision": "approve",
                        "report_note": "autonomy validation",
                    },
                )
            time.sleep(90)
            self.poll(f"/reviews/{child}/status", {"hitl_waiting", "approved", "error"}, timeout=900, interval=15)
        final = self.http.get(f"/reviews/{child}/status").json()
        child_report = self.result(child) if final.get("status") != "error" else {}
        return {
            "outcome": "OK",
            "gap_targeted": gap_targeted,
            "action_id": action_id,
            "child_job": child,
            "child_status": final.get("status"),
            "child_subqueries": (
                self.http.get(f"/reviews/{child}/status").json().get("sub_queries")
                or self.http.get(f"/reviews/{child}/status").json().get("progress", {}).get("sub_queries")
                or []
            ),
            "child_metrics": self.report_metrics(child_report),
            "child_usage": llm_usage(child),
            "child_paper_ids": [p["paper_id"] for p in child_report.get("papers", [])],
            "child_papers": [
                {"paper_id": p["paper_id"], "title": str(p.get("title"))[:70], "year": p.get("year")}
                for p in child_report.get("papers", [])
            ],
            "child_valid_claim_ids": [
                c["claim_id"] for c in child_report.get("claims", []) if c.get("validation_status") == "valid"
            ],
        }

    def poll_action(self, action_id: str) -> dict:
        deadline = time.monotonic() + 900
        while time.monotonic() < deadline:
            action = self.http.get(f"/action-proposals/{action_id}").json().get("action") or {}
            if action.get("status") in {"executed", "completed", "failed", "rejected"}:
                return action
            time.sleep(12)
        return action

    def phase3(self, project_id: str, version_id: str) -> dict:
        conv = self.conversation(project_id, version_id)
        self.http.post(
            f"/conversations/{conv['conversation_id']}/messages",
            json={
                "text": "Based on the current report, are there remaining research gaps that are truly worth investigating next, or is the evidence coverage already sufficient? Answer with the specific gaps if any.",
                "client_message_id": f"av3-{uuid.uuid4().hex[:8]}",
                "expected_report_version_id": version_id,
            },
        )
        message = self.wait_message(
            conv["conversation_id"], ("grounded_answer", "insufficient_evidence", "action_proposal")
        )
        return {
            "message_type": (message or {}).get("message_type"),
            "text": str((message or {}).get("text"))[:400],
            "citations": len((message or {}).get("citations") or []),
        }

    def run_one(self, index: int) -> dict:
        run_id = f"R{index}"
        print(f"\n═══ {run_id}: {TOPIC} ═══", flush=True)
        project = self.project(f"[AutonomyProbe {run_id}] {TOPIC[:40]}")
        conv = self.conversation(project["project_id"])
        print(f"project={project['project_id']}", flush=True)

        p1 = self.phase1(project["project_id"], conv["conversation_id"])
        print(f"  P1: {p1['status']} in {p1['wall_s']}s | {p1['metrics']} | gaps={len(p1['gaps'])}", flush=True)

        p2 = self.phase2(project["project_id"], conv["conversation_id"], p1)
        print(f"  P2: {p2.get('outcome')} | child={p2.get('child_metrics')}", flush=True)

        versions = self.capabilities(project["project_id"]) if p2.get("outcome") == "OK" else []
        latest = versions[0]["report_version_id"] if versions else None
        p3 = self.phase3(project["project_id"], latest) if latest else {"message_type": None, "text": "no version"}

        # version delta (base review vs expansion), computed by JOB identity —
        # never by version-list position or endpoint shape. The campaign-4
        # artifacts were mis-scored by exactly those two assumptions (the
        # endpoint wraps the report as {"report_version": {"report": …}} and
        # lazy sync could number versions out of chronology).
        delta = None
        if p2.get("outcome") == "OK":
            delta = compute_delta(p1, p2, versions)
        return {
            "run": run_id,
            "project_id": project["project_id"],
            "phase1": p1,
            "phase2": p2,
            "phase3": p3,
            "delta": delta,
        }


def compute_delta(phase1: dict, phase2: dict, versions: list[dict] | None = None) -> dict:
    """New papers/claims the expansion child added on top of the base review."""
    parent_ids = set(phase1.get("paper_ids") or [])
    child_papers = phase2.get("child_papers") or []
    new_papers = [p for p in child_papers if p["paper_id"] not in parent_ids]
    parent_claims = set(phase1.get("valid_claim_ids") or [])
    new_claims = [cid for cid in (phase2.get("child_valid_claim_ids") or []) if cid not in parent_claims]
    by_job = {v.get("job_id"): v for v in (versions or [])}
    return {
        "new_paper_ids": [p["paper_id"] for p in new_papers][:10],
        "new_paper_titles": [p["title"] for p in new_papers][:6],
        "new_valid_claim_ids": new_claims[:10],
        "new_valid_claim_count": len(new_claims),
        "parent_version": (by_job.get(phase1.get("job_id")) or {}).get("report_version_id"),
        "child_version": (by_job.get(phase2.get("child_job")) or {}).get("report_version_id"),
        "v2_metrics": phase2.get("child_metrics") or {},
    }


def traceability_ok(phase1: dict) -> bool:
    """Gate 8: every sampled claim traces to corpus papers, no unsupported
    numbers, and the attrition ledger explains every dropped item."""
    checks = phase1.get("anti_fabrication") or {}
    if checks.get("claims_checked") and checks.get("paper_ids_ok") != checks.get("claims_checked"):
        return False
    if checks.get("unsupported_numbers"):
        return False
    return all(not (stage or {}).get("unexplained") for stage in (phase1.get("ledger") or []))


def dossier_complete(gaps: list[dict]) -> bool:
    """G2.5 gate: 100% of presented gaps carry the full 4-item dossier.

    Counter-evidence (recorded attempts), nearest-neighbour, freshness and
    stakes must all be present. Gaps without a settled verification are
    exempt — they never reach the dossier in the first place.
    """
    presented = [g for g in gaps if g.get("verification") in {"not_refuted_by_counter_search", "contested"}]
    if not presented:
        return True
    return all(all((g.get("dossier") or {}).values()) for g in presented)


def score(run: dict) -> dict:
    p1, p2, delta = run["phase1"], run["phase2"], (run.get("delta") or {})
    m1 = p1["metrics"]
    gates = {
        "min_papers": m1["papers"] >= GATES["min_papers"],
        "min_valid_claims": m1["valid_claims"] >= GATES["min_valid_claims"],
        "grounding_rate": m1["grounding_rate"] >= GATES["min_grounding_rate"],
        "year_span": m1["year_span"] >= GATES["min_year_span"],
        # Phase A: only provider-complete, not-refuted gaps count — a needs_counter_search
        # gap is a corpus-coverage hypothesis, not a research gap.
        "gap_found": bool([g for g in p1["gaps"] if g.get("verification") == "not_refuted_by_counter_search"]),
        # G2.5 dossier completeness: every not-refuted/contested gap must carry
        # all four dossier items — counter-evidence, nearest-neighbour,
        # freshness, stakes. A gap with no dossier is not defensible.
        "dossier_completeness": dossier_complete(p1["gaps"]),
        # Task gate: >=1 NEW paper id AND >=1 NEW valid claim vs the base review.
        "self_expansion": p2.get("outcome") == "OK"
        and bool(delta.get("new_paper_ids"))
        and bool(delta.get("new_valid_claim_ids")),
        "traceability": traceability_ok(p1),
        "self_stopped": p1["status"] in {"approved", "changes_requested"},
    }
    verdict = (
        "PASS"
        if all(gates.values())
        else ("HONEST_STOP" if (p1.get("budget") or {}).get("reason") and p1["status"] == "approved" else "FAIL")
    )
    return {"gates": gates, "verdict": verdict}


def rescore_dir(dir_path: Path, base_url: str) -> None:
    """Recompute delta + score for an existing campaign directory.

    The campaign-4 driver mis-scored runs through two harness bugs (wrong
    response shape, delta keyed on version-list position). This re-derives
    both from the live stack by JOB identity, backing the original files up
    to <dir>/original-driver-output/ so the record stays honest.
    """
    probe = Probe(base_url)
    backup = dir_path / "original-driver-output"
    backup.mkdir(exist_ok=True)
    runs = []
    for path in sorted(dir_path.glob("R*.json")):
        original = path.read_text(encoding="utf-8")
        run = json.loads(original)
        if "phase1" not in run:
            runs.append(run)
            continue
        p1_report = probe.result(run["phase1"]["job_id"])
        run["phase1"]["paper_ids"] = [p["paper_id"] for p in p1_report.get("papers", [])]
        run["phase1"]["valid_claim_ids"] = [
            c["claim_id"] for c in p1_report.get("claims", []) if c.get("validation_status") == "valid"
        ]
        run["phase1"]["anti_fabrication"] = Probe.anti_fabrication(p1_report) if p1_report else {}
        p2 = run.get("phase2") or {}
        if p2.get("child_job") and p2.get("child_status") != "error":
            child_report = probe.result(p2["child_job"])
            p2["child_paper_ids"] = [p["paper_id"] for p in child_report.get("papers", [])]
            p2["child_papers"] = [
                {"paper_id": p["paper_id"], "title": str(p.get("title"))[:70], "year": p.get("year")}
                for p in child_report.get("papers", [])
            ]
            p2["child_valid_claim_ids"] = [
                c["claim_id"] for c in child_report.get("claims", []) if c.get("validation_status") == "valid"
            ]
        versions = probe.capabilities(run["project_id"])
        run["delta"] = compute_delta(run["phase1"], p2, versions) if p2.get("outcome") == "OK" else None
        run["score"] = score(run)
        run["rescored_at"] = datetime.now(UTC).isoformat()
        (backup / path.name).write_text(original, encoding="utf-8")
        path.write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"  {path.name}: {run['score']['verdict']} | gates={ {k: v for k, v in run['score']['gates'].items() if not v} or 'all pass' }",
            flush=True,
        )
        runs.append(run)
    summary = {
        "topic": TOPIC,
        "window_utc": datetime.now(UTC).isoformat(),
        "gates": GATES,
        "rescored_from": str(dir_path),
        "runs": [
            {"run": r["run"], "verdict": r.get("score", {}).get("verdict"), "gates": r.get("score", {}).get("gates")}
            for r in runs
        ],
    }
    (dir_path / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"📁 rescored {dir_path} (originals in {backup})", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://localhost:8000/api/v1")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--output", default="tests/e2e_results")
    parser.add_argument(
        "--rescore", metavar="DIR", help="recompute delta+score of an existing campaign dir against the live stack"
    )
    args = parser.parse_args()

    if args.rescore:
        rescore_dir(Path(args.rescore), args.base_url)
        return

    out_dir = Path(args.output) / f"autonomy-validation-{int(time.time())}"
    out_dir.mkdir(parents=True, exist_ok=True)
    probe = Probe(args.base_url)
    runs = []
    for i in range(1, args.runs + 1):
        try:
            run = probe.run_one(i)
        except Exception as exc:  # noqa: BLE001 - a crashed run is a data point, not a stop
            run = {"run": f"R{i}", "error": f"step={probe.step}: {type(exc).__name__}: {exc}"}
        run["score"] = score(run) if "phase1" in run else {"gates": {}, "verdict": "CRASH"}
        runs.append(run)
        (out_dir / f"{run['run']}.json").write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  score: {run['score']}", flush=True)
        if i < args.runs:
            time.sleep(20)  # breathe between runs so provider quotas recover

    summary = {
        "topic": TOPIC,
        "window_utc": datetime.now(UTC).isoformat(),
        "gates": GATES,
        "runs": [
            {"run": r["run"], "verdict": r.get("score", {}).get("verdict"), "gates": r.get("score", {}).get("gates")}
            for r in runs
        ],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n📁 {out_dir}", flush=True)


if __name__ == "__main__":
    main()
