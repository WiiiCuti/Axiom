"""Live arXiv smoke test for the single-connection gate (manual, not collected by pytest).

Protocol (hard cap: 8 arXiv requests in total):
1. One health request (id_list=2210.03822) through the gate. If it is not
   HTTP 200 within 10s, STOP: write the result and exit (no retries into a
   rate-limited state).
2. Sequential: the gold title through the real ``_search_arxiv`` (expects
   arxiv:2210.03822).
3. Concurrent: 3 Phoneme sub-queries from audit/screening_repair_live_vsw7x43s
   through asyncio.gather on separate service instances.

Every HTTP request is logged with start and end time (httpx event hooks plus the
transport's completion), and the script checks that no two requests overlapped
and that each started >= 3s after the previous one ended.
Output: audit/arxiv_fix_20261002/smoke_results.json

Usage: python scripts/smoke_arxiv.py
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from xml.etree import ElementTree

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.services import academic_search  # noqa: E402
from src.services.academic_search import AcademicSearchService  # noqa: E402

SUB_QUERIES = json.loads((ROOT / "audit/screening_repair_live_vsw7x43s/01_search_input.json").read_text())[
    "sub_queries"
]
CONCURRENT_QUERIES = SUB_QUERIES[:3]
GOLD_TITLE = "Is margin all you need? An extensive empirical study of active learning on tabular data"
GOLD_ID = "arxiv:2210.03822"
HEALTH_URL = "https://export.arxiv.org/api/query?id_list=2210.03822"
HEALTH_TIMEOUT_S = 10.0
MAX_REQUESTS = 8
LIMIT = 50
OUT = ROOT / "audit/arxiv_fix_20261002/smoke_results.json"
ATOM = "{http://www.w3.org/2005/Atom}"

requests_log: list[dict] = []
T0 = time.monotonic()


def _rel() -> float:
    return round(time.monotonic() - T0, 3)


class BudgetExceededError(RuntimeError):
    pass


class _LoggingTransport(httpx.AsyncBaseTransport):
    """Wraps the real transport: records start/end/status/entries of every request."""

    def __init__(self, call_label: str) -> None:
        self._inner = httpx.AsyncHTTPTransport(trust_env=False)
        self._label = call_label

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if len(requests_log) >= MAX_REQUESTS:
            raise BudgetExceededError(f"arXiv request budget ({MAX_REQUESTS}) exhausted")
        record = {
            "call": self._label,
            "url": str(request.url),
            "start_s": _rel(),
            "end_s": None,
            "start_wall": datetime.now(UTC).isoformat(),
            "status": None,
            "latency_s": None,
            "entries": None,
            "retry_after": None,
            "error": None,
        }
        requests_log.append(record)
        try:
            response = await self._inner.handle_async_request(request)
            body = await response.aread()
        except Exception as exc:
            record["end_s"] = _rel()
            record["latency_s"] = round(record["end_s"] - record["start_s"], 3)
            record["error"] = type(exc).__name__
            raise
        record["end_s"] = _rel()
        record["latency_s"] = round(record["end_s"] - record["start_s"], 3)
        record["status"] = response.status_code
        record["retry_after"] = response.headers.get("Retry-After")
        if response.status_code == 200:
            try:
                record["entries"] = len(ElementTree.fromstring(body).findall(f"{ATOM}entry"))
            except ElementTree.ParseError:
                record["entries"] = "unparseable"
        # ``body`` is already decoded: drop the encoding/length headers so httpx
        # does not try to decode it a second time.
        headers = [
            (k, v) for k, v in response.headers.multi_items() if k.lower() not in {"content-encoding", "content-length"}
        ]
        return httpx.Response(response.status_code, headers=headers, content=body, request=request)

    async def aclose(self) -> None:
        await self._inner.aclose()


def _make_service(label: str) -> AcademicSearchService:
    settings = academic_search.get_settings()
    client = httpx.AsyncClient(
        transport=_LoggingTransport(label),
        timeout=settings.academic_request_timeout,
        follow_redirects=False,
        headers={"User-Agent": "AxiomAgent/0.1 (scholarly engine)"},  # same as production client
    )
    return AcademicSearchService(client=client)


async def _health() -> dict:
    service = _make_service("health")
    gate = academic_search._ARXIV_THROTTLE
    result: dict = {"call": "health", "url": HEALTH_URL}
    try:
        async with gate.slot(deadline=gate.now() + HEALTH_TIMEOUT_S + 1):
            response = await service.client.get(
                HEALTH_URL,
                headers={"Accept": "application/atom+xml, application/xml"},
                timeout=HEALTH_TIMEOUT_S,
            )
        result["status"] = response.status_code
        result["ok"] = response.status_code == 200
    except Exception as exc:
        result.update(ok=False, error_type=type(exc).__name__, error=str(exc)[:300])
    finally:
        await service.client.aclose()
    result["requests"] = [r for r in requests_log if r["call"] == "health"]
    return result


async def _one_call(label: str, query: str, *, gold: str | None = None) -> dict:
    service = _make_service(label)
    started = _rel()
    result: dict = {"call": label, "query": query, "search_query": academic_search._arxiv_search_query(query)}
    try:
        papers = await service._search_arxiv(query, LIMIT)
        result.update(outcome="ok", n_papers=len(papers), top3_titles=[p["title"] for p in papers[:3]])
        if gold:
            ids = [paper["paper_id"] for paper in papers]
            result.update(gold_id=gold, gold_found=gold in ids, gold_rank=ids.index(gold) + 1 if gold in ids else None)
    except Exception as exc:  # recorded, not hidden
        result.update(outcome="error", error_type=type(exc).__name__, error=str(exc)[:300])
    finally:
        await service.client.aclose()
    result["call_start_s"] = started
    result["call_end_s"] = _rel()
    result["requests"] = [r for r in requests_log if r["call"] == label]
    return result


def _overlap_report() -> dict:
    spans = sorted(
        (r["start_s"], r["end_s"] if r["end_s"] is not None else float("inf"), r["call"]) for r in requests_log
    )
    gaps = [round(nxt[0] - prev[1], 3) for prev, nxt in zip(spans, spans[1:])]
    return {
        "end_to_next_start_gaps_s": gaps,
        "min_end_to_start_gap_s": min(gaps) if gaps else None,
        "overlap_found": any(gap < 0 for gap in gaps),
        "all_gaps_ge_3s": all(gap >= 3.0 for gap in gaps),
    }


def _write(summary: dict) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=2, ensure_ascii=False))


async def main() -> None:
    summary: dict = {
        "generated_at": datetime.now(UTC).isoformat(),
        "interval_s": academic_search._ARXIV_THROTTLE.interval,
        "call_deadline_s": academic_search._ARXIV_THROTTLE.call_deadline,
        "max_query_terms": academic_search._ARXIV_MAX_QUERY_TERMS,
        "request_budget": MAX_REQUESTS,
    }
    health = await _health()
    summary["health"] = health
    if not health.get("ok"):
        summary["stopped"] = "health request was not HTTP 200 within 10s; no further arXiv requests sent"
    else:
        summary["sequential"] = [await _one_call("seq_gold_title", GOLD_TITLE, gold=GOLD_ID)]
        summary["concurrent"] = list(
            await asyncio.gather(*(_one_call(f"conc_sub{i}", q) for i, q in enumerate(CONCURRENT_QUERIES, start=1)))
        )
    summary["total_arxiv_requests"] = len(requests_log)
    summary["requests"] = requests_log
    summary["overlap"] = _overlap_report()
    _write(summary)

    for r in requests_log:
        print(
            f"{r['call']:15} start={r['start_s']:8.3f} end={r['end_s']!s:>8} status={r['status']} "
            f"err={r['error']} entries={r['entries']} retry_after={r['retry_after']}"
        )
    for item in summary.get("sequential", []) + summary.get("concurrent", []):
        print(
            f"{item['call']:15} {item['outcome']} n={item.get('n_papers')} gold={item.get('gold_found', '-')} "
            f"{item.get('error_type', '')} top3={item.get('top3_titles')}"
        )
    print(json.dumps(summary["overlap"]))
    if "stopped" in summary:
        print("STOPPED:", summary["stopped"], health)
    print(f"total arXiv requests: {len(requests_log)} -> {OUT}")


if __name__ == "__main__":
    asyncio.run(main())
