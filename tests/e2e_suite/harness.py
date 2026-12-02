"""Harness cho E2E toàn hệ thống: HTTP client có đo thời gian + sổ ghi bug.

Nguyên tắc:
  * Mọi request đều nằm trong một span nên bảng timing tự có, không cần đo tay.
  * Response 5xx **luôn** là bug — ghi vào sổ bug kèm request/response.
  * Kịch bản chỉ khai báo *kỳ vọng*; harness lo phân loại pass / fail / bug.
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from tests.e2e_suite.tracker import Tracker

log = logging.getLogger("e2e")

# Mức nghiêm trọng: blocker chặn luồng chính, major sai hành vi, minor lệch nhỏ.
Severity = str


@dataclass
class Check:
    scenario: str
    name: str
    ok: bool
    detail: str = ""
    severity: Severity = "major"

    @property
    def icon(self) -> str:
        if self.ok:
            return "✅"
        return {"blocker": "❌", "major": "❌", "minor": "⚠️"}.get(self.severity, "⚠️")


@dataclass
class Bug:
    title: str
    scenario: str
    severity: Severity
    evidence: str
    where: str = ""
    hint: str = ""


@dataclass
class Recorder:
    checks: list[Check] = field(default_factory=list)
    bugs: list[Bug] = field(default_factory=list)
    scenario: str = "-"
    skipped: list[tuple[str, str]] = field(default_factory=list)

    def check(self, name: str, ok: bool, detail: str = "", severity: Severity = "major") -> bool:
        entry = Check(self.scenario, name, bool(ok), detail, severity)
        self.checks.append(entry)
        log.info("   %s %-52s %s", entry.icon, name, detail[:150])
        return entry.ok

    def bug(
        self, title: str, *, severity: Severity = "major", evidence: str = "", where: str = "", hint: str = ""
    ) -> None:
        self.bugs.append(Bug(title, self.scenario, severity, evidence, where, hint))
        log.error("   🐞 [%s] %s — %s", severity, title, evidence[:200])

    def skip(self, name: str, reason: str) -> None:
        self.skipped.append((f"{self.scenario}: {name}", reason))
        log.warning("   ⏭  %s — %s", name, reason)

    @property
    def failed(self) -> list[Check]:
        return [check for check in self.checks if not check.ok and check.severity in {"blocker", "major"}]


# Only underscore-separated ids are real identifiers here (prj_…, job_…, corpus_…).
# Matching a dash too would collapse route segments such as "corpus-versions".
_ID_PATTERN = re.compile(
    r"/(?:job|rjob|prj|act|conv|msg|corpus|graph|edge|ent|entity|node|inv|mem|rep|rv|plan|run|cand|prom|shared|key|model)"
    r"_[A-Za-z0-9_-]+|/[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
)


def route_template(path: str) -> str:
    """Gom URL có id về một nhãn để bảng timing không vỡ vụn."""
    return _ID_PATTERN.sub("/{id}", path)


class FeatureDisabledError(RuntimeError):
    """The route exists but its feature flag is off — a configuration state, not a defect."""

    def __init__(self, path: str) -> None:
        super().__init__(f"{path} → FEATURE_DISABLED")
        self.path = path


class ApiError(RuntimeError):
    def __init__(self, method: str, path: str, status: int, body: str) -> None:
        super().__init__(f"{method} {path} → {status}: {body[:400]}")
        self.method, self.path, self.status, self.body = method, path, status, body


class ApiClient:
    """httpx client đo thời gian từng route và tự ghi bug khi gặp 5xx."""

    def __init__(self, base_url: str, tracker: Tracker, recorder: Recorder, *, timeout: float = 300.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.tracker = tracker
        self.recorder = recorder
        self.client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout, connect=10.0),
            follow_redirects=True,
        )
        self.calls: list[dict[str, Any]] = []

    async def aclose(self) -> None:
        await self.client.aclose()

    async def request(
        self,
        method: str,
        path: str,
        *,
        expect: tuple[int, ...] | None = None,
        **kwargs: Any,
    ) -> Any:
        label = f"{method} {route_template(path)}"
        started = time.perf_counter()
        with self.tracker.span(label, "api") as span:
            response = await self.client.request(method, f"{self.base_url}{path}", **kwargs)
            span.meta["status"] = response.status_code
        elapsed = time.perf_counter() - started
        body = response.text
        self.calls.append(
            {
                "method": method,
                "path": path,
                "route": route_template(path),
                "status": response.status_code,
                "seconds": round(elapsed, 3),
            }
        )

        if response.status_code >= 500:
            self.recorder.bug(
                f"{label} trả {response.status_code}",
                severity="blocker",
                where=label,
                evidence=body[:600],
                hint="Lỗi 5xx là lỗi phía server, không phải input sai — cần truy vào traceback backend.",
            )
            raise ApiError(method, path, response.status_code, body)

        if response.status_code == 404 and "FEATURE_DISABLED" in body:
            raise FeatureDisabledError(path)

        if expect is not None and response.status_code not in expect:
            raise ApiError(method, path, response.status_code, body)

        if response.status_code == 204 or not body:
            return None
        try:
            return response.json()
        except json.JSONDecodeError:
            return body

    async def get(self, path: str, **kwargs: Any) -> Any:
        return await self.request("GET", path, **kwargs)

    async def post(self, path: str, **kwargs: Any) -> Any:
        return await self.request("POST", path, **kwargs)

    async def patch(self, path: str, **kwargs: Any) -> Any:
        return await self.request("PATCH", path, **kwargs)

    async def delete(self, path: str, **kwargs: Any) -> Any:
        return await self.request("DELETE", path, **kwargs)

    async def status_of(self, method: str, path: str, **kwargs: Any) -> int:
        """Gọi và chỉ lấy mã trạng thái — dùng cho các kiểm tra phân quyền."""
        label = f"{method} {route_template(path)}"
        with self.tracker.span(label, "api") as span:
            response = await self.client.request(method, f"{self.base_url}{path}", **kwargs)
            span.meta["status"] = response.status_code
        self.calls.append(
            {
                "method": method,
                "path": path,
                "route": route_template(path),
                "status": response.status_code,
                "seconds": 0.0,
            }
        )
        if response.status_code >= 500:
            self.recorder.bug(
                f"{label} trả {response.status_code}",
                severity="blocker",
                where=label,
                evidence=response.text[:600],
            )
        return response.status_code

    def slowest_routes(self, limit: int = 15) -> list[dict[str, Any]]:
        rows: dict[str, dict[str, Any]] = {}
        for call in self.calls:
            row = rows.setdefault(
                call["route"],
                {
                    "route": call["route"],
                    "calls": 0,
                    "total": 0.0,
                    "max": 0.0,
                    "errors": 0,
                },
            )
            row["calls"] += 1
            row["total"] += call["seconds"]
            row["max"] = max(row["max"], call["seconds"])
            row["errors"] += 1 if call["status"] >= 400 else 0
        for row in rows.values():
            row["avg"] = row["total"] / row["calls"]
        return sorted(rows.values(), key=lambda row: row["max"], reverse=True)[:limit]


async def poll_until(
    client: ApiClient,
    path: str,
    *,
    terminal: set[str],
    tracker: Tracker,
    label: str,
    status_keys: tuple[str, ...] = ("status", "job_status", "workflow_status"),
    interval: float = 3.0,
    timeout: float = 900.0,
) -> dict[str, Any]:
    """Chờ một job async tới trạng thái kết thúc; ném TimeoutError nếu quá hạn."""
    import asyncio

    deadline = time.monotonic() + timeout
    last: dict[str, Any] = {}
    with tracker.span(label, "wait"):
        while True:
            try:
                last = await client.get(path) or {}
            except ApiError as exc:
                if exc.status >= 500:
                    raise
                await asyncio.sleep(interval)
                continue
            status = next((str(last[key]) for key in status_keys if last.get(key)), "unknown")
            if status in terminal:
                return last
            if time.monotonic() > deadline:
                raise TimeoutError(f"{path} vẫn ở trạng thái '{status}' sau {timeout:.0f}s")
            await asyncio.sleep(interval)
