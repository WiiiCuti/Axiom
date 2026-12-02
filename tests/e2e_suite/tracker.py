"""Span tracker dùng chung cho mọi E2E/benchmark của dự án.

Span có quan hệ cha–con nên báo cáo tách được:
  * ``total`` — tổng thời gian span chạy, gồm cả span con
  * ``self``  — thời gian thực sự tiêu ở tầng đó (đã trừ *hợp* các khoảng con,
                nên chạy song song không bị trừ hai lần)

Xếp hạng bottleneck theo ``self`` để không đếm trùng giữa các tầng.
"""

from __future__ import annotations

import logging
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger("e2e")


@dataclass
class Span:
    span_id: int
    name: str
    category: str
    parent_id: int | None
    depth: int
    start: float
    end: float | None = None
    ok: bool = True
    error: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return (self.end if self.end is not None else time.perf_counter()) - self.start


_current_span: ContextVar[int | None] = ContextVar("e2e_current_span", default=None)
_current_depth: ContextVar[int] = ContextVar("e2e_current_depth", default=0)


class Tracker:
    def __init__(self, *, quiet: bool = False) -> None:
        self.spans: list[Span] = []
        self._lock = threading.Lock()
        self._next_id = 0
        self.t0 = time.perf_counter()
        self.quiet = quiet

    def _open(self, name: str, category: str, meta: dict[str, Any]) -> Span:
        with self._lock:
            self._next_id += 1
            span = Span(
                span_id=self._next_id,
                name=name,
                category=category,
                parent_id=_current_span.get(),
                depth=_current_depth.get(),
                start=time.perf_counter(),
                meta=meta,
            )
            self.spans.append(span)
        return span

    def _close(self, span: Span) -> None:
        span.end = time.perf_counter()
        if self.quiet:
            return
        indent = "  " * min(span.depth, 6)
        status = "" if span.ok else f"  ✗ {span.error[:120]}"
        extra = " ".join(f"{key}={value}" for key, value in span.meta.items() if value not in (None, "", 0))
        log.info(
            "%s· %-44s %8.2fs  [%s]%s%s",
            indent,
            span.name,
            span.duration,
            span.category,
            f"  {extra}" if extra else "",
            status,
        )

    @contextmanager
    def span(self, name: str, category: str, **meta: Any):
        span = self._open(name, category, meta)
        token_span = _current_span.set(span.span_id)
        token_depth = _current_depth.set(span.depth + 1)
        try:
            yield span
        except BaseException as exc:  # noqa: BLE001 — ghi lỗi rồi ném tiếp
            span.ok = False
            span.error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            _current_span.reset(token_span)
            _current_depth.reset(token_depth)
            self._close(span)

    def _children(self) -> dict[int, list[Span]]:
        children: dict[int, list[Span]] = {}
        for span in self.spans:
            if span.parent_id is not None:
                children.setdefault(span.parent_id, []).append(span)
        return children

    @staticmethod
    def merged_length(intervals: list[tuple[float, float]]) -> float:
        if not intervals:
            return 0.0
        ordered = sorted(intervals)
        merged_total = 0.0
        current_start, current_end = ordered[0]
        for start, end in ordered[1:]:
            if start > current_end:
                merged_total += current_end - current_start
                current_start, current_end = start, end
            else:
                current_end = max(current_end, end)
        return merged_total + (current_end - current_start)

    def self_times(self) -> dict[int, float]:
        children = self._children()
        result: dict[int, float] = {}
        for span in self.spans:
            intervals = [
                (max(child.start, span.start), min(child.end or span.start, span.end or child.start))
                for child in children.get(span.span_id, [])
                if child.end is not None
            ]
            intervals = [(start, end) for start, end in intervals if end > start]
            result[span.span_id] = max(0.0, span.duration - self.merged_length(intervals))
        return result

    def aggregate(self) -> list[dict[str, Any]]:
        self_time = self.self_times()
        rows: dict[str, dict[str, Any]] = {}
        for span in self.spans:
            row = rows.setdefault(
                span.name,
                {
                    "name": span.name,
                    "category": span.category,
                    "calls": 0,
                    "total": 0.0,
                    "self": 0.0,
                    "max": 0.0,
                    "failures": 0,
                },
            )
            row["calls"] += 1
            row["total"] += span.duration
            row["self"] += self_time[span.span_id]
            row["max"] = max(row["max"], span.duration)
            row["failures"] += 0 if span.ok else 1
        for row in rows.values():
            row["avg"] = row["total"] / row["calls"]
        return sorted(rows.values(), key=lambda row: row["self"], reverse=True)

    def by_category(self) -> list[dict[str, Any]]:
        self_time = self.self_times()
        rows: dict[str, dict[str, Any]] = {}
        for span in self.spans:
            row = rows.setdefault(span.category, {"category": span.category, "calls": 0, "self": 0.0})
            row["calls"] += 1
            row["self"] += self_time[span.span_id]
        return sorted(rows.values(), key=lambda row: row["self"], reverse=True)

    def to_json(self) -> list[dict[str, Any]]:
        self_time = self.self_times()
        return [
            {
                "span_id": span.span_id,
                "parent_id": span.parent_id,
                "name": span.name,
                "category": span.category,
                "depth": span.depth,
                "start": round(span.start - self.t0, 4),
                "end": round((span.end or span.start) - self.t0, 4),
                "duration": round(span.duration, 4),
                "self": round(self_time[span.span_id], 4),
                "ok": span.ok,
                "error": span.error,
                "meta": span.meta,
            }
            for span in self.spans
        ]


def timing_tables(tracker: Tracker) -> list[str]:
    rows = tracker.aggregate()
    total_self = sum(row["self"] for row in rows) or 1.0
    lines = [
        "> `self` là thời gian tiêu tại tầng đó cộng dồn qua mọi lần gọi. Các bước chạy song song "
        "có tổng `self` lớn hơn wall-clock — cột `%` là tỷ trọng công việc, không phải thời gian đồng hồ.",
        "",
        "| Nhóm | Số lần | Self (s) | % |",
        "|---|---:|---:|---:|",
    ]
    for row in tracker.by_category():
        lines.append(
            f"| {row['category']} | {row['calls']} | {row['self']:.2f} | {row['self'] / total_self * 100:.1f}% |"
        )
    lines += [
        "",
        "| Mắt xích | Nhóm | Calls | Total (s) | Self (s) | % | Max (s) | Lỗi |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| `{row['name']}` | {row['category']} | {row['calls']} | {row['total']:.2f} | "
            f"{row['self']:.2f} | {row['self'] / total_self * 100:.1f}% | {row['max']:.2f} | "
            f"{row['failures'] or ''} |"
        )
    return lines


def print_timing_summary(tracker: Tracker, wall_clock: float, *, limit: int = 25) -> None:
    rows = tracker.aggregate()
    total_self = sum(row["self"] for row in rows) or 1.0
    log.info("")
    log.info("═" * 92)
    log.info("  BẢNG TIMING — wall clock %.1fs", wall_clock)
    log.info("═" * 92)
    log.info("  %-38s %6s %9s %9s  %s", "MẮT XÍCH", "CALLS", "TOTAL", "SELF", "SHARE")
    for row in rows[:limit]:
        share = row["self"] / total_self * 100
        log.info(
            "  %-38s %6d %8.2fs %8.2fs  %5.1f%% %s",
            row["name"][:38],
            row["calls"],
            row["total"],
            row["self"],
            share,
            "█" * max(0, int(share / 2)),
        )
    log.info("─" * 92)
    for row in tracker.by_category():
        log.info("  [%-12s] %8.2fs  %5.1f%%", row["category"], row["self"], row["self"] / total_self * 100)
    if rows:
        log.info(
            "  🔥 BOTTLENECK: %s — %.1fs (%.1f%%, %d lần gọi)",
            rows[0]["name"],
            rows[0]["self"],
            rows[0]["self"] / total_self * 100,
            rows[0]["calls"],
        )
    log.info("═" * 92)
