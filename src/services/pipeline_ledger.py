"""Per-stage attrition ledger for the research pipeline.

Every stage that filters, transforms, or re-materializes items records what it
received, what it emitted, and why the difference exists.

The motivation is concrete. The signals already existed — ``PDF_UNAVAILABLE``
warnings in ``source_warnings``, a ``discarded`` count returned by
``materialize_scientific_extraction`` — but each had its own shape and nothing
aggregated them, so a stage that quietly emitted degraded data looked exactly
like a stage that worked. A dropped ``pdf_url`` key disabled the entire
full-text path for months without a single error.

Two things make that class of failure visible here:

* every stage reports ``received``/``emitted`` plus a reason for each missing
  item, and anything unaccounted for surfaces as ``unexplained``;
* :func:`field_attrition` compares the fields carried by items before and after
  a transform, so a value silently dropped by an intermediate store is reported
  by name.

Records are emitted as one fixed, greppable log line and persisted with the job
so they can be read back per run.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

LEDGER_PREFIX = "LEDGER"


@dataclass
class StageRecord:
    """One stage's input, output, and the accounting between them."""

    stage: str
    received: int
    emitted: int
    dropped: dict[str, int] = field(default_factory=dict)
    fields_lost: list[str] = field(default_factory=list)
    detail: dict[str, Any] = field(default_factory=dict)

    @property
    def unexplained(self) -> int:
        """Items that disappeared without a recorded reason.

        A non-zero value means the stage is losing data through a path nobody
        named, which is exactly how the silent failures were introduced.
        """
        return max(0, self.received - self.emitted - sum(self.dropped.values()))

    def as_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "received": self.received,
            "emitted": self.emitted,
            "dropped": dict(self.dropped),
            "unexplained": self.unexplained,
            "fields_lost": list(self.fields_lost),
            "detail": dict(self.detail),
        }

    def as_log_line(self, job_id: str) -> str:
        parts = [
            f"{LEDGER_PREFIX} job={job_id}",
            f"stage={self.stage}",
            f"received={self.received}",
            f"emitted={self.emitted}",
        ]
        if self.dropped:
            reasons = ",".join(f"{reason}:{count}" for reason, count in sorted(self.dropped.items()))
            parts.append(f"dropped={reasons}")
        if self.unexplained:
            parts.append(f"unexplained={self.unexplained}")
        if self.fields_lost:
            parts.append(f"lost_fields={','.join(self.fields_lost)}")
        parts.extend(f"{key}={value}" for key, value in sorted(self.detail.items()))
        return " ".join(parts)


class PipelineLedger:
    """Collects stage records for one job."""

    def __init__(self, job_id: str = "adhoc", records: Sequence[Mapping[str, Any]] | None = None) -> None:
        self.job_id = job_id or "adhoc"
        self.records: list[StageRecord] = [
            StageRecord(
                stage=str(item.get("stage", "unknown")),
                received=int(item.get("received", 0)),
                emitted=int(item.get("emitted", 0)),
                dropped=dict(item.get("dropped") or {}),
                fields_lost=list(item.get("fields_lost") or []),
                detail=dict(item.get("detail") or {}),
            )
            for item in (records or [])
        ]

    def record(
        self,
        stage: str,
        *,
        received: int,
        emitted: int,
        dropped: Mapping[str, int] | None = None,
        fields_lost: Sequence[str] | None = None,
        **detail: Any,
    ) -> StageRecord:
        entry = StageRecord(
            stage=stage,
            received=int(received),
            emitted=int(emitted),
            dropped={key: int(value) for key, value in (dropped or {}).items() if value},
            fields_lost=list(fields_lost or []),
            detail={key: value for key, value in detail.items() if value not in (None, "")},
        )
        self.records.append(entry)
        # Warn rather than inform when a stage loses everything or loses a field:
        # those are the shapes that previously went unnoticed for months.
        emit = logger.warning if (entry.fields_lost or (entry.received and not entry.emitted)) else logger.info
        emit("%s", entry.as_log_line(self.job_id))
        return entry

    def as_list(self) -> list[dict[str, Any]]:
        return [entry.as_dict() for entry in self.records]

    def concerns(self) -> list[str]:
        """Human-readable red flags, ordered by how badly they degrade a run."""
        found: list[str] = []
        for entry in self.records:
            if entry.fields_lost:
                found.append(
                    f"{entry.stage}: mất hẳn trường {', '.join(entry.fields_lost)} — "
                    "mọi tầng sau sẽ chạy trên dữ liệu nghèo hơn mà không báo lỗi"
                )
            if entry.received and not entry.emitted:
                found.append(f"{entry.stage}: nhận {entry.received} nhưng không phát ra gì")
            if entry.unexplained:
                found.append(f"{entry.stage}: {entry.unexplained} mục biến mất không rõ lý do")
        return found


def field_attrition(
    before: Sequence[Mapping[str, Any]],
    after: Sequence[Mapping[str, Any]],
    *,
    track: Sequence[str],
) -> list[str]:
    """Return tracked keys that carried values before a transform and none after.

    Written for the failure that disabled the full-text pipeline: papers went
    into the ranking step carrying ``pdf_url`` and came back out of the vector
    store without it, because the payload written to Qdrant never stored the key.
    Nothing raised, nothing logged, and every paper silently fell back to its
    abstract.
    """
    lost: list[str] = []
    for key in track:
        had = sum(1 for item in before if item.get(key))
        still_has = sum(1 for item in after if item.get(key))
        if had and not still_has:
            lost.append(key)
    return lost


def ledger_from_state(state: Mapping[str, Any], job_id: str | None = None) -> PipelineLedger:
    """Rebuild the ledger carried in agent state so a node can append to it."""
    return PipelineLedger(
        job_id=job_id or str(state.get("job_id") or state.get("thread_id") or "adhoc"),
        records=state.get("_ledger") or [],
    )
