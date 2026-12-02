"""Đọc sổ cái hao hụt của một lượt chạy và chỉ ra chỗ mất dữ liệu.

    python -m tests.e2e_suite.audit --job job_abc123
    python -m tests.e2e_suite.audit --job job_abc123 --graph-job rjob_def456

Sổ cái được các chặng ghi trong lúc chạy (xem ``src/services/pipeline_ledger.py``).
Lệnh này gom chúng thành một bảng và bật cờ đỏ cho những dạng hỏng vốn không phát
ra lỗi: một trường biến mất giữa hai tầng, một chặng nhận vào mà không phát ra gì,
hoặc một corpus toàn abstract trong khi sản phẩm hứa bằng chứng full-text.

Exit code 1 khi có cờ đỏ, để cắm được vào CI.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load_axiom(job_id: str) -> list[dict[str, Any]]:
    from src.services.repositories.reviews import JobRepository

    repository = JobRepository()
    result = repository.get_result(job_id) or {}
    if result.get("ledger"):
        return list(result["ledger"])
    status = repository.get_status(job_id) or {}
    return list(status.get("ledger") or [])


def _load_graph_build(job_id: str) -> list[dict[str, Any]]:
    from sqlalchemy import select

    from src.config import get_settings
    from src.db.research_models import ResearchWorkflowJob
    from src.db.session import session_scope

    settings = get_settings()
    database_url = settings.product_database_url or settings.database_url
    with session_scope(database_url) as session:
        progress = session.execute(
            select(ResearchWorkflowJob.progress_json).where(ResearchWorkflowJob.job_id == job_id)
        ).scalar_one_or_none()
    return list((progress or {}).get("ledger") or [])


def _bar(value: int, total: int, width: int = 22) -> str:
    if total <= 0:
        return " " * width
    filled = max(0, min(width, round(width * value / total)))
    return "█" * filled + "·" * (width - filled)


def red_flags(records: list[dict[str, Any]]) -> list[str]:
    """Những dạng hỏng từng trôi lọt vì không ai gom tín hiệu lại."""
    flags: list[str] = []
    for record in records:
        stage = record.get("stage", "?")
        if record.get("fields_lost"):
            flags.append(
                f"[{stage}] mất hẳn trường {', '.join(record['fields_lost'])} — "
                "mọi tầng sau chạy trên dữ liệu nghèo hơn mà không báo lỗi"
            )
        if record.get("received") and not record.get("emitted"):
            flags.append(f"[{stage}] nhận {record['received']} nhưng không phát ra gì")
        if record.get("unexplained"):
            flags.append(f"[{stage}] {record['unexplained']} mục biến mất không rõ lý do")

        detail = record.get("detail") or {}
        if stage == "seal_corpus":
            full_text = int(detail.get("full_text") or 0)
            abstract = int(detail.get("abstract_only") or 0)
            if abstract and not full_text:
                flags.append(
                    "[seal_corpus] corpus không có bài nào full-text — toàn bộ nhánh "
                    "tải PDF, OCR và chia chunk theo mục đã không chạy"
                )
            elif abstract > full_text:
                flags.append(f"[seal_corpus] {abstract}/{abstract + full_text} bài chỉ có abstract")
        if stage == "ingest_full_text":
            missing_link = int((record.get("dropped") or {}).get("no_pdf_url") or 0)
            received = int(record.get("received") or 0)
            # Some papers genuinely have no open-access PDF; that is the shape of the
            # data, not a defect. Only a *total* absence points at a link being
            # stripped upstream — which is exactly how the full-text path died.
            if received and missing_link == received:
                flags.append(
                    f"[ingest_full_text] cả {received} bài đều không có link PDF — "
                    "kiểm tra xem trường pdf_url có sống sót qua bước xếp hạng không"
                )
    return flags


def render(records: list[dict[str, Any]], title: str) -> str:
    if not records:
        return f"\n{title}\n  (không có bản ghi sổ cái — lượt chạy này có trước khi bật ledger?)\n"

    lines = [f"\n{title}", "─" * 96]
    lines.append(f"  {'CHẶNG':<26}{'VÀO':>7}{'RA':>7}  {'CÒN LẠI':<24} LÝ DO RƠI")
    lines.append("─" * 96)
    for record in records:
        received = int(record.get("received") or 0)
        emitted = int(record.get("emitted") or 0)
        reasons = ", ".join(f"{key}={value}" for key, value in sorted((record.get("dropped") or {}).items()))
        if record.get("unexplained"):
            reasons = f"{reasons}, KHÔNG RÕ={record['unexplained']}" if reasons else f"KHÔNG RÕ={record['unexplained']}"
        if record.get("fields_lost"):
            reasons = f"{reasons}  ⚠ mất trường: {', '.join(record['fields_lost'])}".strip()
        lines.append(
            f"  {str(record.get('stage', '?')):<26}{received:>7}{emitted:>7}  {_bar(emitted, received):<24} {reasons}"
        )
        detail = {key: value for key, value in (record.get("detail") or {}).items() if value not in (None, "")}
        if detail:
            lines.append(" " * 28 + "· " + "  ".join(f"{k}={v}" for k, v in sorted(detail.items())))
    lines.append("─" * 96)
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--job", help="job_id của lượt axiom")
    parser.add_argument("--graph-job", help="job_id của graph build (rjob_…)")
    parser.add_argument("--json", action="store_true", help="In JSON thô thay vì bảng")
    args = parser.parse_args()

    if not args.job and not args.graph_job:
        parser.error("cần ít nhất --job hoặc --graph-job")

    collected: list[dict[str, Any]] = []
    output: list[str] = []

    if args.job:
        records = _load_axiom(args.job)
        collected.extend(records)
        output.append(render(records, f"SỔ CÁI AXIOM — {args.job}"))
    if args.graph_job:
        records = _load_graph_build(args.graph_job)
        collected.extend(records)
        output.append(render(records, f"SỔ CÁI GRAPH BUILD — {args.graph_job}"))

    if args.json:
        print(json.dumps(collected, ensure_ascii=False, indent=2))
    else:
        print("\n".join(output))

    flags = red_flags(collected)
    if flags:
        print("\n  CỜ ĐỎ")
        print("  " + "─" * 92)
        for flag in flags:
            print(f"  ✗ {flag}")
        print()
        return 1
    print("\n  ✓ Không phát hiện mất dữ liệu ngoài dự kiến\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
