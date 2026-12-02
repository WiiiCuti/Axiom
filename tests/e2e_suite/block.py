"""Chạy lại một chặng của pipeline trên dữ liệu thật, không phải fixture tự chế.

    python -m tests.e2e_suite.block --list
    python -m tests.e2e_suite.block --stage rank --topic "federated learning non-IID"
    python -m tests.e2e_suite.block --stage ingest --topic "federated learning non-IID"
    python -m tests.e2e_suite.block --stage extract --corpus corpus_abc
    python -m tests.e2e_suite.block --stage graph_build --corpus corpus_abc

Vì sao cần: chuỗi E2E che lấp lỗi — lỗi đầu tiên giết cả job nên mỗi lượt ~5 phút
chỉ moi được một bug. Ba lượt chạy full trong phiên gỡ lỗi vừa rồi lộ ra đúng ba
bug graph build, từng cái một, dù cả ba nằm sẵn cạnh nhau. Phát lại riêng chặng
graph build trên corpus đã seal mất 105 giây và lộ bug ngay.

Nguyên tắc bắt buộc: **đầu vào của mỗi chặng phải là output thật của chặng trước**
(lấy từ database hoặc từ một lời gọi nhà cung cấp thật), không phải dữ liệu tự chế.
Fixture tự chế đã hai lần giấu bug thật trong dự án này: một fake repository dễ dãi
hơn quy tắc thật, và một test embedding "pass" nhờ gọi API thật bằng key trong .env.

Exit code 1 khi sổ cái có cờ đỏ.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.e2e_suite.audit import red_flags, render  # noqa: E402


def _database_url() -> str:
    from src.config import get_settings

    settings = get_settings()
    return settings.product_database_url or settings.database_url


async def _real_papers(topic: str, limit: int) -> list[dict[str, Any]]:
    """Lấy paper thật từ OpenAlex — chặng duy nhất còn giữ nguyên pdf_url."""
    from src.services.academic_search import AcademicSearchService

    service = AcademicSearchService()
    try:
        papers, _warnings = await service.search(topic, limit)
        return list(papers)
    finally:
        await service.close()


def _corpus_context(corpus_version_id: str) -> dict[str, Any]:
    from sqlalchemy import select

    from src.db.research_models import ResearchCorpusVersion, ResearchWorkflowJob
    from src.db.session import session_scope

    with session_scope(_database_url()) as session:
        corpus = session.execute(
            select(ResearchCorpusVersion).where(ResearchCorpusVersion.corpus_version_id == corpus_version_id)
        ).scalar_one_or_none()
        if corpus is None:
            raise SystemExit(f"Không tìm thấy corpus {corpus_version_id}")
        job_id = session.execute(
            select(ResearchWorkflowJob.job_id).where(
                ResearchWorkflowJob.job_type == "graph_build",
                ResearchWorkflowJob.dedupe_key == corpus_version_id,
            )
        ).scalar_one_or_none()
        return {
            "project_id": corpus.project_id,
            "created_by": corpus.created_by,
            "graph_job_id": job_id,
            "included_count": corpus.included_count,
        }


def list_artifacts(limit: int = 10) -> None:
    from sqlalchemy import select

    from src.db.research_models import ResearchCorpusVersion
    from src.db.session import session_scope

    with session_scope(_database_url()) as session:
        rows = session.execute(
            select(
                ResearchCorpusVersion.corpus_version_id,
                ResearchCorpusVersion.project_id,
                ResearchCorpusVersion.status,
                ResearchCorpusVersion.content_scope,
                ResearchCorpusVersion.included_count,
            )
            .order_by(ResearchCorpusVersion.corpus_version_id.desc())
            .limit(limit)
        ).all()
    print("\n  CORPUS CÓ THẬT TRONG DATABASE")
    print("  " + "─" * 92)
    print(f"  {'corpus_version_id':<40}{'status':<10}{'scope':<12}{'bài':>5}  project")
    for corpus_id, project_id, status, scope, count in rows:
        print(f"  {corpus_id:<40}{status:<10}{str(scope):<12}{count:>5}  {project_id}")
    print()


async def stage_rank(topic: str, limit: int) -> list[dict[str, Any]]:
    """Bài báo đi vào xếp hạng có pdf_url, đi ra còn không?

    Đây chính là đường nối đã làm chết cả nhánh full-text: bước xếp hạng dựng lại
    Paper từ payload Qdrant, nên trường nào payload không lưu là mất vĩnh viễn.
    """
    from src.services.pipeline_ledger import PipelineLedger, field_attrition
    from src.services.vector_store import QdrantVectorStore

    papers = await _real_papers(topic, limit)
    with_pdf = sum(1 for paper in papers if paper.get("pdf_url"))
    print(f"  OpenAlex trả {len(papers)} bài, {with_pdf} bài có pdf_url")

    store = QdrantVectorStore()
    ranked = await store.index_and_rank(papers, topic, "block_rank_probe", limit)

    ledger = PipelineLedger("block:rank")
    ledger.record(
        "screen_papers",
        received=len(papers),
        emitted=len(ranked),
        dropped={"not_returned_by_ranker": max(0, len(papers) - len(ranked))},
        fields_lost=field_attrition(papers, ranked, track=("pdf_url", "source")),
        pdf_url_in=with_pdf,
        pdf_url_out=sum(1 for paper in ranked if paper.get("pdf_url")),
    )
    return ledger.as_list()


async def stage_ingest(topic: str, limit: int) -> list[dict[str, Any]]:
    """Trong số bài có link PDF, bao nhiêu thực sự ra được full text?"""
    from src.agents.nodes.axiom import _pdf_attrition
    from src.config import get_settings
    from src.services.paper_ingestion import ingest_papers
    from src.services.pipeline_ledger import PipelineLedger

    papers = await _real_papers(topic, limit)
    print(f"  Thử tải {len(papers)} bài, {sum(1 for p in papers if p.get('pdf_url'))} bài có pdf_url")

    documents, warnings = await ingest_papers(papers, "block_ingest_probe", root=get_settings().paper_storage_dir)
    downloaded = sum(1 for document in documents if document.get("downloaded"))

    ledger = PipelineLedger("block:ingest")
    ledger.record(
        "ingest_full_text",
        received=len(papers),
        emitted=downloaded,
        dropped=_pdf_attrition(warnings),
    )
    return ledger.as_list()


async def stage_extract(corpus_version_id: str, chunks_wanted: int) -> list[dict[str, Any]]:
    """Chạy trích xuất trên chunk thật của một corpus đã seal."""
    from src.extraction.scientific_extractor import ScientificExtractor
    from src.services.pipeline_ledger import PipelineLedger
    from src.services.repositories.research_corpus import ResearchContentRepository

    context = _corpus_context(corpus_version_id)
    content = ResearchContentRepository(_database_url())
    chunks = content.corpus_chunks(project_id=context["project_id"], corpus_version_id=corpus_version_id)[
        :chunks_wanted
    ]
    print(f"  Trích xuất {len(chunks)} chunk từ {corpus_version_id}")

    extractor = ScientificExtractor()
    proposed = 0
    failures: dict[str, int] = {}
    for chunk in chunks:
        try:
            extraction = await extractor.extract(
                chunk_id=chunk["chunk_id"],
                title=chunk["title"],
                chunk_text=chunk["chunk_text"],
                section_name=str(chunk.get("section_name") or "unknown"),
            )
            proposed += len(extraction.relations)
        except Exception as exc:  # noqa: BLE001 — đếm chứ không dừng
            key = type(exc).__name__
            failures[key] = failures.get(key, 0) + 1

    ledger = PipelineLedger("block:extract")
    ledger.record(
        "extract_relations",
        received=len(chunks),
        emitted=len(chunks) - sum(failures.values()),
        dropped=failures,
        relations_proposed=proposed,
    )
    return ledger.as_list()


async def stage_graph_build(corpus_version_id: str) -> list[dict[str, Any]]:
    """Phát lại graph build trên corpus đã seal — chặng tốn nhất, chạy lẻ rẻ nhất."""
    import time

    from src.services.graph_build import GraphBuildService

    context = _corpus_context(corpus_version_id)
    job_id = context["graph_job_id"]
    service = GraphBuildService(_database_url())
    if not job_id:
        job = service.enqueue(
            project_id=context["project_id"],
            corpus_version_id=corpus_version_id,
            actor_id=context["created_by"],
        )
        job_id = job["job_id"]
    print(f"  Graph build cho {corpus_version_id} ({context['included_count']} bài), job {job_id}")

    started = time.perf_counter()
    result = await service.run_job(
        job_id=job_id,
        project_id=context["project_id"],
        corpus_version_id=corpus_version_id,
        actor_id=context["created_by"],
        require_review=False,
    )
    print(
        f"  Xong sau {time.perf_counter() - started:.1f}s — "
        f"status={result.get('status')} edges={result.get('edge_count')}"
    )

    from tests.e2e_suite.audit import _load_graph_build

    return _load_graph_build(job_id)


STAGES = ("rank", "ingest", "extract", "graph_build")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=STAGES, help="Chặng cần phát lại")
    parser.add_argument("--topic", default="federated learning non-IID data heterogeneity")
    parser.add_argument("--limit", type=int, default=10, help="Số bài cho chặng rank/ingest")
    parser.add_argument("--corpus", help="corpus_version_id cho chặng extract/graph_build")
    parser.add_argument("--chunks", type=int, default=3, help="Số chunk cho chặng extract")
    parser.add_argument("--list", action="store_true", help="Liệt kê corpus có thật trong database")
    args = parser.parse_args()

    if args.list:
        list_artifacts()
        return 0
    if not args.stage:
        parser.error("cần --stage hoặc --list")
    if args.stage in {"extract", "graph_build"} and not args.corpus:
        parser.error(f"chặng {args.stage} cần --corpus (xem `--list`)")

    print(f"\n  CHẶNG: {args.stage}")
    print("  " + "─" * 92)

    if args.stage == "rank":
        records = asyncio.run(stage_rank(args.topic, args.limit))
    elif args.stage == "ingest":
        records = asyncio.run(stage_ingest(args.topic, args.limit))
    elif args.stage == "extract":
        records = asyncio.run(stage_extract(args.corpus, args.chunks))
    else:
        records = asyncio.run(stage_graph_build(args.corpus))

    print(render(records, f"SỔ CÁI — {args.stage}"))

    flags = red_flags(records)
    if flags:
        print("  CỜ ĐỎ")
        print("  " + "─" * 92)
        for flag in flags:
            print(f"  ✗ {flag}")
        print()
        return 1
    print("  ✓ Chặng này không mất dữ liệu ngoài dự kiến\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
