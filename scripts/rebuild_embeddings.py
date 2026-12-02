"""G1.4 — rebuild_embeddings: reindex a project corpus from stored chunks.

The improvement plan requires that a Qdrant collection can be rebuilt from
``scientific_paper_chunks`` without refetching anything from providers. This
CLI is the missing caller: it resolves the project's latest queryable corpus
version (or takes an explicit one), deletes the old index, and re-uploads the
stored chunks through ``ResearchVectorStore.rebuild_corpus_index``.

Usage:
    .venv/bin/python scripts/rebuild_embeddings.py --project-id <id>
    .venv/bin/python scripts/rebuild_embeddings.py --project-id <id> \
        --corpus-version-id <id>

Acceptance (plan G1.4): delete the collection, run this tool, then confirm
the HybridRAG benchmark does not regress against its frozen baseline.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sqlalchemy import select  # noqa: E402

from src.config import get_settings  # noqa: E402
from src.db.research_models import ResearchCorpusVersion  # noqa: E402
from src.db.session import session_scope  # noqa: E402
from src.services.research_vector_store import ResearchVectorStore  # noqa: E402


def latest_queryable_corpus(database_url: str, project_id: str) -> tuple[str, int] | None:
    with session_scope(database_url) as session:
        row = session.execute(
            select(ResearchCorpusVersion.corpus_version_id, ResearchCorpusVersion.version_number)
            .where(
                ResearchCorpusVersion.project_id == project_id,
                ResearchCorpusVersion.status == "ready",
                ResearchCorpusVersion.queryable.is_(True),
            )
            .order_by(ResearchCorpusVersion.version_number.desc())
            .limit(1)
        ).first()
    return (row[0], row[1]) if row else None


async def rebuild(project_id: str, corpus_version_id: str) -> int:
    settings = get_settings()
    store = ResearchVectorStore(
        database_url=settings.product_database_url or settings.database_url,
    )
    return await store.rebuild_corpus_index(
        project_id=project_id,
        corpus_version_id=corpus_version_id,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-id", required=True)
    parser.add_argument("--corpus-version-id", default=None)
    args = parser.parse_args()

    settings = get_settings()
    database_url = settings.product_database_url or settings.database_url

    if args.corpus_version_id:
        corpus_version_id = args.corpus_version_id
        print(f"Using explicit corpus version: {corpus_version_id}")
    else:
        resolved = latest_queryable_corpus(database_url, args.project_id)
        if resolved is None:
            print(f"No queryable corpus version found for project {args.project_id}.")
            return 1
        corpus_version_id, version_number = resolved
        print(f"Resolved latest queryable corpus: {corpus_version_id} (version {version_number})")

    indexed = asyncio.run(rebuild(args.project_id, corpus_version_id))
    print(f"Rebuilt embedding index from stored chunks: {indexed} chunks uploaded.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
