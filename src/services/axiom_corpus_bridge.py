"""Bridge completed axiom output into a sealed research corpus."""

from __future__ import annotations

import logging
import time
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import func, select, text

from src.db.research_models import ResearchCorpusPaper, ResearchCorpusVersion, ResearchWorkflowJob
from src.db.session import session_scope
from src.services.graph_build import GraphBuildService
from src.services.observability import log_trace
from src.services.paper_ingestion import _detect_sections
from src.services.pipeline_ledger import PipelineLedger
from src.services.repositories.research_corpus import (
    ResearchContentRepository,
    canonical_json,
    new_id,
    sha256,
)

logger = logging.getLogger(__name__)


class AxiomCorpusBridge:
    """Persist selected papers, seal one corpus, then queue its graph build."""

    def __init__(self, database_url: str) -> None:
        self.content = ResearchContentRepository(database_url)
        self.database_url = database_url

    async def seal_and_enqueue(
        self,
        *,
        project_id: str,
        actor_id: str,
        axiom_job_id: str,
        papers: list[dict[str, Any]],
        markdown_by_paper_id: dict[str, str],
        citation_pairs: list[dict[str, str]] | None = None,
        publish_autonomously: bool = False,
    ) -> dict[str, str]:
        """Create a project corpus and enqueue (but do not run) graph extraction."""
        started_at = time.monotonic()
        log_trace(
            "axiom_corpus_bridge",
            "started",
            job_id=axiom_job_id,
            project_id=project_id,
            papers_received=len(papers),
        )
        try:
            corpus_job = self.content.create_workflow_job(
                project_id=project_id,
                requested_by=actor_id,
                job_type="corpus_import",
                dedupe_key=axiom_job_id,
                input_json={"axiom_job_id": axiom_job_id},
                checkpoint_thread_id=f"corpus-import:axiom:{axiom_job_id}",
                idempotency_key=f"axiom-corpus:{axiom_job_id}",
            )
        except Exception as exc:
            log_trace(
                "axiom_corpus_bridge",
                "failed",
                status="error",
                latency_ms=(time.monotonic() - started_at) * 1000,
                level=logging.ERROR,
                job_id=axiom_job_id,
                project_id=project_id,
                phase="create_corpus_job",
                error_type=type(exc).__name__,
            )
            raise
        existing = self.content.workflow_job(project_id=project_id, job_id=corpus_job["job_id"])
        existing_corpus_id = existing.get("result_resource_id") if existing else None
        if existing_corpus_id:
            result = self._enqueue_graph(
                project_id=project_id,
                actor_id=actor_id,
                axiom_job_id=axiom_job_id,
                corpus_version_id=str(existing_corpus_id),
                citation_pairs=citation_pairs,
                publish_autonomously=publish_autonomously,
            )
            log_trace(
                "axiom_corpus_bridge",
                "reused_corpus",
                latency_ms=(time.monotonic() - started_at) * 1000,
                job_id=axiom_job_id,
                project_id=project_id,
                corpus_version_id=str(existing_corpus_id),
                graph_job_id=result["corpus_build_job_id"],
            )
            return result

        persisted = {"full_text": 0, "abstract": 0}
        skipped: dict[str, int] = {}
        for paper in papers:
            paper_id = str(paper.get("paper_id") or "").strip()
            if not paper_id:
                skipped["missing_paper_id"] = skipped.get("missing_paper_id", 0) + 1
                continue
            full_text = markdown_by_paper_id.get(paper_id)
            try:
                if full_text:
                    self.content.persist_public_content(
                        project_id=project_id,
                        actor_id=actor_id,
                        paper=paper,
                        text=full_text,
                        source_url=str(paper.get("pdf_url") or paper.get("url") or ""),
                        source_type="oa_pdf",
                        content_scope="full_text",
                        section_spans=_detect_sections(full_text),
                        discovered_via="bootstrap_import",
                        first_seen_in_job=corpus_job["job_id"],
                    )
                    persisted["full_text"] += 1
                    continue
                abstract = str(paper.get("abstract") or "").strip()
                if not abstract:
                    skipped["no_text_at_all"] = skipped.get("no_text_at_all", 0) + 1
                    continue
                self.content.persist_public_content(
                    project_id=project_id,
                    actor_id=actor_id,
                    paper=paper,
                    text=abstract,
                    source_url=str(paper.get("url") or ""),
                    source_type="openalex_abstract",
                    content_scope="abstract",
                    discovered_via="bootstrap_import",
                    first_seen_in_job=corpus_job["job_id"],
                )
                persisted["abstract"] += 1
            except Exception as exc:
                # One paper's row can collide on a global constraint the search layer
                # can't see in advance — e.g. the same publication already known to
                # the system under a different source's paper_id, so it shares a
                # doi_normalized with an existing row that _upsert_paper's ON
                # CONFLICT (paper_id) doesn't cover. Losing that one paper is
                # recoverable; losing the whole corpus because of it is not.
                logger.warning(
                    "node=axiom_corpus_bridge paper_persist_failed project=%s paper=%s error=%s",
                    project_id,
                    paper_id,
                    exc,
                )
                skipped["persist_failed"] = skipped.get("persist_failed", 0) + 1

        # A corpus made only of abstracts cannot support the full-text evidence the
        # product promises, so the mix is recorded rather than left implicit.
        ledger = PipelineLedger(axiom_job_id)
        ledger.record(
            "seal_corpus",
            received=len(papers),
            emitted=persisted["full_text"] + persisted["abstract"],
            dropped=skipped,
            full_text=persisted["full_text"],
            abstract_only=persisted["abstract"],
        )
        members = self.content.list_all_project_content(project_id=project_id)
        if not members:
            raise ValueError("No importable content for project after persisting current papers")

        corpus_version_id = self._seal_corpus(
            project_id=project_id,
            actor_id=actor_id,
            corpus_job_id=corpus_job["job_id"],
            members=members,
        )
        result = self._enqueue_graph(
            project_id=project_id,
            actor_id=actor_id,
            axiom_job_id=axiom_job_id,
            corpus_version_id=corpus_version_id,
            citation_pairs=citation_pairs,
            publish_autonomously=publish_autonomously,
        )
        log_trace(
            "axiom_corpus_bridge",
            "completed",
            latency_ms=(time.monotonic() - started_at) * 1000,
            job_id=axiom_job_id,
            project_id=project_id,
            corpus_version_id=corpus_version_id,
            graph_job_id=result["corpus_build_job_id"],
            full_text=persisted["full_text"],
            abstract_only=persisted["abstract"],
            skipped=sum(skipped.values()),
        )
        return result

    def _seal_corpus(
        self,
        *,
        project_id: str,
        actor_id: str,
        corpus_job_id: str,
        members: list[dict[str, Any]],
    ) -> str:
        corpus_hash = sha256(
            canonical_json(
                sorted(
                    [
                        {key: member[key] for key in ("paper_id", "content_id", "content_policy_id", "content_hash")}
                        for member in members
                    ],
                    key=lambda member: (member["paper_id"], member["content_id"]),
                )
            )
        )
        content_scope = (
            "full_text"
            if all(member["content_scope"] == "full_text" for member in members)
            else ("abstract" if all(member["content_scope"] == "abstract" for member in members) else "mixed")
        )
        with session_scope(self.database_url) as session:
            job = session.get(ResearchWorkflowJob, corpus_job_id)
            if job is None or job.project_id != project_id:
                raise ValueError("Corpus import workflow was not found for this project")
            if job.result_resource_id:
                return str(job.result_resource_id)

            session.execute(
                text("SELECT pg_advisory_xact_lock(hashtext(:scope))"),
                {"scope": f"corpus_seal:{project_id}:{corpus_hash}"},
            ).scalar_one()

            existing = session.execute(
                select(ResearchCorpusVersion).where(
                    ResearchCorpusVersion.project_id == project_id,
                    ResearchCorpusVersion.corpus_hash == corpus_hash,
                )
            ).scalar_one_or_none()

            if existing is not None:
                job.status = "completed"
                job.result_resource_type = "corpus_version"
                job.result_resource_id = existing.corpus_version_id
                job.completed_at = datetime.now(UTC)
                return str(existing.corpus_version_id)

            session.execute(
                text("SELECT pg_advisory_xact_lock(hashtext(:scope))"),
                {"scope": f"corpus_version:{project_id}"},
            ).scalar_one()

            version_number = session.execute(
                select(func.coalesce(func.max(ResearchCorpusVersion.version_number), 0) + 1).where(
                    ResearchCorpusVersion.project_id == project_id
                )
            ).scalar_one()
            corpus = ResearchCorpusVersion(
                corpus_version_id=new_id("corpus"),
                project_id=project_id,
                version_number=version_number,
                origin="exploratory_import",
                content_scope=content_scope,
                status="building",
                queryable=False,
                included_count=len(members),
                flow_counts_json={"axiom_papers": len(members)},
                created_by_job_id=corpus_job_id,
                created_by=actor_id,
            )
            session.add(corpus)
            session.flush()
            for member in members:
                session.add(
                    ResearchCorpusPaper(
                        corpus_version_id=corpus.corpus_version_id,
                        paper_id=member["paper_id"],
                        content_id=member["content_id"],
                        content_policy_id=member["content_policy_id"],
                        review_status="valid",
                        content_scope=member["content_scope"],
                        content_hash=member["content_hash"],
                    )
                )
            session.flush()
            corpus.corpus_hash = corpus_hash
            corpus.status = "ready"
            corpus.queryable = True
            job.status = "completed"
            job.result_resource_type = "corpus_version"
            job.result_resource_id = corpus.corpus_version_id
            job.completed_at = datetime.now(UTC)
            return corpus.corpus_version_id

    def _enqueue_graph(
        self,
        *,
        project_id: str,
        actor_id: str,
        axiom_job_id: str,
        corpus_version_id: str,
        citation_pairs: list[dict[str, str]] | None = None,
        publish_autonomously: bool = False,
    ) -> dict[str, str]:
        graph_job = GraphBuildService(self.database_url).enqueue(
            project_id=project_id,
            corpus_version_id=corpus_version_id,
            actor_id=actor_id,
            idempotency_key=f"axiom-graph:{axiom_job_id}",
            citation_pairs=citation_pairs,
            publish_autonomously=publish_autonomously,
        )
        logger.info(
            "node=axiom_corpus_bridge project=%s corpus=%s graph_job=%s",
            project_id,
            corpus_version_id,
            graph_job["job_id"],
        )
        return {
            "corpus_version_id": corpus_version_id,
            "corpus_build_job_id": graph_job["job_id"],
        }
