"""Database-leased runner for independent research workflows.

Run this module in a dedicated worker process in production.  The API may host
one local worker for development, but queued rows remain recoverable by any
worker after a lease expires.
"""

from __future__ import annotations

import asyncio
import logging
import socket
import time
from typing import Any

from sqlalchemy import select

from src.config import get_settings
from src.corpus_curation.service import CorpusCurationService
from src.db.discovery_models import ScientificDiscoveryRun
from src.db.session import session_scope
from src.discovery.service import DiscoveryService
from src.services.graph_build import GraphBuildService
from src.services.observability import bind_log_context, log_trace
from src.services.report_artifacts import ReportArtifactService
from src.services.repositories.research_corpus import ResearchContentRepository
from src.services.research_vector_store import ResearchVectorStore
from src.shared_knowledge.promotion_service import KnowledgePromotionService

logger = logging.getLogger(__name__)
_JOB_TYPES = {"graph_build", "corpus_curation", "discovery", "knowledge_promotion", "artifact_generation"}


class ResearchWorkflowWorker:
    def __init__(self, database_url: str | None = None, worker_id: str | None = None) -> None:
        self.content = ResearchContentRepository(database_url)
        self.database_url = self.content.database_url
        self.worker_id = worker_id or f"research-worker:{socket.gethostname()}:{id(self)}"
        self.graphs = GraphBuildService(self.database_url)
        self.curation = CorpusCurationService(self.database_url)
        self.discovery = DiscoveryService(self.database_url)
        self.promotions = KnowledgePromotionService(self.database_url)
        self.artifacts = ReportArtifactService(self.database_url)

    async def run_once(self, *, limit: int = 5) -> int:
        self.content.requeue_expired_workflows(job_types=_JOB_TYPES)
        jobs = self.content.claim_queued_workflows(worker_id=self.worker_id, job_types=_JOB_TYPES, limit=limit)
        for job in jobs:
            started_at = time.monotonic()
            with bind_log_context(job_id=job["job_id"], project_id=job["project_id"]):
                log_trace(
                    "research_workflow",
                    "started",
                    job_type=job["job_type"],
                    worker_id=self.worker_id,
                )
                try:
                    await self._run(job)
                except Exception as exc:  # services persist durable failure state
                    logger.exception("Research workflow failed job_type=%s", job["job_type"])
                    log_trace(
                        "research_workflow",
                        "completed",
                        status="error",
                        latency_ms=(time.monotonic() - started_at) * 1000,
                        job_type=job["job_type"],
                        error_type=type(exc).__name__,
                    )
                else:
                    log_trace(
                        "research_workflow",
                        "completed",
                        latency_ms=(time.monotonic() - started_at) * 1000,
                        job_type=job["job_type"],
                    )
        return len(jobs)

    async def run_forever(self) -> None:
        while True:
            claimed = await self.run_once()
            if not claimed:
                await asyncio.sleep(get_settings().research_worker_poll_seconds)

    async def _run(self, job: dict[str, Any]) -> None:
        values = job["input_json"]
        if job["job_type"] == "graph_build":
            result = await self.graphs.run_job(
                job_id=job["job_id"],
                project_id=job["project_id"],
                corpus_version_id=values["corpus_version_id"],
                actor_id=job["requested_by"],
                require_review=bool(values.get("require_review", False)),
                extraction_schema_version=str(values.get("extraction_schema_version") or "scientific_core"),
                citation_pairs=values.get("citation_pairs") or [],
                publish_autonomously=bool(values.get("publish_autonomously", False)),
            )
            graph_version_id = result.get("graph_version_id")
            if get_settings().research_discovery_enabled and result.get("status") == "published" and graph_version_id:
                try:
                    self.discovery.enqueue(
                        project_id=job["project_id"],
                        graph_version_id=graph_version_id,
                        shared_graph_version_id=None,
                        discovery_scope="project_only",
                        actor_id=job["requested_by"],
                        idempotency_key=f"auto-discovery:{graph_version_id}",
                    )
                    logger.info(
                        "auto_discovery_enqueued project=%s graph_version=%s",
                        job["project_id"],
                        graph_version_id,
                    )
                except Exception as exc:
                    logger.warning(
                        "auto_discovery_enqueue_failed project=%s graph_version=%s error=%s",
                        job["project_id"],
                        graph_version_id,
                        exc,
                    )
            return
        if job["job_type"] == "corpus_curation":
            await self.curation.run_job(
                job_id=job["job_id"],
                project_id=job["project_id"],
                protocol_version_id=values["protocol_version_id"],
                actor_id=job["requested_by"],
                max_results_per_query=values["max_results_per_query"],
                shared_graph_version_id=values.get("shared_graph_version_id"),
            )
            return
        if job["job_type"] == "knowledge_promotion":
            result = await asyncio.to_thread(
                self.promotions.resume_job, project_id=job["project_id"], job_id=job["job_id"]
            )
            shared_graph_version_id = result.get("shared_graph_version_id")
            if shared_graph_version_id and get_settings().research_vector_enabled:
                await ResearchVectorStore(database_url=self.database_url).rebuild_shared_index(
                    shared_graph_version_id=shared_graph_version_id
                )
            return
        if job["job_type"] == "artifact_generation":
            await self.artifacts.run_job(job_id=job["job_id"], project_id=job["project_id"])
            return
        with session_scope(self.database_url) as session:
            run_id = session.execute(
                select(ScientificDiscoveryRun.discovery_run_id).where(
                    ScientificDiscoveryRun.workflow_job_id == job["job_id"]
                )
            ).scalar_one_or_none()
        if run_id is None:
            raise ValueError("Discovery workflow has no discovery run")
        await asyncio.to_thread(self.discovery.run, project_id=job["project_id"], run_id=run_id)


def main() -> None:
    asyncio.run(ResearchWorkflowWorker().run_forever())


if __name__ == "__main__":  # pragma: no cover - process entry point
    main()
