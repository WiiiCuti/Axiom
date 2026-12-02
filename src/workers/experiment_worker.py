"""Dedicated Docker-capable worker; never started inside the web API."""

import asyncio
import logging
import time
from uuid import uuid4

from sqlalchemy.exc import DBAPIError, OperationalError

from src.config import get_settings
from src.experiments.repository import ExperimentRepository, LeaseLostError
from src.experiments.service import ExperimentService
from src.services.observability import bind_log_context, log_trace
from src.services.repositories.research_corpus import ResearchContentRepository

logger = logging.getLogger(__name__)


def _is_connection_failure(exc: DBAPIError) -> bool:
    sqlstate = getattr(exc.orig, "sqlstate", None)
    return (
        exc.connection_invalidated
        or bool(sqlstate and (sqlstate.startswith("08") or sqlstate in {"57P01", "57P02", "57P03"}))
        or (isinstance(exc, OperationalError) and sqlstate is None)
    )


class ExperimentWorker:
    def __init__(self, database_url: str | None = None):
        self.settings = get_settings()
        database_url = database_url or self.settings.product_database_url or self.settings.database_url
        self.content = ResearchContentRepository(database_url)
        self.repository = ExperimentRepository(database_url)
        self.service = ExperimentService(self.repository, stdlib_image=self.settings.experiment_docker_image)
        self.worker_id = f"experiment-worker:{uuid4().hex}"

    async def _heartbeat(self, job: dict):
        while True:
            await asyncio.sleep(self.settings.research_workflow_lease_seconds / 3)
            self.repository.checkpoint(
                job=job, worker_id=self.worker_id, lease_seconds=self.settings.research_workflow_lease_seconds
            )

    async def run_once(self) -> int:
        if not self.settings.research_experiments_enabled:
            return 0
        self.content.requeue_expired_workflows(job_types={"experiment"})
        jobs = self.content.claim_queued_workflows(worker_id=self.worker_id, job_types={"experiment"}, limit=1)
        for job in jobs:
            started_at = time.monotonic()
            with bind_log_context(job_id=job["job_id"], project_id=job["project_id"]):
                log_trace("experiment_workflow", "started", worker_id=self.worker_id, job_id=job["job_id"])
                logger.info("Claimed experiment workflow job=%s worker=%s", job["job_id"], self.worker_id)
                task = asyncio.create_task(self.service.run_job(job, self.worker_id))
                heartbeat = asyncio.create_task(self._heartbeat(job))
                try:
                    done, _ = await asyncio.wait({task, heartbeat}, return_when=asyncio.FIRST_COMPLETED)
                    if task in done:
                        await task
                        latency_ms = (time.monotonic() - started_at) * 1000
                        log_trace(
                            "experiment_workflow",
                            "completed",
                            latency_ms=latency_ms,
                            worker_id=self.worker_id,
                            job_id=job["job_id"],
                        )
                        logger.info("Completed experiment workflow job=%s in %.2fs", job["job_id"], latency_ms / 1000)
                    else:
                        await heartbeat
                except LeaseLostError:
                    log_trace(
                        "experiment_workflow",
                        "lease_lost",
                        status="error",
                        worker_id=self.worker_id,
                        job_id=job["job_id"],
                    )
                    logger.warning("Experiment lease lost job=%s", job["job_id"])
                except DBAPIError:
                    # A failed commit may already have persisted. Cancel this attempt
                    # and let lease expiry/reclaim resolve ownership, never replay here.
                    raise
                except Exception as exc:
                    # Check ownership and persist failure in the same transaction.
                    try:
                        self.repository.checkpoint(job=job, worker_id=self.worker_id, error=type(exc).__name__)
                    except LeaseLostError:
                        pass
                    latency_ms = (time.monotonic() - started_at) * 1000
                    log_trace(
                        "experiment_workflow",
                        "failed",
                        status="error",
                        latency_ms=latency_ms,
                        worker_id=self.worker_id,
                        job_id=job["job_id"],
                        error_type=type(exc).__name__,
                    )
                    logger.warning("Experiment worker failure job=%s type=%s", job["job_id"], type(exc).__name__)
                finally:
                    task.cancel()
                    heartbeat.cancel()
                    await asyncio.gather(task, heartbeat, return_exceptions=True)
        return len(jobs)

    async def run_forever(self):
        if not self.settings.research_experiments_enabled:
            raise RuntimeError("Set RESEARCH_EXPERIMENTS_ENABLED=true to start the experiment worker")
        retry_seconds = 1
        while True:
            try:
                claimed = await self.run_once()
            except DBAPIError as exc:
                if not _is_connection_failure(exc):
                    raise
                logger.warning("Experiment database unavailable; retrying in %ss", retry_seconds)
                await asyncio.sleep(retry_seconds)
                retry_seconds = min(retry_seconds * 2, 30)
                continue
            retry_seconds = 1
            if not claimed:
                await asyncio.sleep(self.settings.research_worker_poll_seconds)


def main():
    asyncio.run(ExperimentWorker().run_forever())


if __name__ == "__main__":
    main()
