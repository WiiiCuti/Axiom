"""Axiom worker runtime module."""

from __future__ import annotations

import asyncio
import logging
import os
import socket
import time
from collections.abc import Awaitable
from uuid import uuid4

from src.config import Settings
from src.services.jobs import AxiomJobService
from src.services.redis_jobs import RedisJobNotifier
from src.services.repositories.reviews import JobRepository

logger = logging.getLogger(__name__)


class AxiomWorkerRuntime:
    """AxiomWorkerRuntime component."""

    def __init__(
        self,
        repository: JobRepository,
        job_service: AxiomJobService,
        settings: Settings,
        notifier: RedisJobNotifier | None = None,
    ) -> None:
        self.repository = repository
        self.job_service = job_service
        self.settings = settings
        self.notifier = notifier or RedisJobNotifier(settings)
        self.worker_id = f"{socket.gethostname()}:{os.getpid()}:{uuid4().hex[:8]}"
        self._tasks: set[asyncio.Task[None]] = set()
        self._scanner: asyncio.Task[None] | None = None
        self._stopping = asyncio.Event()

    @property
    def active_jobs(self) -> int:
        return len(self._tasks)

    async def start(self) -> None:
        if self._scanner is not None:
            return
        logger.info(
            "Literature-review worker started (mode=%s, concurrency=%s)",
            self.settings.worker_mode,
            self.settings.worker_max_concurrent_jobs,
        )
        await self.notifier.start(consumer=self.worker_id)
        self._scanner = asyncio.create_task(self._run_loop(), name="axiom-job-worker")

    async def stop(self) -> None:
        self._stopping.set()
        tasks = [*self._tasks]
        if self._scanner is not None:
            self._scanner.cancel()
            tasks.append(self._scanner)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await self.notifier.close()
        self._scanner = None

    async def dispatch_once(self) -> None:
        """Execute dispatch once."""
        available = self.settings.worker_max_concurrent_jobs - self.active_jobs
        if available <= 0:
            return

        for job_id, payload in self.repository.get_resuming_jobs(
            limit=available, worker_id=self.worker_id, lease_seconds=self.settings.worker_lease_seconds
        ):
            self._launch(
                job_id,
                self.job_service.resume(
                    job_id,
                    payload,
                    worker_id=self.worker_id,
                    execution_fence=payload.get("_execution_fence"),
                ),
                "resume",
            )
        available = self.settings.worker_max_concurrent_jobs - self.active_jobs
        if available <= 0:
            return
        for job_id, initial_state in self.repository.claim_queued_jobs(
            limit=available, worker_id=self.worker_id, lease_seconds=self.settings.worker_lease_seconds
        ):
            self._launch(
                job_id,
                self.job_service.run(
                    job_id,
                    initial_state,
                    worker_id=self.worker_id,
                    execution_fence=initial_state.get("_execution_fence"),
                ),
                "run",
            )

    def _launch(self, job_id: str, coroutine: Awaitable[None], operation: str) -> None:
        task = asyncio.create_task(coroutine, name=f"axiom-{operation}:{job_id}")
        self._tasks.add(task)

        def _completed(finished: asyncio.Task[None]) -> None:
            self._tasks.discard(finished)
            if finished.cancelled():
                return
            try:
                finished.result()
            except Exception:
                logger.exception("Unhandled worker task failure for job %s", job_id)

        task.add_done_callback(_completed)

    async def _run_loop(self) -> None:
        next_heartbeat = 0.0
        while not self._stopping.is_set():
            try:
                if time.monotonic() >= next_heartbeat:
                    reclaimed = self.repository.reclaim_expired_jobs()
                    if reclaimed:
                        logger.warning("Reclaimed expired jobs from a dead worker: %s", ", ".join(reclaimed))
                    self.repository.renew_worker_leases(self.worker_id, self.settings.worker_lease_seconds)
                    next_heartbeat = time.monotonic() + self.settings.worker_heartbeat_seconds
                await self.dispatch_once()
                if self.notifier.enabled and not self.notifier.subscribed:
                    await self.notifier.start(consumer=self.worker_id)
                if self.notifier.subscribed:
                    available = max(1, self.settings.worker_max_concurrent_jobs - self.active_jobs)
                    pending = await self.notifier.reclaim_pending(available, self.settings.worker_lease_seconds * 1000)
                    fresh = await self.notifier.read_requests(available)
                    for message_id, _ in [*pending, *fresh]:
                        await self.dispatch_once()
                        await self.notifier.acknowledge(message_id)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Job worker dispatch scan failed")
            if self.notifier.subscribed:
                await asyncio.sleep(0)
            else:
                try:
                    await asyncio.wait_for(self._stopping.wait(), timeout=self.settings.worker_poll_seconds)
                except TimeoutError:
                    pass
