"""Axiom worker main module."""

from __future__ import annotations

import asyncio
import logging
import os

os.environ.setdefault("RUNTIME_ROLE", "worker")
os.environ.setdefault("WORKER_MODE", "external")

from src.api.routers.reviews import job_service, repository
from src.config import get_settings
from src.services.worker_runtime import AxiomWorkerRuntime
from src.workers.research_worker import ResearchWorkflowWorker


async def main() -> None:
    settings = get_settings()
    runtime = AxiomWorkerRuntime(repository, job_service, settings)
    await runtime.start()
    research_task: asyncio.Task[None] | None = None
    # Artifact generation is enabled independently of the optional graph,
    # curation, shared-knowledge, and discovery feature flags. A dormant
    # worker is harmless; without it queued reader artifacts would never run.
    if settings.research_worker_enabled:
        research_task = asyncio.create_task(ResearchWorkflowWorker().run_forever())
    try:
        await asyncio.Event().wait()
    finally:
        if research_task is not None:
            research_task.cancel()
            await asyncio.gather(research_task, return_exceptions=True)
        await runtime.stop()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(main())
