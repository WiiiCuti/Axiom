"""Dedicated coordinator: one leased step, then release while children run."""

import asyncio
import logging
from time import monotonic

from src.config import get_settings
from src.research_programs.repository import ProgramLeaseError, ProgramRepository
from src.research_programs.service import ProgramBudgetError, ResearchProgramService
from src.services.observability import bind_log_context, log_trace

logger = logging.getLogger(__name__)


class ResearchProgramWorker:
    def __init__(self, database_url=None):
        self.settings = get_settings()
        self.repository = ProgramRepository(
            database_url or self.settings.product_database_url or self.settings.database_url,
            database_url or self.settings.database_url,
        )
        self.service = ResearchProgramService(self.repository)

    async def run_once(self):
        if not self.settings.research_programs_enabled or not self.settings.research_experiments_enabled:
            return 0
        program = self.repository.claim()
        if program is None:
            return 0
        start_time = monotonic()
        with bind_log_context(program_id=program["program_id"], project_id=program["project_id"]):
            logger.info("Research program tick program=%s phase=%s", program["program_id"], program["state"]["phase"])
            log_trace(
                "program_workflow",
                "tick_started",
                program_id=program["program_id"],
                project_id=program["project_id"],
                phase=program["state"]["phase"],
                revision=program["revision"],
            )
            prior_failure = program["state"].pop("step_failure", {})
            try:
                try:
                    await self.service.tick(program)
                except ProgramBudgetError as exc:
                    self.service.exhaust_budget(program, str(exc))
                except ProgramLeaseError:
                    raise
                except Exception as exc:
                    # Errors consume reserved calls. Two consecutive failures at the
                    # same checkpoint require intervention; never spin indefinitely.
                    latency_ms = (monotonic() - start_time) * 1000
                    state = program["state"]
                    errors = state["errors"]
                    phase = state["phase"]
                    errors.append(
                        {
                            "phase": phase,
                            "revision": program["revision"],
                            "type": type(exc).__name__,
                            "message": str(exc)[:500],
                        }
                    )
                    log_trace(
                        "program_workflow",
                        "tick_failed",
                        status="error",
                        program_id=program["program_id"],
                        project_id=program["project_id"],
                        phase=phase,
                        error_type=type(exc).__name__,
                        latency_ms=latency_ms,
                    )
                    logger.warning(
                        "Research program failed program=%s phase=%s type=%s",
                        program["program_id"],
                        phase,
                        type(exc).__name__,
                    )
                    count = prior_failure.get("count", 0) + 1 if prior_failure.get("phase") == phase else 1
                    state["step_failure"] = {"phase": phase, "count": count}
                    if count >= 2:
                        self.service.block(program, "repeated_step_failure")
                    else:
                        self.repository.save(program, release=True, delay=10)
                else:
                    latency_ms = (monotonic() - start_time) * 1000
                    log_trace(
                        "program_workflow",
                        "tick_completed",
                        program_id=program["program_id"],
                        project_id=program["project_id"],
                        phase=program["state"]["phase"],
                        latency_ms=latency_ms,
                    )
                    logger.info(
                        "Research program tick completed program=%s phase=%s in %.2fs",
                        program["program_id"],
                        program["state"]["phase"],
                        latency_ms / 1000,
                    )
            except ProgramLeaseError:
                latency_ms = (monotonic() - start_time) * 1000
                log_trace(
                    "program_workflow",
                    "lease_lost",
                    status="error",
                    program_id=program["program_id"],
                    project_id=program["project_id"],
                    latency_ms=latency_ms,
                )
                logger.info("Research program lease lost program=%s", program["program_id"])
        return 1

    async def run_forever(self):
        if not self.settings.research_programs_enabled or not self.settings.research_experiments_enabled:
            raise RuntimeError("Set RESEARCH_PROGRAMS_ENABLED=true and RESEARCH_EXPERIMENTS_ENABLED=true")
        while True:
            if not await self.run_once():
                await asyncio.sleep(self.settings.research_worker_poll_seconds)


def main():
    logging.basicConfig(level=logging.INFO)
    asyncio.run(ResearchProgramWorker().run_forever())


if __name__ == "__main__":
    main()
