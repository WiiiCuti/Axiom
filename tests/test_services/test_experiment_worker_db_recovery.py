"""Same-process recovery after real PostgreSQL connection refusal."""

import asyncio
import socket
from unittest.mock import AsyncMock

import pytest
from sqlalchemy.engine import make_url

from src.config import get_settings
from src.experiments.runner import DockerRunner
from src.services.repositories.research_corpus import ResearchContentRepository
from src.workers.experiment_worker import ExperimentWorker
from tests.test_services.test_experiments import Generator, setup_run


@pytest.mark.asyncio
async def test_same_process_recovers_real_connection_refusal(postgres_test_url, monkeypatch):
    import os

    if os.environ.get("AXIOM_TEST_DOCKER") != "1":
        pytest.skip("Set AXIOM_TEST_DOCKER=1 for real sandbox execution")
    repo, project, actor, spec = setup_run(postgres_test_url)
    job = repo.enqueue(
        project_id=project["project_id"], actor_id=actor["actor_id"], spec=spec, idempotency_key="connection-recovery"
    )
    monkeypatch.setattr(get_settings(), "research_experiments_enabled", True)
    instance = ExperimentWorker(postgres_test_url)
    instance.service.generator = Generator()
    instance.service.runner = DockerRunner()
    # Reserve a non-listening local port so refusal is real and cannot hit a service.
    with socket.socket() as refused:
        refused.bind(("127.0.0.1", 0))
        unavailable_url = make_url(postgres_test_url).set(host="127.0.0.1", port=refused.getsockname()[1])
        instance.content = ResearchContentRepository(unavailable_url.render_as_string(hide_password=False))
        real_sleep = asyncio.sleep
        recovered = False
        original_run_once = instance.run_once

        async def sleep(delay):
            nonlocal recovered
            if not recovered:
                assert delay == 1
                assert repo.get(project_id=project["project_id"], job_id=job["job_id"])["status"] == "queued"
                instance.content = ResearchContentRepository(postgres_test_url)
                recovered = True
                return
            await real_sleep(delay)

        async def run_once():
            count = await original_run_once()
            if count:
                raise asyncio.CancelledError()
            return count

        monkeypatch.setattr(asyncio, "sleep", sleep)
        instance.run_once = run_once
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(instance.run_forever(), timeout=90)
    result = repo.get(project_id=project["project_id"], job_id=job["job_id"])
    assert recovered and result["status"] == "completed"
    assert result["state"]["quality_status"] == "valid_result"
    assert result["state"]["final_test"]["metrics"]["mean"] == 1
    # A completed job remains unclaimable after reconnecting/polling again.
    instance.service.run_job = AsyncMock()
    assert await original_run_once() == 0
    instance.service.run_job.assert_not_awaited()
