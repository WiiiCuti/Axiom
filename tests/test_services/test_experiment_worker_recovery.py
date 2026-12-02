"""Worker retry policy and cancellation without external service connections."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from sqlalchemy.exc import OperationalError, ProgrammingError

from src.experiments.repository import LeaseLostError
from src.workers.experiment_worker import ExperimentWorker, _is_connection_failure


def db_error(sqlstate=None, *, invalidated=False, cls=OperationalError):
    original = RuntimeError("database unavailable")
    original.sqlstate = sqlstate
    return cls("SELECT 1", {}, original, connection_invalidated=invalidated)


def worker():
    instance = ExperimentWorker.__new__(ExperimentWorker)
    instance.settings = SimpleNamespace(research_experiments_enabled=True, research_worker_poll_seconds=5)
    instance.worker_id = "test-owner"
    instance.content = Mock()
    instance.content.claim_queued_workflows.return_value = []
    instance.repository = Mock()
    instance.service = SimpleNamespace(run_job=AsyncMock())
    return instance


@pytest.mark.parametrize("state", [None, "08001", "08006", "57P01", "57P02", "57P03"])
def test_connection_failure_classification(state):
    assert _is_connection_failure(db_error(state))


@pytest.mark.parametrize("state", ["28P01", "3D000", "42501", "57014", "40001", "23505"])
def test_other_database_errors_are_not_retried(state):
    assert not _is_connection_failure(db_error(state))


def test_invalidated_connection_is_retryable_but_programming_error_is_not():
    assert _is_connection_failure(db_error(invalidated=True))
    assert not _is_connection_failure(db_error(cls=ProgrammingError))


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["requeue_expired_workflows", "claim_queued_workflows"])
async def test_same_worker_recovers_from_queue_connection_failure(monkeypatch, stage):
    instance = worker()
    getattr(instance.content, stage).side_effect = [db_error(), []]
    sleep = AsyncMock(side_effect=[None, asyncio.CancelledError()])
    monkeypatch.setattr(asyncio, "sleep", sleep)
    with pytest.raises(asyncio.CancelledError):
        await instance.run_forever()
    assert getattr(instance.content, stage).call_count == 2
    assert [call.args[0] for call in sleep.call_args_list] == [1, 5]
    instance.repository.checkpoint.assert_not_called()


@pytest.mark.asyncio
async def test_backoff_is_capped_and_resets_after_success(monkeypatch):
    instance = worker()
    instance.run_once = AsyncMock(side_effect=[*[db_error()] * 8, 1, db_error(), asyncio.CancelledError()])
    sleep = AsyncMock()
    monkeypatch.setattr(asyncio, "sleep", sleep)
    with pytest.raises(asyncio.CancelledError):
        await instance.run_forever()
    assert [call.args[0] for call in sleep.call_args_list] == [1, 2, 4, 8, 16, 30, 30, 30, 1]


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [db_error("28P01"), db_error(cls=ProgrammingError), ValueError("bug")])
async def test_permanent_errors_escape_retry_loop(monkeypatch, error):
    instance = worker()
    instance.run_once = AsyncMock(side_effect=error)
    sleep = AsyncMock()
    monkeypatch.setattr(asyncio, "sleep", sleep)
    with pytest.raises(type(error)):
        await instance.run_forever()
    sleep.assert_not_awaited()


@pytest.mark.asyncio
async def test_shutdown_interrupts_backoff(monkeypatch):
    instance = worker()
    instance.run_once = AsyncMock(side_effect=db_error())
    monkeypatch.setattr(asyncio, "sleep", AsyncMock(side_effect=asyncio.CancelledError()))
    with pytest.raises(asyncio.CancelledError):
        await instance.run_forever()
    assert instance.run_once.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [db_error(), LeaseLostError("lost")])
async def test_heartbeat_failure_cancels_active_execution_without_writing(failure):
    instance = worker()
    instance.content.claim_queued_workflows.return_value = [{"job_id": "job", "project_id": "project"}]
    started, cancelled = asyncio.Event(), asyncio.Event()

    async def execute(*args):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    async def heartbeat(*args):
        await started.wait()
        raise failure

    instance.service.run_job = execute
    instance._heartbeat = heartbeat
    if isinstance(failure, LeaseLostError):
        assert await instance.run_once() == 1
    else:
        with pytest.raises(OperationalError):
            await instance.run_once()
    assert cancelled.is_set()
    instance.repository.checkpoint.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("during_error_checkpoint", [False, True])
async def test_service_or_error_checkpoint_db_failure_cancels_heartbeat(during_error_checkpoint):
    instance = worker()
    instance.content.claim_queued_workflows.return_value = [{"job_id": "job", "project_id": "project"}]
    started, cancelled = asyncio.Event(), asyncio.Event()

    async def heartbeat(*args):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    async def execute(*args):
        await started.wait()
        raise ValueError("execution failed") if during_error_checkpoint else db_error()

    instance.service.run_job = execute
    instance._heartbeat = heartbeat
    instance.repository.checkpoint.side_effect = db_error()
    with pytest.raises(OperationalError):
        await instance.run_once()
    assert cancelled.is_set()
    assert instance.repository.checkpoint.call_count == int(during_error_checkpoint)
