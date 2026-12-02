"""The reviewer gate must announce its stage on both pause paths.

No node ever writes ``hitl_stage="review"`` into the graph state — the value is
derived from the paused node names. The reviewer gate is only ever reached after
the user has already resumed past the sub-query and paper gates, so a resume path
that forgets to pass those names leaves the UI polling ``hitl_waiting`` with no
idea which panel to open.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import pytest

from src.services import jobs as jobs_module
from src.services.jobs import AxiomJobService


@pytest.mark.parametrize(
    "verdict,expected",
    [
        ({"passed": False, "deficiencies": [{"code": "NO_VERIFIED_GAPS"}]}, "needs_remedy"),
        ({"passed": True, "deficiencies": []}, "passed"),
        (None, "not_evaluated"),
    ],
)
def test_completed_report_exposes_quality_independently_of_workflow_status(verdict, expected):
    from src.models.schemas.reviews import AxiomResultResponse

    budget = {"allowed": False, "reason": "max_remedy_rounds"}
    persisted = jobs_module._result_from_state({"critic_verdict": verdict, "budget_status": budget})
    response = AxiomResultResponse(
        **persisted,
        job_id="job_quality",
        status="approved",
        topic="reasoning",
        review_summary={"total_claims": 0, "reviewed_claims": 0, "supported_claims": 0, "unsupported_claims": 0},
    )
    assert response.quality_status == expected
    assert response.critic_verdict == verdict
    assert response.budget_status == budget


class _RecordingRepository:
    database_url = "postgresql://stub/stub"

    def __init__(self) -> None:
        self.completed: list[dict[str, Any]] = []
        self.finalized: list[dict[str, Any]] = []
        self.failures: list[str] = []

    def update_progress(self, *_args, **_kwargs) -> None:
        return None

    def complete_job(self, _job_id: str, result: dict[str, Any]) -> None:
        self.completed.append(result)

    def finalize_job(self, _job_id: str, state: dict[str, Any]) -> None:
        self.finalized.append(state)

    def fail_job(self, _job_id: str, error: str) -> None:
        self.failures.append(error)

    def assert_execution_fence(self, *_args, **_kwargs) -> None:
        return None


def _paused_agent(state: dict[str, Any], paused_at: tuple[str, ...]):
    class _Agent:
        async def astream(self, _input, config=None, stream_mode=None):
            # One update, then the graph parks on the interrupt.
            for node, values in (("compose_literature_review", {"literature_review": {"title": "T"}}),):
                yield {node: values}

        async def aget_state(self, _config):
            return SimpleNamespace(values=state, next=paused_at)

    return _Agent()


@pytest.fixture
def stub_graph_runtime(monkeypatch):
    """Replace the checkpointer and compiled graph with in-memory stubs."""

    @asynccontextmanager
    async def _checkpointer(_url):
        yield SimpleNamespace(setup=_noop)

    async def _noop():
        return None

    monkeypatch.setattr(jobs_module.AsyncPostgresSaver, "from_conn_string", staticmethod(_checkpointer), raising=False)
    monkeypatch.setattr(jobs_module, "_persist_report_message", lambda *_args, **_kwargs: None)

    def _install(state: dict[str, Any], paused_at: tuple[str, ...]) -> None:
        agent = _paused_agent(state, paused_at)
        monkeypatch.setattr(jobs_module, "uncompiled_graph", SimpleNamespace(compile=lambda **_kwargs: agent))

    return _install


@pytest.mark.asyncio
async def test_resume_pausing_at_human_review_reports_the_review_stage(stub_graph_runtime):
    # review_papers_node clears hitl_stage before the reviewer gate is reached.
    state = {"job_id": "job_1", "papers": [], "claims": [], "hitl_stage": None, "error": None}
    stub_graph_runtime(state, ("human_review",))
    repository = _RecordingRepository()

    await AxiomJobService(repository).resume("job_1", {"hitl_decision": "approve"})

    assert repository.completed, "a HITL pause must persist a result snapshot"
    assert repository.completed[-1]["hitl_stage"] == "review"


@pytest.mark.asyncio
async def test_run_pausing_at_human_review_reports_the_review_stage(stub_graph_runtime):
    state = {"job_id": "job_2", "papers": [], "claims": [], "hitl_stage": None, "error": None}
    stub_graph_runtime(state, ("human_review",))
    repository = _RecordingRepository()

    await AxiomJobService(repository).run("job_2", {"original_topic": "t"})

    assert repository.completed[-1]["hitl_stage"] == "review"


@pytest.mark.asyncio
async def test_resume_keeps_the_stage_a_node_already_declared(stub_graph_runtime):
    """A pause at the paper gate keeps the stage the previous node set."""
    state = {"job_id": "job_3", "papers": [], "claims": [], "hitl_stage": "papers", "error": None}
    stub_graph_runtime(state, ("review_papers",))
    repository = _RecordingRepository()

    await AxiomJobService(repository).resume("job_3", {"mode": "ranked"})

    assert repository.completed[-1]["hitl_stage"] == "papers"
