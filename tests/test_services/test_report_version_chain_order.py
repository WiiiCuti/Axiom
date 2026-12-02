"""Axiom test report version chain order module."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

from src.services.repositories.reviews import JobRepository
from src.services.repositories.workspace import WorkspaceRepository
from src.services.workspace import WorkspaceService

_PARENT_REPORT = {
    "papers": [{"paper_id": "p1", "title": "base corpus", "year": 2024}],
    "claims": [],
    "papers_count": 1,
    "original_topic": "topic",
}
_CHILD_REPORT = {
    "papers": [{"paper_id": "c1", "title": "expansion corpus", "year": 2025}],
    "claims": [],
    "papers_count": 1,
    "original_topic": "topic",
}


def _report_with_ids(job_id: str, report: dict) -> dict:
    return {**report, "job_id": job_id}


async def _drive_action_to_completion(service: WorkspaceService, action_id: str) -> None:
    await service.execute_action(action_id)
    for _ in range(200):
        await asyncio.sleep(0.05)
        action = service.repository.get_action(action_id)
        if action and action["status"] in {"completed", "failed"}:
            return
    raise AssertionError("action did not reach a terminal state")


async def test_child_version_chains_after_unsynced_parent(postgres_test_url, monkeypatch):
    """Exact campaign-4 path: parent approved with a report, NO version yet
    (lazy sync never ran), action base NULL — the child completes and must
    chain AFTER the parent review, not steal version 1."""
    repository = WorkspaceRepository(postgres_test_url)
    jobs = JobRepository(postgres_test_url)
    service = WorkspaceService(repository, jobs, AsyncMock())

    actor = repository.upsert_actor("act_chain_order", display_name="Chain Order")
    project = repository.create_project(actor["actor_id"], "Chain project", "chain")
    project_id = project["project_id"]

    # Parent review: approved with a result, deliberately NOT version-synced.
    jobs.create_job("job_chain_parent", actor["actor_id"], "researcher", "topic", 10, execution_mode="autonomous")
    jobs.complete_job("job_chain_parent", _report_with_ids("job_chain_parent", _PARENT_REPORT))
    jobs.update_status("job_chain_parent", "approved")
    repository.link_review_job(
        project_id, "job_chain_parent", actor["actor_id"], "project_review", topic="topic", max_results=10
    )

    action = repository.create_action(
        {
            "project_id": project_id,
            "action_type": "search_more",
            "base_report_version_id": None,
            "parameters": {"query": "gap expansion", "limit": 5, "purpose": "missing_evidence"},
            "reason": "test",
            "acceptance_criteria": ["new papers pass screening"],
            "estimated_impact": {
                "summary": "t",
                "affected_paper_ids": [],
                "affected_claim_ids": [],
                "affected_gap_ids": [],
                "may_change_corpus": True,
                "requires_new_papers": True,
                "expected_new_papers_min": 0,
                "expected_new_papers_max": 5,
                "cost_class": "low",
            },
            "proposed_by": actor["actor_id"],
            "status": "proposed",
        }
    )
    repository.decide_action(action["action_id"], actor["actor_id"], "approved", "idem-chain", {})

    class _CompletingJobService:
        """Stands in for the worker: running the child finishes it."""

        def __init__(self) -> None:
            self.repository = jobs

        async def run(self, job_id: str, initial_state: dict) -> None:
            self.repository.complete_job(job_id, _report_with_ids(job_id, _CHILD_REPORT))
            self.repository.update_status(job_id, "approved")

    service.job_service = _CompletingJobService()
    monkeypatch.setattr(service, "_enrich_search_topic_with_graph_gaps", AsyncMock(side_effect=lambda p, t: t))

    await _drive_action_to_completion(service, action["action_id"])

    final_action = repository.get_action(action["action_id"])
    assert final_action["status"] == "completed", f"action failed: {final_action.get('failure')}"

    versions = repository.list_report_versions(project_id)  # version_number DESC
    by_job = {v["job_id"]: v for v in versions}
    parent_version = by_job["job_chain_parent"]
    child_version = by_job[final_action["executed_job_id"]]
    assert parent_version["version_number"] == 1, (
        f"parent review completed first but got v{parent_version['version_number']}"
    )
    assert child_version["version_number"] == 2
    assert child_version["parent_report_version_id"] == parent_version["report_version_id"], (
        "expansion must chain to the review it expands, not the reverse"
    )
    # The project default must point at the newest report (the expansion).
    project_row = repository.get_project(project_id) or {}
    assert project_row["active_report_version_id"] == child_version["report_version_id"]


async def test_lazy_sync_materializes_in_completion_order(postgres_test_url):
    """Backstop: one sync discovering several unmaterialized jobs must order
    them by job completion time, not by link creation order."""
    repository = WorkspaceRepository(postgres_test_url)
    jobs = JobRepository(postgres_test_url)
    service = WorkspaceService(repository, jobs, AsyncMock())

    actor = repository.upsert_actor("act_sync_order", display_name="Sync Order")
    project = repository.create_project(actor["actor_id"], "Sync project", "sync")
    project_id = project["project_id"]

    # job_linked_first is linked first but finishes later; job_linked_second
    # finishes earlier. Link order and completion order disagree.
    for job_id, report in (
        ("job_linked_first", _PARENT_REPORT),
        ("job_linked_second", _CHILD_REPORT),
    ):
        jobs.create_job(job_id, actor["actor_id"], "researcher", "topic", 10, execution_mode="autonomous")
        jobs.complete_job(job_id, _report_with_ids(job_id, report))
        jobs.update_status(job_id, "approved")
        repository.link_review_job(
            project_id, job_id, actor["actor_id"], "project_review", topic="topic", max_results=10
        )
    # complete_job wrote near-identical timestamps; backdate the first-linked
    # job so completion order provably disagrees with link order.
    from sqlalchemy import text as sql_text

    with jobs._connect() as session:  # noqa: SLF001 - test fixture only
        session.execute(
            sql_text("update review_jobs set completed_at = '2026-01-02T00:00:00+00:00' where id = 'job_linked_first'")
        )
        session.execute(
            sql_text("update review_jobs set completed_at = '2026-01-01T00:00:00+00:00' where id = 'job_linked_second'")
        )
    jobs._status_cache.invalidate("job_linked_first")
    jobs._status_cache.invalidate("job_linked_second")

    versions = service.sync_project_versions(project_id, actor["actor_id"])
    v1 = next(v for v in versions if v["version_number"] == 1)
    v2 = next(v for v in versions if v["version_number"] == 2)
    assert v1["job_id"] == "job_linked_second", "job that completed first must materialize as v1"
    assert v2["job_id"] == "job_linked_first"
    assert v2["parent_report_version_id"] == v1["report_version_id"]
