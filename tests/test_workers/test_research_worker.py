from __future__ import annotations

import pytest

from src.services.observability import current_context
from src.workers.research_worker import ResearchWorkflowWorker


@pytest.mark.asyncio
async def test_research_worker_claims_and_dispatches_a_queued_graph_build() -> None:
    calls: list[dict] = []

    class Content:
        def requeue_expired_workflows(self, **kwargs):
            assert kwargs["job_types"] == {
                "graph_build",
                "corpus_curation",
                "discovery",
                "knowledge_promotion",
                "artifact_generation",
            }

        def claim_queued_workflows(self, **kwargs):
            assert kwargs["worker_id"] == "test-worker"
            return [
                {
                    "job_id": "rjob_1",
                    "project_id": "project_1",
                    "requested_by": "actor_1",
                    "job_type": "graph_build",
                    "input_json": {"corpus_version_id": "corpus_1", "extraction_schema_version": "scientific_core"},
                }
            ]

    class Graphs:
        async def run_job(self, **kwargs):
            calls.append({**kwargs, "context": current_context()})
            return {"graph_version_id": "graph_1", "status": "published"}

    worker = object.__new__(ResearchWorkflowWorker)
    worker.worker_id = "test-worker"
    worker.content = Content()
    worker.graphs = Graphs()

    assert await worker.run_once() == 1
    assert calls == [
        {
            "job_id": "rjob_1",
            "project_id": "project_1",
            "corpus_version_id": "corpus_1",
            "actor_id": "actor_1",
            "require_review": False,
            "extraction_schema_version": "scientific_core",
            # Forwarded since the autonomous-publish fix: jobs that did not
            # opt in keep the human review gate exactly as before.
            "publish_autonomously": False,
            # G3.1b: snowball citation pairs ride the same job input.
            "citation_pairs": [],
            "context": {"job_id": "rjob_1", "project_id": "project_1"},
        }
    ]


@pytest.mark.asyncio
async def test_research_worker_enqueues_discovery_only_after_a_published_graph(monkeypatch) -> None:
    calls: list[dict] = []

    class Graphs:
        async def run_job(self, **_kwargs):
            return {"graph_version_id": "graph_1", "status": "published"}

    class Discovery:
        def enqueue(self, **kwargs):
            calls.append(kwargs)

    worker = object.__new__(ResearchWorkflowWorker)
    worker.graphs = Graphs()
    worker.discovery = Discovery()
    monkeypatch.setattr(
        "src.workers.research_worker.get_settings",
        lambda: type("Settings", (), {"research_discovery_enabled": True})(),
    )

    await worker._run(
        {
            "job_id": "job_1",
            "project_id": "project_1",
            "requested_by": "actor_1",
            "job_type": "graph_build",
            "input_json": {"corpus_version_id": "corpus_1"},
        }
    )

    assert calls == [
        {
            "project_id": "project_1",
            "graph_version_id": "graph_1",
            "shared_graph_version_id": None,
            "discovery_scope": "project_only",
            "actor_id": "actor_1",
            "idempotency_key": "auto-discovery:graph_1",
        }
    ]


@pytest.mark.asyncio
async def test_research_worker_does_not_enqueue_discovery_for_an_unpublished_graph(monkeypatch) -> None:
    class Graphs:
        async def run_job(self, **_kwargs):
            return {"graph_version_id": "graph_1", "status": "reviewing"}

    class Discovery:
        def enqueue(self, **_kwargs):
            raise AssertionError("Discovery must wait for graph publication")

    worker = object.__new__(ResearchWorkflowWorker)
    worker.graphs = Graphs()
    worker.discovery = Discovery()
    monkeypatch.setattr(
        "src.workers.research_worker.get_settings",
        lambda: type("Settings", (), {"research_discovery_enabled": True})(),
    )

    await worker._run(
        {
            "job_id": "job_1",
            "project_id": "project_1",
            "requested_by": "actor_1",
            "job_type": "graph_build",
            "input_json": {"corpus_version_id": "corpus_1"},
        }
    )
