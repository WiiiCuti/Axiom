from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import update

from src.db.research_models import ResearchWorkflowJob
from src.db.session import session_scope
from src.services.repositories.research_corpus import ResearchContentRepository
from src.services.repositories.workspace import WorkspaceRepository


def test_research_workflow_lease_is_single_claim_and_recoverable(postgres_test_url: str):
    actor_id = "workflow_worker"
    projects = WorkspaceRepository(postgres_test_url)
    projects.upsert_actor(actor_id, display_name="Workflow Worker")
    project = projects.create_project(actor_id, "Worker project", "test")
    repository = ResearchContentRepository(postgres_test_url)
    job = repository.create_workflow_job(
        project_id=project["project_id"],
        requested_by=actor_id,
        job_type="graph_build",
        dedupe_key="corpus_worker",
        input_json={"corpus_version_id": "corpus_worker"},
        checkpoint_thread_id="worker:graph:corpus_worker",
    )

    first = repository.claim_queued_workflows(worker_id="worker-a", job_types={"graph_build"})
    assert [item["job_id"] for item in first] == [job["job_id"]]
    assert repository.claim_queued_workflows(worker_id="worker-b", job_types={"graph_build"}) == []
    with session_scope(postgres_test_url) as session:
        session.execute(
            update(ResearchWorkflowJob)
            .where(ResearchWorkflowJob.job_id == job["job_id"])
            .values(lease_expires_at=datetime.now(UTC) - timedelta(seconds=1))
        )
    assert repository.requeue_expired_workflows(job_types={"graph_build"}) == 1
    recovered = repository.claim_queued_workflows(worker_id="worker-b", job_types={"graph_build"})
    assert [item["job_id"] for item in recovered] == [job["job_id"]]
    assert recovered[0]["requested_by"] == actor_id


def test_fail_or_requeue_workflow_requeues_while_attempts_remain(postgres_test_url: str):
    actor_id = "workflow_retry"
    projects = WorkspaceRepository(postgres_test_url)
    projects.upsert_actor(actor_id, display_name="Workflow Retry")
    project = projects.create_project(actor_id, "Retry project", "test")
    repository = ResearchContentRepository(postgres_test_url)
    job = repository.create_workflow_job(
        project_id=project["project_id"],
        requested_by=actor_id,
        job_type="graph_build",
        dedupe_key="corpus_retry",
        input_json={"corpus_version_id": "corpus_retry"},
        checkpoint_thread_id="worker:graph:corpus_retry",
    )
    repository.claim_queued_workflows(worker_id="worker-a", job_types={"graph_build"})
    assert repository.workflow_job(project_id=project["project_id"], job_id=job["job_id"])["attempt"] == 1

    status = repository.fail_or_requeue_workflow(
        job_id=job["job_id"], error_code="ConflictError", error_detail="duplicate request"
    )

    assert status == "queued"
    stored = repository.workflow_job(project_id=project["project_id"], job_id=job["job_id"])
    assert stored["status"] == "queued"
    assert stored["lease_owner"] is None
    assert stored["error_code"] == "ConflictError"

    # Still has one attempt left (attempt=1 < max_attempts=2), so a worker can claim it again.
    recovered = repository.claim_queued_workflows(worker_id="worker-b", job_types={"graph_build"})
    assert [item["job_id"] for item in recovered] == [job["job_id"]]
    assert repository.workflow_job(project_id=project["project_id"], job_id=job["job_id"])["attempt"] == 2


def test_fail_or_requeue_workflow_fails_terminally_once_attempts_are_exhausted(postgres_test_url: str):
    actor_id = "workflow_retry_exhausted"
    projects = WorkspaceRepository(postgres_test_url)
    projects.upsert_actor(actor_id, display_name="Workflow Retry Exhausted")
    project = projects.create_project(actor_id, "Retry exhausted project", "test")
    repository = ResearchContentRepository(postgres_test_url)
    job = repository.create_workflow_job(
        project_id=project["project_id"],
        requested_by=actor_id,
        job_type="graph_build",
        dedupe_key="corpus_retry_exhausted",
        input_json={"corpus_version_id": "corpus_retry_exhausted"},
        checkpoint_thread_id="worker:graph:corpus_retry_exhausted",
    )
    repository.claim_queued_workflows(worker_id="worker-a", job_types={"graph_build"})
    repository.fail_or_requeue_workflow(job_id=job["job_id"], error_code="Boom", error_detail="first failure")
    repository.claim_queued_workflows(worker_id="worker-a", job_types={"graph_build"})

    status = repository.fail_or_requeue_workflow(job_id=job["job_id"], error_code="Boom", error_detail="second failure")

    assert status == "failed"
    stored = repository.workflow_job(project_id=project["project_id"], job_id=job["job_id"])
    assert stored["status"] == "failed"
    assert stored["completed_at"] is not None
    assert repository.claim_queued_workflows(worker_id="worker-b", job_types={"graph_build"}) == []


def test_research_workflow_idempotency_returns_the_original_job(postgres_test_url: str):
    actor_id = "workflow_idempotency"
    projects = WorkspaceRepository(postgres_test_url)
    projects.upsert_actor(actor_id, display_name="Workflow Idempotency")
    project = projects.create_project(actor_id, "Idempotency project", "test")
    repository = ResearchContentRepository(postgres_test_url)
    values = {
        "project_id": project["project_id"],
        "requested_by": actor_id,
        "job_type": "graph_build",
        "dedupe_key": "corpus_idempotency",
        "input_json": {"corpus_version_id": "corpus_idempotency"},
        "checkpoint_thread_id": "worker:graph:corpus_idempotency",
        "idempotency_key": "request-1",
    }

    first = repository.create_workflow_job(**values)
    second = repository.create_workflow_job(**values)

    assert second["job_id"] == first["job_id"]
    with pytest.raises(ValueError, match="Idempotency key"):
        repository.create_workflow_job(**(values | {"input_json": {"corpus_version_id": "another-corpus"}}))
