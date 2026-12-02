import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from src.api.routers import reviews as routes
from src.api.routers import workspace as ws_routes
from src.config import get_settings
from src.services import workspace as ws_service_module
from src.services.full_text import ResolvedFullText
from src.services.repositories.reviews import JobRepository
from src.services.repositories.workspace import ProjectResearchBusyError, WorkspaceRepository
from src.services.vector_store import VectorStoreError
from src.services.workspace import WorkspaceService


@pytest.fixture
def ws_isolated(postgres_test_url, monkeypatch):
    jobs = JobRepository(postgres_test_url)
    repository = WorkspaceRepository(postgres_test_url)
    job_service = SimpleNamespace(run=AsyncMock(), resume=AsyncMock(), repository=jobs)
    service = WorkspaceService(repository, jobs, job_service)

    # availability. Mock Qdrant so deletion tests do not fail on missing server.
    mock_vector_store = AsyncMock()
    mock_vector_store.delete_job_vectors = AsyncMock(return_value=None)
    monkeypatch.setattr(
        "src.api.routers.workspace.QdrantVectorStore",
        lambda **kwargs: mock_vector_store,
    )

    monkeypatch.setattr(ws_routes, "ws_repository", repository)
    monkeypatch.setattr(ws_routes, "ws_service", service)
    monkeypatch.setattr(ws_routes, "review_repository", jobs)
    monkeypatch.setattr(ws_routes, "job_service", job_service)
    monkeypatch.setattr(routes, "repository", jobs)
    monkeypatch.setattr(routes, "job_service", job_service)
    return repository, jobs, service


async def login(client, token="researcher:alice"):
    response = await client.post("/api/v1/auth/session", json={"bootstrap_token": token})
    assert response.status_code == 201
    return response.json()["actor"]


async def create_project(client):
    response = await client.post("/api/v1/projects", json={"name": "Grounded project", "description": "test"})
    assert response.status_code == 201
    return response.json()["project"]


def report_fixture():
    return {
        "original_topic": "AI literature review",
        "search_query": "AI literature review",
        "papers": [
            {
                "paper_id": "W1",
                "title": "Grounded review",
                "authors": ["A"],
                "year": 2025,
                "doi": None,
                "url": "https://openalex.org/W1",
                "abstract": "The method reduces review time.",
            }
        ],
        "claims": [
            {
                "claim_id": "c1",
                "claim_type": "contribution",
                "text": "The method reduces review time.",
                "supporting_paper_ids": ["W1"],
                "evidence": [{"paper_id": "W1", "quote": "The method reduces review time.", "section": "abstract"}],
                "validation_status": "valid",
                "validation_errors": [],
            }
        ],
        "evidence_rows": [],
        "themes": [],
        "decision_trace": [],
        "potential_gaps": [
            {
                "gap_id": "gap1",
                "aspect": "rural settings",
                "papers_checked": 1,
                "coverage": [{"paper_id": "W1", "mentioned": False, "evidence_quote": None}],
                "scope_statement": "Within 1 OpenAlex abstract, rural settings were not reported.",
            }
        ],
        "references": [
            {
                "paper_id": "W1",
                "title": "Grounded review",
                "authors": ["A"],
                "year": 2025,
                "doi": None,
                "url": "https://openalex.org/W1",
                "source": "openalex",
                "metadata_valid": True,
            }
        ],
        "scope_disclaimer": "Limited to this OpenAlex abstract corpus.",
    }


@pytest.mark.asyncio
async def test_v2_requires_opaque_session(client, ws_isolated):
    response = await client.get("/api/v1/me")
    assert response.status_code == 401
    await login(client)
    response = await client.get("/api/v1/me")
    assert response.status_code == 200
    assert response.json()["actor"]["actor_id"] == "alice"


@pytest.mark.asyncio
async def test_v2_forbids_identity_extra_fields(client, ws_isolated):
    await login(client)
    response = await client.post(
        "/api/v1/projects",
        json={"name": "Project", "description": "", "user_id": "mallory", "role": "owner"},
    )
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_project_accept_persists_content_before_legacy_vector_index(client, ws_isolated, monkeypatch):
    repository, jobs, _ = ws_isolated
    await login(client)
    project = await create_project(client)
    job_id = "job_project_content"
    repository.link_review_job(project["project_id"], job_id, "alice", "project_review")
    jobs.create_job(job_id, "alice", "researcher", "Durable content", 10)
    result = report_fixture()
    result["papers_count"] = 1
    result["papers"][0]["is_open_access"] = True
    result["papers"][0]["cited_by_count"] = 0
    jobs.complete_job(job_id, result)
    calls: list[str] = []

    class FakeResolver:
        async def resolve(self, paper):
            calls.append("resolve")
            assert paper["paper_id"] == "W1"
            # Use the real contract so a new field cannot silently bypass the stub.
            return ResolvedFullText(text="Durable OA text.", source="https://example.test/paper.pdf")

        async def close(self):
            return None

    class FakeContentRepository:
        def persist_public_content(self, **kwargs):
            calls.append("persist")
            assert kwargs["project_id"] == project["project_id"]
            assert kwargs["actor_id"] == "alice"
            return {
                "paper_id": "W1",
                "content_id": "cnt_1",
                "content_policy_id": "cpol_1",
                "content_hash": "hash_1",
                "chunk_ids": ["chk_1"],
                "created": True,
            }

    class FakeVectorStore:
        collection = "legacy-test"

        async def index_accepted_paper(self, _paper, _text, _job_id):
            calls.append("index")
            return 1

    monkeypatch.setattr(ws_routes, "FullTextResolver", FakeResolver)
    monkeypatch.setattr(ws_routes, "research_content_repository", FakeContentRepository())
    monkeypatch.setattr(ws_routes, "QdrantVectorStore", FakeVectorStore)
    # This test pins the durable-content ordering only; the research vector index
    # is a separate concern and must not depend on the developer's .env flag.
    monkeypatch.setattr(get_settings(), "research_vector_enabled", False, raising=False)

    response = await client.post(f"/api/v1/projects/{project['project_id']}/reviews/{job_id}/papers/W1/accept")

    assert response.status_code == 200, response.text
    assert calls == ["resolve", "persist", "index"]
    assert response.json()["content_id"] == "cnt_1"
    assert jobs.get_result(job_id)["papers"][0]["review_status"] == "valid"


@pytest.mark.asyncio
async def test_project_owner_can_delete_finished_review_and_dependencies(client, ws_isolated):
    repository, jobs, _ = ws_isolated
    await login(client)
    project = await create_project(client)
    created = await client.post(
        f"/api/v1/projects/{project['project_id']}/reviews",
        json={"topic": "Disposable test review", "max_results": 10},
    )
    assert created.status_code == 202
    job_id = created.json()["job_id"]

    active_delete = await client.delete(f"/api/v1/projects/{project['project_id']}/reviews/{job_id}")
    assert active_delete.status_code == 409
    assert active_delete.json()["detail"]["code"] == "REVIEW_ACTIVE"

    jobs.fail_job(job_id, "test complete")
    version = repository.create_report_version(
        project["project_id"], report_fixture(), "alice", "test fixture", job_id=job_id
    )
    revised_report = report_fixture()
    revised_report["claims"][0]["text"] = "The revised method reduces review time."
    revised_version = repository.create_report_version(
        project["project_id"], revised_report, "alice", "reviewer revision", job_id=job_id
    )
    assert version["version_number"] == 1
    assert revised_version["version_number"] == 2
    next_job_version = repository.create_report_version(
        project["project_id"], report_fixture(), "alice", "second review", job_id="job_second_project_review"
    )
    assert next_job_version["version_number"] == 3
    deleted = await client.delete(f"/api/v1/projects/{project['project_id']}/reviews/{job_id}")
    assert deleted.status_code == 204
    assert repository.project_for_job(job_id) is None
    assert repository.get_report_version(project["project_id"], version["report_version_id"]) is None
    assert repository.get_report_version(project["project_id"], revised_version["report_version_id"]) is None
    assert jobs.get_status(job_id) is None
    listed = await client.get(f"/api/v1/projects/{project['project_id']}/reviews")
    assert listed.json()["items"] == []


@pytest.mark.asyncio
async def test_project_queues_many_threads_but_caps_two_active_agents(client, ws_isolated):
    """Migration 0004 relaxed the gate: queueing is free, two agents may run.

    The API only persists queued work, so the 409 now fires when a third job is
    promoted to running/resuming — not when it is created.
    """
    repository, jobs, _ = ws_isolated
    await login(client)
    project = await create_project(client)

    job_ids = []
    for topic in ("Primary research question", "Second parallel run", "Third parallel run"):
        response = await client.post(
            f"/api/v1/projects/{project['project_id']}/reviews",
            json={"topic": topic, "max_results": 10},
        )
        assert response.status_code == 202, response.text
        job_ids.append(response.json()["job_id"])

    assert all(jobs.get_status(job_id)["status"] == "queued" for job_id in job_ids)

    repository.update_review_status(job_ids[0], "running")
    repository.update_review_status(job_ids[1], "running")
    with pytest.raises(ProjectResearchBusyError):
        repository.update_review_status(job_ids[2], "running")

    jobs.fail_job(job_ids[0], "first thread stopped")
    repository.update_review_status(job_ids[0], "error")
    repository.update_review_status(job_ids[2], "running")

    links = {link["job_id"]: link["status"] for link in repository.list_review_links(project["project_id"])}
    assert links[job_ids[0]] == "error"
    assert links[job_ids[2]] == "running"


def test_worker_restart_marks_only_interrupted_jobs_as_error(postgres_test_url):
    jobs = JobRepository(postgres_test_url)
    jobs.create_job("running-job", "alice", "researcher", "RAG", 10)
    jobs.update_progress("running-job", "extract_evidence")
    jobs.create_job("waiting-job", "alice", "researcher", "RAG review", 10)
    jobs.update_status("waiting-job", "hitl_waiting")

    interrupted = jobs.fail_orphaned_active_jobs("9999-12-31T23:59:59+00:00")

    assert interrupted == ["running-job"]
    assert jobs.get_status("running-job")["status"] == "error"
    assert jobs.get_status("waiting-job")["status"] == "hitl_waiting"


@pytest.mark.asyncio
async def test_project_owner_can_delete_project_and_all_reviews(client, ws_isolated):
    repository, jobs, _ = ws_isolated
    await login(client)
    project = await create_project(client)
    created = await client.post(
        f"/api/v1/projects/{project['project_id']}/reviews",
        json={"topic": "Disposable project review", "max_results": 10},
    )
    job_id = created.json()["job_id"]

    active_delete = await client.delete(f"/api/v1/projects/{project['project_id']}")
    assert active_delete.status_code == 409
    assert active_delete.json()["detail"]["code"] == "PROJECT_HAS_ACTIVE_REVIEWS"

    jobs.fail_job(job_id, "test complete")
    repository.create_report_version(project["project_id"], report_fixture(), "alice", "test fixture", job_id=job_id)
    deleted = await client.delete(f"/api/v1/projects/{project['project_id']}")
    assert deleted.status_code == 204
    assert repository.get_project(project["project_id"]) is None
    assert repository.project_for_job(job_id) is None
    assert repository.list_report_versions(project["project_id"]) == []
    assert jobs.get_status(job_id) is None
    assert (await client.get("/api/v1/projects")).json()["items"] == []


@pytest.mark.asyncio
async def test_delete_review_returns_503_when_qdrant_cleanup_fails(client, ws_isolated):
    """Qdrant cleanup failure must block relational deletion -> HTTP 503."""
    repository, jobs, _ = ws_isolated
    await login(client)
    project = await create_project(client)
    created = await client.post(
        f"/api/v1/projects/{project['project_id']}/reviews",
        json={"topic": "Test review", "max_results": 10},
    )
    job_id = created.json()["job_id"]
    jobs.fail_job(job_id, "test complete")
    repository.create_report_version(project["project_id"], report_fixture(), "alice", "fixture", job_id=job_id)

    # Simulate Qdrant failure
    with patch("src.api.routers.workspace.QdrantVectorStore") as mock_cls:
        mock_instance = AsyncMock()
        mock_instance.delete_job_vectors = AsyncMock(side_effect=VectorStoreError("Qdrant unavailable"))
        mock_cls.return_value = mock_instance

        response = await client.delete(f"/api/v1/projects/{project['project_id']}/reviews/{job_id}")
        assert response.status_code == 503
        assert response.json()["detail"]["code"] == "REVIEW_CLEANUP_FAILED"

        # Relational data must NOT have been deleted
        assert repository.project_for_job(job_id) is not None
        assert jobs.get_status(job_id) is not None


@pytest.mark.asyncio
async def test_grounded_chat_has_project_version_citation(client, ws_isolated, monkeypatch):
    repository, _, service = ws_isolated
    await login(client)
    project = await create_project(client)
    version = repository.create_report_version(project["project_id"], report_fixture(), "alice", "fixture")
    repository.upsert_gaps_from_report(project["project_id"], version["report_version_id"], report_fixture())
    response = await client.post(
        f"/api/v1/projects/{project['project_id']}/conversations",
        json={"initial_report_version_id": version["report_version_id"]},
    )
    conversation = response.json()["conversation"]
    monkeypatch.setattr(
        service,
        "capability_snapshot",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("chat rebuilt capability snapshot")),
    )
    response = await client.post(
        f"/api/v1/conversations/{conversation['conversation_id']}/messages",
        json={
            "client_message_id": "turn-1",
            "text": "What does the method report about review time?",
            "expected_report_version_id": version["report_version_id"],
        },
    )
    assert response.status_code == 202, response.text
    message = response.json()["assistant_message"]
    assert message["message_type"] == "grounded_answer"
    assert message["citations"][0]["paper_id"] == "W1"
    assert message["citations"][0]["report_version_id"] == version["report_version_id"]


@pytest.mark.asyncio
async def test_empty_conversation_creation_is_idempotent(client, ws_isolated):
    repository, _, _ = ws_isolated
    await login(client)
    project = await create_project(client)
    version = repository.create_report_version(project["project_id"], report_fixture(), "alice", "fixture")
    payload = {"initial_report_version_id": version["report_version_id"]}

    first = await client.post(f"/api/v1/projects/{project['project_id']}/conversations", json=payload)
    second = await client.post(f"/api/v1/projects/{project['project_id']}/conversations", json=payload)

    assert first.status_code == second.status_code == 201
    assert first.json()["reused"] is False
    assert second.json()["reused"] is True
    assert first.json()["conversation"]["conversation_id"] == second.json()["conversation"]["conversation_id"]
    assert len(repository.list_conversations(project["project_id"], "alice")) == 1


@pytest.mark.asyncio
async def test_empty_project_returns_insufficient_evidence(client, ws_isolated):
    await login(client)
    project = await create_project(client)
    response = await client.post(
        f"/api/v1/projects/{project['project_id']}/conversations", json={"initial_report_version_id": None}
    )
    conversation = response.json()["conversation"]
    response = await client.post(
        f"/api/v1/conversations/{conversation['conversation_id']}/messages",
        json={"client_message_id": "turn-1", "text": "What are the findings?", "expected_report_version_id": None},
    )
    assert response.json()["assistant_message"]["message_type"] == "insufficient_evidence"
    assert response.json()["assistant_message"]["citations"] == []


@pytest.mark.asyncio
async def test_message_retry_is_idempotent_and_stale_context_is_blocked(client, ws_isolated):
    repository, _, _ = ws_isolated
    await login(client)
    project = await create_project(client)
    version = repository.create_report_version(project["project_id"], report_fixture(), "alice", "fixture")
    conversation = (
        await client.post(
            f"/api/v1/projects/{project['project_id']}/conversations",
            json={"initial_report_version_id": version["report_version_id"]},
        )
    ).json()["conversation"]
    payload = {
        "client_message_id": "same-id",
        "text": "review time",
        "expected_report_version_id": version["report_version_id"],
    }
    first = await client.post(f"/api/v1/conversations/{conversation['conversation_id']}/messages", json=payload)
    second = await client.post(f"/api/v1/conversations/{conversation['conversation_id']}/messages", json=payload)
    assert first.status_code == second.status_code == 202
    assert second.json()["duplicate"] is True
    stale = await client.post(
        f"/api/v1/conversations/{conversation['conversation_id']}/messages",
        json={**payload, "client_message_id": "new-id", "expected_report_version_id": "rv_stale"},
    )
    assert stale.status_code == 409
    assert stale.json()["detail"]["code"] == "CONVERSATION_CONTEXT_STALE"


@pytest.mark.asyncio
async def test_memory_requires_confirmation_and_preserves_lineage(client, ws_isolated, monkeypatch):
    indexed = []

    async def fake_index(repository, memory):
        indexed.append(memory["memory_id"])

    monkeypatch.setattr(ws_routes, "index_confirmed_memory", fake_index)
    await login(client)
    project = await create_project(client)
    response = await client.post(
        f"/api/v1/projects/{project['project_id']}/memories",
        json={"memory_type": "hypothesis", "content": {"text": "A hypothesis, not a fact"}},
    )
    memory = response.json()["memory"]
    assert memory["status"] == "proposed"
    confirmed = await client.post(
        f"/api/v1/projects/{project['project_id']}/memories/{memory['memory_id']}/confirm", json={}
    )
    assert confirmed.json()["memory"]["status"] == "active"
    assert indexed == [memory["memory_id"]]
    superseded = await client.post(
        f"/api/v1/projects/{project['project_id']}/memories/{memory['memory_id']}/supersede",
        json={"content": {"text": "Narrowed hypothesis"}, "evidence_ids": []},
    )
    assert superseded.status_code == 201
    assert superseded.json()["memory"]["supersedes_memory_id"] == memory["memory_id"]


@pytest.mark.asyncio
async def test_mutation_requires_confirmation_and_idempotency_key(client, ws_isolated):
    repository, _, _ = ws_isolated
    await login(client)
    project = await create_project(client)
    version = repository.create_report_version(project["project_id"], report_fixture(), "alice", "fixture")
    response = await client.post(
        f"/api/v1/projects/{project['project_id']}/action-proposals",
        json={
            "base_report_version_id": version["report_version_id"],
            "action_type": "discard_claim",
            "parameters": {"claim_id": "c1", "reason": "unsupported"},
            "reason": "Remove unsupported claim",
            "acceptance_criteria": ["Claim lineage remains auditable"],
            "estimated_impact": {
                "summary": "Discard one claim",
                "affected_paper_ids": [],
                "affected_claim_ids": ["c1"],
                "affected_gap_ids": [],
                "may_change_corpus": False,
                "requires_revalidation": True,
                "expected_new_papers_min": 0,
                "expected_new_papers_max": 0,
                "cost_class": "low",
            },
        },
    )
    action = response.json()["action"]
    assert action["status"] == "proposed"
    missing_key = await client.post(
        f"/api/v1/action-proposals/{action['action_id']}/approve",
        json={"expected_status": "proposed", "expected_base_report_version_id": version["report_version_id"]},
    )
    assert missing_key.status_code == 400
    approved = await client.post(
        f"/api/v1/action-proposals/{action['action_id']}/approve",
        headers={"Idempotency-Key": "stable-key"},
        json={"expected_status": "proposed", "expected_base_report_version_id": version["report_version_id"]},
    )
    assert approved.status_code == 202
    assert approved.json()["action"]["approved_by"] == "alice"


@pytest.mark.asyncio
async def test_action_parameters_are_discriminated(client, ws_isolated):
    await login(client)
    project = await create_project(client)
    response = await client.post(
        f"/api/v1/projects/{project['project_id']}/action-proposals",
        json={
            "action_type": "search_more",
            "parameters": {"claim_id": "wrong-schema"},
            "reason": "bad",
            "acceptance_criteria": [],
            "estimated_impact": {
                "summary": "bad",
                "affected_paper_ids": [],
                "affected_claim_ids": [],
                "affected_gap_ids": [],
                "may_change_corpus": True,
                "requires_revalidation": True,
                "expected_new_papers_min": 0,
                "expected_new_papers_max": 1,
                "cost_class": "low",
            },
        },
    )
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "ACTION_PARAMETERS_INVALID"


@pytest.mark.asyncio
async def test_project_isolation_hides_resources(client, ws_isolated):
    await login(client, "researcher:alice")
    project = await create_project(client)
    await client.delete("/api/v1/auth/session")
    await login(client, "researcher:mallory")
    response = await client.get(f"/api/v1/projects/{project['project_id']}")
    assert response.status_code == 404


@pytest.mark.asyncio
async def test_gap_requires_countersearch_and_creates_reviewer_feedback(client, ws_isolated):
    repository, _, _ = ws_isolated
    await login(client)
    project = await create_project(client)
    job_id = "job_gap_review"
    repository.link_review_job(project["project_id"], job_id, "alice", "project_review", "Gap review", 10)
    version = repository.create_report_version(project["project_id"], report_fixture(), "alice", "fixture", job_id)
    repository.upsert_gaps_from_report(project["project_id"], version["report_version_id"], report_fixture())
    await client.post(
        f"/api/v1/projects/{project['project_id']}/members",
        json={"actor_id": "reviewer_demo", "project_role": "reviewer"},
    )
    _, invitation_token = repository.create_invitation(project["project_id"], job_id, "reviewer@example.com", "alice")
    repository.accept_invitation(invitation_token, "reviewer_demo")
    await client.delete("/api/v1/auth/session")
    await login(client, "reviewer:reviewer_demo")
    blocked = await client.post(
        "/api/v1/gaps/gap1/review",
        json={"report_version_id": version["report_version_id"], "verdict": "approve", "note": "looks good"},
    )
    assert blocked.status_code == 409
    repository.complete_gap_countersearch("gap1", version["report_version_id"], [])
    reviewed = await client.post(
        "/api/v1/gaps/gap1/review",
        json={"report_version_id": version["report_version_id"], "verdict": "approve", "note": "scoped correctly"},
    )
    assert reviewed.status_code == 201
    assert reviewed.json()["gap"]["status"] == "reviewer_approved"
    question = await client.get("/api/v1/gaps/gap1/research-question")
    assert question.status_code == 200
    await client.delete("/api/v1/auth/session")
    await login(client)
    feedback = await client.get(f"/api/v1/projects/{project['project_id']}/review-feedback")
    assert feedback.json()["items"][0]["target_id"] == "gap1"


@pytest.mark.asyncio
async def test_action_becomes_stale_when_report_version_changes(client, ws_isolated):
    repository, _, _ = ws_isolated
    await login(client)
    project = await create_project(client)
    version = repository.create_report_version(project["project_id"], report_fixture(), "alice", "fixture")
    response = await client.post(
        f"/api/v1/projects/{project['project_id']}/action-proposals",
        json={
            "base_report_version_id": version["report_version_id"],
            "action_type": "discard_claim",
            "parameters": {"claim_id": "c1", "reason": "unsupported"},
            "reason": "Remove unsupported claim",
            "acceptance_criteria": [],
            "estimated_impact": {
                "summary": "Discard claim",
                "affected_paper_ids": [],
                "affected_claim_ids": ["c1"],
                "affected_gap_ids": [],
                "may_change_corpus": False,
                "requires_revalidation": True,
                "expected_new_papers_min": 0,
                "expected_new_papers_max": 0,
                "cost_class": "low",
            },
        },
    )
    action = response.json()["action"]
    repository.create_report_version(project["project_id"], report_fixture(), "alice", "new evidence")
    stale = await client.post(
        f"/api/v1/action-proposals/{action['action_id']}/approve",
        headers={"Idempotency-Key": "stale-key"},
        json={"expected_status": "proposed", "expected_base_report_version_id": version["report_version_id"]},
    )
    assert stale.status_code == 409
    assert stale.json()["detail"]["code"] == "ACTION_STALE"


@pytest.mark.asyncio
async def test_workspace_metrics_observe_citation_policy(client, ws_isolated):
    repository, _, _ = ws_isolated
    await login(client)
    project = await create_project(client)
    version = repository.create_report_version(project["project_id"], report_fixture(), "alice", "fixture")
    conversation = (
        await client.post(
            f"/api/v1/projects/{project['project_id']}/conversations",
            json={"initial_report_version_id": version["report_version_id"]},
        )
    ).json()["conversation"]
    await client.post(
        f"/api/v1/conversations/{conversation['conversation_id']}/messages",
        json={
            "client_message_id": "metrics-turn",
            "text": "review time",
            "expected_report_version_id": version["report_version_id"],
        },
    )
    response = await client.get("/api/v1/metrics/workspace")
    assert response.status_code == 200
    assert response.json()["factual_answer_citation_coverage"] == 1.0
    assert response.json()["invalid_citations"] == 0


@pytest.mark.asyncio
async def test_project_review_uses_session_actor_and_creates_feedback(client, ws_isolated):
    repository, jobs, _ = ws_isolated
    await login(client)
    project = await create_project(client)
    await client.post(
        f"/api/v1/projects/{project['project_id']}/members",
        json={"actor_id": "reviewer_demo", "project_role": "reviewer"},
    )
    job_id = "job_project_review"
    jobs.create_job(job_id, "alice", "researcher", "AI literature review", 10)
    repository.link_review_job(project["project_id"], job_id, "alice", "project_review")
    result = report_fixture()
    result["papers_count"] = 1
    jobs.complete_job(job_id, result)
    _, invitation_token = repository.create_invitation(project["project_id"], job_id, "reviewer@example.com", "alice")
    repository.accept_invitation(invitation_token, "reviewer_demo")
    await client.delete("/api/v1/auth/session")
    await login(client, "reviewer:reviewer_demo")
    response = await client.post(
        f"/api/v1/projects/{project['project_id']}/reviews/{job_id}/review",
        json={
            "decisions": [{"claim_id": "c1", "verdict": "unsupported", "note": "Evidence is too narrow"}],
            "reference_checks": [],
            "report_decision": "request_changes",
            "report_note": "Please reground this claim",
        },
    )
    assert response.status_code == 202, response.text
    feedback = response.json()["feedback"]
    assert feedback[0]["target_id"] == "c1"
    assert feedback[0]["requested_action"] == "rerun_grounding"
    await client.delete("/api/v1/auth/session")
    await login(client)
    stored = await client.get(f"/api/v1/projects/{project['project_id']}/review-feedback")
    assert stored.json()["items"][0]["report_version_id"]


@pytest.mark.asyncio
async def test_invitation_assigns_only_the_target_review(client, ws_isolated, monkeypatch):
    repository, jobs, _ = ws_isolated
    await login(client)
    project = await create_project(client)
    job_id = "job_invited_review"
    jobs.create_job(job_id, "alice", "researcher", "Review invitation", 10)
    repository.link_review_job(project["project_id"], job_id, "alice", "project_review", "Review invitation", 10)
    monkeypatch.setattr(
        ws_routes.invitation_email_service,
        "send_review_invitation",
        AsyncMock(return_value=SimpleNamespace(status="not_configured", provider_id=None, error=None)),
    )
    invited = await client.post(
        f"/api/v1/projects/{project['project_id']}/reviews/{job_id}/invitations",
        json={"email": "bob@example.com", "expires_in_days": 7},
    )
    assert invited.status_code == 201, invited.text
    assert invited.json()["invitation"]["email_delivery_status"] == "not_configured"
    old_token = invited.json()["invitation_url"].split("invitation=", 1)[1]
    monkeypatch.setattr(
        ws_routes,
        "get_settings",
        lambda: SimpleNamespace(
            app_env="development",
            resend_api_key="re_test",
            resend_from_email="Review <review@example.com>",
            invitation_base_url="http://localhost:3000/",
            resend_min_interval_seconds=60,
        ),
    )
    monkeypatch.setattr(
        ws_routes.invitation_email_service,
        "send_review_invitation",
        AsyncMock(return_value=SimpleNamespace(status="sent", provider_id="email_123", error=None)),
    )
    resent = await client.post(
        f"/api/v1/projects/{project['project_id']}/invitations/{invited.json()['invitation']['invitation_id']}/resend"
    )
    assert resent.status_code == 200, resent.text
    assert resent.json()["invitation"]["email_delivery_status"] == "sent"
    assert resent.json()["invitation"]["resend_email_id"] == "email_123"
    token = resent.json()["invitation_url"].split("invitation=", 1)[1]
    obsolete = await client.get(f"/api/v1/invitations/{old_token}")
    assert obsolete.status_code == 404
    await client.delete("/api/v1/auth/session")
    await login(client, "researcher:bob")
    accepted = await client.post("/api/v1/invitations/accept", json={"token": token})
    assert accepted.status_code == 201, accepted.text
    assignments = await client.get("/api/v1/review-assignments")
    assert assignments.json()["items"][0]["job_id"] == job_id
    projects = await client.get("/api/v1/projects")
    assert projects.json()["items"][0]["project_role"] == "reviewer"
    chat = await client.post(
        f"/api/v1/projects/{project['project_id']}/conversations",
        json={"initial_report_version_id": None},
    )
    assert chat.status_code == 403


@pytest.mark.asyncio
async def test_project_review_allows_and_labels_self_review(client, ws_isolated):
    repository, jobs, _ = ws_isolated
    await login(client, "reviewer:alice")
    project = repository.create_project("alice", "Self-review project", "")
    repository.add_member(project["project_id"], "alice", "reviewer")
    job_id = "job_self_review"
    jobs.create_job(job_id, "alice", "researcher", "AI literature review", 10)
    repository.link_review_job(project["project_id"], job_id, "alice", "project_review")
    result = report_fixture()
    result["papers_count"] = 1
    jobs.complete_job(job_id, result)
    response = await client.post(
        f"/api/v1/projects/{project['project_id']}/reviews/{job_id}/review",
        json={
            "decisions": [{"claim_id": "c1", "verdict": "supported", "note": ""}],
            "reference_checks": [{"paper_id": "W1", "verdict": "valid", "note": ""}],
            "report_decision": "approve",
            "report_note": "Author verification",
        },
    )
    assert response.status_code == 202, response.text
    assert response.json()["submission"]["review_type"] == "self_review"
    assert response.json()["submission"]["decision"] == "approve"
    assert response.json()["submission"]["decisions"][0]["claim_id"] == "c1"
    assert response.json()["submission"]["reference_checks"][0]["paper_id"] == "W1"


@pytest.mark.asyncio
async def test_revise_action_regrounds_before_creating_version(ws_isolated, monkeypatch):
    repository, _, service = ws_isolated
    repository.create_session("researcher:alice")
    project = repository.create_project("alice", "Reground project", "")
    version = repository.create_report_version(project["project_id"], report_fixture(), "alice", "fixture")
    action = repository.create_action(
        {
            "project_id": project["project_id"],
            "base_report_version_id": version["report_version_id"],
            "action_type": "revise_claim",
            "parameters": {"claim_id": "c1", "proposed_text": "A narrower supported claim.", "reason": "review"},
            "reason": "Reviewer requested a narrower claim",
            "acceptance_criteria": ["Reground before versioning"],
            "estimated_impact": {
                "summary": "Revise one claim",
                "affected_paper_ids": ["W1"],
                "affected_claim_ids": ["c1"],
                "affected_gap_ids": [],
                "may_change_corpus": False,
                "requires_revalidation": True,
                "expected_new_papers_min": 0,
                "expected_new_papers_max": 0,
                "cost_class": "low",
            },
            "proposed_by": "alice",
        }
    )
    repository.decide_action(
        action["action_id"],
        "alice",
        "approved",
        "revise-key",
        {"expected_status": "proposed", "expected_base_report_version_id": version["report_version_id"]},
    )
    grounded = report_fixture()["claims"][0]
    grounded["text"] = "A narrower supported claim."
    monkeypatch.setattr(ws_service_module, "validate_grounding_node", AsyncMock(return_value={"claims": [grounded]}))
    await service.execute_action(action["action_id"])
    await asyncio.gather(*tuple(service._background_tasks))
    completed = repository.get_action(action["action_id"])
    assert completed["status"] == "completed"
    new_version = repository.get_report_version(project["project_id"], completed["result_report_version_id"])
    assert new_version["report"]["claims"][0]["text"] == "A narrower supported claim."
    assert new_version["report"]["revision_log"][0]["previous_text"] == "The method reduces review time."
