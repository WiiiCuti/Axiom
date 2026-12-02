"""Regression: the chat router must forward CreateMessageRequest.mode.

The HTTP layer used to drop ``mode`` when calling WorkspaceService.answer_message, so
``mode="knowledge"`` could never reach the knowledge-answer branch — a silent
routing bug where the client asks for one behaviour and gets another.
"""

from unittest.mock import AsyncMock

import pytest

from src.api.routers import workspace as ws_routes
from src.services.workspace import WorkspaceService


@pytest.fixture
def mode_isolated(postgres_test_url, monkeypatch):
    from src.services.repositories.reviews import JobRepository
    from src.services.repositories.workspace import WorkspaceRepository

    repository = WorkspaceRepository(postgres_test_url)
    jobs = JobRepository(postgres_test_url)
    job_service = AsyncMock()
    service = WorkspaceService(repository, jobs, job_service)
    monkeypatch.setattr(ws_routes, "ws_repository", repository)
    monkeypatch.setattr(ws_routes, "ws_service", service)
    return repository, service


async def _login(client, actor_id: str):
    response = await client.post("/api/v1/auth/session", json={"bootstrap_token": f"researcher:{actor_id}"})
    assert response.status_code == 201


async def test_message_mode_is_forwarded_to_service(client, mode_isolated, monkeypatch):
    repository, service = mode_isolated
    await _login(client, "act_mode_fwd")

    actor = repository.upsert_actor("act_mode_fwd", display_name="Mode Forward")
    project = repository.create_project(actor["actor_id"], "Mode project", "mode routing")
    conversation, _ = repository.get_or_create_conversation(
        project["project_id"], actor["actor_id"], None, force_new=True
    )

    captured: dict = {}

    async def fake_answer(conv, act, text, *, mode="grounded"):
        captured["mode"] = mode
        return {
            "message_type": "knowledge_answer",
            "text": "explanation",
            "report_version_id": None,
            "citations": [],
        }

    monkeypatch.setattr(service, "answer_message", fake_answer)

    response = await client.post(
        f"/api/v1/conversations/{conversation['conversation_id']}/messages",
        json={
            "text": "Kernel trick trong SVM là gì?",
            "mode": "knowledge",
            "client_message_id": "mode-fwd-1",
        },
    )
    assert response.status_code == 202
    assert captured["mode"] == "knowledge"
    assert response.json()["assistant_message"]["message_type"] == "knowledge_answer"


async def test_message_mode_defaults_to_grounded(client, mode_isolated, monkeypatch):
    repository, service = mode_isolated
    await _login(client, "act_mode_default")

    actor = repository.upsert_actor("act_mode_default", display_name="Mode Default")
    project = repository.create_project(actor["actor_id"], "Mode project 2", "mode routing")
    conversation, _ = repository.get_or_create_conversation(
        project["project_id"], actor["actor_id"], None, force_new=True
    )

    captured: dict = {}

    async def fake_answer(conv, act, text, *, mode="grounded"):
        captured["mode"] = mode
        return {"message_type": "greeting", "text": "hi", "report_version_id": None, "citations": []}

    monkeypatch.setattr(service, "answer_message", fake_answer)

    response = await client.post(
        f"/api/v1/conversations/{conversation['conversation_id']}/messages",
        json={"text": "hello", "client_message_id": "mode-default-1"},
    )
    assert response.status_code == 202
    assert captured["mode"] == "grounded"
