"""Axiom test conversations module."""

from __future__ import annotations

import pytest
from httpx import AsyncClient

from tests.test_workspace.conftest import ACTOR_ALICE, ACTOR_OUTSIDER


async def _login(client: AsyncClient, actor_id: str = ACTOR_ALICE, role: str = "researcher"):
    resp = await client.post("/api/v1/auth/session", json={"bootstrap_token": f"{role}:{actor_id}"})
    assert resp.status_code in (200, 201), resp.text


async def _create_project(client: AsyncClient) -> dict:
    resp = await client.post("/api/v1/projects", json={"name": "Chat Test Project", "description": ""})
    assert resp.status_code == 201, resp.text
    return resp.json()["project"]


@pytest.mark.asyncio
async def test_chat_001_capability_snapshot_returned(client, ws_isolated):
    """Execute test chat 001 capability snapshot returned."""
    repository, jobs, _ = ws_isolated
    await _login(client)
    project = await _create_project(client)
    project_id = project["project_id"]

    resp = await client.get(f"/api/v1/projects/{project_id}/capabilities")
    assert resp.status_code == 200, resp.text
    snap = resp.json()["capability_snapshot"]
    assert snap["project_id"] == project_id
    assert snap["data_stage"] in {"empty", "abstract_ready", "search_running"}
    assert "allowed_tools" in snap
    assert "snapshot_schema_version" in snap
    assert snap["snapshot_schema_version"] == "2.0"


@pytest.mark.asyncio
async def test_chat_001b_capability_snapshot_has_actor_and_role(client, ws_isolated):
    """Execute test chat 001b capability snapshot has actor and role."""
    repository, jobs, _ = ws_isolated
    await _login(client)
    project = await _create_project(client)
    project_id = project["project_id"]

    resp = await client.get(f"/api/v1/projects/{project_id}/capabilities")
    assert resp.status_code == 200
    snap = resp.json()["capability_snapshot"]
    assert snap["actor_id"] == ACTOR_ALICE
    assert snap["project_role"] in {"owner", "researcher", "reviewer"}


@pytest.mark.asyncio
async def test_chat_002_empty_stage_data_stage(client, ws_isolated):
    """Execute test chat 002 empty stage data stage."""
    repository, jobs, _ = ws_isolated
    await _login(client)
    project = await _create_project(client)
    project_id = project["project_id"]

    resp = await client.get(f"/api/v1/projects/{project_id}/capabilities")
    assert resp.status_code == 200
    snap = resp.json()["capability_snapshot"]
    assert snap["data_stage"] in {"empty", "search_running"}
    assert snap["factual_answers_allowed"] is False or snap["data_stage"] == "abstract_ready"


@pytest.mark.asyncio
async def test_chat_003_conversation_creation(client, ws_isolated):
    """Execute test chat 003 conversation creation."""
    repository, jobs, service = ws_isolated
    await _login(client)
    project = await _create_project(client)
    project_id = project["project_id"]

    resp = await client.post(
        f"/api/v1/projects/{project_id}/conversations",
        json={"initial_report_version_id": None},
    )
    assert resp.status_code == 201, resp.text
    body = resp.json()
    conv = body.get("conversation", body)
    assert "conversation_id" in conv, f"conversation_id missing from response: {body}"
    assert conv.get("project_id") == project_id, f"Wrong project_id in conversation: {conv}"


@pytest.mark.asyncio
async def test_chat_003b_outsider_cannot_create_conversation(client, ws_isolated):
    """Execute test chat 003b outsider cannot create conversation."""
    repository, jobs, _ = ws_isolated
    await _login(client)
    project = await _create_project(client)
    project_id = project["project_id"]
    await client.delete("/api/v1/auth/session")

    await _login(client, ACTOR_OUTSIDER)
    resp = await client.post(
        f"/api/v1/projects/{project_id}/conversations",
        json={"initial_report_version_id": None},
    )
    assert resp.status_code in (403, 404), f"Outsider should not create conversation: {resp.status_code}"


@pytest.mark.asyncio
async def test_chat_007_idempotent_message(client, ws_isolated):
    """Execute test chat 007 idempotent message."""
    repository, jobs, _ = ws_isolated
    await _login(client)
    project = await _create_project(client)
    project_id = project["project_id"]

    conv_resp = await client.post(
        f"/api/v1/projects/{project_id}/conversations",
        json={"initial_report_version_id": None},
    )
    assert conv_resp.status_code == 201
    conv_id = conv_resp.json()["conversation"]["conversation_id"]

    msg_payload = {
        "content": "What is the main finding?",
        "client_message_id": "cmsg_test_idempotency_001",
    }

    r1 = await client.post(f"/api/v1/conversations/{conv_id}/messages", json=msg_payload)
    r2 = await client.post(f"/api/v1/conversations/{conv_id}/messages", json=msg_payload)

    assert r1.status_code < 500, f"First message failed: {r1.status_code} {r1.text}"
    assert r2.status_code < 500, f"Duplicate message caused server error: {r2.status_code}"
    if r1.status_code < 300 and r2.status_code < 300:
        assert r1.json().get("message_id") == r2.json().get("message_id"), (
            "Duplicate client_message_id produced two distinct message_ids"
        )


@pytest.mark.asyncio
async def test_chat_008_stale_report_version(client, ws_isolated):
    """Execute test chat 008 stale report version."""
    repository, jobs, service = ws_isolated
    await _login(client)
    project = await _create_project(client)
    project_id = project["project_id"]

    conv_resp = await client.post(
        f"/api/v1/projects/{project_id}/conversations",
        json={"initial_report_version_id": None},
    )
    assert conv_resp.status_code == 201
    conv_id = conv_resp.json()["conversation"]["conversation_id"]

    resp = await client.post(
        f"/api/v1/conversations/{conv_id}/messages",
        json={
            "content": "Summarise",
            "client_message_id": "cmsg_stale_001",
            "expected_report_version_id": "rpt_version_does_not_exist",
        },
    )
    assert resp.status_code in (404, 409, 422), f"Stale version should be rejected, got {resp.status_code}: {resp.text}"
    if resp.status_code == 409:
        assert resp.json().get("detail", {}).get("code") == "CONVERSATION_CONTEXT_STALE", (
            f"Expected CONVERSATION_CONTEXT_STALE code: {resp.json()}"
        )
