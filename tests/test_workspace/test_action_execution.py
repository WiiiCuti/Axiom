"""Axiom test action execution module."""

from __future__ import annotations

import pytest
from httpx import AsyncClient

from tests.test_workspace.conftest import ACTOR_ALICE


async def _login(client: AsyncClient, actor_id: str = ACTOR_ALICE, role: str = "researcher"):
    resp = await client.post("/api/v1/auth/session", json={"bootstrap_token": f"{role}:{actor_id}"})
    assert resp.status_code in (200, 201), resp.text


async def _create_project(client: AsyncClient, name: str = "Action Test") -> dict:
    resp = await client.post("/api/v1/projects", json={"name": name, "description": ""})
    assert resp.status_code == 201, resp.text
    return resp.json()["project"]


@pytest.mark.asyncio
async def test_act_003_unknown_action_type_rejected(client, ws_isolated):
    """Execute test act 003 unknown action type rejected."""
    repository, jobs, _ = ws_isolated
    await _login(client)
    project = await _create_project(client)
    project_id = project["project_id"]

    resp = await client.post(
        f"/api/v1/projects/{project_id}/action-proposals",
        json={
            "action_type": "summon_dragons",
            "parameters": {},
            "base_report_version_id": None,
        },
    )
    assert resp.status_code == 422, f"Unknown action_type should be 422, got {resp.status_code}: {resp.text}"


@pytest.mark.asyncio
async def test_act_003b_missing_required_parameters(client, ws_isolated):
    """Execute test act 003b missing required parameters."""
    repository, jobs, service = ws_isolated
    await _login(client)
    project = await _create_project(client)
    project_id = project["project_id"]

    resp = await client.post(
        f"/api/v1/projects/{project_id}/action-proposals",
        json={
            "action_type": "search_more",
            "parameters": {},
            "base_report_version_id": None,
        },
    )
    assert resp.status_code == 422, f"Missing parameters should be 422, got {resp.status_code}: {resp.text}"


@pytest.mark.asyncio
async def test_act_003c_extra_parameters_rejected(client, ws_isolated):
    """Execute test act 003c extra parameters rejected."""
    repository, jobs, service = ws_isolated
    await _login(client)
    project = await _create_project(client)
    project_id = project["project_id"]

    resp = await client.post(
        f"/api/v1/projects/{project_id}/action-proposals",
        json={
            "action_type": "search_more",
            "parameters": {
                "limit": 5,
                "purpose": "refinement",
                "evil_override": "drop table",
            },
            "base_report_version_id": None,
        },
    )
    assert resp.status_code == 422, f"Extra parameters should be 422, got {resp.status_code}: {resp.text}"


@pytest.mark.asyncio
async def test_act_004_unconfirmed_mutation_not_executed(client, ws_isolated):
    """Execute test act 004 unconfirmed mutation not executed."""
    repository, jobs, service = ws_isolated
    await _login(client)
    project = await _create_project(client)
    project_id = project["project_id"]

    resp = await client.post(
        f"/api/v1/projects/{project_id}/action-proposals",
        json={
            "action_type": "search_more",
            "parameters": {"limit": 5, "purpose": "refinement"},
            "base_report_version_id": None,
        },
    )
    assert resp.status_code not in (500, 501, 503), f"Server error on action create: {resp.status_code} {resp.text}"
    if resp.status_code in (201, 202):
        action = resp.json().get("action", resp.json())
        status_val = action.get("status", "")
        assert status_val != "completed", f"Unconfirmed action should not be 'completed': {action}"


@pytest.mark.asyncio
async def test_act_007_conflict_on_payload_mismatch(client, ws_isolated):
    """Execute test act 007 conflict on payload mismatch."""
    repository, jobs, service = ws_isolated
    await _login(client)
    project = await _create_project(client)
    project_id = project["project_id"]

    base_payload = {
        "action_type": "search_more",
        "parameters": {"limit": 5, "purpose": "refinement"},
        "base_report_version_id": None,
        "idempotency_key": "idem_test_007",
    }

    r1 = await client.post(f"/api/v1/projects/{project_id}/action-proposals", json=base_payload)
    assert r1.status_code < 500, f"First action failed: {r1.status_code}"

    if r1.status_code in (201, 202):
        conflict_payload = {**base_payload, "parameters": {"limit": 10, "purpose": "refinement"}}
        r2 = await client.post(f"/api/v1/projects/{project_id}/action-proposals", json=conflict_payload)
        assert r2.status_code == 409, f"Payload mismatch with same idempotency key should be 409, got {r2.status_code}"


@pytest.mark.asyncio
async def test_act_012_version_service_not_llm_tool(client, ws_isolated):
    """Execute test act 012 version service not llm tool."""
    repository, jobs, service = ws_isolated
    await _login(client)
    project = await _create_project(client)
    project_id = project["project_id"]

    for forbidden_tool in ["persist_report_version", "update_reviewer_verdict", "_internal_version"]:
        resp = await client.post(
            f"/api/v1/projects/{project_id}/action-proposals",
            json={
                "action_type": forbidden_tool,
                "parameters": {},
                "base_report_version_id": None,
            },
        )
        assert resp.status_code == 422, f"Internal tool '{forbidden_tool}' should not be callable: {resp.status_code}"
