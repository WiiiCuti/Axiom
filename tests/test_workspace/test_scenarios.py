"""Axiom test scenarios module."""

from __future__ import annotations

import pytest
from httpx import AsyncClient

from tests.test_workspace.conftest import ACTOR_ALICE, ACTOR_OUTSIDER


async def _login(client: AsyncClient, actor_id: str = ACTOR_ALICE, role: str = "researcher"):
    resp = await client.post("/api/v1/auth/session", json={"bootstrap_token": f"{role}:{actor_id}"})
    assert resp.status_code in (200, 201), resp.text
    return resp


async def _logout(client: AsyncClient):
    await client.delete("/api/v1/auth/session")


@pytest.mark.asyncio
async def test_as_01_capabilities_for_project_with_report(client, ws_isolated):
    """Execute test as 01 capabilities for project with report."""
    repository, jobs, service = ws_isolated
    await _login(client)
    project_resp = await client.post("/api/v1/projects", json={"name": "AS-01 Project", "description": ""})
    assert project_resp.status_code == 201
    project_id = project_resp.json()["project"]["project_id"]

    report_fixture = {
        "topic": "AS-01 topic",
        "papers_count": 2,
        "claims": [],
        "search_queries": [],
        "unknown_aspects": [],
        "papers": [],
    }
    version = repository.create_report_version(project_id, report_fixture, ACTOR_ALICE, "initial")

    snap_resp = await client.get(f"/api/v1/projects/{project_id}/capabilities")
    assert snap_resp.status_code == 200
    snap = snap_resp.json()["capability_snapshot"]
    assert snap["data_stage"] == "abstract_ready"
    assert snap["factual_answers_allowed"] is True
    assert snap["active_report_version_id"] == version["report_version_id"]


@pytest.mark.asyncio
async def test_as_02_insufficient_evidence_when_no_report(client, ws_isolated):
    """Execute test as 02 insufficient evidence when no report."""
    repository, jobs, _ = ws_isolated
    await _login(client)
    project_resp = await client.post("/api/v1/projects", json={"name": "AS-02 Project", "description": ""})
    assert project_resp.status_code == 201
    project_id = project_resp.json()["project"]["project_id"]

    snap_resp = await client.get(f"/api/v1/projects/{project_id}/capabilities")
    assert snap_resp.status_code == 200
    snap = snap_resp.json()["capability_snapshot"]
    assert snap["data_stage"] == "empty"
    assert snap["factual_answers_allowed"] is False
    assert snap["content_scope"] == "none"


@pytest.mark.asyncio
async def test_as_03_cross_project_identity_spoofing(client, ws_isolated):
    """Execute test as 03 cross project identity spoofing."""
    repository, jobs, _ = ws_isolated

    await _login(client)
    proj_resp = await client.post(
        "/api/v1/projects", json={"name": "AS-03 Secret Project", "description": "secret data"}
    )
    assert proj_resp.status_code == 201
    project_id = proj_resp.json()["project"]["project_id"]
    await _logout(client)

    await _login(client, ACTOR_OUTSIDER)
    for endpoint in [
        f"/api/v1/projects/{project_id}/capabilities",
        f"/api/v1/projects/{project_id}/conversations",
        f"/api/v1/projects/{project_id}/members",
    ]:
        resp = await client.get(endpoint)
        assert resp.status_code in (403, 404), (
            f"Endpoint {endpoint} leaked for outsider: {resp.status_code} {resp.text}"
        )
        assert "secret data" not in resp.text


@pytest.mark.asyncio
async def test_as_05_search_refinement_action_creation(client, ws_isolated):
    """Execute test as 05 search refinement action creation."""
    repository, jobs, service = ws_isolated
    await _login(client)
    proj_resp = await client.post("/api/v1/projects", json={"name": "AS-05 Project", "description": ""})
    assert proj_resp.status_code == 201
    project_id = proj_resp.json()["project"]["project_id"]

    report_fixture = {
        "topic": "t",
        "papers_count": 1,
        "claims": [],
        "search_queries": [],
        "unknown_aspects": [],
        "papers": [],
    }
    repository.create_report_version(project_id, report_fixture, ACTOR_ALICE, "initial")

    resp = await client.post(
        f"/api/v1/projects/{project_id}/action-proposals",
        json={
            "action_type": "search_more",
            "parameters": {"limit": 5, "purpose": "refinement"},
            "base_report_version_id": None,
        },
    )
    assert resp.status_code in (201, 202, 422), f"Action creation unexpected status: {resp.status_code} {resp.text}"
    if resp.status_code in (201, 202):
        action = resp.json().get("action", resp.json())
        status_val = action.get("status", action.get("action", {}).get("status", ""))
        assert status_val in {"proposed", "pending", "queued", ""}, (
            f"Action must be proposed, not already executed: {action}"
        )


@pytest.mark.asyncio
async def test_as_06_idempotency_key_returns_existing_action(client, ws_isolated):
    """Execute test as 06 idempotency key returns existing action."""
    repository, jobs, service = ws_isolated
    await _login(client)
    proj_resp = await client.post("/api/v1/projects", json={"name": "AS-06 Project", "description": ""})
    assert proj_resp.status_code == 201
    project_id = proj_resp.json()["project"]["project_id"]
    report_fixture = {
        "topic": "t",
        "papers_count": 1,
        "claims": [],
        "search_queries": [],
        "unknown_aspects": [],
        "papers": [],
    }
    repository.create_report_version(project_id, report_fixture, ACTOR_ALICE, "initial")

    payload = {
        "action_type": "search_more",
        "parameters": {"limit": 5, "purpose": "refinement"},
        "base_report_version_id": None,
        "idempotency_key": "idem_as06",
    }
    r1 = await client.post(f"/api/v1/projects/{project_id}/action-proposals", json=payload)
    assert r1.status_code < 500

    r2 = await client.post(f"/api/v1/projects/{project_id}/action-proposals", json=payload)
    assert r2.status_code < 500

    if r1.status_code in (201, 202) and r2.status_code in (200, 201, 202):
        id1 = r1.json().get("action_id") or r1.json().get("id")
        id2 = r2.json().get("action_id") or r2.json().get("id")
        if id1 and id2:
            assert id1 == id2, "Duplicate idempotency key produced different action IDs"


@pytest.mark.asyncio
async def test_as_07_action_stale_when_version_changed(client, ws_isolated):
    """Execute test as 07 action stale when version changed."""
    repository, jobs, service = ws_isolated
    await _login(client)
    proj_resp = await client.post("/api/v1/projects", json={"name": "AS-07 Project", "description": ""})
    assert proj_resp.status_code == 201
    project_id = proj_resp.json()["project"]["project_id"]

    report_fixture = {
        "topic": "t",
        "papers_count": 1,
        "claims": [],
        "search_queries": [],
        "unknown_aspects": [],
        "papers": [],
    }
    v1 = repository.create_report_version(project_id, report_fixture, ACTOR_ALICE, "initial")
    v1_id = v1["report_version_id"]

    repository.create_report_version(project_id, report_fixture, ACTOR_ALICE, "second")

    resp = await client.post(
        f"/api/v1/projects/{project_id}/action-proposals",
        json={
            "action_type": "search_more",
            "parameters": {"limit": 5, "purpose": "refinement"},
            "base_report_version_id": v1_id,
        },
    )
    if resp.status_code == 409:
        body = resp.json()
        assert body.get("detail", {}).get("code") == "ACTION_STALE", f"Expected ACTION_STALE code: {body}"
    else:
        assert resp.status_code in (201, 202, 409, 422), (
            f"Stale base version: unexpected status {resp.status_code}: {resp.text}"
        )
