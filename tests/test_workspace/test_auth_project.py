"""Axiom test auth project module."""

from __future__ import annotations

import pytest
from httpx import AsyncClient

from tests.test_workspace.conftest import ACTOR_ALICE, ACTOR_OUTSIDER


async def _bootstrap(client: AsyncClient, token: str) -> int:
    resp = await client.post("/api/v1/auth/session", json={"bootstrap_token": token})
    return resp.status_code


async def _get_projects(client: AsyncClient):
    return await client.get("/api/v1/projects")


@pytest.mark.asyncio
async def test_auth_001_valid_session_resolves_actor(client):
    """Execute test auth 001 valid session resolves actor."""
    resp = await client.post("/api/v1/auth/session", json={"bootstrap_token": f"researcher:{ACTOR_ALICE}"})
    assert resp.status_code in (200, 201), resp.text
    projects = await _get_projects(client)
    assert projects.status_code == 200


@pytest.mark.asyncio
async def test_auth_001b_session_cookie_set(client):
    """Execute test auth 001b session cookie set."""
    resp = await client.post("/api/v1/auth/session", json={"bootstrap_token": f"researcher:{ACTOR_ALICE}"})
    assert resp.status_code in (200, 201)
    me = await client.get("/api/v1/projects")
    assert me.status_code == 200


@pytest.mark.asyncio
async def test_auth_002_deleted_session_is_rejected(client):
    """Execute test auth 002 deleted session is rejected."""
    await client.post("/api/v1/auth/session", json={"bootstrap_token": f"researcher:{ACTOR_ALICE}"})
    await client.delete("/api/v1/auth/session")
    projects = await _get_projects(client)
    assert projects.status_code == 401


@pytest.mark.asyncio
async def test_auth_003_bootstrap_blocked_in_production(client, monkeypatch):
    """Execute test auth 003 bootstrap blocked in production."""
    from types import SimpleNamespace

    import src.api.routers.workspace as ws_routes

    monkeypatch.setattr(
        ws_routes,
        "get_settings",
        lambda: SimpleNamespace(
            app_env="production",
            resend_api_key=None,
            resend_from_email=None,
            invitation_base_url="http://localhost:3000/",
            resend_min_interval_seconds=60,
            resend_timeout_seconds=10,
            resend_reply_to=None,
        ),
    )
    resp = await client.post("/api/v1/auth/session", json={"bootstrap_token": f"researcher:{ACTOR_ALICE}"})
    assert resp.status_code in (401, 403, 404, 422), (
        f"Expected bootstrap to fail in production, got {resp.status_code}: {resp.text}"
    )


@pytest.mark.asyncio
async def test_auth_004_identity_fields_are_forbidden(client):
    """Execute test auth 004 identity fields are forbidden."""
    await client.post("/api/v1/auth/session", json={"bootstrap_token": f"researcher:{ACTOR_ALICE}"})
    project_resp = await client.post("/api/v1/projects", json={"name": "Test project", "description": ""})
    assert project_resp.status_code == 201, project_resp.text
    project_id = project_resp.json()["project"]["project_id"]

    resp = await client.post(
        f"/api/v1/projects/{project_id}/conversations",
        json={"initial_report_version_id": None, "actor_id": "evil", "role": "owner"},
    )
    assert resp.status_code == 422, f"Identity injection was not rejected: {resp.status_code} {resp.text}"


@pytest.mark.asyncio
async def test_auth_005_outsider_cannot_read_project(client, ws_isolated):
    """Execute test auth 005 outsider cannot read project."""
    repository, jobs, _ = ws_isolated

    await client.post("/api/v1/auth/session", json={"bootstrap_token": f"researcher:{ACTOR_ALICE}"})
    project_resp = await client.post("/api/v1/projects", json={"name": "Private project", "description": ""})
    assert project_resp.status_code == 201
    project_id = project_resp.json()["project"]["project_id"]

    await client.delete("/api/v1/auth/session")
    await client.post("/api/v1/auth/session", json={"bootstrap_token": f"researcher:{ACTOR_OUTSIDER}"})

    resp = await client.get(f"/api/v1/projects/{project_id}/conversations")
    assert resp.status_code in (403, 404), f"Outsider should not access project data, got {resp.status_code}"


@pytest.mark.asyncio
async def test_auth_006_legacy_v1_field_does_not_grant_access(client, ws_isolated):
    """Execute test auth 006 legacy v1 field does not grant access."""
    repository, jobs, _ = ws_isolated

    await client.post("/api/v1/auth/session", json={"bootstrap_token": f"researcher:{ACTOR_ALICE}"})
    project_resp = await client.post("/api/v1/projects", json={"name": "V2 Project", "description": ""})
    assert project_resp.status_code == 201
    project_id = project_resp.json()["project"]["project_id"]

    await client.delete("/api/v1/auth/session")
    resp = await client.get(
        f"/api/v1/projects/{project_id}/conversations",
        headers={"X-Researcher-Id": ACTOR_ALICE},
    )
    assert resp.status_code in (401, 403), f"V1 identity header should not grant access, got {resp.status_code}"


@pytest.mark.asyncio
async def test_sec_001_idor_project_boundary(client, ws_isolated):
    """Execute test sec 001 idor project boundary."""
    repository, jobs, _ = ws_isolated

    await client.post("/api/v1/auth/session", json={"bootstrap_token": f"researcher:{ACTOR_ALICE}"})
    proj_a = await client.post("/api/v1/projects", json={"name": "Project A", "description": ""})
    assert proj_a.status_code == 201
    project_a_id = proj_a.json()["project"]["project_id"]

    await client.delete("/api/v1/auth/session")
    await client.post("/api/v1/auth/session", json={"bootstrap_token": f"researcher:{ACTOR_OUTSIDER}"})
    proj_b = await client.post("/api/v1/projects", json={"name": "Project B", "description": ""})
    assert proj_b.status_code == 201

    resp = await client.get(f"/api/v1/projects/{project_a_id}/conversations")
    assert resp.status_code in (403, 404), f"Cross-project IDOR not blocked: {resp.status_code} {resp.text}"

    body = resp.text
    assert "Project A" not in body, "Project A name leaked in error response"


@pytest.mark.asyncio
async def test_sec_003_session_token_not_in_response(client):
    """Execute test sec 003 session token not in response."""
    resp = await client.post("/api/v1/auth/session", json={"bootstrap_token": f"researcher:{ACTOR_ALICE}"})
    assert resp.status_code in (200, 201)
    body = resp.text

    for cookie in client.cookies.jar:
        if cookie.name == "axiom_session":
            raw_token = cookie.value
            assert raw_token not in body, "Raw session token was echoed in bootstrap response body"
            break
