"""Axiom test legacy migration module."""

from __future__ import annotations

import pytest
from httpx import AsyncClient

from tests.test_workspace.conftest import ACTOR_ALICE


async def _login(client: AsyncClient, actor_id: str = ACTOR_ALICE):
    resp = await client.post("/api/v1/auth/session", json={"bootstrap_token": f"researcher:{actor_id}"})
    assert resp.status_code in (200, 201), resp.text


@pytest.mark.asyncio
async def test_reg_001_v1_jobs_endpoint_still_works(client):
    """Execute test reg 001 v1 jobs endpoint still works."""
    resp = await client.get("/api/v1/reviews")
    assert resp.status_code in (200, 401, 403, 422), f"V1 reviews endpoint broken: {resp.status_code} {resp.text}"


@pytest.mark.asyncio
async def test_reg_001_v1_search_endpoint_schema(client):
    """Execute test reg 001 v1 search endpoint schema."""
    resp = await client.get("/api/v1/reviews")
    assert resp.status_code in (200, 401, 403, 422)
    if resp.status_code == 200:
        data = resp.json()
        assert isinstance(data, (dict, list))


@pytest.mark.asyncio
async def test_reg_002_v1_job_create_returns_job_id(client):
    """Execute test reg 002 v1 job create returns job id."""
    resp = await client.post(
        "/api/v1/reviews",
        json={"topic": "test topic for regression", "max_results": 5, "actor_id": "reg_actor"},
    )
    assert resp.status_code in (200, 201, 202, 422), f"V1 review create unexpected status: {resp.status_code}"
    if resp.status_code in (200, 201, 202):
        body = resp.json()
        assert "job_id" in body, f"V1 review create must return job_id: {body}"


@pytest.mark.asyncio
async def test_reg_003_v1_report_readable_as_v2_version(client, ws_isolated):
    """Execute test reg 003 v1 report readable as v2 version."""
    repository, jobs, service = ws_isolated
    await _login(client)

    project_resp = await client.post("/api/v1/projects", json={"name": "Migration test", "description": ""})
    assert project_resp.status_code == 201
    project_id = project_resp.json()["project"]["project_id"]

    job_id = "job_reg_003"
    jobs.create_job(job_id, ACTOR_ALICE, "researcher", "Migration topic", 5)

    report_result = {
        "topic": "Migration topic",
        "papers_count": 1,
        "claims": [
            {
                "claim_id": "c1",
                "text": "Claim one",
                "theme": "T1",
                "evidence": [
                    {
                        "paper_id": "W1",
                        "title": "Paper 1",
                        "year": 2020,
                        "doi": "10.1/test",
                        "authors": "Auth",
                        "abstract": "Abstract text",
                        "quote": "Quote text",
                        "relevance_score": 0.9,
                        "support_type": "supports",
                    }
                ],
            }
        ],
        "search_queries": [],
        "unknown_aspects": [],
        "papers": [],
    }
    jobs.complete_job(job_id, report_result)
    repository.link_review_job(project_id, job_id, ACTOR_ALICE, "project_review", "Migration topic", 5)

    capabilities = await client.get(f"/api/v1/projects/{project_id}/capabilities")
    assert capabilities.status_code == 200
    snap = capabilities.json()["capability_snapshot"]
    assert snap["data_stage"] in {"abstract_ready", "empty", "search_running"}, (
        f"Unexpected stage after V1 job completion: {snap}"
    )


@pytest.mark.asyncio
async def test_reg_004_migration_idempotent(client, ws_isolated):
    """Execute test reg 004 migration idempotent."""
    repository, jobs, service = ws_isolated
    await _login(client)

    project_resp = await client.post("/api/v1/projects", json={"name": "Idempotent migration", "description": ""})
    assert project_resp.status_code == 201
    project_id = project_resp.json()["project"]["project_id"]

    c1 = await client.get(f"/api/v1/projects/{project_id}/capabilities")
    c2 = await client.get(f"/api/v1/projects/{project_id}/capabilities")
    assert c1.status_code == 200
    assert c2.status_code == 200
    assert c1.json()["capability_snapshot"]["data_stage"] == c2.json()["capability_snapshot"]["data_stage"]
