"""Axiom conftest module."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

_COUNTER: int = 0


def _next_id(prefix: str = "id") -> str:
    """Execute next id."""
    global _COUNTER  # noqa: PLW0603
    _COUNTER += 1
    return f"{prefix}_{_COUNTER:06d}"


def reset_counter() -> None:
    global _COUNTER  # noqa: PLW0603
    _COUNTER = 0


# Isolated PostgreSQL database fixture


@pytest.fixture()
def isolated_db(postgres_test_url):
    """Return the PostgreSQL URL reset by the root test fixture."""
    return postgres_test_url


@pytest_asyncio.fixture()
async def v2_client(isolated_db, monkeypatch):
    """AsyncClient wired to the root PostgreSQL test application."""
    from src.main import app

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


@pytest.fixture()
def ws_isolated(postgres_test_url, monkeypatch):
    """Execute ws isolated."""
    from src.api.routers import reviews as routes
    from src.api.routers import workspace as ws_routes
    from src.services.repositories.reviews import JobRepository
    from src.services.repositories.workspace import WorkspaceRepository
    from src.services.workspace import WorkspaceService

    jobs = JobRepository(postgres_test_url)
    repository = WorkspaceRepository(postgres_test_url)
    job_service_mock = SimpleNamespace(run=AsyncMock(), resume=AsyncMock(), repository=jobs)
    service = WorkspaceService(repository, jobs, job_service_mock)

    monkeypatch.setattr(ws_routes, "ws_repository", repository)
    monkeypatch.setattr(ws_routes, "ws_service", service)
    monkeypatch.setattr(ws_routes, "review_repository", jobs)
    monkeypatch.setattr(ws_routes, "job_service", job_service_mock)
    monkeypatch.setattr(routes, "repository", jobs)
    monkeypatch.setattr(routes, "job_service", job_service_mock)

    import src.api.routers.workspace as _wsr

    monkeypatch.setattr(
        _wsr.invitation_email_service,
        "send_review_invitation",
        AsyncMock(return_value=SimpleNamespace(status="not_configured", provider_id=None, error=None)),
    )

    return repository, jobs, service


@pytest.fixture()
def v2_repo(isolated_db):
    """Return a WorkspaceRepository bound to an isolated database.

    Useful for integration tests that operate below the HTTP layer.
    """
    from src.services.repositories.workspace import WorkspaceRepository

    return WorkspaceRepository(isolated_db)


ACTOR_ALICE = "alice"
ACTOR_BOB = "bob"
ACTOR_REVIEWER = "rev_carol"
ACTOR_OUTSIDER = "outsider"


@pytest.fixture()
def actor_matrix(v2_repo):
    """Execute actor matrix."""
    repo = v2_repo

    for actor_id in [ACTOR_ALICE, ACTOR_BOB, ACTOR_REVIEWER, ACTOR_OUTSIDER]:
        repo.upsert_actor(
            actor_id=actor_id,
            email=f"{actor_id}@example.com",
            display_name=actor_id.capitalize(),
            provider="test",
        )

    project_a = repo.create_project(ACTOR_ALICE, "Project Alpha", "First project")
    project_b = repo.create_project(ACTOR_ALICE, "Project Beta", "Sibling project")

    repo.add_member(project_a["project_id"], ACTOR_BOB, "researcher")
    repo.add_member(project_a["project_id"], ACTOR_REVIEWER, "reviewer")

    return SimpleNamespace(
        repo=repo,
        project_a=project_a,
        project_b=project_b,
        owner_id=ACTOR_ALICE,
        researcher_id=ACTOR_BOB,
        reviewer_id=ACTOR_REVIEWER,
        outsider_id=ACTOR_OUTSIDER,
    )


async def login_as(client: AsyncClient, actor_id: str, role: str = "researcher") -> None:
    """Execute login as."""
    resp = await client.post("/api/v1/auth/session", json={"bootstrap_token": f"{role}:{actor_id}"})
    assert resp.status_code in (200, 201), f"Bootstrap failed for {actor_id}: {resp.text}"


async def logout(client: AsyncClient) -> None:
    await client.delete("/api/v1/auth/session")


@pytest.fixture(autouse=True)
def _no_live_email(monkeypatch):
    """Execute no live email."""
    import src.api.routers.workspace as ws_routes

    try:
        monkeypatch.setattr(
            ws_routes.invitation_email_service,
            "send_review_invitation",
            AsyncMock(return_value=SimpleNamespace(status="not_configured", provider_id=None, error=None)),
        )
    except (AttributeError, TypeError):
        pass
