from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.api.routers import scientific_graph
from src.models.schemas.scientific_graph import GraphBuildRequest, GraphBuildReviewRequest


@pytest.mark.asyncio
async def test_graph_build_v2_requires_the_dedicated_experiment_assertions_flag(monkeypatch):
    monkeypatch.setattr(
        scientific_graph,
        "get_settings",
        lambda: SimpleNamespace(research_graph_enabled=True, research_experiment_assertions_enabled=False),
    )

    with pytest.raises(Exception) as raised:
        await scientific_graph.create_graph_build(
            project_id="project",
            request=GraphBuildRequest(corpus_version_id="corpus"),
            actor={"actor_id": "actor"},
        )

    assert raised.value.status_code == 404
    assert raised.value.detail == {"code": "FEATURE_DISABLED"}


@pytest.mark.asyncio
async def test_graph_build_v2_uses_the_scientific_core_contract_when_flags_are_enabled(monkeypatch):
    monkeypatch.setattr(
        scientific_graph,
        "get_settings",
        lambda: SimpleNamespace(research_graph_enabled=True, research_experiment_assertions_enabled=True),
    )
    monkeypatch.setattr(scientific_graph.ws_service, "require_membership", lambda *_args, **_kwargs: None)
    calls = []
    monkeypatch.setattr(
        scientific_graph.build_service,
        "enqueue",
        lambda **kwargs: calls.append(kwargs) or {"job_id": "job", "status": "queued"},
    )

    response = await scientific_graph.create_graph_build(
        project_id="project",
        request=GraphBuildRequest(corpus_version_id="corpus"),
        actor={"actor_id": "actor"},
    )

    assert response["status"] == "queued"
    assert calls[0]["extraction_schema_version"] == "scientific_core"


@pytest.mark.asyncio
async def test_graph_build_review_records_an_immutable_audit_disposition(monkeypatch):
    monkeypatch.setattr(
        scientific_graph,
        "get_settings",
        lambda: SimpleNamespace(research_graph_enabled=True),
    )
    monkeypatch.setattr(scientific_graph.ws_service, "require_membership", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        scientific_graph.build_service,
        "review",
        lambda **_kwargs: {"graph_version_id": "graph_1", "status": "published"},
    )
    audits = []
    monkeypatch.setattr(
        scientific_graph.ws_service.repository,
        "audit",
        lambda *args, **kwargs: audits.append((args, kwargs)),
    )

    response = await scientific_graph.review_graph_build(
        project_id="project",
        job_id="job",
        request=GraphBuildReviewRequest(approve=True, reason="Evidence checked"),
        actor={"actor_id": "reviewer"},
    )

    assert response["status"] == "published"
    assert audits == [
        (
            ("project", "reviewer", "scientific_graph.review_approved", "graph_version", "graph_1"),
            {"metadata": {"workflow_job_id": "job", "reason": "Evidence checked"}},
        )
    ]
