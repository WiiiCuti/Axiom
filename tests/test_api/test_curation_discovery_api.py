from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.api.routers import scientific_graph
from src.models.schemas.scientific_graph import EdgePromotionRequest, PromotionReviewRequest, PromotionRevokeRequest


def _enable_shared(monkeypatch) -> None:
    monkeypatch.setattr(
        scientific_graph,
        "get_settings",
        lambda: SimpleNamespace(research_shared_knowledge_enabled=True, research_vector_enabled=False),
    )
    monkeypatch.setattr(scientific_graph.ws_service, "require_membership", lambda *_args, **_kwargs: None)


@pytest.mark.asyncio
async def test_phase4_propose_promotion_is_pinned_to_the_graph_version(monkeypatch) -> None:
    _enable_shared(monkeypatch)
    monkeypatch.setattr(scientific_graph.repository, "assertion_in_graph_version", lambda **_kwargs: True)
    calls = []
    monkeypatch.setattr(
        scientific_graph.promotion_service,
        "enqueue_edge_proposal",
        lambda **kwargs: calls.append(kwargs) or {"job_id": "promotion_job", "status": "queued"},
    )

    response = await scientific_graph.propose_edge_promotion(
        project_id="project_1",
        graph_version_id="graph_1",
        edge_assertion_id="edge_1",
        request=EdgePromotionRequest(review_notes="Ready for review"),
        actor={"actor_id": "researcher_1"},
    )

    assert response == {"job_id": "promotion_job", "status": "queued"}
    assert calls == [
        {
            "project_id": "project_1",
            "edge_assertion_id": "edge_1",
            "requested_by": "researcher_1",
        }
    ]


@pytest.mark.asyncio
async def test_phase4_propose_promotion_rejects_an_edge_outside_the_graph_version(monkeypatch) -> None:
    _enable_shared(monkeypatch)
    monkeypatch.setattr(scientific_graph.repository, "assertion_in_graph_version", lambda **_kwargs: False)
    enqueues = []
    monkeypatch.setattr(
        scientific_graph.promotion_service,
        "enqueue_edge_proposal",
        lambda **kwargs: enqueues.append(kwargs),
    )

    with pytest.raises(Exception) as raised:
        await scientific_graph.propose_edge_promotion(
            project_id="project_1",
            graph_version_id="graph_1",
            edge_assertion_id="edge_2",
            request=EdgePromotionRequest(),
            actor={"actor_id": "researcher_1"},
        )

    assert raised.value.status_code == 409
    assert raised.value.detail["code"] == "PROMOTION_PREREQUISITE_MISSING"
    assert enqueues == []


@pytest.mark.asyncio
async def test_phase4_review_accepts_the_new_decision_contract(monkeypatch) -> None:
    _enable_shared(monkeypatch)
    calls = []
    monkeypatch.setattr(
        scientific_graph.promotion_service,
        "review_proposal",
        lambda **kwargs: calls.append(kwargs) or {"promotion_id": "promotion_1", "status": "rejected"},
    )

    response = await scientific_graph.review_promotion_proposal(
        project_id="project_1",
        promotion_id="promotion_1",
        request=PromotionReviewRequest(decision="reject", reason="Insufficient evidence"),
        actor={"actor_id": "owner_1"},
    )

    assert response["status"] == "rejected"
    assert calls[0]["approve"] is False


@pytest.mark.asyncio
async def test_phase4_list_and_phase5_revoke_use_the_new_promotion_routes(monkeypatch) -> None:
    _enable_shared(monkeypatch)
    monkeypatch.setattr(
        scientific_graph.shared_repository,
        "list_promotions",
        lambda **kwargs: [{"promotion_id": "promotion_1", "project_id": kwargs["source_project_id"]}],
    )
    calls = []
    monkeypatch.setattr(
        scientific_graph.promotion_service,
        "enqueue_revocation",
        lambda **kwargs: calls.append(kwargs) or {"job_id": "revoke_job", "status": "queued"},
    )

    assert await scientific_graph.list_promotion_proposals(
        project_id="project_1",
        actor={"actor_id": "actor_1"},
    ) == {"items": [{"promotion_id": "promotion_1", "project_id": "project_1"}]}
    response = await scientific_graph.revoke_promotion(
        project_id="project_1",
        promotion_id="promotion_1",
        request=PromotionRevokeRequest(reason="Source withdrawn"),
        actor={"actor_id": "owner_1"},
    )

    assert response == {"job_id": "revoke_job", "status": "queued"}
    assert calls == [
        {
            "project_id": "project_1",
            "promotion_id": "promotion_1",
            "reviewer_id": "owner_1",
            "reason": "Source withdrawn",
        }
    ]


@pytest.mark.asyncio
async def test_phase5_shared_gap_and_latest_version_endpoints(monkeypatch) -> None:
    _enable_shared(monkeypatch)
    monkeypatch.setattr(
        scientific_graph.shared_repository,
        "list_versions",
        lambda: [{"shared_graph_version_id": "shared_1", "queryable": True}],
    )
    monkeypatch.setattr(
        scientific_graph.gap_engine,
        "detect_from_shared_graph",
        lambda **kwargs: [{"gap_type": "missing_evaluation", "limit": kwargs["limit"]}],
    )

    response = await scientific_graph.shared_knowledge_gaps(
        actor={"actor_id": "actor_1"},
        topic="FedProx",
        limit=3,
    )

    assert response == {
        "shared_graph_version_id": "shared_1",
        "topic": "FedProx",
        "gaps": [{"gap_type": "missing_evaluation", "limit": 3}],
    }
    assert await scientific_graph.latest_shared_version(actor={"actor_id": "actor_1"}) == {
        "shared_graph_version_id": "shared_1",
        "queryable": True,
    }
