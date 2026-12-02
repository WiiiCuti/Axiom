from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Header, HTTPException, Query, status
from sqlalchemy.exc import IntegrityError

from src.api.routers.workspace import Actor, ws_service
from src.config import get_settings
from src.models.schemas.scientific_graph import (
    ContentPolicyPromoteRequest,
    EdgePromotionRequest,
    GraphBuildRequest,
    GraphBuildReviewRequest,
    GraphQueryRequest,
    PromotionReviewRequest,
    PromotionRevokeRequest,
)
from src.retrieval.graph_rag import GraphRAGService
from src.scientific_graph.repository import ScientificGraphRepository
from src.services.gap_engine import GapEngine
from src.services.graph_build import GraphBuildService
from src.shared_knowledge.access_policy import ContentAccessPolicyService
from src.shared_knowledge.promotion_service import KnowledgePromotionService
from src.shared_knowledge.shared_graph_repository import SharedGraphRepository

router = APIRouter(tags=["Scientific Graph"])
settings = get_settings()
database_url = settings.product_database_url or settings.database_url
repository = ScientificGraphRepository(database_url)
build_service = GraphBuildService(database_url)
graph_rag_service = GraphRAGService(database_url)
shared_repository = SharedGraphRepository(database_url)
promotion_service = KnowledgePromotionService(database_url)
access_policy_service = ContentAccessPolicyService(database_url)
gap_engine = GapEngine(database_url)


def _require_enabled() -> None:
    if not get_settings().research_graph_enabled:
        raise HTTPException(status_code=404, detail={"code": "FEATURE_DISABLED"})


def _require_experiment_assertions_enabled() -> None:
    if not get_settings().research_experiment_assertions_enabled:
        raise HTTPException(status_code=404, detail={"code": "FEATURE_DISABLED"})


@router.post("/projects/{project_id}/graph-builds", status_code=status.HTTP_202_ACCEPTED)
async def create_graph_build(
    project_id: str,
    request: GraphBuildRequest,
    actor: Actor,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key", max_length=200),
) -> dict[str, Any]:
    _require_enabled()
    _require_experiment_assertions_enabled()
    ws_service.require_membership(project_id, actor, {"owner", "researcher"})
    try:
        job = build_service.enqueue(
            project_id=project_id,
            corpus_version_id=request.corpus_version_id,
            actor_id=actor["actor_id"],
            idempotency_key=idempotency_key,
            require_review=request.require_review,
            extraction_schema_version=request.extraction_schema_version,
        )
    except IntegrityError as exc:
        raise HTTPException(status_code=409, detail={"code": "ACTIVE_WORKFLOW_EXISTS"}) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail={"code": "IDEMPOTENCY_KEY_REUSED", "message": str(exc)}) from exc
    return job


@router.get("/projects/{project_id}/graph-builds/{job_id}/status")
async def graph_build_status(project_id: str, job_id: str, actor: Actor) -> dict[str, Any]:
    _require_enabled()
    ws_service.require_membership(project_id, actor)
    job = build_service.content.workflow_job(project_id=project_id, job_id=job_id)
    if not job or job["job_type"] != "graph_build":
        raise HTTPException(status_code=404, detail={"code": "ENTITY_NOT_FOUND"})
    return job


@router.post("/projects/{project_id}/graph-builds/{job_id}/review")
async def review_graph_build(
    project_id: str,
    job_id: str,
    request: GraphBuildReviewRequest,
    actor: Actor,
) -> dict[str, Any]:
    _require_enabled()
    ws_service.require_membership(project_id, actor, {"owner", "researcher", "reviewer"})
    try:
        result = build_service.review(project_id=project_id, job_id=job_id, approve=request.approve)
        # The graph version itself remains immutable after publication.  A
        # reviewer disposition is therefore an append-only project audit event
        # rather than an edit to its evidence history.
        ws_service.repository.audit(
            project_id,
            actor["actor_id"],
            "scientific_graph.review_approved" if request.approve else "scientific_graph.review_rejected",
            "graph_version",
            result["graph_version_id"],
            metadata={"workflow_job_id": job_id, "reason": request.reason},
        )
        return result
    except ValueError as exc:
        raise HTTPException(status_code=409, detail={"code": "GRAPH_REVIEW_NOT_REQUIRED", "message": str(exc)}) from exc


@router.get("/projects/{project_id}/graph-versions")
async def list_graph_versions(project_id: str, actor: Actor) -> dict[str, Any]:
    _require_enabled()
    ws_service.require_membership(project_id, actor)
    return {"items": repository.list_versions(project_id=project_id)}


@router.get("/projects/{project_id}/graph-versions/{graph_version_id}")
async def get_graph_version(project_id: str, graph_version_id: str, actor: Actor) -> dict[str, Any]:
    _require_enabled()
    ws_service.require_membership(project_id, actor)
    graph = repository.version(project_id=project_id, graph_version_id=graph_version_id)
    if not graph:
        raise HTTPException(status_code=404, detail={"code": "ENTITY_NOT_FOUND"})
    return graph


@router.get("/projects/{project_id}/graph-versions/{graph_version_id}/entities")
async def list_graph_entities(project_id: str, graph_version_id: str, actor: Actor) -> dict[str, Any]:
    _require_enabled()
    ws_service.require_membership(project_id, actor)
    return {"items": repository.entity_snapshots(project_id=project_id, graph_version_id=graph_version_id)}


@router.get("/projects/{project_id}/graph-versions/{graph_version_id}/edges")
async def list_graph_edges(project_id: str, graph_version_id: str, actor: Actor) -> dict[str, Any]:
    _require_enabled()
    ws_service.require_membership(project_id, actor)
    return {"items": repository.edge_snapshots(project_id=project_id, graph_version_id=graph_version_id)}


@router.get("/projects/{project_id}/graph-versions/{graph_version_id}/experiment-groups")
async def list_graph_experiment_groups(
    project_id: str,
    graph_version_id: str,
    actor: Actor,
) -> dict[str, Any]:
    _require_enabled()
    ws_service.require_membership(project_id, actor)
    try:
        return {
            "items": repository.experiment_group_snapshots(
                project_id=project_id,
                graph_version_id=graph_version_id,
            )
        }
    except ValueError as exc:
        raise HTTPException(status_code=409, detail={"code": "GRAPH_NOT_QUERYABLE", "message": str(exc)}) from exc


@router.get("/projects/{project_id}/graph-versions/{graph_version_id}/neighbors/{entity_id}")
async def graph_neighbors(
    project_id: str,
    graph_version_id: str,
    entity_id: str,
    actor: Actor,
    max_hops: int = Query(default=1, ge=1, le=2),
) -> dict[str, Any]:
    _require_enabled()
    ws_service.require_membership(project_id, actor)
    try:
        return repository.neighbors(
            project_id=project_id,
            graph_version_id=graph_version_id,
            entity_id=entity_id,
            max_hops=max_hops,
        )
    except ValueError as exc:
        raise HTTPException(status_code=409, detail={"code": "GRAPH_NOT_QUERYABLE", "message": str(exc)}) from exc


@router.get("/projects/{project_id}/graph/edges/{edge_assertion_id}/evidence")
async def graph_edge_evidence(project_id: str, edge_assertion_id: str, actor: Actor) -> dict[str, Any]:
    _require_enabled()
    ws_service.require_membership(project_id, actor)
    return {"items": repository.edge_evidence(project_id=project_id, edge_assertion_id=edge_assertion_id)}


@router.post("/projects/{project_id}/graph-query")
async def graph_query(project_id: str, request: GraphQueryRequest, actor: Actor) -> dict[str, Any]:
    if not get_settings().research_graphrag_enabled:
        raise HTTPException(status_code=404, detail={"code": "FEATURE_DISABLED"})
    ws_service.require_membership(project_id, actor, {"owner", "researcher"})
    try:
        result = await graph_rag_service.query(project_id=project_id, request=request)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail={"code": "GRAPH_QUERY_INVALID", "message": str(exc)}) from exc
    if request.retrieval_scope == "project_plus_shared":
        ws_service.repository.audit(
            project_id,
            actor["actor_id"],
            "shared_graph.queried",
            "shared_graph_version",
            str(request.shared_graph_version_id),
            metadata={
                "result_count": len(result.get("citations", [])),
                "answer_status": result.get("answer_status"),
                "policy_decision": "allowed",
            },
        )
    return result


def _require_shared_enabled() -> None:
    if not get_settings().research_shared_knowledge_enabled:
        raise HTTPException(status_code=404, detail={"code": "SHARED_KNOWLEDGE_DISABLED"})


@router.get("/projects/{project_id}/shared-library/search")
async def search_shared_library(
    project_id: str,
    actor: Actor,
    shared_graph_version_id: str,
    q: str = Query(min_length=1, max_length=500),
    limit: int = Query(default=20, ge=1, le=50),
) -> dict[str, Any]:
    _require_shared_enabled()
    ws_service.require_membership(project_id, actor)
    try:
        items = shared_repository.search_library(shared_graph_version_id=shared_graph_version_id, query=q, limit=limit)
    except ValueError as exc:
        raise HTTPException(
            status_code=409,
            detail={"code": "SHARED_GRAPH_VERSION_NOT_PUBLISHED", "message": str(exc)},
        ) from exc
    ws_service.repository.audit(
        project_id,
        actor["actor_id"],
        "shared_library.searched",
        "shared_graph_version",
        shared_graph_version_id,
        metadata={"query": q, "result_count": len(items), "policy_decision": "allowed"},
    )
    return {"shared_graph_version_id": shared_graph_version_id, "items": items}


@router.post(
    "/projects/{project_id}/content-policies/{content_policy_id}/promote-to-shared",
    status_code=status.HTTP_201_CREATED,
)
async def promote_content_policy_to_shared(
    project_id: str,
    content_policy_id: str,
    request: ContentPolicyPromoteRequest,
    actor: Actor,
) -> dict[str, Any]:
    # A promoted edge's evidence has to point at content whose policy is
    # already "shared" — nothing in this codebase created that policy before
    # this route existed, so every promote-edge attempt failed on a
    # precondition no one could satisfy.
    _require_shared_enabled()
    ws_service.require_membership(project_id, actor, {"owner", "reviewer"})
    try:
        result = access_policy_service.promote_to_shared(
            content_policy_id=content_policy_id,
            reviewer_id=actor["actor_id"],
            project_id=project_id,
            policy_snapshot={"review_notes": request.review_notes},
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=409,
            detail={"code": "CONTENT_POLICY_PROMOTION_FAILED", "message": str(exc)},
        ) from exc
    ws_service.repository.audit(
        project_id,
        actor["actor_id"],
        "content_policy.promoted_to_shared",
        "content_policy",
        result["content_policy_id"],
        metadata={"parent_content_policy_id": content_policy_id},
    )
    return result


@router.get("/projects/{project_id}/shared-graph-versions")
async def list_shared_graph_versions(project_id: str, actor: Actor) -> dict[str, Any]:
    _require_shared_enabled()
    ws_service.require_membership(project_id, actor)
    return {"items": shared_repository.list_versions()}


@router.get("/projects/{project_id}/shared-graph-versions/{shared_graph_version_id}")
async def get_shared_graph_version(
    project_id: str,
    shared_graph_version_id: str,
    actor: Actor,
) -> dict[str, Any]:
    _require_shared_enabled()
    ws_service.require_membership(project_id, actor)
    version = shared_repository.version(shared_graph_version_id=shared_graph_version_id)
    if version is None:
        raise HTTPException(status_code=404, detail={"code": "SHARED_GRAPH_VERSION_NOT_PUBLISHED"})
    return version


@router.post(
    "/projects/{project_id}/graph-versions/{graph_version_id}/edges/{edge_assertion_id}/propose-promotion",
    status_code=status.HTTP_202_ACCEPTED,
)
async def propose_edge_promotion(
    project_id: str,
    graph_version_id: str,
    edge_assertion_id: str,
    request: EdgePromotionRequest,
    actor: Actor,
) -> dict[str, Any]:
    _require_shared_enabled()
    ws_service.require_membership(project_id, actor, {"owner", "researcher"})
    if not repository.assertion_in_graph_version(
        project_id=project_id,
        graph_version_id=graph_version_id,
        edge_assertion_id=edge_assertion_id,
    ):
        raise HTTPException(
            status_code=409,
            detail={
                "code": "PROMOTION_PREREQUISITE_MISSING",
                "message": "Edge assertion is not part of this project graph version.",
            },
        )
    try:
        return promotion_service.enqueue_edge_proposal(
            project_id=project_id,
            edge_assertion_id=edge_assertion_id,
            requested_by=actor["actor_id"],
        )
    except IntegrityError as exc:
        raise HTTPException(status_code=409, detail={"code": "ACTIVE_WORKFLOW_EXISTS"}) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=409,
            detail={"code": "PROMOTION_PREREQUISITE_MISSING", "message": str(exc)},
        ) from exc


@router.get("/projects/{project_id}/promotion-proposals")
async def list_promotion_proposals(project_id: str, actor: Actor) -> dict[str, Any]:
    _require_shared_enabled()
    ws_service.require_membership(project_id, actor)
    return {"items": shared_repository.list_promotions(source_project_id=project_id)}


@router.post("/projects/{project_id}/promotion-proposals/{promotion_id}/review")
async def review_promotion_proposal(
    project_id: str,
    promotion_id: str,
    request: PromotionReviewRequest,
    actor: Actor,
) -> dict[str, Any]:
    _require_shared_enabled()
    ws_service.require_membership(project_id, actor, {"owner"})
    try:
        return promotion_service.review_proposal(
            project_id=project_id,
            promotion_id=promotion_id,
            reviewer_id=actor["actor_id"],
            approve=request.approved,
        )
    except ValueError as exc:
        raise HTTPException(status_code=409, detail={"code": "PROMOTION_REVIEW_REQUIRED", "message": str(exc)}) from exc


@router.post(
    "/projects/{project_id}/promotion-proposals/{promotion_id}/revoke",
    status_code=status.HTTP_202_ACCEPTED,
)
async def revoke_promotion(
    project_id: str,
    promotion_id: str,
    request: PromotionRevokeRequest,
    actor: Actor,
) -> dict[str, Any]:
    _require_shared_enabled()
    ws_service.require_membership(project_id, actor, {"owner"})
    try:
        result = promotion_service.enqueue_revocation(
            project_id=project_id,
            promotion_id=promotion_id,
            reviewer_id=actor["actor_id"],
            reason=request.reason,
        )
        return result
    except IntegrityError as exc:
        raise HTTPException(status_code=409, detail={"code": "ACTIVE_WORKFLOW_EXISTS"}) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail={"code": "SHARED_PROMOTION_REVOKED", "message": str(exc)}) from exc


@router.get("/shared-knowledge/gaps")
async def shared_knowledge_gaps(
    actor: Actor,
    topic: str = Query(min_length=1, max_length=500),
    limit: int = Query(default=10, ge=1, le=50),
) -> dict[str, Any]:
    _require_shared_enabled()
    latest = next((version for version in shared_repository.list_versions() if version["queryable"]), None)
    if latest is None:
        return {"shared_graph_version_id": None, "topic": topic, "gaps": []}
    try:
        gaps = gap_engine.detect_from_shared_graph(
            shared_graph_version_id=latest["shared_graph_version_id"],
            topic=topic,
            limit=limit,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=409, detail={"code": "SHARED_GRAPH_VERSION_NOT_PUBLISHED", "message": str(exc)}
        ) from exc
    return {"shared_graph_version_id": latest["shared_graph_version_id"], "topic": topic, "gaps": gaps}


@router.get("/shared-knowledge/latest-version")
async def latest_shared_version(actor: Actor) -> dict[str, Any]:
    _require_shared_enabled()
    latest = next((version for version in shared_repository.list_versions() if version["queryable"]), None)
    if latest is None:
        raise HTTPException(status_code=404, detail={"code": "NO_SHARED_GRAPH"})
    return latest
