from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Header, HTTPException, status
from sqlalchemy.exc import IntegrityError

from src.api.routers.workspace import Actor, ws_service
from src.config import get_settings
from src.discovery.service import DiscoveryService
from src.models.schemas.discovery import CandidateReviewRequest, DiscoveryRunRequest

router = APIRouter(tags=["Research Discovery"])
settings = get_settings()
database_url = settings.product_database_url or settings.database_url
service = DiscoveryService(database_url)


def _require_enabled() -> None:
    if not get_settings().research_discovery_enabled:
        raise HTTPException(status_code=404, detail={"code": "FEATURE_DISABLED"})


@router.post("/projects/{project_id}/discovery-runs", status_code=status.HTTP_202_ACCEPTED)
async def create_discovery_run(
    project_id: str,
    request: DiscoveryRunRequest,
    actor: Actor,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key", max_length=200),
) -> dict[str, Any]:
    _require_enabled()
    ws_service.require_membership(project_id, actor, {"owner", "researcher"})
    try:
        run = service.enqueue(
            project_id=project_id,
            graph_version_id=request.graph_version_id,
            shared_graph_version_id=request.shared_graph_version_id,
            discovery_scope=request.discovery_scope,
            actor_id=actor["actor_id"],
            idempotency_key=idempotency_key,
        )
    except IntegrityError as exc:
        raise HTTPException(status_code=409, detail={"code": "DISCOVERY_ALREADY_RUNNING"}) from exc
    except ValueError as exc:
        code = "IDEMPOTENCY_KEY_REUSED" if "Idempotency key" in str(exc) else "GRAPH_VERSION_STALE"
        raise HTTPException(status_code=409, detail={"code": code, "message": str(exc)}) from exc
    return run


@router.get("/projects/{project_id}/discovery-runs/{run_id}/status")
async def discovery_status(project_id: str, run_id: str, actor: Actor) -> dict[str, Any]:
    _require_enabled()
    ws_service.require_membership(project_id, actor)
    run = service.repository.run(project_id=project_id, run_id=run_id)
    if run is None:
        raise HTTPException(status_code=404, detail={"code": "ENTITY_NOT_FOUND"})
    return run


@router.get("/projects/{project_id}/candidates")
async def list_candidates(project_id: str, actor: Actor) -> dict[str, Any]:
    _require_enabled()
    ws_service.require_membership(project_id, actor)
    return {"items": service.repository.list_candidates(project_id=project_id)}


@router.get("/projects/{project_id}/candidates/{candidate_id}")
async def get_candidate(project_id: str, candidate_id: str, actor: Actor) -> dict[str, Any]:
    _require_enabled()
    ws_service.require_membership(project_id, actor)
    candidate = service.repository.candidate(project_id=project_id, candidate_id=candidate_id)
    if candidate is None:
        raise HTTPException(status_code=404, detail={"code": "ENTITY_NOT_FOUND"})
    return candidate


@router.post("/projects/{project_id}/candidates/{candidate_id}/validate")
async def validate_candidate(project_id: str, candidate_id: str, actor: Actor) -> dict[str, Any]:
    _require_enabled()
    ws_service.require_membership(project_id, actor, {"owner", "researcher"})
    try:
        return await service.validate_candidate(project_id=project_id, candidate_id=candidate_id)
    except ValueError as exc:
        raise HTTPException(
            status_code=409, detail={"code": "VALIDATION_PREREQUISITE_MISSING", "message": str(exc)}
        ) from exc


@router.post("/projects/{project_id}/candidates/{candidate_id}/review")
async def review_candidate(
    project_id: str,
    candidate_id: str,
    request: CandidateReviewRequest,
    actor: Actor,
) -> dict[str, Any]:
    _require_enabled()
    ws_service.require_membership(project_id, actor, {"owner", "researcher", "reviewer"})
    try:
        return service.review_candidate(
            project_id=project_id,
            candidate_id=candidate_id,
            approve=request.decision == "approve",
            reason=request.reason,
        )
    except ValueError as exc:
        raise HTTPException(status_code=409, detail={"code": "CANDIDATE_STALE", "message": str(exc)}) from exc


@router.post("/projects/{project_id}/candidates/{candidate_id}/research-question")
async def candidate_research_question(project_id: str, candidate_id: str, actor: Actor) -> dict[str, Any]:
    _require_enabled()
    ws_service.require_membership(project_id, actor)
    try:
        return service.research_question(project_id=project_id, candidate_id=candidate_id)
    except ValueError as exc:
        raise HTTPException(
            status_code=409, detail={"code": "VALIDATION_PREREQUISITE_MISSING", "message": str(exc)}
        ) from exc


@router.post("/projects/{project_id}/candidates/{candidate_id}/experiment")
async def candidate_experiment(project_id: str, candidate_id: str, actor: Actor) -> dict[str, Any]:
    _require_enabled()
    ws_service.require_membership(project_id, actor)
    try:
        return service.experiment(project_id=project_id, candidate_id=candidate_id)
    except ValueError as exc:
        raise HTTPException(
            status_code=409, detail={"code": "VALIDATION_PREREQUISITE_MISSING", "message": str(exc)}
        ) from exc
