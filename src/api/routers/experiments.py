"""Project-scoped experiment submission and durable results."""

import asyncio
import logging

from fastapi import APIRouter, Header, HTTPException
from sqlalchemy.exc import IntegrityError

from src.api.routers.workspace import Actor, ws_service
from src.config import get_settings
from src.experiments.codegen import CodeGenerator
from src.experiments.repository import ExperimentRepository
from src.experiments.schemas import ExperimentPlanRequest, ExperimentRequest
from src.services.observability import log_trace

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Research Experiments"])


def repository() -> ExperimentRepository:
    settings = get_settings()
    if not settings.research_experiments_enabled:
        raise HTTPException(status_code=404, detail={"code": "FEATURE_DISABLED"})
    return ExperimentRepository(settings.product_database_url or settings.database_url)


@router.post("/projects/{project_id}/experiment-plans")
async def plan_experiment(project_id: str, request: ExperimentPlanRequest, actor: Actor) -> dict:
    repo = repository()
    ws_service.require_membership(project_id, actor, {"owner", "researcher"})
    try:
        source = repo.source(project_id=project_id, report_version_id=request.report_version_id, gap_id=request.gap_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail={"code": "INVALID_EXPERIMENT_SOURCE", "message": str(exc)}) from exc
    try:
        return await asyncio.wait_for(CodeGenerator().plan(request, source["gap"]), 120)
    except Exception as exc:
        raise HTTPException(status_code=503, detail={"code": "EXPERIMENT_PLANNER_UNAVAILABLE"}) from exc


@router.get("/projects/{project_id}/experiments/metrics")
async def get_experiment_metrics(project_id: str, actor: Actor) -> dict:
    repo = repository()
    ws_service.require_membership(project_id, actor, {"owner", "researcher", "reviewer"})
    return repo.metrics(project_id=project_id)


@router.post("/projects/{project_id}/experiments", status_code=202)
async def create_experiment(
    project_id: str,
    request: ExperimentRequest,
    actor: Actor,
    idempotency_key: str = Header(alias="Idempotency-Key", min_length=1, max_length=200),
) -> dict:
    repo = repository()
    ws_service.require_membership(project_id, actor, {"owner", "researcher"})
    try:
        result = repo.enqueue(
            project_id=project_id, actor_id=actor["actor_id"], spec=request, idempotency_key=idempotency_key
        )
        log_trace(
            "experiment_api",
            "enqueued",
            project_id=project_id,
            actor_id=actor["actor_id"],
            job_id=result["job_id"],
            status=result["status"],
        )
        logger.info("Enqueued experiment job=%s project=%s", result["job_id"], project_id)
        return result
    except ValueError as exc:
        raise HTTPException(status_code=422, detail={"code": "INVALID_EXPERIMENT", "message": str(exc)}) from exc
    except IntegrityError as exc:
        raise HTTPException(status_code=409, detail={"code": "EXPERIMENT_ALREADY_RUNNING"}) from exc


@router.get("/projects/{project_id}/experiments/{job_id}")
async def get_experiment(project_id: str, job_id: str, actor: Actor) -> dict:
    repo = repository()
    ws_service.require_membership(project_id, actor, {"owner", "researcher"})
    result = repo.get(project_id=project_id, job_id=job_id)
    if result is None:
        raise HTTPException(status_code=404, detail={"code": "ENTITY_NOT_FOUND"})
    return result
