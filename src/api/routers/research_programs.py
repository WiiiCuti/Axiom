"""Project membership protects missions, dataset registration and controls."""

import logging

from fastapi import APIRouter, Header, HTTPException

from src.api.routers.workspace import Actor, ws_service
from src.config import get_settings
from src.research_programs.repository import ProgramRepository
from src.research_programs.schemas import ProgramControl, ProgramRequest, RegisterDataset, RegisterOpenML
from src.services.observability import log_trace

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Research Programs"])


def repository():
    settings = get_settings()
    if not settings.research_programs_enabled or not settings.research_experiments_enabled:
        raise HTTPException(status_code=404, detail={"code": "FEATURE_DISABLED"})
    return ProgramRepository(settings.product_database_url or settings.database_url, settings.database_url)


def public(snapshot):
    return {k: v for k, v in snapshot.items() if k != "lease_token"}


def invalid(exc):
    return HTTPException(status_code=422, detail={"code": "INVALID_RESEARCH_PROGRAM", "message": str(exc)})


@router.post("/projects/{project_id}/research-datasets", status_code=201)
async def register_dataset(project_id: str, request: RegisterDataset, actor: Actor):
    repo = repository()
    ws_service.require_membership(project_id, actor, {"owner", "researcher"})
    try:
        res = repo.register_dataset(project_id, request.dataset)
        log_trace(
            "program_api",
            "dataset_registered",
            project_id=project_id,
            actor_id=actor["actor_id"],
            dataset_id=res["dataset_id"],
            name=request.dataset.name,
        )
        logger.info("Registered dataset dataset_id=%s project=%s", res["dataset_id"], project_id)
        return res
    except ValueError as exc:
        raise invalid(exc) from exc


@router.get("/projects/{project_id}/research-datasets")
async def list_datasets(project_id: str, actor: Actor):
    repo = repository()
    ws_service.require_membership(project_id, actor, {"owner", "researcher", "reviewer"})
    return {"datasets": repo.catalog(project_id)}


@router.post("/projects/{project_id}/research-datasets/openml", status_code=201)
def register_openml_dataset(project_id: str, request: RegisterOpenML, actor: Actor):
    from src.research_programs.dataset_sources.openml import register_openml

    repo = repository()
    ws_service.require_membership(project_id, actor, {"owner", "researcher"})
    try:
        return register_openml(repo, project_id, request.openml_id, seed=request.seed)
    except Exception:
        # Neither provider errors nor validation payloads may expose source rows.
        raise HTTPException(status_code=422, detail={"code": "OPENML_REGISTRATION_FAILED"}) from None


@router.post("/projects/{project_id}/research-programs", status_code=202)
async def create_program(
    project_id: str,
    request: ProgramRequest,
    actor: Actor,
    idempotency_key: str = Header(alias="Idempotency-Key", min_length=1, max_length=200),
):
    repo = repository()
    ws_service.require_membership(project_id, actor, {"owner", "researcher"})
    try:
        result = public(repo.create(project_id, actor["actor_id"], request, idempotency_key))
        log_trace(
            "program_api",
            "created",
            project_id=project_id,
            actor_id=actor["actor_id"],
            program_id=result["program_id"],
            status=result["status"],
        )
        logger.info("Created research program program_id=%s project=%s", result["program_id"], project_id)
        return result
    except ValueError as exc:
        raise invalid(exc) from exc


@router.get("/projects/{project_id}/research-programs/metrics")
async def get_program_metrics(project_id: str, actor: Actor) -> dict:
    repo = repository()
    ws_service.require_membership(project_id, actor, {"owner", "researcher", "reviewer"})
    return repo.metrics(project_id=project_id)


@router.get("/projects/{project_id}/research-programs/{program_id}")
async def get_program(project_id: str, program_id: str, actor: Actor):
    repo = repository()
    ws_service.require_membership(project_id, actor, {"owner", "researcher", "reviewer"})
    result = repo.get(project_id, program_id)
    if result is None:
        raise HTTPException(status_code=404, detail={"code": "ENTITY_NOT_FOUND"})
    return public(result)


@router.post("/projects/{project_id}/research-programs/{program_id}/control")
async def control_program(project_id: str, program_id: str, request: ProgramControl, actor: Actor):
    repo = repository()
    ws_service.require_membership(project_id, actor, {"owner", "researcher"})
    try:
        result = public(repo.control(project_id, program_id, request.action))
        log_trace(
            "program_api",
            "controlled",
            project_id=project_id,
            actor_id=actor["actor_id"],
            program_id=program_id,
            action=request.action,
            status=result["status"],
        )
        logger.info(
            "Controlled research program program_id=%s action=%s status=%s",
            program_id,
            request.action,
            result["status"],
        )
        return result
    except KeyError as exc:
        raise HTTPException(status_code=404, detail={"code": "ENTITY_NOT_FOUND"}) from exc
    except ValueError as exc:
        raise invalid(exc) from exc
