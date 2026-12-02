from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Header, HTTPException, status
from sqlalchemy.exc import IntegrityError

from src.api.routers.workspace import Actor, ws_service
from src.config import get_settings
from src.corpus_curation.repository import CorpusCurationRepository
from src.corpus_curation.service import CorpusCurationService
from src.models.schemas.research_curation import (
    CurationRunRequest,
    ProtocolCreateRequest,
    ScreeningDecisionRequest,
)

router = APIRouter(tags=["Research Curation"])
settings = get_settings()
database_url = settings.product_database_url or settings.database_url
repository = CorpusCurationRepository(database_url)
service = CorpusCurationService(database_url)


def _require_enabled() -> None:
    if not get_settings().research_corpus_curation_enabled:
        raise HTTPException(status_code=404, detail={"code": "FEATURE_DISABLED"})


@router.post("/projects/{project_id}/protocols", status_code=status.HTTP_201_CREATED)
async def create_protocol(
    project_id: str,
    request: ProtocolCreateRequest,
    actor: Actor,
) -> dict[str, Any]:
    _require_enabled()
    ws_service.require_membership(project_id, actor, {"owner", "researcher"})
    try:
        return repository.create_protocol(
            project_id=project_id,
            actor_id=actor["actor_id"],
            values=request.model_dump(),
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail={"code": "INVALID_PROTOCOL", "message": str(exc)}) from exc


@router.get("/projects/{project_id}/protocols")
async def list_protocols(project_id: str, actor: Actor) -> dict[str, Any]:
    _require_enabled()
    ws_service.require_membership(project_id, actor)
    return {"items": repository.list_protocols(project_id=project_id)}


@router.post("/projects/{project_id}/protocols/{protocol_version_id}/lock")
async def lock_protocol(project_id: str, protocol_version_id: str, actor: Actor) -> dict[str, Any]:
    _require_enabled()
    ws_service.require_membership(project_id, actor, {"owner"})
    try:
        return repository.lock_protocol(project_id=project_id, protocol_version_id=protocol_version_id)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail={"code": "PROTOCOL_NOT_LOCKED", "message": str(exc)}) from exc


@router.post("/projects/{project_id}/curation-runs", status_code=status.HTTP_202_ACCEPTED)
async def create_curation_run(
    project_id: str,
    request: CurationRunRequest,
    actor: Actor,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key", max_length=200),
) -> dict[str, Any]:
    _require_enabled()
    ws_service.require_membership(project_id, actor, {"owner", "researcher"})
    try:
        job = service.enqueue(
            project_id=project_id,
            protocol_version_id=request.protocol_version_id,
            actor_id=actor["actor_id"],
            max_results_per_query=request.max_results_per_query,
            shared_graph_version_id=request.shared_graph_version_id,
            idempotency_key=idempotency_key,
        )
    except IntegrityError as exc:
        raise HTTPException(status_code=409, detail={"code": "CURATION_ALREADY_RUNNING"}) from exc
    except ValueError as exc:
        code = "IDEMPOTENCY_KEY_REUSED" if "Idempotency key" in str(exc) else "PROTOCOL_NOT_LOCKED"
        raise HTTPException(status_code=409, detail={"code": code, "message": str(exc)}) from exc
    return job


@router.get("/projects/{project_id}/curation-runs/{job_id}/status")
async def curation_status(project_id: str, job_id: str, actor: Actor) -> dict[str, Any]:
    _require_enabled()
    ws_service.require_membership(project_id, actor)
    job = service.content.workflow_job(project_id=project_id, job_id=job_id)
    if job is None or job["job_type"] != "corpus_curation":
        raise HTTPException(status_code=404, detail={"code": "ENTITY_NOT_FOUND"})
    return job


@router.get("/projects/{project_id}/curation-runs/{job_id}/screening-queue")
async def screening_queue(project_id: str, job_id: str, actor: Actor) -> dict[str, Any]:
    _require_enabled()
    ws_service.require_membership(project_id, actor)
    return {"items": repository.screening_queue(project_id=project_id, job_id=job_id)}


@router.post("/projects/{project_id}/curation-runs/{job_id}/screening-decisions")
async def submit_screening_decision(
    project_id: str,
    job_id: str,
    request: ScreeningDecisionRequest,
    actor: Actor,
) -> dict[str, Any]:
    _require_enabled()
    ws_service.require_membership(project_id, actor, {"owner", "researcher"})
    try:
        return service.submit_decision(
            job_id=job_id,
            project_id=project_id,
            actor_id=actor["actor_id"],
            values=request.model_dump(),
        )
    except ValueError as exc:
        raise HTTPException(status_code=409, detail={"code": "SCREENING_REVIEW_REQUIRED", "message": str(exc)}) from exc


@router.get("/projects/{project_id}/corpus-versions")
async def list_corpus_versions(project_id: str, actor: Actor) -> dict[str, Any]:
    _require_enabled()
    ws_service.require_membership(project_id, actor)
    return {"items": repository.list_corpora(project_id=project_id)}


@router.get("/projects/{project_id}/corpus-versions/{corpus_version_id}")
async def get_corpus_version(project_id: str, corpus_version_id: str, actor: Actor) -> dict[str, Any]:
    _require_enabled()
    ws_service.require_membership(project_id, actor)
    corpus = repository.corpus(project_id=project_id, corpus_version_id=corpus_version_id)
    if corpus is None:
        raise HTTPException(status_code=404, detail={"code": "ENTITY_NOT_FOUND"})
    return corpus


@router.get("/projects/{project_id}/corpus-versions/{corpus_version_id}/flow")
async def get_corpus_flow(project_id: str, corpus_version_id: str, actor: Actor) -> dict[str, Any]:
    corpus = await get_corpus_version(project_id, corpus_version_id, actor)
    return {
        "corpus_version_id": corpus_version_id,
        "flow_counts": corpus["flow_counts_json"],
        "included_count": corpus["included_count"],
    }
