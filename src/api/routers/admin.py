from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status

from src.api.routers.workspace import current_actor
from src.models.schemas.admin import AdminKeyCreate, AdminKeyUpdate, AdminModelCreate, AdminModelUpdate
from src.services.api_key_encryption import APIKeyEncryptionError
from src.services.repositories.model_configuration import (
    ModelConfigurationRepository,
    get_model_configuration_repository,
)

router = APIRouter(prefix="/admin", tags=["Admin Models"])


def require_admin(actor: Annotated[dict[str, Any], Depends(current_actor)]) -> dict[str, Any]:
    if actor.get("actor_type") != "admin":
        raise HTTPException(status_code=403, detail={"code": "ADMIN_REQUIRED"})
    return actor


AdminActor = Annotated[dict[str, Any], Depends(require_admin)]


def _repository() -> ModelConfigurationRepository:
    return get_model_configuration_repository()


@router.get("/models")
def list_models(_actor: AdminActor) -> dict[str, Any]:
    return {"items": _repository().list_models()}


@router.post("/models", status_code=status.HTTP_201_CREATED)
def create_model(request: AdminModelCreate, _actor: AdminActor) -> dict[str, Any]:
    try:
        return {"model": _repository().create_model(request.model_dump())}
    except ValueError as exc:
        raise HTTPException(status_code=409, detail={"code": "MODEL_CONFLICT", "message": str(exc)}) from exc


@router.put("/models/{model_id}")
def update_model(model_id: str, request: AdminModelUpdate, _actor: AdminActor) -> dict[str, Any]:
    try:
        model = _repository().update_model(model_id, request.model_dump(exclude_unset=True))
    except ValueError as exc:
        raise HTTPException(status_code=409, detail={"code": "MODEL_CONFLICT", "message": str(exc)}) from exc
    if model is None:
        raise HTTPException(status_code=404, detail={"code": "MODEL_NOT_FOUND"})
    return {"model": model}


@router.delete("/models/{model_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_model(model_id: str, _actor: AdminActor) -> Response:
    if not _repository().delete_model(model_id):
        raise HTTPException(status_code=404, detail={"code": "MODEL_NOT_FOUND"})
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/keys")
def list_keys(
    _actor: AdminActor,
    model_id: str | None = Query(default=None),
) -> dict[str, Any]:
    return {"items": _repository().list_keys(model_id)}


@router.post("/keys", status_code=status.HTTP_201_CREATED)
def create_keys(request: AdminKeyCreate, _actor: AdminActor) -> dict[str, Any]:
    try:
        items = _repository().create_keys(request.model_id, request.key_values, request.is_active)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail={"code": "MODEL_NOT_FOUND"}) from exc
    except APIKeyEncryptionError as exc:
        raise HTTPException(
            status_code=503, detail={"code": "KEY_ENCRYPTION_UNAVAILABLE", "message": str(exc)}
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail={"code": "KEY_CONFLICT", "message": str(exc)}) from exc
    return {"items": items}


@router.put("/keys/{key_id}")
def update_key(key_id: str, request: AdminKeyUpdate, _actor: AdminActor) -> dict[str, Any]:
    try:
        key = _repository().update_key(key_id, request.model_dump(exclude_unset=True))
    except APIKeyEncryptionError as exc:
        raise HTTPException(
            status_code=503, detail={"code": "KEY_ENCRYPTION_UNAVAILABLE", "message": str(exc)}
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail={"code": "KEY_CONFLICT", "message": str(exc)}) from exc
    if key is None:
        raise HTTPException(status_code=404, detail={"code": "KEY_NOT_FOUND"})
    return {"key": key}


@router.delete("/keys/{key_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_key(key_id: str, _actor: AdminActor) -> Response:
    if not _repository().delete_key(key_id):
        raise HTTPException(status_code=404, detail={"code": "KEY_NOT_FOUND"})
    return Response(status_code=status.HTTP_204_NO_CONTENT)
