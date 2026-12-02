"""Axiom   init   module."""

from src.api.routers.reviews import router as reviews_router
from src.api.routers.workspace import router as workspace_router

__all__ = ["reviews_router", "workspace_router"]
