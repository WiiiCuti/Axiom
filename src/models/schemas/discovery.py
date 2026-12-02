from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DiscoveryRunRequest(_StrictModel):
    graph_version_id: str = Field(min_length=1)
    discovery_scope: Literal["project_only", "project_plus_shared"] = "project_only"
    shared_graph_version_id: str | None = None
    strategy: Literal["MODEL_DATASET_TASK"] = "MODEL_DATASET_TASK"

    @model_validator(mode="after")
    def shared_scope_is_pinned(self) -> DiscoveryRunRequest:
        if self.discovery_scope == "project_plus_shared" and not self.shared_graph_version_id:
            raise ValueError("project_plus_shared requires shared_graph_version_id")
        if self.discovery_scope == "project_only" and self.shared_graph_version_id:
            raise ValueError("project_only cannot pin a shared graph version")
        return self


class CandidateReviewRequest(_StrictModel):
    decision: Literal["approve", "reject"]
    reason: str = Field(min_length=3, max_length=2000)
