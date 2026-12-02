from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ProtocolCreateRequest(_StrictModel):
    research_question: str = Field(min_length=3, max_length=4000)
    search_queries: list[str] = Field(min_length=1, max_length=20)
    inclusion_criteria: list[dict[str, Any]] = Field(default_factory=list)
    exclusion_criteria: list[dict[str, Any]] = Field(default_factory=list)
    year_from: int | None = Field(default=None, ge=1800, le=2200)
    year_to: int | None = Field(default=None, ge=1800, le=2200)
    languages: list[str] = Field(default_factory=lambda: ["en"])
    source_names: list[str] = Field(default_factory=lambda: ["openalex"])
    review_mode: Literal["exploratory", "systematic_assisted"] = "systematic_assisted"

    @model_validator(mode="after")
    def valid_year_range(self) -> ProtocolCreateRequest:
        if self.year_from and self.year_to and self.year_from > self.year_to:
            raise ValueError("year_from cannot be after year_to")
        return self


class CurationRunRequest(_StrictModel):
    protocol_version_id: str = Field(min_length=1)
    max_results_per_query: int = Field(default=20, ge=1, le=50)
    shared_graph_version_id: str | None = None


class ScreeningDecisionRequest(_StrictModel):
    paper_id: str = Field(min_length=1)
    stage: Literal["title", "abstract", "full_text"]
    decision: Literal["include", "exclude", "maybe"]
    reason_codes: list[str] = Field(default_factory=list)
    criterion_results: list[dict[str, Any]] = Field(default_factory=list)
    evidence_quote: str | None = None
    expected_current_decision_id: str | None = None
