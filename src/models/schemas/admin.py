from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

ModelType = Literal["llm", "embedding"]
Provider = Literal["google", "openai", "ollama", "opencode", "openrouter"]


class AdminModelCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    provider: Provider
    type: ModelType
    is_active: bool = True
    priority: int = Field(default=100, ge=0, le=100_000)

    @field_validator("name", "provider")
    @classmethod
    def normalize_text(cls, value: str) -> str:
        return value.strip()


class AdminModelUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=200)
    provider: Provider | None = None
    type: ModelType | None = None
    is_active: bool | None = None
    priority: int | None = Field(default=None, ge=0, le=100_000)

    @field_validator("name", "provider")
    @classmethod
    def normalize_optional_text(cls, value: str | None) -> str | None:
        return value.strip() if value is not None else None


class AdminKeyCreate(BaseModel):
    model_id: str = Field(min_length=1, max_length=100)
    key_values: list[str] = Field(min_length=1, max_length=100)
    is_active: bool = True

    @field_validator("key_values")
    @classmethod
    def normalize_keys(cls, values: list[str]) -> list[str]:
        keys = list(dict.fromkeys(value.strip() for value in values if value.strip()))
        if not keys:
            raise ValueError("At least one non-empty API key is required")
        return keys


class AdminKeyUpdate(BaseModel):
    key_value: str | None = Field(default=None, min_length=1, max_length=10_000)
    is_active: bool | None = None
    reset_error_count: bool = False

    @field_validator("key_value")
    @classmethod
    def normalize_key(cls, value: str | None) -> str | None:
        return value.strip() if value is not None else None
