"""Shared abstractions for the structured-output tier system.

The package owns the router, four tier adapters, TTL capability registry and
Markdown contract machinery used by production structured-output call sites.

Tier preference is terminal and one-way per call:

    native_json_schema → json_mode → prompted_json → markdown → unavailable

The router never revisits a tier that already failed for the current call, and
every tier ultimately yields the same validated Pydantic object — business
logic must never learn which mode produced it.
"""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, ClassVar

_JSON_FENCE_PATTERN = re.compile(r"^```(?:json)?\s*(?P<body>[\s\S]*?)\s*```$", re.IGNORECASE)


class StructuredOutputMode(str, Enum):
    NATIVE_JSON_SCHEMA = "native_json_schema"
    JSON_MODE = "json_mode"
    PROMPTED_JSON = "prompted_json"
    MARKDOWN = "markdown_structured_output"


#: Terminal preference order. The router walks this list once per call; a tier
#: that fails or is unavailable is never retried within the same call.
MODE_PREFERENCE: tuple[StructuredOutputMode, ...] = (
    StructuredOutputMode.NATIVE_JSON_SCHEMA,
    StructuredOutputMode.JSON_MODE,
    StructuredOutputMode.PROMPTED_JSON,
    StructuredOutputMode.MARKDOWN,
)


class StructuredOutputError(Exception):
    """Base class for structured-output tier failures."""


class StructuredOutputParseError(StructuredOutputError):
    """A provider response could not be parsed into a payload."""


class SchemaValidationError(StructuredOutputError):
    """A parsed payload does not satisfy the Pydantic schema."""


class CrossReferenceError(SchemaValidationError):
    """A payload references identifiers that do not exist in the payload."""


class MarkdownSyntaxError(StructuredOutputParseError):
    """Markdown output violates the syntax contract (bad heading/fence)."""


class MarkdownStructureError(StructuredOutputParseError):
    """Markdown output violates the structure contract.

    Unknown headings, missing required fields, wrong heading levels, bullets
    under non-array fields and ``Item`` blocks outside object arrays.
    """


class ModeUnavailableError(StructuredOutputError):
    """A tier cannot serve this request at all (flag off, schema incompatible)."""


class MarkdownSchemaIncompatibleError(ModeUnavailableError):
    """The schema cannot be represented by the Markdown contract.

    Schema-level property: the router records NO capability state for it —
    another endpoint of the same model is not "incompatible" by association.
    """


class EndpointModeUnsupportedError(ModeUnavailableError):
    """The client cannot apply this tier's provider-side options.

    Endpoint-level property: the router marks the capability key unsupported
    for the TTL window so the tier is skipped without a network call.
    """


class StructuredOutputUnavailableError(StructuredOutputError):
    """Every eligible tier has been exhausted for this call.

    Raised instead of looping back to an earlier tier; the caller's existing
    provider-rotation / job-level fallback logic owns the outcome.
    """


@dataclass(frozen=True)
class AdapterResult:
    """One tier attempt: a raw payload (or an already-validated instance for
    the native and markdown tiers), the provider-reported token usage, and how
    many repair rounds the tier consumed internally."""

    payload: Any
    usage: dict[str, int] | None = None
    repair_count: int = 0


@dataclass(frozen=True)
class AdapterAttempt:
    """One provider request made inside an adapter.

    Most adapters make exactly one request, which the router can account for
    directly.  Markdown repair is different: one tier attempt may make several
    provider requests, so it reports each request separately through this
    lightweight internal callback.
    """

    parse_success: bool
    validation_success: bool
    usage: dict[str, int] | None = None
    retry_count: int = 0
    parse_error: str | None = None
    schema_error: str | None = None
    provider_error: str | None = None
    latency_ms: int | None = None


AdapterAttemptCallback = Callable[[AdapterAttempt], None]


@dataclass(frozen=True)
class StructuredOutputEvent:
    """Observability record for one tier attempt (doc §45)."""

    provider: str
    model: str
    structured_output_mode: str
    parse_success: bool
    validation_success: bool
    retry_count: int = 0
    parse_error: str | None = None
    schema_error: str | None = None
    latency_ms: int | None = None
    tokens_prompt: int | None = None
    tokens_completion: int | None = None
    provider_request_made: bool = True
    provider_error: str | None = None


@dataclass
class StructuredOutputResult:
    """The router's return value: one validated domain object, regardless of
    which tier produced it."""

    value: Any
    mode: StructuredOutputMode
    usage: dict[str, int] | None
    retry_count: int
    events: list[StructuredOutputEvent] = field(default_factory=list)


def extract_token_usage(response: object) -> dict[str, int] | None:
    """Execute extract token usage."""

    usage = getattr(response, "usage_metadata", None)
    if isinstance(usage, dict) and "input_tokens" in usage:
        return {
            "prompt": int(usage.get("input_tokens") or 0),
            "completion": int(usage.get("output_tokens") or 0),
        }

    metadata = getattr(response, "response_metadata", None)
    if isinstance(metadata, dict):
        legacy = metadata.get("token_usage") or metadata.get("usage")
        if isinstance(legacy, dict):
            prompt = legacy.get("prompt_tokens", legacy.get("input_tokens"))
            completion = legacy.get("completion_tokens", legacy.get("output_tokens"))
            if prompt is not None or completion is not None:
                return {"prompt": int(prompt or 0), "completion": int(completion or 0)}
    return None


def candidate_endpoint(candidate: object) -> tuple[str, str, str]:
    """Return (provider, model, base_url) from an LLMClientCandidate-like object."""

    endpoint = getattr(candidate, "endpoint", None)
    provider = getattr(endpoint, "provider", None) or "unknown"
    model = getattr(endpoint, "model", None) or "unknown"
    base_url = getattr(endpoint, "host", None) or ""
    return provider, model, base_url


def parse_json_payload(content: object) -> Any:
    """Parse exactly one JSON object, optionally wrapped in one JSON fence.

    Strict by design — parity with ``_parse_prompted_json`` in
    src/agents/nodes/axiom.py: prose around the object is rejected rather
    than recovered, because lenient extraction has silently accepted malformed
    data in the past.
    """

    if not isinstance(content, str):
        raise StructuredOutputParseError("Model response content must be a text JSON object")

    text = content.strip()
    fenced = _JSON_FENCE_PATTERN.fullmatch(text)
    if fenced:
        text = fenced.group("body").strip()
    elif text.startswith("```") or text.endswith("```"):
        raise StructuredOutputParseError("Model response contains an incomplete or non-JSON Markdown fence")

    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise StructuredOutputParseError(f"Model returned invalid JSON: {exc.msg}") from exc


class StructuredOutputAdapter(ABC):
    """One structured-output tier. Adapters never validate twice: they either
    return a raw payload (router validates) or an already-validated instance
    (native binding / markdown repair loop already did)."""

    mode: ClassVar[StructuredOutputMode]

    @abstractmethod
    async def call(
        self,
        candidate: object,
        prompt: object,
        schema: type,
        inputs: dict,
        *,
        on_attempt: AdapterAttemptCallback | None = None,
        max_repair_retries: int | None = None,
    ) -> AdapterResult:
        """Execute one attempt in this tier. Raises typed errors on failure."""
