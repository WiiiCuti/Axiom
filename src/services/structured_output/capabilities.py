"""TTL-based structured-output capability state.

A capability key distinguishes (provider, base_url, model, mode) so that a
downgrade of one gateway/model pair never contaminates another endpoint that
happens to share a provider name or a model name.

State machine (per key):

    UNKNOWN ──successful call──► SUPPORTED
       │                            │
       └── explicit provider ───────┴──► UNSUPPORTED ──TTL expiry──► UNKNOWN
           capability rejection

Parse and schema-validation failures never change capability state: they are
response quality for one request/schema, not evidence that the endpoint lacks
the API feature.  Only explicit provider rejection marks a mode unsupported.

Transient provider failures (429/5xx/connection/timeout) NEVER write state:
they are availability events, not capability evidence, and making one
permanent would strand a model on a worse tier for the process lifetime.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import Enum

from src.services.structured_output.base import StructuredOutputMode, candidate_endpoint

DEFAULT_TTL_SECONDS = 900.0

# Canonical home of the response_format rejection markers. Ported verbatim
# from _SCHEMA_CAPABILITY_ERROR_MARKERS in src/agents/nodes/axiom.py —
SCHEMA_CAPABILITY_ERROR_MARKERS = (
    "response_format type is unavailable",
    "response_format is unavailable",
    "response_format is not supported",
    "response_format unsupported",
    "json_schema is not supported",
    "structured output is not supported",
    "structured outputs are not supported",
)


def is_schema_capability_error(error: Exception) -> bool:
    """Return True when a provider explicitly rejects native ``response_format``."""

    message = str(error).lower()
    return any(marker in message for marker in SCHEMA_CAPABILITY_ERROR_MARKERS)


class CapabilityStatus(str, Enum):
    UNKNOWN = "unknown"
    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"


@dataclass(frozen=True)
class CapabilityKey:
    provider: str
    base_url: str
    model: str
    mode: StructuredOutputMode


def capability_key(candidate: object, mode: StructuredOutputMode) -> CapabilityKey:
    provider, model, base_url = candidate_endpoint(candidate)
    return CapabilityKey(provider=provider, base_url=base_url, model=model, mode=mode)


@dataclass
class CapabilityState:
    status: CapabilityStatus = CapabilityStatus.UNKNOWN
    last_change_at: float | None = None
    ttl_expiry: float | None = None


class CapabilityRegistry:
    """Process-wide, TTL-scoped capability state per (provider, base_url, model, mode).

    ``UNSUPPORTED`` always carries an expiry: a downgrade is a hint that saves
    a doomed network call, never a verdict. When the TTL lapses the key
    returns to ``UNKNOWN`` and the next call re-probes the tier.
    """

    def __init__(
        self,
        *,
        ttl_seconds: float = DEFAULT_TTL_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        self._ttl_seconds = ttl_seconds
        self._clock = clock
        self._lock = threading.Lock()
        self._states: dict[CapabilityKey, CapabilityState] = {}

    @property
    def ttl_seconds(self) -> float:
        return self._ttl_seconds

    def status(self, key: CapabilityKey) -> CapabilityStatus:
        with self._lock:
            state = self._states.get(key)
            if state is None:
                return CapabilityStatus.UNKNOWN
            if self._expired(state):
                # Lazy expiry: back to UNKNOWN so the next call re-probes
                # instead of trusting a stale downgrade.
                state.status = CapabilityStatus.UNKNOWN
                state.ttl_expiry = None
                state.last_change_at = self._clock()
            return state.status

    def is_available(self, key: CapabilityKey) -> bool:
        """UNKNOWN and SUPPORTED are both eligible; only a live UNSUPPORTED skips a tier."""

        return self.status(key) is not CapabilityStatus.UNSUPPORTED

    def mark_supported(self, key: CapabilityKey) -> None:
        with self._lock:
            self._states[key] = CapabilityState(
                status=CapabilityStatus.SUPPORTED,
                last_change_at=self._clock(),
            )

    def mark_unsupported(self, key: CapabilityKey) -> None:
        """Explicit provider rejection: skip the tier until the TTL lapses."""

        with self._lock:
            self._states[key] = CapabilityState(
                status=CapabilityStatus.UNSUPPORTED,
                last_change_at=self._clock(),
                ttl_expiry=self._clock() + self._ttl_seconds,
            )

    def record_success(self, key: CapabilityKey) -> None:
        with self._lock:
            self._states[key] = CapabilityState(
                status=CapabilityStatus.SUPPORTED,
                last_change_at=self._clock(),
            )

    def snapshot(self) -> dict[CapabilityKey, CapabilityState]:
        """Point-in-time copy for tests and diagnostics."""

        with self._lock:
            return {key: replace(state) for key, state in self._states.items()}

    def _expired(self, state: CapabilityState) -> bool:
        return (
            state.status is CapabilityStatus.UNSUPPORTED
            and state.ttl_expiry is not None
            and self._clock() >= state.ttl_expiry
        )


_registry: CapabilityRegistry | None = None


def get_capability_registry() -> CapabilityRegistry:
    """Process-wide registry built from settings on first use."""

    global _registry
    if _registry is None:
        from src.config import get_settings

        settings = get_settings()
        _registry = CapabilityRegistry(ttl_seconds=settings.structured_output_capability_ttl_seconds)
    return _registry
