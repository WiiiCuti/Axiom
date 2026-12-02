"""CapabilityRegistry: TTL expiration, re-probing, isolation, transient neutrality."""

from __future__ import annotations

import pytest

from src.services.structured_output.base import StructuredOutputMode
from src.services.structured_output.capabilities import (
    CapabilityKey,
    CapabilityRegistry,
    CapabilityStatus,
    is_schema_capability_error,
)

MODE = StructuredOutputMode.NATIVE_JSON_SCHEMA


class FakeClock:
    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _key(provider="openai", model="m1", base_url="https://a.test", mode=MODE) -> CapabilityKey:
    return CapabilityKey(provider=provider, base_url=base_url, model=model, mode=mode)


def test_unsupported_expires_to_unknown_and_reprobes():
    clock = FakeClock()
    registry = CapabilityRegistry(ttl_seconds=300, clock=clock)
    key = _key()

    registry.mark_unsupported(key)
    assert registry.status(key) is CapabilityStatus.UNSUPPORTED
    assert not registry.is_available(key)

    clock.advance(299)
    assert registry.status(key) is CapabilityStatus.UNSUPPORTED

    clock.advance(1)  # exactly at TTL expiry
    assert registry.status(key) is CapabilityStatus.UNKNOWN
    assert registry.is_available(key)


def test_successful_reprobe_restores_supported():
    clock = FakeClock()
    registry = CapabilityRegistry(ttl_seconds=60, clock=clock)
    key = _key()

    registry.mark_unsupported(key)
    clock.advance(61)
    registry.record_success(key)
    assert registry.status(key) is CapabilityStatus.SUPPORTED
    assert registry.is_available(key)


def test_capability_isolation_between_keys():
    clock = FakeClock()
    registry = CapabilityRegistry(ttl_seconds=60, clock=clock)

    downgraded = _key(provider="opencode", model="m-free", base_url="https://opencode.test")
    same_model_other_host = _key(provider="opencode", model="m-free", base_url="https://other.test")
    same_host_other_model = _key(provider="opencode", model="m-pro", base_url="https://opencode.test")
    same_names_other_provider = _key(provider="openrouter", model="m-free", base_url="https://opencode.test")
    other_mode = _key(mode=StructuredOutputMode.PROMPTED_JSON)

    registry.mark_unsupported(downgraded)
    for healthy in (same_model_other_host, same_host_other_model, same_names_other_provider, other_mode):
        assert registry.is_available(healthy), f"{healthy} must not inherit the downgrade"


def test_ttl_must_be_positive():
    with pytest.raises(ValueError):
        CapabilityRegistry(ttl_seconds=0)


def test_schema_capability_error_markers():
    assert is_schema_capability_error(RuntimeError("response_format type is unavailable now"))
    assert is_schema_capability_error(RuntimeError("structured outputs are not supported here"))
    # Transient/provider failures are NOT capability evidence.
    assert not is_schema_capability_error(RuntimeError("Error code: 429 - rate limit"))
    assert not is_schema_capability_error(RuntimeError("status code 500"))
    assert not is_schema_capability_error(RuntimeError("connection error"))
