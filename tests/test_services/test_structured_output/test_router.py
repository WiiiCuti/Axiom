"""Router: terminal tier progression, capability transitions, observability events.

Correction #1 is pinned here: the router never loops back to an exhausted
tier, and exhausting every tier raises StructuredOutputUnavailableError for
the caller's existing rotation/fallback logic to handle.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from src.services.structured_output.base import (
    StructuredOutputMode,
    StructuredOutputUnavailableError,
)
from src.services.structured_output.capabilities import CapabilityRegistry, CapabilityStatus
from src.services.structured_output.router import StructuredOutputRouter

from .conftest import (
    REPORT_EXPECTED,
    REPORT_MARKDOWN,
    MockCandidate,
    MockPrompt,
    NativeClient,
    RawClient,
    Report,
)

PROMPT = MockPrompt()
REPORT_JSON = json.dumps({"topic": "t", "summary": "s"})
BAD_JSON = "not-json-at-all"
CAPABILITY_ERROR = RuntimeError("response_format type is unavailable now")


class FakeClock:
    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class TieredClient:
    """One client serving all tiers: native raises, raw calls return queued contents."""

    def __init__(self, *, native_error: Exception | None = None, responses: list | None = None) -> None:
        self.native_error = native_error
        self.responses = list(responses or [])
        self.bound_kwargs: dict | None = None
        self.native_calls = 0
        self.raw_calls = 0

    def with_structured_output(self, _schema, include_raw=None, **_kwargs):
        self.native_calls += 1
        client = self

        async def ainvoke(_inputs):
            raise client.native_error or RuntimeError("native call failed")

        return SimpleNamespace(ainvoke=ainvoke)

    def bind(self, **kwargs):
        self.bound_kwargs = dict(kwargs)
        return self

    async def ainvoke(self, _messages):
        self.raw_calls += 1
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return SimpleNamespace(content=item, usage_metadata={"input_tokens": 10, "output_tokens": 5})


def make_router(
    *,
    clock: FakeClock | None = None,
    json_mode_enabled: bool = False,
    markdown_enabled: bool = False,
    canary: frozenset[str] = frozenset({"Report"}),
):
    registry = CapabilityRegistry(ttl_seconds=300, clock=clock or FakeClock())
    router = StructuredOutputRouter(
        registry=registry,
        json_mode_enabled=json_mode_enabled,
        markdown_enabled=markdown_enabled,
        markdown_canary_schemas=canary,
    )
    return router, registry


def mode_of(key) -> StructuredOutputMode:
    return key.mode


@pytest.mark.asyncio
async def test_default_flags_route_native_then_prompted():
    router, registry = make_router()
    candidate = MockCandidate(TieredClient(native_error=CAPABILITY_ERROR, responses=[REPORT_JSON]))

    result = await router.generate(candidate, PROMPT, Report, {})

    assert result.mode is StructuredOutputMode.PROMPTED_JSON
    assert result.value == Report(topic="t", summary="s")
    # The capability rejection marked native unsupported (TTL-scoped).
    native_key = next(k for k in registry.snapshot() if k.mode is StructuredOutputMode.NATIVE_JSON_SCHEMA)
    assert registry.status(native_key) is CapabilityStatus.UNSUPPORTED


@pytest.mark.asyncio
async def test_native_parse_error_falls_to_prompted():
    router, registry = make_router()
    client = NativeClient(envelope={"parsed": None, "parsing_error": ValueError("bad"), "raw": None})
    # native fails → prompted on the same candidate's raw client
    candidate = MockCandidate(_NativeThenRawClient(client, [REPORT_JSON]))

    result = await router.generate(candidate, PROMPT, Report, {})

    assert result.mode is StructuredOutputMode.PROMPTED_JSON


@pytest.mark.asyncio
async def test_native_mapping_is_validated_before_returning():
    router, _ = make_router()
    invalid = {"summary": "missing required topic"}
    candidate = MockCandidate(
        _NativeThenRawClient(
            NativeClient(envelope={"parsed": invalid, "parsing_error": None, "raw": None}),
            [REPORT_JSON],
        )
    )

    result = await router.generate(candidate, PROMPT, Report, {})

    assert result.mode is StructuredOutputMode.PROMPTED_JSON
    assert result.value == Report(topic="t", summary="s")
    assert result.events[0].structured_output_mode == "native_json_schema"
    assert result.events[0].schema_error


class _NativeThenRawClient:
    """with_structured_output delegates to the native mock; ainvoke serves raw tiers."""

    def __init__(self, native: NativeClient, responses: list) -> None:
        self._native = native
        self._raw = RawClient(responses)

    def with_structured_output(self, *args, **kwargs):
        return self._native.with_structured_output(*args, **kwargs)

    def bind(self, **kwargs):
        return self._raw.bind(**kwargs)

    async def ainvoke(self, messages):
        return await self._raw.ainvoke(messages)


@pytest.mark.asyncio
async def test_prompted_failure_never_loops_back():
    """Prompted JSON failed → unavailable (not another prompted attempt, not markdown)."""

    router, _ = make_router()
    client = TieredClient(native_error=CAPABILITY_ERROR, responses=[BAD_JSON])
    candidate = MockCandidate(client)

    with pytest.raises(StructuredOutputUnavailableError, match="All structured-output tiers exhausted"):
        await router.generate(candidate, PROMPT, Report, {})

    assert client.raw_calls == 1, "prompted JSON must be attempted exactly once"


@pytest.mark.asyncio
async def test_full_terminal_progression_native_jsonmode_prompted_markdown():
    router, _ = make_router(json_mode_enabled=True, markdown_enabled=True)
    client = TieredClient(
        native_error=CAPABILITY_ERROR,
        responses=[BAD_JSON, BAD_JSON, REPORT_MARKDOWN],
    )
    candidate = MockCandidate(client)

    result = await router.generate(candidate, PROMPT, Report, {})

    assert result.mode is StructuredOutputMode.MARKDOWN
    assert result.value == REPORT_EXPECTED
    assert [event.structured_output_mode for event in result.events] == [
        "native_json_schema",
        "json_mode",
        "prompted_json",
        "markdown_structured_output",
    ]
    assert client.native_calls == 1
    assert client.raw_calls == 3  # json_mode + prompted + markdown
    assert client.bound_kwargs == {"response_format": {"type": "json_object"}}


@pytest.mark.asyncio
async def test_markdown_disabled_ends_in_unavailable():
    router, _ = make_router(json_mode_enabled=True, markdown_enabled=False)
    client = TieredClient(native_error=CAPABILITY_ERROR, responses=[BAD_JSON, BAD_JSON])
    candidate = MockCandidate(client)

    with pytest.raises(StructuredOutputUnavailableError):
        await router.generate(candidate, PROMPT, Report, {})


@pytest.mark.asyncio
async def test_markdown_canary_gate_blocks_uncleared_schemas():
    router, _ = make_router(markdown_enabled=True, canary=frozenset({"AssertionVerification"}))
    client = TieredClient(native_error=CAPABILITY_ERROR, responses=[BAD_JSON])
    candidate = MockCandidate(client)

    with pytest.raises(StructuredOutputUnavailableError):
        await router.generate(candidate, PROMPT, Report, {})

    assert client.raw_calls == 1, "markdown must not be attempted for a non-canary schema"


@pytest.mark.asyncio
async def test_markdown_incompatible_schema_fails_closed():
    from src.models.schemas.scientific_graph import ScientificExtractionDraft

    router, _ = make_router(markdown_enabled=True, canary=frozenset({"ScientificExtractionDraft"}))
    client = TieredClient(native_error=CAPABILITY_ERROR, responses=[BAD_JSON])
    candidate = MockCandidate(client)

    with pytest.raises(StructuredOutputUnavailableError):
        await router.generate(candidate, PROMPT, ScientificExtractionDraft, {})

    # The incompatibility is recorded as an event reason, not capability state.
    assert client.raw_calls == 1


@pytest.mark.asyncio
async def test_exhausted_modes_are_never_retried():
    router, _ = make_router()
    client = TieredClient(responses=[REPORT_JSON])
    candidate = MockCandidate(client)

    result = await router.generate(
        candidate,
        PROMPT,
        Report,
        {},
        exhausted_modes=frozenset({StructuredOutputMode.NATIVE_JSON_SCHEMA}),
    )

    assert result.mode is StructuredOutputMode.PROMPTED_JSON
    assert client.native_calls == 0


@pytest.mark.asyncio
async def test_transient_provider_error_propagates_without_capability_state():
    router, registry = make_router()
    client = TieredClient(native_error=RuntimeError("Error code: 429 - rate limit"))
    candidate = MockCandidate(client)

    with pytest.raises(RuntimeError, match="429"):
        await router.generate(candidate, PROMPT, Report, {})

    assert registry.snapshot() == {}, "a transient provider failure must not write capability state"


@pytest.mark.asyncio
async def test_unsupported_tier_skipped_until_ttl_then_reprobed():
    clock = FakeClock()
    router, registry = make_router(clock=clock)
    client = TieredClient(native_error=CAPABILITY_ERROR, responses=[REPORT_JSON] * 3)
    candidate = MockCandidate(client)

    await router.generate(candidate, PROMPT, Report, {})  # native rejected → prompted
    assert client.native_calls == 1

    await router.generate(candidate, PROMPT, Report, {})  # within TTL: native skipped
    assert client.native_calls == 1

    clock.advance(301)  # TTL lapses → UNKNOWN → re-probe
    await router.generate(candidate, PROMPT, Report, {})
    assert client.native_calls == 2


@pytest.mark.asyncio
async def test_static_native_unsupported_skips_native():
    router, _ = make_router()
    client = TieredClient(responses=[REPORT_JSON])
    candidate = MockCandidate(client, native_schema_supported=False)

    result = await router.generate(candidate, PROMPT, Report, {})

    assert result.mode is StructuredOutputMode.PROMPTED_JSON
    assert client.native_calls == 0


@pytest.mark.asyncio
async def test_repeated_parse_failures_do_not_poison_endpoint_capability():
    router, registry = make_router()
    client = TieredClient(responses=[BAD_JSON] * 4)
    candidate = MockCandidate(client, native_schema_supported=False)

    for _ in range(4):
        with pytest.raises(StructuredOutputUnavailableError):
            await router.generate(candidate, PROMPT, Report, {})
    assert client.raw_calls == 4
    assert all(state.status is not CapabilityStatus.UNSUPPORTED for state in registry.snapshot().values())


@pytest.mark.asyncio
async def test_no_eligible_modes_raises_unavailable():
    router, _ = make_router()
    candidate = MockCandidate(TieredClient())

    with pytest.raises(StructuredOutputUnavailableError, match="No structured-output tier available"):
        await router.generate(
            candidate,
            PROMPT,
            Report,
            {},
            exhausted_modes=frozenset(StructuredOutputMode),
        )


@pytest.mark.asyncio
async def test_identical_domain_object_across_all_modes():
    other_modes = lambda mode: frozenset(set(StructuredOutputMode) - {mode})  # noqa: E731

    # native
    router, _ = make_router()
    native_client = NativeClient(parsed=REPORT_EXPECTED)
    result = await router.generate(
        MockCandidate(native_client),
        PROMPT,
        Report,
        {},
        exhausted_modes=other_modes(StructuredOutputMode.NATIVE_JSON_SCHEMA),
    )
    assert result.value == REPORT_EXPECTED and result.mode is StructuredOutputMode.NATIVE_JSON_SCHEMA

    # json mode
    router, _ = make_router(json_mode_enabled=True)
    result = await router.generate(
        MockCandidate(
            RawClient(
                [
                    json.dumps(
                        {
                            "topic": "RAG grounding",
                            "summary": "A short summary.",
                            "findings": [
                                {
                                    "text": "Finding one\nspans two lines",
                                    "confidence": 0.87,
                                    "is_primary": True,
                                    "status": "supported",
                                    "tags": ["rag", "grounding"],
                                    "attributes": {"metric_value": 0.87, "unit": None},
                                }
                            ],
                            "reviewers": ["alice", "bob"],
                        }
                    )
                ]
            )
        ),
        PROMPT,
        Report,
        {},
        exhausted_modes=other_modes(StructuredOutputMode.JSON_MODE),
    )
    assert result.value == REPORT_EXPECTED and result.mode is StructuredOutputMode.JSON_MODE

    # prompted json
    router, _ = make_router()
    result = await router.generate(
        MockCandidate(
            RawClient(
                [
                    json.dumps(
                        {
                            "topic": "RAG grounding",
                            "summary": "A short summary.",
                            "findings": [
                                {
                                    "text": "Finding one\nspans two lines",
                                    "confidence": 0.87,
                                    "is_primary": True,
                                    "status": "supported",
                                    "tags": ["rag", "grounding"],
                                    "attributes": {"metric_value": 0.87, "unit": None},
                                }
                            ],
                            "reviewers": ["alice", "bob"],
                        }
                    )
                ]
            )
        ),
        PROMPT,
        Report,
        {},
        exhausted_modes=other_modes(StructuredOutputMode.PROMPTED_JSON),
    )
    assert result.value == REPORT_EXPECTED and result.mode is StructuredOutputMode.PROMPTED_JSON

    # markdown
    router, _ = make_router(markdown_enabled=True)
    result = await router.generate(
        MockCandidate(RawClient([REPORT_MARKDOWN])),
        PROMPT,
        Report,
        {},
        exhausted_modes=other_modes(StructuredOutputMode.MARKDOWN),
    )
    assert result.value == REPORT_EXPECTED and result.mode is StructuredOutputMode.MARKDOWN


@pytest.mark.asyncio
async def test_success_event_carries_required_observability_fields():
    router, _ = make_router()
    events = []
    candidate = MockCandidate(RawClient([REPORT_JSON]))

    result = await router.generate(
        candidate,
        PROMPT,
        Report,
        {},
        exhausted_modes=frozenset({StructuredOutputMode.NATIVE_JSON_SCHEMA}),
        on_event=events.append,
    )

    assert len(events) == 1
    event = events[0]
    assert event.provider == "openai"
    assert event.model == "gpt-test"
    assert event.structured_output_mode == "prompted_json"
    assert event.parse_success is True
    assert event.validation_success is True
    assert event.retry_count == 0
    assert event.parse_error is None and event.schema_error is None
    assert event.latency_ms is not None
    assert event.tokens_prompt == 10 and event.tokens_completion == 5
    assert result.events == events


@pytest.mark.asyncio
async def test_failure_events_distinguish_parse_and_schema_errors():
    router, _ = make_router()
    events = []
    candidate = MockCandidate(TieredClient(native_error=CAPABILITY_ERROR, responses=[json.dumps({"topic": "t"})]))

    with pytest.raises(StructuredOutputUnavailableError):
        await router.generate(candidate, PROMPT, Report, {}, on_event=events.append)

    modes = [event.structured_output_mode for event in events]
    assert modes == ["native_json_schema", "prompted_json"]
    assert events[0].parse_error and "response_format" in events[0].parse_error
    assert events[0].parse_success is False and events[0].validation_success is False
    assert events[1].schema_error and "does not match the required schema" in events[1].schema_error


@pytest.mark.asyncio
async def test_markdown_repair_count_surfaces_in_result_and_event():
    router, _ = make_router(markdown_enabled=True)
    bad = REPORT_MARKDOWN.replace("#### confidence\n0.87", "#### confidense\n0.87")
    candidate = MockCandidate(RawClient([bad, REPORT_MARKDOWN]))
    events = []

    result = await router.generate(
        candidate,
        PROMPT,
        Report,
        {},
        exhausted_modes=frozenset({StructuredOutputMode.NATIVE_JSON_SCHEMA, StructuredOutputMode.PROMPTED_JSON}),
        on_event=events.append,
    )

    assert result.retry_count == 1
    assert len(events) == 2
    assert events[0].retry_count == 0
    assert events[0].parse_success is False
    assert events[0].tokens_prompt == 10 and events[0].tokens_completion == 5
    assert events[-1].retry_count == 1
    assert events[-1].parse_success is True
    assert events[-1].tokens_prompt == 10 and events[-1].tokens_completion == 5


@pytest.mark.asyncio
async def test_markdown_provider_error_after_failed_response_flushes_both_attempts():
    router, _ = make_router(markdown_enabled=True)
    bad = REPORT_MARKDOWN.replace("#### confidence\n0.87", "#### confidense\n0.87")
    candidate = MockCandidate(RawClient([bad, RuntimeError("Error code: 429 - rate limit")]))
    events = []

    with pytest.raises(RuntimeError, match="429"):
        await router.generate(
            candidate,
            PROMPT,
            Report,
            {},
            exhausted_modes=frozenset({StructuredOutputMode.NATIVE_JSON_SCHEMA, StructuredOutputMode.PROMPTED_JSON}),
            on_event=events.append,
        )

    assert len(events) == 2
    assert events[0].parse_error and events[0].tokens_prompt == 10
    assert events[1].provider_error == "Error code: 429 - rate limit"
    assert events[1].retry_count == 1


@pytest.mark.asyncio
async def test_event_callback_failure_never_breaks_the_call():
    router, _ = make_router()
    candidate = MockCandidate(RawClient([REPORT_JSON]))

    def broken_callback(_event):
        raise RuntimeError("observability backend down")

    result = await router.generate(
        candidate,
        PROMPT,
        Report,
        {},
        exhausted_modes=frozenset({StructuredOutputMode.NATIVE_JSON_SCHEMA}),
        on_event=broken_callback,
    )
    assert result.value == Report(topic="t", summary="s")
