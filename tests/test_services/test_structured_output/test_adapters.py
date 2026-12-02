"""Adapter unit tests: native envelope handling, JSON-mode binding, prompted JSON, markdown repair."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.services.structured_output.base import (
    EndpointModeUnsupportedError,
    MarkdownSchemaIncompatibleError,
    StructuredOutputParseError,
)
from src.services.structured_output.json_mode import JsonModeAdapter
from src.services.structured_output.markdown_adapter import MarkdownStructuredAdapter
from src.services.structured_output.native_json_schema import NativeJsonSchemaAdapter
from src.services.structured_output.prompted_json import PromptedJsonAdapter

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


@pytest.mark.asyncio
async def test_native_adapter_reads_usage_from_raw_envelope():
    parsed = Report(topic="t", summary="s")
    client = NativeClient(
        envelope={
            "parsed": parsed,
            "parsing_error": None,
            "raw": SimpleNamespace(usage_metadata={"input_tokens": 7, "output_tokens": 3}),
        }
    )
    result = await NativeJsonSchemaAdapter().call(MockCandidate(client), PROMPT, Report, {})

    assert result.payload is parsed
    assert result.usage == {"prompt": 7, "completion": 3}
    assert client.include_raw_requested == [True]


@pytest.mark.asyncio
async def test_native_adapter_falls_back_when_include_raw_is_rejected():
    parsed = Report(topic="t", summary="s")
    client = NativeClient(parsed=parsed, reject_include_raw=True)
    result = await NativeJsonSchemaAdapter().call(MockCandidate(client), PROMPT, Report, {})

    assert result.payload is parsed
    assert result.usage is None
    assert client.structured_calls == 2


@pytest.mark.asyncio
async def test_native_adapter_raises_on_parsing_error():
    client = NativeClient(envelope={"parsed": None, "parsing_error": ValueError("bad json"), "raw": None})
    with pytest.raises(StructuredOutputParseError, match="bad json"):
        await NativeJsonSchemaAdapter().call(MockCandidate(client), PROMPT, Report, {})


@pytest.mark.asyncio
async def test_native_adapter_raises_when_parsed_is_missing():
    client = NativeClient(envelope={"parsed": None, "parsing_error": None, "raw": None})
    with pytest.raises(StructuredOutputParseError, match="no parsed object"):
        await NativeJsonSchemaAdapter().call(MockCandidate(client), PROMPT, Report, {})


@pytest.mark.asyncio
async def test_native_adapter_accepts_non_dict_envelope():
    parsed = Report(topic="t", summary="s")
    client = NativeClient(parsed=parsed)  # integration ignored include_raw
    result = await NativeJsonSchemaAdapter().call(MockCandidate(client), PROMPT, Report, {})
    assert result.payload is parsed


@pytest.mark.asyncio
async def test_prompted_json_adapter_builds_messages_and_parses():
    client = RawClient(['```json\n{"topic": "t", "summary": "s"}\n```'])
    result = await PromptedJsonAdapter().call(MockCandidate(client), PROMPT, Report, {"x": 1})

    assert result.payload == {"topic": "t", "summary": "s"}
    assert result.usage == {"prompt": 10, "completion": 5}
    messages = client.calls[0]
    assert messages[0].type == "system"
    assert "Return exactly one valid JSON object" in messages[0].content
    assert '"properties"' in messages[0].content  # the schema rides in the system message
    assert messages[1].content == "task {'x': 1}"


@pytest.mark.asyncio
async def test_prompted_json_adapter_rejects_prose_around_json():
    client = RawClient(['Sure! {"topic": "t", "summary": "s"}'])
    with pytest.raises(StructuredOutputParseError, match="invalid JSON"):
        await PromptedJsonAdapter().call(MockCandidate(client), PROMPT, Report, {})


@pytest.mark.asyncio
async def test_json_mode_adapter_binds_response_format_for_openai_compatible():
    client = RawClient(['{"topic": "t", "summary": "s"}'])
    candidate = MockCandidate(client, provider="openai", host="https://api.openai.test/v1")

    result = await JsonModeAdapter().call(candidate, PROMPT, Report, {})

    assert client.bound_kwargs == {"response_format": {"type": "json_object"}}
    assert result.payload == {"topic": "t", "summary": "s"}


@pytest.mark.asyncio
async def test_json_mode_adapter_binds_response_mime_type_for_google():
    client = RawClient(['{"topic": "t", "summary": "s"}'])
    candidate = MockCandidate(client, provider="google", host="")

    await JsonModeAdapter().call(candidate, PROMPT, Report, {})

    assert client.bound_kwargs == {"response_mime_type": "application/json"}


@pytest.mark.asyncio
async def test_json_mode_adapter_raises_endpoint_unsupported_when_bind_fails():
    client = RawClient([])
    client.bind_error = TypeError("bind() got an unexpected keyword argument 'response_format'")
    candidate = MockCandidate(client)

    with pytest.raises(EndpointModeUnsupportedError, match="JSON mode binding"):
        await JsonModeAdapter().call(candidate, PROMPT, Report, {})


@pytest.mark.asyncio
async def test_markdown_adapter_returns_validated_object_without_repairs():
    client = RawClient([REPORT_MARKDOWN])
    result = await MarkdownStructuredAdapter().call(MockCandidate(client), PROMPT, Report, {})

    assert result.payload == REPORT_EXPECTED
    assert result.repair_count == 0
    assert len(client.calls) == 1
    system = client.calls[0][0]
    assert "Markdown Structured Output" in system.content
    assert "# Report" in system.content  # the template rides in the system message


@pytest.mark.asyncio
async def test_markdown_adapter_repairs_with_categorized_errors():
    bad = REPORT_MARKDOWN.replace("#### confidence\n0.87", "#### confidense\n0.87")
    client = RawClient([bad, REPORT_MARKDOWN])
    result = await MarkdownStructuredAdapter().call(MockCandidate(client), PROMPT, Report, {})

    assert result.payload == REPORT_EXPECTED
    assert result.repair_count == 1
    assert len(client.calls) == 2
    repair_messages = client.calls[1]
    # previous response + repair prompt were appended to the original messages
    assert any(getattr(message, "type", "") == "ai" for message in repair_messages)
    repair_prompt = repair_messages[-1]
    assert "does not satisfy the required Markdown schema" in repair_prompt.content
    assert "Unknown heading 'confidense'" in repair_prompt.content


@pytest.mark.asyncio
async def test_markdown_adapter_repair_loop_is_bounded():
    bad = REPORT_MARKDOWN.replace("#### confidence\n0.87", "#### confidense\n0.87")
    adapter = MarkdownStructuredAdapter(max_repair_retries=2)
    client = RawClient([bad, bad, bad, bad])

    with pytest.raises(StructuredOutputParseError, match="Unknown heading"):
        await adapter.call(MockCandidate(client), PROMPT, Report, {})

    assert len(client.calls) == 3  # initial attempt + at most 2 repairs


@pytest.mark.asyncio
async def test_markdown_adapter_fails_closed_on_incompatible_schema():
    from src.models.schemas.scientific_graph import ScientificExtractionDraft

    client = RawClient([])
    with pytest.raises(MarkdownSchemaIncompatibleError):
        await MarkdownStructuredAdapter().call(MockCandidate(client), PROMPT, ScientificExtractionDraft, {})
    assert client.calls == []  # no network call for a schema-level rejection
