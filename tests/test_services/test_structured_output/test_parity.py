"""Axiom test parity module."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from src.agents.nodes.axiom import _parse_prompted_json, _StructuredLLMInvoker, _usage_from
from src.services.structured_output.base import extract_token_usage, parse_json_payload
from src.services.structured_output.native_json_schema import NativeJsonSchemaAdapter
from src.services.structured_output.prompted_json import prompted_json_messages
from src.services.structured_output.validator import SchemaValidator

from .conftest import MockCandidate, MockPrompt, NativeClient, Report


class ParitySchema(BaseModel):
    value: str


PROMPT = MockPrompt()
CONTENTS = [
    '```json\n{"value":"valid"}\n```',
    '{"value":"valid"}',
    'Here is the result: {"value":"invalid"}',
    '```json\n{"value":"unterminated"',
    '{"value":"invalid","unexpected":true}',
    "not json at all",
]


@pytest.mark.parametrize("content", CONTENTS)
def test_parse_and_validate_parity(content):
    """New parse+validate chain must match _parse_prompted_json for outcome and message."""

    old_outcome = old_error = None
    try:
        old_outcome = _parse_prompted_json(content, ParitySchema)
    except Exception as exc:
        old_error = str(exc)

    new_outcome = new_error = None
    try:
        payload = parse_json_payload(content)
        new_outcome = SchemaValidator().validate_payload(payload, ParitySchema)
    except Exception as exc:
        new_error = str(exc)

    assert (old_outcome == new_outcome) if old_outcome is not None else (new_outcome is None)
    assert old_error == new_error


def test_non_string_content_parity():
    old_error = new_error = None
    try:
        _parse_prompted_json(None, ParitySchema)
    except Exception as exc:
        old_error = str(exc)
    try:
        parse_json_payload(None)
    except Exception as exc:
        new_error = str(exc)
    assert old_error == new_error
    assert "must be a text JSON object" in new_error


def test_prompted_json_messages_parity():
    invoker = _StructuredLLMInvoker(PROMPT, ParitySchema, "parity-test")

    old_messages = invoker._prompted_json_messages({"input": 1})
    new_messages = prompted_json_messages(PROMPT, ParitySchema, {"input": 1})

    assert len(old_messages) == len(new_messages)
    assert old_messages[0].content == new_messages[0].content
    assert old_messages[0].type == new_messages[0].type == "system"
    assert [m.content for m in old_messages[1:]] == [m.content for m in new_messages[1:]]


@pytest.mark.parametrize(
    "response",
    [
        SimpleNamespace(usage_metadata={"input_tokens": 5, "output_tokens": 2}),
        SimpleNamespace(response_metadata={"token_usage": {"prompt_tokens": 3, "completion_tokens": 4}}),
        SimpleNamespace(response_metadata={"usage": {"input_tokens": 1, "output_tokens": 2}}),
        SimpleNamespace(),
        SimpleNamespace(response_metadata={"usage": "not-a-dict"}),
    ],
)
def test_usage_extraction_parity(response):
    assert _usage_from(response) == extract_token_usage(response)


@pytest.mark.asyncio
async def test_native_adapter_envelope_parity():
    parsed = Report(topic="t", summary="s")
    raw = SimpleNamespace(usage_metadata={"input_tokens": 9, "output_tokens": 4})
    client = NativeClient(envelope={"parsed": parsed, "parsing_error": None, "raw": raw})
    candidate = MockCandidate(client)

    invoker = _StructuredLLMInvoker(PROMPT, Report, "parity-test")
    old_parsed, old_usage = await invoker._structured_call(candidate, {})
    new_result = await NativeJsonSchemaAdapter().call(candidate, PROMPT, Report, {})

    assert old_parsed is new_result.payload is parsed
    assert old_usage == new_result.usage == {"prompt": 9, "completion": 4}


@pytest.mark.asyncio
async def test_native_adapter_include_raw_fallback_parity():
    parsed = Report(topic="t", summary="s")
    client = NativeClient(parsed=parsed, reject_include_raw=True)
    candidate = MockCandidate(client)

    invoker = _StructuredLLMInvoker(PROMPT, Report, "parity-test")
    old_parsed, old_usage = await invoker._structured_call(candidate, {})
    new_result = await NativeJsonSchemaAdapter().call(candidate, PROMPT, Report, {})

    assert old_parsed is new_result.payload is parsed
    assert old_usage is new_result.usage is None
