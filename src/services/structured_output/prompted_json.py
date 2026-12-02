"""Axiom prompted json module."""

from __future__ import annotations

import json

from langchain_core.messages import SystemMessage

from src.services.structured_output.base import (
    AdapterAttemptCallback,
    AdapterResult,
    StructuredOutputAdapter,
    StructuredOutputMode,
    extract_token_usage,
    parse_json_payload,
)

INSTRUCTION_TEMPLATE = (
    "Return exactly one valid JSON object and no Markdown, code fence, or surrounding text. "
    "The response must validate against this JSON Schema exactly: "
    "{schema_json}"
)


def prompted_json_messages(prompt: object, schema: type, inputs: dict) -> list:
    """Build the messages for a prompted-JSON call (schema rides in the system message)."""

    schema_json = json.dumps(schema.model_json_schema(), ensure_ascii=False)
    instruction = INSTRUCTION_TEMPLATE.format(schema_json=schema_json)
    return [SystemMessage(content=instruction), *prompt.format_messages(**inputs)]


class PromptedJsonAdapter(StructuredOutputAdapter):
    mode = StructuredOutputMode.PROMPTED_JSON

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
        messages = prompted_json_messages(prompt, schema, inputs)
        raw_client = getattr(candidate, "client", candidate)
        response = await raw_client.ainvoke(messages)
        raw_content = getattr(response, "content", response)
        payload = parse_json_payload(raw_content)
        return AdapterResult(payload=payload, usage=extract_token_usage(response))
