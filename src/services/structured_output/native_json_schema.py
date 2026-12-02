"""Axiom native json schema module."""

from __future__ import annotations

from src.services.structured_output.base import (
    AdapterAttemptCallback,
    AdapterResult,
    StructuredOutputAdapter,
    StructuredOutputMode,
    StructuredOutputParseError,
    extract_token_usage,
)


class NativeJsonSchemaAdapter(StructuredOutputAdapter):
    mode = StructuredOutputMode.NATIVE_JSON_SCHEMA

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
        try:
            structured_llm = candidate.with_structured_output(schema, include_raw=True, strict=True)
        except TypeError:
            # Some legacy call sites require strict schema enforcement even on
            # integrations that reject ``include_raw``.  Preserve that
            # contract when supported, then make the fully generic fallback.
            try:
                structured_llm = candidate.with_structured_output(schema, strict=True)
            except TypeError:
                structured_llm = candidate.with_structured_output(schema)
            parsed = await (prompt | structured_llm).ainvoke(inputs)
            return AdapterResult(payload=parsed, usage=None)

        # Keep the TypeError fallback above limited to client construction.
        # A TypeError thrown by the HTTP invocation is a real failed request;
        # the key scheduler must release it and rotate rather than resend this
        # logical call through the same API key.
        envelope = await (prompt | structured_llm).ainvoke(inputs)

        if not isinstance(envelope, dict):
            # An integration that ignored include_raw and returned the parsed
            # object anyway. Honour the result; usage stays unknown.
            return AdapterResult(payload=envelope, usage=None)

        # Preserve the invoker's contract: a parse failure raises rather than
        # returning a null result the caller would treat as valid output.
        if envelope.get("parsing_error"):
            raise StructuredOutputParseError(str(envelope["parsing_error"]))

        parsed = envelope.get("parsed")
        if parsed is None:
            raise StructuredOutputParseError("Native structured output returned no parsed object")
        return AdapterResult(payload=parsed, usage=extract_token_usage(envelope.get("raw")))
