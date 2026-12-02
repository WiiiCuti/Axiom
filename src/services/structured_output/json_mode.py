"""Axiom json mode module."""

from __future__ import annotations

from src.services.structured_output.base import (
    AdapterAttemptCallback,
    AdapterResult,
    EndpointModeUnsupportedError,
    StructuredOutputAdapter,
    StructuredOutputMode,
    candidate_endpoint,
    extract_token_usage,
    parse_json_payload,
)
from src.services.structured_output.prompted_json import prompted_json_messages


class JsonModeAdapter(StructuredOutputAdapter):
    mode = StructuredOutputMode.JSON_MODE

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
        provider, _, _ = candidate_endpoint(candidate)
        client = getattr(candidate, "client", candidate)
        bound = self._bind_json_mode(client, provider)
        # JSON Mode constrains the format only — the schema must still be in
        # the prompt, and the response is still strictly parsed and validated.
        messages = prompted_json_messages(prompt, schema, inputs)
        response = await bound.ainvoke(messages)
        raw_content = getattr(response, "content", response)
        payload = parse_json_payload(raw_content)
        return AdapterResult(payload=payload, usage=extract_token_usage(response))

    @staticmethod
    def _bind_json_mode(client: object, provider: str) -> object:
        try:
            if provider == "google":
                return client.bind(response_mime_type="application/json")
            return client.bind(response_format={"type": "json_object"})
        except (TypeError, AttributeError) as exc:
            raise EndpointModeUnsupportedError(
                f"Client for provider '{provider}' does not support JSON mode binding: {exc}"
            ) from exc
