"""Shared persistence callback for structured-output provider requests."""

from __future__ import annotations

from collections.abc import Callable

from src.services.structured_output.base import StructuredOutputEvent


def make_structured_output_event_recorder(
    node_name: str,
    *,
    job_id: str | None = None,
) -> Callable[[StructuredOutputEvent], None]:
    """Return an ``on_event`` callback that writes one row per provider call.

    Router events also describe local policy decisions (disabled mode,
    incompatible schema, cached unsupported capability).  Those events are
    useful in-memory but are deliberately not billed as LLM calls.
    """

    attempt = 0
    recorder = None

    def record(event: StructuredOutputEvent) -> None:
        nonlocal attempt, recorder
        if not event.provider_request_made:
            return

        from src.config import get_settings
        from src.services.budget import LLMUsageRecorder
        from src.services.observability import current_context

        context = current_context()
        resolved_job_id = job_id or context.get("job_id") or context.get("request_id") or "adhoc"
        trace_id = context.get("request_id") or resolved_job_id
        if recorder is None:
            recorder = LLMUsageRecorder(get_settings().database_url)

        attempt += 1
        error_message = event.provider_error or event.schema_error or event.parse_error
        if event.provider_error:
            error_type = "ProviderError"
        elif event.schema_error:
            error_type = "SchemaValidationError"
        elif event.parse_error:
            error_type = "StructuredOutputParseError"
        else:
            error_type = None

        recorder.record(
            job_id=resolved_job_id,
            trace_id=trace_id,
            node_name=node_name,
            provider=event.provider,
            model=event.model,
            status="success" if event.validation_success else "error",
            attempt=attempt,
            tokens_prompt=event.tokens_prompt,
            tokens_completion=event.tokens_completion,
            latency_ms=event.latency_ms,
            error_type=error_type,
            error_message=error_message,
            structured_output_mode=event.structured_output_mode,
            parse_success=event.parse_success,
            validation_success=event.validation_success,
            retry_count=event.retry_count,
        )

    return record
