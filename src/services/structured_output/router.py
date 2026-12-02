"""Axiom router module."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable

from src.services.structured_output.base import (
    MODE_PREFERENCE,
    AdapterAttempt,
    AdapterResult,
    EndpointModeUnsupportedError,
    MarkdownSchemaIncompatibleError,
    ModeUnavailableError,
    SchemaValidationError,
    StructuredOutputAdapter,
    StructuredOutputEvent,
    StructuredOutputMode,
    StructuredOutputParseError,
    StructuredOutputResult,
    StructuredOutputUnavailableError,
    candidate_endpoint,
)
from src.services.structured_output.capabilities import (
    CapabilityRegistry,
    capability_key,
    get_capability_registry,
    is_schema_capability_error,
)
from src.services.structured_output.json_mode import JsonModeAdapter
from src.services.structured_output.markdown_adapter import MarkdownStructuredAdapter
from src.services.structured_output.native_json_schema import NativeJsonSchemaAdapter
from src.services.structured_output.prompted_json import PromptedJsonAdapter
from src.services.structured_output.validator import SchemaValidator

logger = logging.getLogger(__name__)

EventCallback = Callable[[StructuredOutputEvent], None]

DEFAULT_CANARY_SCHEMAS = ("AssertionVerification",)


def _parse_canary_names(raw: str) -> frozenset[str]:
    return frozenset(name.strip() for name in raw.split(",") if name.strip())


class StructuredOutputRouter:
    def __init__(
        self,
        *,
        registry: CapabilityRegistry | None = None,
        json_mode_enabled: bool = False,
        markdown_enabled: bool = False,
        markdown_canary_schemas: frozenset[str] = frozenset(DEFAULT_CANARY_SCHEMAS),
        max_repair_retries: int = 2,
        adapters: dict[StructuredOutputMode, StructuredOutputAdapter] | None = None,
    ) -> None:
        self._registry = registry or get_capability_registry()
        self._json_mode_enabled = json_mode_enabled
        self._markdown_enabled = markdown_enabled
        self._canary_schemas = markdown_canary_schemas
        self._validator = SchemaValidator()
        self._adapters: dict[StructuredOutputMode, StructuredOutputAdapter] = adapters or {
            StructuredOutputMode.NATIVE_JSON_SCHEMA: NativeJsonSchemaAdapter(),
            StructuredOutputMode.JSON_MODE: JsonModeAdapter(),
            StructuredOutputMode.PROMPTED_JSON: PromptedJsonAdapter(),
            StructuredOutputMode.MARKDOWN: MarkdownStructuredAdapter(max_repair_retries=max_repair_retries),
        }

    @classmethod
    def from_settings(cls, settings=None) -> StructuredOutputRouter:
        """Execute from settings."""

        if settings is None:
            from src.config import get_settings

            settings = get_settings()
        return cls(
            json_mode_enabled=settings.structured_output_json_mode_enabled,
            markdown_enabled=settings.structured_output_markdown_enabled,
            markdown_canary_schemas=_parse_canary_names(settings.structured_output_markdown_canary_schemas),
            max_repair_retries=settings.structured_output_max_repair_retries,
        )

    def eligible_modes(
        self,
        candidate: object,
        schema: type,
        exhausted_modes: frozenset[StructuredOutputMode] = frozenset(),
    ) -> list[StructuredOutputMode]:
        """Ordered tiers this candidate may still serve, after capability state,
        static policy, feature flags, the canary allowlist and caller-side
        exhaustion are applied."""

        modes: list[StructuredOutputMode] = []
        for mode in MODE_PREFERENCE:
            if mode in exhausted_modes:
                continue
            key = capability_key(candidate, mode)
            if not self._registry.is_available(key):
                # Live UNSUPPORTED: skip without a network call until the TTL
                # lapses and the key returns to UNKNOWN for re-probing.
                continue
            if mode is StructuredOutputMode.NATIVE_JSON_SCHEMA and not getattr(
                candidate, "native_schema_supported", True
            ):
                continue
            if mode is StructuredOutputMode.JSON_MODE and not self._json_mode_enabled:
                continue
            if mode is StructuredOutputMode.MARKDOWN:
                if not self._markdown_enabled:
                    continue
                if getattr(schema, "__name__", "") not in self._canary_schemas:
                    continue
            modes.append(mode)
        return modes

    async def generate(
        self,
        candidate: object,
        prompt: object,
        schema: type,
        inputs: dict,
        *,
        exhausted_modes: frozenset[StructuredOutputMode] = frozenset(),
        on_event: EventCallback | None = None,
        single_request: bool = False,
    ) -> StructuredOutputResult:
        provider, model, _ = candidate_endpoint(candidate)
        modes = self.eligible_modes(candidate, schema, exhausted_modes)
        events: list[StructuredOutputEvent] = []

        if not modes:
            raise StructuredOutputUnavailableError(
                f"No structured-output tier available for schema '{getattr(schema, '__name__', schema)}' "
                f"on {provider}:{model}"
            )

        last_error: Exception | None = None
        for mode in modes:
            adapter = self._adapters[mode]
            key = capability_key(candidate, mode)
            started = time.perf_counter()
            usage: dict[str, int] | None = None
            retry_count = 0
            adapter_attempts: list[AdapterAttempt] = []
            try:
                call_kwargs = {"on_attempt": adapter_attempts.append}
                if single_request:
                    # A scheduled lease represents one provider HTTP request.
                    # Markdown repairs otherwise make several requests under
                    # one key, so production scheduler callers request zero
                    # internal repairs and rotate at the lease boundary.
                    call_kwargs["max_repair_retries"] = 0
                result: AdapterResult = await adapter.call(candidate, prompt, schema, inputs, **call_kwargs)
                usage = result.usage
                retry_count = result.repair_count
                # Every mode has the same boundary contract: callers receive
                # a validated schema instance.  Native integrations may return
                # either that instance or an untrusted mapping in an
                # include_raw envelope, so mappings must be validated here too.
                value = (
                    result.payload
                    if isinstance(result.payload, schema)
                    else self._validator.validate_payload(result.payload, schema)
                )
                self._registry.record_success(key)
                if adapter_attempts:
                    self._emit_adapter_attempts(events, on_event, provider, model, mode, adapter_attempts)
                else:
                    event = StructuredOutputEvent(
                        provider=provider,
                        model=model,
                        structured_output_mode=mode.value,
                        parse_success=True,
                        validation_success=True,
                        retry_count=retry_count,
                        latency_ms=int((time.perf_counter() - started) * 1000),
                        tokens_prompt=(usage or {}).get("prompt"),
                        tokens_completion=(usage or {}).get("completion"),
                    )
                    events.append(event)
                    self._emit(on_event, event)
                return StructuredOutputResult(
                    value=value, mode=mode, usage=usage, retry_count=retry_count, events=events
                )
            except MarkdownSchemaIncompatibleError as exc:
                # Schema-level property: no capability state is recorded.
                event = self._event(provider, model, mode, started, parse_error=str(exc), provider_request_made=False)
                events.append(event)
                self._emit(on_event, event)
            except EndpointModeUnsupportedError as exc:
                # The client cannot apply this tier's provider options: skip it
                # for the TTL window without another network call.
                self._registry.mark_unsupported(key)
                event = self._event(provider, model, mode, started, parse_error=str(exc), provider_request_made=False)
                events.append(event)
                self._emit(on_event, event)
            except ModeUnavailableError as exc:
                event = self._event(provider, model, mode, started, parse_error=str(exc), provider_request_made=False)
                events.append(event)
                self._emit(on_event, event)
            except StructuredOutputParseError as exc:
                last_error = exc
                if adapter_attempts:
                    self._emit_adapter_attempts(events, on_event, provider, model, mode, adapter_attempts)
                else:
                    event = self._event(provider, model, mode, started, parse_error=str(exc))
                    events.append(event)
                    self._emit(on_event, event)
                if single_request:
                    raise StructuredOutputUnavailableError(
                        f"Structured response failed validation on one leased key for "
                        f"schema '{getattr(schema, '__name__', schema)}'"
                    ) from exc
            except SchemaValidationError as exc:
                last_error = exc
                if adapter_attempts:
                    self._emit_adapter_attempts(events, on_event, provider, model, mode, adapter_attempts)
                else:
                    event = self._event(provider, model, mode, started, schema_error=str(exc))
                    events.append(event)
                    self._emit(on_event, event)
                if single_request:
                    raise StructuredOutputUnavailableError(
                        f"Structured response failed validation on one leased key for "
                        f"schema '{getattr(schema, '__name__', schema)}'"
                    ) from exc
            except Exception as exc:
                if is_schema_capability_error(exc):
                    # The provider explicitly rejected the tier's response_format:
                    # capability evidence, TTL-scoped (never permanent).
                    self._registry.mark_unsupported(key)
                    if adapter_attempts:
                        self._emit_adapter_attempts(events, on_event, provider, model, mode, adapter_attempts)
                    else:
                        event = self._event(provider, model, mode, started, parse_error=str(exc))
                        events.append(event)
                        self._emit(on_event, event)
                    if single_request:
                        raise StructuredOutputUnavailableError(
                            f"Structured mode was rejected after one leased request on {provider}:{model}"
                        ) from exc
                    continue
                # Provider-level failure (auth, throttling, 5xx, connection):
                # NOT a tier decision. Surface it; the caller's rotation and
                # backoff logic owns provider errors.
                if adapter_attempts:
                    self._emit_adapter_attempts(events, on_event, provider, model, mode, adapter_attempts)
                else:
                    event = self._event(provider, model, mode, started, provider_error=str(exc))
                    events.append(event)
                    self._emit(on_event, event)
                raise

        raise StructuredOutputUnavailableError(
            f"All structured-output tiers exhausted for schema '{getattr(schema, '__name__', schema)}' "
            f"on {provider}:{model}"
        ) from last_error

    @staticmethod
    def _event(
        provider: str,
        model: str,
        mode: StructuredOutputMode,
        started: float,
        *,
        parse_error: str | None = None,
        schema_error: str | None = None,
        provider_error: str | None = None,
        provider_request_made: bool = True,
    ) -> StructuredOutputEvent:
        return StructuredOutputEvent(
            provider=provider,
            model=model,
            structured_output_mode=mode.value,
            parse_success=schema_error is not None,
            validation_success=False,
            parse_error=parse_error,
            schema_error=schema_error,
            provider_error=provider_error,
            provider_request_made=provider_request_made,
            latency_ms=int((time.perf_counter() - started) * 1000),
        )

    @classmethod
    def _emit_adapter_attempts(
        cls,
        events: list[StructuredOutputEvent],
        on_event: EventCallback | None,
        provider: str,
        model: str,
        mode: StructuredOutputMode,
        attempts: list[AdapterAttempt],
    ) -> None:
        for attempt in attempts:
            usage = attempt.usage or {}
            event = StructuredOutputEvent(
                provider=provider,
                model=model,
                structured_output_mode=mode.value,
                parse_success=attempt.parse_success,
                validation_success=attempt.validation_success,
                retry_count=attempt.retry_count,
                parse_error=attempt.parse_error,
                schema_error=attempt.schema_error,
                provider_error=attempt.provider_error,
                latency_ms=attempt.latency_ms,
                tokens_prompt=usage.get("prompt"),
                tokens_completion=usage.get("completion"),
            )
            events.append(event)
            cls._emit(on_event, event)

    @staticmethod
    def _emit(on_event: EventCallback | None, event: StructuredOutputEvent) -> None:
        if on_event is None:
            return
        try:
            on_event(event)
        except Exception:  # noqa: BLE001 - observability must never break a call
            logger.warning("structured-output event callback failed", exc_info=True)


_router: StructuredOutputRouter | None = None


def get_structured_output_router() -> StructuredOutputRouter:
    """Execute get structured output router."""

    global _router
    if _router is None:
        _router = StructuredOutputRouter.from_settings()
    return _router
