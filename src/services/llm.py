"""Axiom llm module."""

from __future__ import annotations

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Protocol
from weakref import WeakKeyDictionary

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

from src.config import Settings, get_settings
from src.services.llm_scheduler import (
    ErrorAction,
    ErrorPolicy,
    InProcessKeyScheduler,
    LLMGateway,
    RedisKeyScheduler,
    candidate_key_id,
    classify_error,
    error_status_code,
)
from src.services.repositories.model_configuration import get_model_configuration_repository

_VALID_PROVIDERS = ("google", "openai", "ollama", "opencode", "openrouter", "xkiro")
logger = logging.getLogger(__name__)

# Event-loop objects, not ``id(loop)``, key runtime state.  A closed loop's ID
# can be reused by Python; a weak key prevents a fresh worker/test loop from
# inheriting an old key's cooldown or quarantine state.
_graphrag_pools: WeakKeyDictionary[Any, dict[tuple[tuple[tuple[str, ...], ...], int], LLMClientLeasePool]] = (
    WeakKeyDictionary()
)
_llm_pools: WeakKeyDictionary[Any, dict[tuple[tuple[str, ...], ...], LLMClientLeasePool]] = WeakKeyDictionary()
_shared_key_schedulers: WeakKeyDictionary[Any, InProcessKeyScheduler] = WeakKeyDictionary()
# Scheduler identity is a hash of the physical credential; the Admin database
# deliberately uses a separate immutable key record ID.  This mapping contains
# neither plaintext nor encrypted credentials and bridges durable cooldown data.
_admin_project_route_ids: dict[str, set[str]] = {}


@dataclass(frozen=True)
class LLMEndpoint:
    """LLMEndpoint component."""

    provider: str
    model: str
    api_key: str = field(repr=False)
    host: str | None = None
    model_id: str | None = None
    key_id: str | None = None

    @property
    def label(self) -> str:
        return f"{self.provider}:{self.model}"


@dataclass(frozen=True)
class LLMClientCandidate:
    """LLMClientCandidate component."""

    endpoint: LLMEndpoint
    client: Any = field(repr=False)
    native_schema_supported: bool

    def with_structured_output(self, *args, **kwargs):
        return self.client.with_structured_output(*args, **kwargs)

    async def ainvoke(self, *args, **kwargs):
        return await self.client.ainvoke(*args, **kwargs)


def _distinct_project_candidates(
    candidates: list[LLMClientCandidate], *, limit: int | None = None
) -> list[LLMClientCandidate]:
    """Keep the highest-priority route for each physical API credential."""

    selected: list[LLMClientCandidate] = []
    seen_key_ids: set[str] = set()
    for candidate in candidates:
        key_id = candidate_key_id(candidate)
        if key_id in seen_key_ids:
            continue
        seen_key_ids.add(key_id)
        selected.append(candidate)
        if limit is not None and len(selected) >= limit:
            break
    return selected


class LLMClientLeasePool:
    """Backward-compatible facade over the fair key scheduler.

    ``lease`` keeps the old context-manager API so GraphRAG callers do not
    need to know about scheduler internals.  Selection is no longer queue
    order: the least-used non-cooling key is chosen atomically.
    """

    def __init__(
        self,
        candidates: list[LLMClientCandidate],
        *,
        limit: int | None = None,
        settings: Settings | None = None,
        name: str = "llm",
        scheduler: InProcessKeyScheduler | None = None,
    ) -> None:
        _register_admin_scheduler_identities(candidates)
        selected = _distinct_project_candidates(candidates, limit=limit)
        if not selected:
            raise ValueError("At least one LLM endpoint is required")
        settings = settings or get_settings()
        if scheduler is None:
            scheduler_kwargs = {
                "name": name,
                "window_seconds": settings.llm_scheduler_window_seconds,
                "rate_limit_cooldown_seconds": settings.llm_cooldown_rate_limit_seconds,
                "timeout_cooldown_seconds": settings.llm_cooldown_timeout_seconds,
                "connection_cooldown_seconds": settings.llm_cooldown_connection_seconds,
                "lease_ttl_seconds": settings.llm_scheduler_lease_ttl_seconds,
                "state_loader": _load_admin_scheduler_states,
            }
            # Redis makes the lease global across workers.  It fails closed if
            # unavailable, because per-worker fallback would reuse a key.
            scheduler = (
                RedisKeyScheduler(selected, redis_url=settings.redis_url, **scheduler_kwargs)
                if settings.redis_enabled
                else InProcessKeyScheduler(selected, **scheduler_kwargs)
            )
        self._scheduler = scheduler
        self._gateway = LLMGateway(self._scheduler)
        self._candidates = selected
        self.size = len(selected)

    @property
    def candidates(self) -> tuple[LLMClientCandidate, ...]:
        """One ordered route per physical project in this scheduler view."""

        return tuple(self._candidates)

    @asynccontextmanager
    async def lease(self, *, excluded_key_ids: set[str] | None = None):
        async with self._gateway.lease(
            self._candidates,
            excluded_key_ids=excluded_key_ids or (),
        ) as candidate:
            if isinstance(self._scheduler, RedisKeyScheduler):
                record_endpoint_leased(getattr(candidate, "endpoint", None))
            yield candidate

    async def wait_for_capacity(self) -> None:
        await self._scheduler.wait_for_capacity(self._candidates)

    async def state_for(self, candidate: LLMClientCandidate) -> dict[str, object] | None:
        return await self._scheduler.state_for(candidate)

    async def record_usage(
        self,
        candidate: LLMClientCandidate,
        *,
        tokens_input: int | None,
        tokens_output: int | None,
    ) -> None:
        await self._scheduler.record_usage(
            candidate,
            tokens_input=tokens_input,
            tokens_output=tokens_output,
        )


def _split_values(raw: str) -> list[str]:
    return [value.strip() for value in raw.split(",") if value.strip()]


def _unique(values: list[str]) -> list[str]:
    return list(dict.fromkeys(value for value in values if value))


def _provider_keys(settings: Settings, provider: str) -> list[str]:
    singular = {
        "google": settings.google_api_key,
        "openai": settings.openai_api_key,
        "ollama": settings.ollama_api_key,
        "opencode": settings.opencode_api_key,
        "openrouter": settings.openrouter_api_key,
        "xkiro": settings.xkiro_api_key,
    }[provider]
    pool = {
        "google": settings.google_api_keys,
        "openai": settings.openai_api_keys,
        "ollama": settings.ollama_api_keys,
        "opencode": settings.opencode_api_keys,
        "openrouter": settings.openrouter_api_keys,
        "xkiro": settings.xkiro_api_keys,
    }[provider]
    keys = _unique([singular, *_split_values(pool)])

    if not keys and settings.llm_api_key:
        if settings.llm_provider == provider:
            keys = [settings.llm_api_key]
        elif settings.llm_provider == "auto":
            model = settings.llm_model.lower()
            if provider == "google" and model.startswith("gemini"):
                keys = [settings.llm_api_key]
            elif provider == "openai" and (model.startswith("gpt") or model.startswith(("o1", "o3", "o4"))):
                keys = [settings.llm_api_key]
    return keys


def _model_for_provider(settings: Settings, provider: str) -> str:
    model = {
        "google": settings.google_model,
        "openai": settings.openai_model,
        "ollama": settings.ollama_model,
        "opencode": settings.opencode_model,
        "openrouter": settings.openrouter_model,
        "xkiro": settings.xkiro_model,
    }[provider]
    return model.strip() or settings.llm_model.strip()


def _host_for_provider(settings: Settings, provider: str) -> str | None:
    if provider == "ollama":
        return settings.ollama_host.strip()
    if provider == "opencode":
        return settings.opencode_host.strip()
    if provider == "openrouter":
        return settings.openrouter_host.strip()
    if provider == "xkiro":
        return settings.xkiro_host.strip()
    return None


def _validate_provider_model(provider: str, model: str) -> None:
    model_lower = model.lower()
    if provider == "google" and (
        model_lower.startswith("gpt")
        or model_lower.startswith(("o1", "o3", "o4"))
        or model_lower.startswith("openrouter/")
    ):
        raise ValueError(f"GOOGLE_MODEL '{model}' is not a Gemini model.")
    if provider == "openai" and (model_lower.startswith("gemini") or model_lower.startswith("openrouter/")):
        raise ValueError(f"OPENAI_MODEL '{model}' is not a direct OpenAI model.")
    if provider == "openrouter" and "/" not in model:
        raise ValueError(
            f"OPENROUTER_MODEL '{model}' is invalid. "
            "Use an OpenRouter slug such as 'openrouter/auto' or 'author/model'."
        )


def _missing_configuration(settings: Settings, provider: str) -> list[str]:
    names = {
        "google": ("GOOGLE_API_KEY(S)", "GOOGLE_MODEL", None),
        "openai": ("OPENAI_API_KEY(S)", "OPENAI_MODEL", None),
        "ollama": ("OLLAMA_API_KEY(S)", "OLLAMA_MODEL", "OLLAMA_HOST"),
        "opencode": ("OPENCODE_API_KEY(S)", "OPENCODE_MODEL", "OPENCODE_HOST"),
        "openrouter": ("OPENROUTER_API_KEY(S)", "OPENROUTER_MODEL", "OPENROUTER_HOST"),
        "xkiro": ("XKIRO_API_KEY(S)", "XKIRO_MODEL", "XKIRO_HOST"),
    }
    key_name, model_name, host_name = names[provider]
    missing = []
    if not _provider_keys(settings, provider):
        missing.append(key_name)
    if not _model_for_provider(settings, provider):
        missing.append(model_name)
    if host_name and not _host_for_provider(settings, provider):
        missing.append(host_name)
    return missing


def _configuration_errors(settings: Settings, provider: str) -> list[str]:
    errors = _missing_configuration(settings, provider)
    model = _model_for_provider(settings, provider)
    if model:
        try:
            _validate_provider_model(provider, model)
        except ValueError as exc:
            errors.append(str(exc))

    host = _host_for_provider(settings, provider)
    if host and not host.startswith(("http://", "https://")):
        errors.append(f"{provider.upper()}_HOST must start with http:// or https://")
    return errors


def _endpoint_for(settings: Settings, provider: str, api_key: str) -> LLMEndpoint:
    model = _model_for_provider(settings, provider)
    _validate_provider_model(provider, model)
    return LLMEndpoint(
        provider=provider,
        model=model,
        api_key=api_key,
        host=_host_for_provider(settings, provider),
    )


def _openai_compatible_base_url(host: str) -> str:
    normalized = host.rstrip("/")
    return normalized if normalized.endswith("/v1") else f"{normalized}/v1"


# One client per endpoint, reused across calls. Each ChatOpenAI/ChatGoogleGenerativeAI
# owns an HTTP connection pool, and a graph build asks for the full endpoint list once
# per chunk and once per relation — rebuilding them would create thousands of pools and
# throw away every keep-alive connection.
_client_cache: dict[tuple[Any, ...], Any] = {}


def _build_client(endpoint: LLMEndpoint, settings: Settings):
    cache_key = (
        endpoint.provider,
        endpoint.model,
        endpoint.api_key,
        endpoint.host,
        settings.llm_temperature,
        settings.llm_timeout,
    )
    cached = _client_cache.get(cache_key)
    if cached is not None:
        return cached
    client = _create_client(endpoint, settings)
    _client_cache[cache_key] = client
    return client


def _create_client(endpoint: LLMEndpoint, settings: Settings):
    if endpoint.provider == "google":
        return ChatGoogleGenerativeAI(
            model=endpoint.model,
            google_api_key=endpoint.api_key,
            temperature=settings.llm_temperature,
            # SDK retries would repeat an HTTP request on this same API key,
            # bypassing the fair lease scheduler.  Retries are owned above the
            # provider client and always rotate to another key.
            max_retries=0,
            timeout=settings.llm_timeout,
        )

    kwargs = {
        "model": endpoint.model,
        "api_key": endpoint.api_key,
        "temperature": settings.llm_temperature,
        # See the equivalent Google setting above: never silently retry the
        # same project/key inside the SDK.
        "max_retries": 0,
        "timeout": settings.llm_timeout,
    }
    if endpoint.provider in {"ollama", "opencode", "openrouter", "xkiro"}:
        kwargs["base_url"] = _openai_compatible_base_url(endpoint.host or "")
    if endpoint.provider == "openrouter":
        headers = {}
        if settings.openrouter_site_url:
            headers["HTTP-Referer"] = settings.openrouter_site_url
        if settings.openrouter_app_name:
            headers["X-Title"] = settings.openrouter_app_name
        if headers:
            kwargs["default_headers"] = headers
        kwargs["max_tokens"] = 4096
    return ChatOpenAI(**kwargs)


def _supports_native_schema(endpoint: LLMEndpoint) -> bool:
    """Execute supports native schema."""

    if endpoint.provider == "ollama" and "ollama.com" in (endpoint.host or "").lower():
        return False
    if endpoint.provider == "opencode" and endpoint.model.strip().lower().endswith("-free"):
        return False
    return True


def _auto_provider_order(settings: Settings) -> list[str]:
    order = _split_values(settings.llm_fallback_order) or list(_VALID_PROVIDERS)
    invalid = [provider for provider in order if provider not in _VALID_PROVIDERS]
    if invalid:
        raise ValueError(
            "LLM_FALLBACK_ORDER only accepts google, openai, ollama, opencode, openrouter; "
            f"received: {', '.join(invalid)}"
        )
    return list(dict.fromkeys(order))


def _configured_endpoints(settings: Settings) -> list[LLMEndpoint]:
    if settings.llm_provider == "auto":
        providers = _auto_provider_order(settings)
        complete_providers = [provider for provider in providers if not _configuration_errors(settings, provider)]
        if not complete_providers:
            details = "; ".join(
                f"{provider}: {', '.join(_configuration_errors(settings, provider))}" for provider in providers
            )
            raise ValueError(f"No fully configured LLM provider for auto mode. Missing: {details}")
    else:
        providers = [settings.llm_provider]
        errors = _configuration_errors(settings, settings.llm_provider)
        if errors:
            raise ValueError(
                f"LLM_PROVIDER='{settings.llm_provider}' is invalid or incomplete. Details: {', '.join(errors)}"
            )
        complete_providers = providers

    endpoints = [
        _endpoint_for(settings, provider, api_key)
        for provider in complete_providers
        for api_key in _provider_keys(settings, provider)
    ]

    return endpoints


def _database_endpoints(settings: Settings) -> tuple[list[LLMEndpoint], bool]:
    """Load ready Admin routes and report whether managed routing is configured."""

    try:
        repository = get_model_configuration_repository()
        routes = repository.active_routes("llm")
        has_managed_routes = repository.has_active_routes("llm")
    except Exception as exc:
        logger.warning("Admin model routing is unavailable; using environment configuration: %s", exc)
        return [], False
    endpoints: list[LLMEndpoint] = []
    for route in routes:
        if route.provider not in _VALID_PROVIDERS:
            logger.warning("Skipping unsupported admin LLM provider %s", route.provider)
            continue
        try:
            _validate_provider_model(route.provider, route.name)
        except ValueError as exc:
            logger.warning("Skipping invalid admin LLM model %s: %s", route.name, exc)
            continue
        endpoints.append(
            LLMEndpoint(
                provider=route.provider,
                model=route.name,
                api_key=route.key_value,
                host=_host_for_provider(settings, route.provider),
                model_id=route.model_id,
                key_id=route.key_id,
            )
        )
    return endpoints, has_managed_routes


def _runtime_endpoints(settings: Settings) -> list[LLMEndpoint]:
    managed, has_managed_routes = _database_endpoints(settings)
    endpoints = managed if managed else _configured_endpoints(settings)
    if has_managed_routes and not managed:
        raise ValueError("All active Admin-managed LLM routes are temporarily cooling down")
    # Disabling provider failover must never disable key rotation.  All keys
    # belonging to the selected primary provider remain eligible, while keys
    # for later providers are deliberately excluded.  This matters when every
    # API key is a separate provider project: ``false`` still distributes work
    # across every configured project for that provider.
    if not settings.llm_failover_enabled and endpoints:
        primary_provider = endpoints[0].provider
        endpoints = [endpoint for endpoint in endpoints if endpoint.provider == primary_provider]
    # Runtime ordering is deterministic. Fairness, cooldowns and in-flight
    # exclusion are scheduler responsibilities; doing any of those here would
    # make independent callers disagree about which key is available.
    return endpoints


def _provider_status_code(error: Exception) -> int | None:
    return error_status_code(error)


def is_retryable_endpoint_error(error: Exception) -> bool:
    """Whether callers may try another key after this attempt.

    The scheduler quarantines 401/403 keys and cools transient failures before
    this function returns.  Retrying therefore means "try another key", never
    "repeat the same key".
    """

    return classify_error(error).action.value != "no_penalty"


def record_endpoint_used(endpoint: LLMEndpoint | Any | None) -> None:
    key_id = getattr(endpoint, "key_id", None)
    if not key_id:
        return
    try:
        get_model_configuration_repository().mark_used(key_id)
    except Exception as exc:  # pragma: no cover - routing must survive audit failure
        logger.warning("Could not update API key usage metadata: %s", exc)


def record_endpoint_leased(endpoint: LLMEndpoint | Any | None) -> None:
    """Persist the start timestamp required for Redis-restart recovery."""

    key_id = getattr(endpoint, "key_id", None)
    if not key_id:
        return
    try:
        get_model_configuration_repository().mark_leased(key_id)
    except Exception as exc:  # Redis still owns the live lease; keep request availability.
        logger.warning("Could not persist distributed LLM lease start: %s", exc)


_ENDPOINT_LABEL_ATTR = "_llm_endpoint_label"


def note_error_endpoint(error: Exception, endpoint: LLMEndpoint | Any | None) -> None:
    """Tag an exception with the endpoint that produced it, for logging.

    A batch of identical ``APITimeoutError`` warnings says nothing about which
    provider to fix; with several providers pooled, the label is what turns a
    log line into a decision.
    """
    label = getattr(endpoint, "label", None)
    if label:
        try:
            setattr(error, _ENDPOINT_LABEL_ATTR, label)
        except AttributeError:  # pragma: no cover - some exceptions refuse attributes
            pass


def error_endpoint_label(error: Exception) -> str:
    return str(getattr(error, _ENDPOINT_LABEL_ATTR, "unknown"))


def record_endpoint_error(endpoint: LLMEndpoint | Any | None, error: Exception) -> None:
    """Persist admin-route error metadata.

    Runtime cooldown/quarantine is applied by the scheduler that owned the
    lease.  Keeping this function preserves the Admin audit trail for callers
    that already report an endpoint error.
    """

    key_id = getattr(endpoint, "key_id", None)
    policy = classify_error(error)
    if not key_id or policy.action is ErrorAction.NO_PENALTY:
        return
    try:
        get_model_configuration_repository().mark_error(
            key_id,
            _provider_status_code(error),
            cooldown_seconds=_durable_cooldown_seconds(policy),
        )
    except Exception as exc:  # pragma: no cover - routing must survive audit failure
        logger.warning("Could not update API key error metadata: %s", exc)


def _durable_cooldown_seconds(policy: ErrorPolicy) -> int:
    """Persist the same base availability policy used by the runtime lease.

    The exact progressive count remains runtime/Redis state; persisting its
    five-second base keeps a worker restart conservative without reviving the
    legacy, unrelated five-minute cooldown for every error.
    """

    settings = get_settings()
    if policy.action is ErrorAction.RATE_LIMIT:
        return int(max(settings.llm_cooldown_rate_limit_seconds, policy.retry_after_seconds or 0))
    if policy.action is ErrorAction.MEDIUM_COOLDOWN:
        return settings.llm_cooldown_timeout_seconds
    if policy.action is ErrorAction.SHORT_COOLDOWN:
        return settings.llm_cooldown_connection_seconds
    if policy.action is ErrorAction.PROGRESSIVE_COOLDOWN:
        return 5
    # 401/403 are quarantined in the current scheduler. Persisting the
    # existing admin invalid-key cooldown prevents a process restart from
    # immediately reviving an administratively managed bad credential.
    return settings.api_key_invalid_cooldown_seconds


def get_llm():
    """Execute get llm."""

    settings = get_settings()
    endpoint = _runtime_endpoints(settings)[0]
    return LLMClientCandidate(
        endpoint=endpoint,
        client=_build_client(endpoint, settings),
        native_schema_supported=_supports_native_schema(endpoint),
    )


class LLMProvider(Protocol):
    """Seam for one-shot plain-text invocations that must be usage-recorded.

    The graph's structured calls account through ``_StructuredLLMInvoker``;
    plain-text calls used to reach ``client.invoke`` directly and were invisible
    to ``ai_interaction_logs`` — and therefore to the budget guard. Every new
    text call site depends on this interface so accounting cannot be bypassed.
    """

    async def ainvoke_text(self, messages: list[Any], *, job_id: str, node_name: str) -> Any: ...

    def invoke_text(self, messages: list[Any], *, job_id: str, node_name: str) -> Any: ...


def _response_token_usage(response: Any) -> tuple[int | None, int | None]:
    """Read (prompt, completion) tokens from provider usage metadata, if present."""

    usage = getattr(response, "usage_metadata", None)
    if isinstance(usage, dict):
        prompt, completion = usage.get("input_tokens"), usage.get("output_tokens")
        if prompt is not None or completion is not None:
            return int(prompt or 0), int(completion or 0)
    metadata = getattr(response, "response_metadata", None)
    usage = metadata.get("usage_metadata") if isinstance(metadata, dict) else None
    if isinstance(usage, dict):
        prompt, completion = usage.get("input_tokens"), usage.get("output_tokens")
        if prompt is not None or completion is not None:
            return int(prompt or 0), int(completion or 0)
    legacy = (metadata.get("token_usage") or metadata.get("usage")) if isinstance(metadata, dict) else None
    if isinstance(legacy, dict):
        prompt = legacy.get("prompt_tokens", legacy.get("input_tokens"))
        completion = legacy.get("completion_tokens", legacy.get("output_tokens"))
        if prompt is not None or completion is not None:
            return int(prompt or 0), int(completion or 0)
    return None, None


class RoutedLLMProvider:
    """Default LLMProvider: lease a configured key and record every attempt.

    Recording is fire-and-forget through LLMUsageRecorder (fail-soft by design);
    a broken accounting write must not fail the user-visible answer.
    """

    async def ainvoke_text(self, messages: list[Any], *, job_id: str = "adhoc", node_name: str = "llm_text") -> Any:
        from src.services.budget import LLMUsageRecorder
        from src.services.observability import redact_secrets

        call_logger = logging.getLogger("axiom.llm")
        recorder = LLMUsageRecorder(get_settings().database_url)
        pool = get_llm_lease_pool()
        candidates = list(pool.candidates)
        used_key_ids: set[str] = set()
        last_error: Exception | None = None

        for attempt in range(1, len(candidates) + 1):
            candidate = None
            started = time.monotonic()
            try:
                async with pool.lease(excluded_key_ids=used_key_ids) as candidate:
                    used_key_ids.add(candidate_key_id(candidate))
                    response = await candidate.client.ainvoke(messages)
                    tokens_prompt, tokens_completion = _response_token_usage(response)
                    await pool.record_usage(
                        candidate,
                        tokens_input=tokens_prompt,
                        tokens_output=tokens_completion,
                    )
                    latency_ms = int((time.monotonic() - started) * 1000)
                    call_logger.info(
                        "llm_call job_id=%s node=%s provider=%s model=%s key_id=%s attempt=%s status=ok "
                        "latency_ms=%s tokens_prompt=%s tokens_completion=%s",
                        job_id,
                        node_name,
                        candidate.endpoint.provider,
                        candidate.endpoint.model,
                        candidate_key_id(candidate),
                        attempt,
                        latency_ms,
                        tokens_prompt,
                        tokens_completion,
                    )
                    recorder.record(
                        job_id=job_id,
                        node_name=node_name,
                        provider=candidate.endpoint.provider,
                        model=candidate.endpoint.model,
                        status="ok",
                        attempt=attempt,
                        tokens_prompt=tokens_prompt,
                        tokens_completion=tokens_completion,
                        latency_ms=latency_ms,
                    )
                    record_endpoint_used(candidate.endpoint)
                    return response
            except Exception as exc:  # noqa: BLE001 - record, then rotate if the key can be retried elsewhere
                last_error = exc
                if candidate is None:
                    raise
                latency_ms = int((time.monotonic() - started) * 1000)
                call_logger.warning(
                    "llm_call job_id=%s node=%s provider=%s model=%s key_id=%s attempt=%s status=error "
                    "latency_ms=%s error_type=%s error=%s",
                    job_id,
                    node_name,
                    candidate.endpoint.provider,
                    candidate.endpoint.model,
                    candidate_key_id(candidate),
                    attempt,
                    latency_ms,
                    type(exc).__name__,
                    redact_secrets(str(exc))[:300],
                )
                recorder.record(
                    job_id=job_id,
                    node_name=node_name,
                    provider=candidate.endpoint.provider,
                    model=candidate.endpoint.model,
                    status="error",
                    attempt=attempt,
                    latency_ms=latency_ms,
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                )
                record_endpoint_error(getattr(candidate, "endpoint", None), exc)
                if not is_retryable_endpoint_error(exc) or attempt == len(candidates):
                    raise

        assert last_error is not None
        raise last_error

    def invoke_text(self, messages: list[Any], *, job_id: str = "adhoc", node_name: str = "llm_text") -> Any:
        """Compatibility bridge for synchronous integrations.

        Production async paths use :meth:`ainvoke_text`; calling this bridge
        from an active event loop is intentionally rejected instead of silently
        blocking the worker and bypassing scheduler fairness.
        """

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.ainvoke_text(messages, job_id=job_id, node_name=node_name))
        raise RuntimeError("invoke_text() cannot run inside an event loop; use ainvoke_text()")


@lru_cache(maxsize=1)
def get_llm_provider() -> LLMProvider:
    """Single accessor so tests and future backends swap one symbol."""

    return RoutedLLMProvider()


def get_llm_candidates() -> list:
    """Return the primary endpoint plus its fallbacks from one consistent ordering.

    Previously, callers combined `[get_llm(), *get_llm_fallbacks()]`, and each of
    those two functions called `_runtime_endpoints()` independently — which
    shuffles key order within a model on every call. That mixed two different
    shuffles: a key picked as primary by the first call could reappear in the
    second call's fallback list, while some other key never got tried in the
    same attempt. This computes the ordering once so the full candidate list
    is consistent.
    """
    settings = get_settings()
    endpoints = _runtime_endpoints(settings)
    return [
        LLMClientCandidate(
            endpoint=endpoint,
            client=_build_client(endpoint, settings),
            native_schema_supported=_supports_native_schema(endpoint),
        )
        for endpoint in endpoints
    ]


def _candidate_pool_fingerprint(candidates: list[LLMClientCandidate]) -> tuple[tuple[str, ...], ...]:
    # Candidate lists may be rotated by GraphRAG for locality.  The scheduler
    # identity must still be order-independent; otherwise two rotations create
    # two pools and can concurrently reuse the same physical API key.
    return tuple(
        sorted(
            (
                candidate_key_id(candidate),
                str(getattr(getattr(candidate, "endpoint", None), "provider", "unknown")),
                str(getattr(getattr(candidate, "endpoint", None), "model", "unknown")),
                str(getattr(getattr(candidate, "endpoint", None), "host", "") or ""),
            )
            for candidate in candidates
        )
    )


def _shared_key_scheduler(settings: Settings) -> InProcessKeyScheduler:
    """Return one scheduler per event loop for every physical LLM key.

    Main-agent and GraphRAG pools are merely candidate *views* over this
    scheduler.  Their workloads may have different allowed endpoints, but two
    views that share a key still share its counter, cooldown and in-flight
    lease; this is what makes the no-duplicate guarantee system-wide.
    """

    loop = asyncio.get_running_loop()
    scheduler = _shared_key_schedulers.get(loop)
    if scheduler is not None:
        return scheduler
    kwargs = {
        "name": "global",
        "window_seconds": settings.llm_scheduler_window_seconds,
        "rate_limit_cooldown_seconds": settings.llm_cooldown_rate_limit_seconds,
        "timeout_cooldown_seconds": settings.llm_cooldown_timeout_seconds,
        "connection_cooldown_seconds": settings.llm_cooldown_connection_seconds,
        "lease_ttl_seconds": settings.llm_scheduler_lease_ttl_seconds,
        "state_loader": _load_admin_scheduler_states,
    }
    scheduler = (
        RedisKeyScheduler(redis_url=settings.redis_url, **kwargs)
        if settings.redis_enabled
        else InProcessKeyScheduler(**kwargs)
    )
    _shared_key_schedulers[loop] = scheduler
    return scheduler


def _register_admin_scheduler_identities(candidates: list[LLMClientCandidate]) -> None:
    for candidate in candidates:
        route_id = getattr(getattr(candidate, "endpoint", None), "key_id", None)
        if route_id:
            _admin_project_route_ids.setdefault(candidate_key_id(candidate), set()).add(str(route_id))


def _load_admin_scheduler_states(project_ids: list[str]) -> dict[str, dict[str, int | bool]]:
    """Read only durable Admin key status; environment keys have no DB row."""

    route_ids = {route_id for project_id in project_ids for route_id in _admin_project_route_ids.get(project_id, set())}
    if not route_ids:
        return {}
    try:
        rows = get_model_configuration_repository().scheduler_key_states(sorted(route_ids))
    except Exception as exc:  # A state seed is an optimization, never an outage.
        logger.warning("Could not load durable LLM scheduler state: %s", exc)
        return {}
    settings = get_settings()
    now_ms = int(time.time() * 1000)
    restart_grace_ms = int(max(settings.llm_scheduler_lease_ttl_seconds, settings.llm_timeout) * 1000)
    states: dict[str, dict[str, int | bool]] = {}
    for project_id in project_ids:
        route_states = [
            rows[route_id] for route_id in _admin_project_route_ids.get(project_id, set()) if route_id in rows
        ]
        if not route_states:
            continue
        # Duplicate Admin rows may represent one physical project.  Preserve
        # the safest combined state instead of letting one healthy duplicate
        # revive a credential another record placed in cooldown.
        last_used_at_ms = max(int(state["last_used_at_ms"]) for state in route_states)
        recovery_until_ms = last_used_at_ms + restart_grace_ms if last_used_at_ms > now_ms - restart_grace_ms else 0
        states[project_id] = {
            "disabled": any(bool(state["disabled"]) for state in route_states),
            "consecutive_errors": max(int(state["consecutive_errors"]) for state in route_states),
            "cooldown_until_ms": max(max(int(state["cooldown_until_ms"]) for state in route_states), recovery_until_ms),
            "last_selected_at_ms": max(int(state["last_selected_at_ms"]) for state in route_states),
        }
    return states


def get_llm_lease_pool(
    candidates: list[LLMClientCandidate] | None = None,
    *,
    limit: int | None = None,
) -> LLMClientLeasePool:
    """Return the process-wide scheduler for normal LLM work.

    Every async main-pipeline call receives the same pool in one event loop, so
    concurrently executing nodes cannot select the same configured key.
    """

    raw_candidates = get_llm_candidates() if candidates is None else candidates
    _register_admin_scheduler_identities(raw_candidates)
    selected = _distinct_project_candidates(raw_candidates, limit=limit)
    if not selected:
        raise ValueError("At least one LLM endpoint is required")
    loop = asyncio.get_running_loop()
    pools_for_loop = _llm_pools.setdefault(loop, {})
    cache_key = _candidate_pool_fingerprint(selected)
    pool = pools_for_loop.get(cache_key)
    if pool is None:
        settings = get_settings()
        pool = LLMClientLeasePool(selected, settings=settings, name="main", scheduler=_shared_key_scheduler(settings))
        pools_for_loop[cache_key] = pool
    return pool


async def generate_structured(
    prompt: object,
    schema: type,
    inputs: dict[str, Any],
    *,
    on_event=None,
    candidates: list[LLMClientCandidate] | None = None,
):
    """Generate one validated structured response through the shared scheduler.

    Small structured callers (planning, GraphRAG synthesis, extraction) use
    this rather than selecting a raw client themselves.  A retry always leases
    another configured key; the router remains responsible only for output
    format/schema compatibility.
    """

    from src.services.structured_output import StructuredOutputError
    from src.services.structured_output.router import get_structured_output_router

    pool = get_llm_lease_pool(candidates)
    configured = list(pool.candidates)
    used_key_ids: set[str] = set()
    last_error: Exception | None = None
    for attempt in range(1, len(configured) + 1):
        candidate = None
        try:
            async with pool.lease(excluded_key_ids=used_key_ids) as candidate:
                used_key_ids.add(candidate_key_id(candidate))
                result = await get_structured_output_router().generate(
                    candidate,
                    prompt,
                    schema,
                    inputs,
                    on_event=on_event,
                    single_request=True,
                )
                await pool.record_usage(
                    candidate,
                    tokens_input=(result.usage or {}).get("prompt"),
                    tokens_output=(result.usage or {}).get("completion"),
                )
                record_endpoint_used(candidate.endpoint)
                return result
        except Exception as exc:
            last_error = exc
            if candidate is not None:
                record_endpoint_error(getattr(candidate, "endpoint", None), exc)
            # Parse/schema errors reflect this response contract. The router
            # has already tried its eligible output tiers; another key may have
            # a compatible implementation, so rotate once when available.
            if isinstance(exc, StructuredOutputError) or is_retryable_endpoint_error(exc):
                if attempt < len(configured):
                    continue
            raise
    assert last_error is not None
    raise last_error


def get_llm_route_status() -> list[dict[str, str]]:
    """Execute get llm route status."""

    settings = get_settings()
    route = []
    seen = set()
    for endpoint in _runtime_endpoints(settings):
        key = (endpoint.provider, endpoint.model)
        if key in seen:
            continue
        seen.add(key)
        route.append({"provider": endpoint.provider, "model": endpoint.model})
    return route


def _graphrag_endpoints(settings: Settings) -> list[LLMEndpoint]:
    """Return every key of every provider RESEARCH_GRAPHRAG_PROVIDERS names.

    Unset, this falls back to the LLM_PROVIDER route so nothing changes. Set, it
    takes precedence: a graph build spends one call per chunk and one per
    relation, so it benefits from pooling several providers' free keys, while
    interactive routes stay on whichever single provider LLM_PROVIDER pins.

    A provider that is listed but not fully configured is skipped with a warning
    rather than failing the build — losing one provider's keys should slow a
    graph build down, not stop it. Only an empty result is fatal.
    """
    names = _split_values(settings.research_graphrag_providers)
    if not names:
        return _configured_endpoints(settings)
    unknown = [name for name in names if name not in _VALID_PROVIDERS]
    if unknown:
        raise ValueError(
            f"RESEARCH_GRAPHRAG_PROVIDERS only accepts {', '.join(_VALID_PROVIDERS)}; received: {', '.join(unknown)}"
        )
    endpoints: list[LLMEndpoint] = []
    skipped: list[str] = []
    for provider in dict.fromkeys(names):
        errors = _configuration_errors(settings, provider)
        if errors:
            skipped.append(f"{provider}: {', '.join(errors)}")
            continue
        endpoints.extend(_endpoint_for(settings, provider, api_key) for api_key in _provider_keys(settings, provider))
    if skipped:
        logger.warning("GraphRAG provider(s) skipped as incomplete: %s", "; ".join(skipped))
    if not endpoints:
        raise ValueError(
            f"No fully configured GraphRAG provider in RESEARCH_GRAPHRAG_PROVIDERS. Missing: {'; '.join(skipped)}"
        )
    return endpoints


def get_flat_endpoint_pool() -> list[LLMClientCandidate]:
    """Return the configured GraphRAG endpoints in stable provider/key order."""
    settings = get_settings()
    managed, has_managed_routes = _database_endpoints(settings)
    if has_managed_routes and not managed:
        raise ValueError("All active Admin-managed LLM routes are temporarily cooling down")
    endpoints = managed if has_managed_routes else _graphrag_endpoints(settings)
    return [
        LLMClientCandidate(
            endpoint=ep,
            client=_build_client(ep, settings),
            native_schema_supported=_supports_native_schema(ep),
        )
        for ep in endpoints
    ]


def get_graphrag_lease_pool(*, limit: int | None = None) -> LLMClientLeasePool:
    """Return the process-wide scheduler for the active GraphRAG route."""

    raw_candidates = get_flat_endpoint_pool()
    _register_admin_scheduler_identities(raw_candidates)
    candidates = _distinct_project_candidates(raw_candidates, limit=limit)
    effective_limit = len(candidates)
    fingerprint = _candidate_pool_fingerprint(candidates)
    loop = asyncio.get_running_loop()
    pools_for_loop = _graphrag_pools.setdefault(loop, {})
    cache_key = (fingerprint, effective_limit)
    pool = pools_for_loop.get(cache_key)
    if pool is None:
        settings = get_settings()
        pool = LLMClientLeasePool(
            candidates,
            limit=effective_limit,
            settings=settings,
            name="graphrag",
            scheduler=_shared_key_scheduler(settings),
        )
        pools_for_loop[cache_key] = pool
    return pool


def get_graphrag_candidates(chunk_id: str) -> list[LLMClientCandidate]:
    """Return a flat endpoint pool starting from the slot assigned to *chunk_id*.

    Different ``chunk_id`` values hash to different starting positions, so
    concurrent chunk workers naturally spread across all configured keys and
    providers without any explicit coordination.  If the primary endpoint fails
    the caller falls back through the remaining slots in order.

    This function is **only** for GraphRAG batch extraction.  All other LLM
    callers use the same global scheduler, so this ordering affects only the
    eligible GraphRAG view, never key exclusivity or fairness.
    """
    pool = _distinct_project_candidates(get_flat_endpoint_pool())
    if not pool:
        return []
    start = hash(chunk_id) % len(pool)
    # Rotate the pool so chunk_id's assigned slot comes first.
    return pool[start:] + pool[:start]
