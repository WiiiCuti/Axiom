"""Fair, lease-based scheduling for configured LLM API keys.

The scheduler is deliberately independent of provider SDKs.  Callers supply
candidate objects with an ``endpoint`` attribute; the scheduler then makes one
atomic choice, increments that key's attempt counter, and keeps the key leased
until the request finishes.  This prevents concurrent requests from reusing a
key and makes key rotation observable instead of relying on random shuffles.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from collections.abc import AsyncIterator, Callable, Iterable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any
from uuid import uuid4

import redis.asyncio as aioredis

logger = logging.getLogger(__name__)


class ErrorAction(StrEnum):
    """How a failed provider request affects one key's availability."""

    NO_PENALTY = "no_penalty"
    SHORT_COOLDOWN = "short_cooldown"
    MEDIUM_COOLDOWN = "medium_cooldown"
    PROGRESSIVE_COOLDOWN = "progressive_cooldown"
    RATE_LIMIT = "rate_limit"
    QUARANTINE = "quarantine"
    MANUAL_REVIEW = "manual_review"


@dataclass(frozen=True)
class ErrorPolicy:
    action: ErrorAction
    status_code: int | None = None
    retry_after_seconds: float | None = None


@dataclass
class KeyState:
    """Runtime scheduling state for one API key.

    ``candidate`` is process-local and excluded from representations so neither
    client internals nor credentials can accidentally reach a log line.
    """

    key_id: str
    candidate: object = field(repr=False, compare=False)
    registration_order: int = 0
    window_attempts: int = 0
    window_input_tokens: int = 0
    window_output_tokens: int = 0
    lifetime_attempts: int = 0
    in_flight: bool = False
    last_selected_at: float = 0.0
    last_success_at: float = 0.0
    last_error_at: float = 0.0
    cooldown_until: float = 0.0
    consecutive_errors: int = 0
    last_error_code: int | None = None
    disabled: bool = False
    window_started_at: float = field(default_factory=time.monotonic)

    def public_dict(self) -> dict[str, object]:
        """A secret-free state projection suitable for metrics and tests."""

        # Do not use ``dataclasses.asdict`` here: it recursively copies the
        # provider client retained by ``candidate`` before it can be removed.
        # Besides being expensive, some SDK clients contain non-copyable locks.
        return {
            "key_id": self.key_id,
            "registration_order": self.registration_order,
            "window_attempts": self.window_attempts,
            "window_input_tokens": self.window_input_tokens,
            "window_output_tokens": self.window_output_tokens,
            "lifetime_attempts": self.lifetime_attempts,
            "in_flight": self.in_flight,
            "last_selected_at": self.last_selected_at,
            "last_success_at": self.last_success_at,
            "last_error_at": self.last_error_at,
            "cooldown_until": self.cooldown_until,
            "consecutive_errors": self.consecutive_errors,
            "last_error_code": self.last_error_code,
            "disabled": self.disabled,
            "window_started_at": self.window_started_at,
        }


class LLMCapacityError(RuntimeError):
    """No key can be leased now.

    ``retry_at`` is a monotonic timestamp when a cooldown is next expected to
    end.  It is ``None`` if every key is quarantined and waiting cannot help.
    """

    def __init__(self, message: str, *, retry_at: float | None = None) -> None:
        super().__init__(message)
        self.retry_at = retry_at


def error_status_code(error: BaseException) -> int | None:
    """Read a provider HTTP status without depending on a provider SDK."""

    response = getattr(error, "response", None)
    status = getattr(response, "status_code", None) or getattr(error, "status_code", None)
    if isinstance(status, int):
        return status

    message = str(error).lower()
    if any(
        marker in message
        for marker in (
            "api_key_invalid",
            "api key not valid",
            "invalid api key",
            "invalid authentication",
            "authentication_error",
            "unauthenticated",
            "unauthorized",
        )
    ):
        return 401
    if any(marker in message for marker in ("permission_denied", "forbidden")):
        return 403
    if any(marker in message for marker in ("resource_exhausted", "rate limit", "too many requests")):
        return 429
    for status_code in (401, 403, 408, 409, 429, 500, 502, 503, 504):
        if str(status_code) in message:
            return status_code
    return None


def _retry_after_seconds(error: BaseException) -> float | None:
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None)
    value = None
    if headers is not None:
        value = headers.get("retry-after") or headers.get("Retry-After")
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        return None


def classify_error(error: BaseException) -> ErrorPolicy:
    """Classify availability errors without penalising malformed output.

    This module intentionally recognises error shapes rather than importing
    SDK-specific exception classes.  That keeps Google and OpenAI-compatible
    providers on one policy path.
    """

    status = error_status_code(error)
    retry_after = _retry_after_seconds(error)
    if status == 401:
        return ErrorPolicy(ErrorAction.QUARANTINE, status)
    if status == 403:
        return ErrorPolicy(ErrorAction.MANUAL_REVIEW, status)
    if status == 429:
        return ErrorPolicy(ErrorAction.RATE_LIMIT, status, retry_after)
    if status == 408:
        return ErrorPolicy(ErrorAction.MEDIUM_COOLDOWN, status)
    if status in {500, 502, 503, 504}:
        return ErrorPolicy(ErrorAction.PROGRESSIVE_COOLDOWN, status)
    if status == 409:
        return ErrorPolicy(ErrorAction.SHORT_COOLDOWN, status)

    name = type(error).__name__.lower()
    message = str(error).lower()
    if "timeout" in name or "timeout" in message or "readtimeout" in name:
        return ErrorPolicy(ErrorAction.MEDIUM_COOLDOWN, status)
    if any(marker in name or marker in message for marker in ("connection", "connecterror", "dns", "reset")):
        return ErrorPolicy(ErrorAction.SHORT_COOLDOWN, status)
    return ErrorPolicy(ErrorAction.NO_PENALTY, status)


def candidate_key_id(candidate: object) -> str:
    """Return a stable, secret-free key identity for a client candidate."""

    endpoint = getattr(candidate, "endpoint", None)
    api_key = getattr(endpoint, "api_key", None)
    if api_key:
        digest = hashlib.sha256(str(api_key).encode("utf-8")).hexdigest()[:16]
        provider = getattr(endpoint, "provider", "unknown")
        # A credential/project can serve several models.  Model must never be
        # part of this identity or the same API key could be leased concurrently
        # by two model routes and bypass its shared project quota.
        return f"{provider}:{digest}"
    configured_id = getattr(endpoint, "key_id", None)
    if configured_id:
        # Unit-test fakes and redacted integrations may not expose a secret.
        # An Admin record ID is then the safest available identity.
        return str(configured_id)
    # Fakes used in unit tests may have no endpoint.  Their process identity is
    # sufficient and is never persisted outside this scheduler instance.
    return f"candidate:{id(candidate)}"


class InProcessKeyScheduler:
    """Async, fair key scheduler for one Python process/event loop.

    It is the safe fallback when Redis is disabled or unavailable.  A lease is
    held through the request, so a key cannot be selected by two concurrent
    coroutines.  Keys are chosen by current-window attempts, then selection
    time, which gives a strict fair rotation among equally loaded keys.
    """

    def __init__(
        self,
        candidates: Iterable[object] = (),
        *,
        window_seconds: float = 60.0,
        rate_limit_cooldown_seconds: float = 60.0,
        timeout_cooldown_seconds: float = 30.0,
        connection_cooldown_seconds: float = 10.0,
        lease_ttl_seconds: float = 90.0,
        name: str = "llm",
        state_loader: Callable[[list[str]], dict[str, dict[str, int | bool]]] | None = None,
    ) -> None:
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        self.name = name
        self.size = 0
        self._states: dict[str, KeyState] = {}
        self._next_registration_order = 0
        self._window_seconds = window_seconds
        self._rate_limit_cooldown_seconds = rate_limit_cooldown_seconds
        self._timeout_cooldown_seconds = timeout_cooldown_seconds
        self._connection_cooldown_seconds = connection_cooldown_seconds
        self.lease_ttl_seconds = lease_ttl_seconds
        self._state_loader = state_loader
        self._lock = asyncio.Lock()
        self._changed = asyncio.Event()
        self._register_initial(candidates)

    def _register_initial(self, candidates: Iterable[object]) -> None:
        for candidate in candidates:
            key_id = candidate_key_id(candidate)
            if key_id in self._states:
                continue
            self._states[key_id] = KeyState(
                key_id=key_id,
                candidate=candidate,
                registration_order=self._next_registration_order,
            )
            self._next_registration_order += 1
        self.size = len(self._states)

    async def register(self, candidates: Iterable[object]) -> None:
        """Add or refresh candidates without erasing counters/cooldowns."""

        async with self._lock:
            for candidate in candidates:
                key_id = candidate_key_id(candidate)
                state = self._states.get(key_id)
                if state is None:
                    self._states[key_id] = KeyState(
                        key_id=key_id,
                        candidate=candidate,
                        registration_order=self._next_registration_order,
                    )
                    self._next_registration_order += 1
                # A key may intentionally have multiple model routes.  Keep
                # the earliest configured candidate as the state fallback;
                # _acquire selects from the caller's current route view.
            self.size = len(self._states)

    def _refresh_window(self, state: KeyState, now: float) -> None:
        if now - state.window_started_at < self._window_seconds:
            return
        state.window_attempts = 0
        state.window_input_tokens = 0
        state.window_output_tokens = 0
        state.window_started_at = now

    async def _acquire(
        self,
        candidates: Iterable[object],
        *,
        excluded_key_ids: frozenset[str],
    ) -> tuple[str, object]:
        await self.register(candidates)
        candidate_for_key: dict[str, object] = {}
        for candidate in candidates:
            candidate_for_key.setdefault(candidate_key_id(candidate), candidate)
        allowed_key_ids = frozenset(candidate_for_key)
        now = time.monotonic()
        async with self._lock:
            eligible: list[KeyState] = []
            waiting_until: list[float] = []
            for state in self._states.values():
                self._refresh_window(state, now)
                if (
                    state.key_id not in allowed_key_ids
                    or state.key_id in excluded_key_ids
                    or state.disabled
                    or state.in_flight
                ):
                    continue
                if state.cooldown_until > now:
                    waiting_until.append(state.cooldown_until)
                    continue
                eligible.append(state)
            if not eligible:
                retry_at = min(waiting_until) if waiting_until else None
                raise LLMCapacityError(
                    f"No available LLM key in scheduler '{self.name}'",
                    retry_at=retry_at,
                )
            selected = min(
                eligible,
                key=lambda state: (state.window_attempts, state.last_selected_at, state.registration_order),
            )
            selected.in_flight = True
            selected.window_attempts += 1
            selected.lifetime_attempts += 1
            selected.last_selected_at = now
            logger.debug(
                "llm_key_lease_acquired scheduler=%s key_id=%s attempt_id=%s window_attempts=%s lifetime_attempts=%s",
                self.name,
                selected.key_id,
                f"{selected.key_id}:{selected.lifetime_attempts}",
                selected.window_attempts,
                selected.lifetime_attempts,
            )
            return selected.key_id, candidate_for_key[selected.key_id]

    @asynccontextmanager
    async def lease(
        self,
        candidates: Iterable[object] | None = None,
        *,
        excluded_key_ids: Iterable[str] = (),
        wait: bool = True,
    ) -> AsyncIterator[object]:
        """Lease the least-used eligible candidate for one provider request."""

        supplied = (
            tuple(candidates) if candidates is not None else tuple(state.candidate for state in self._states.values())
        )
        excluded = frozenset(excluded_key_ids)
        while True:
            try:
                key_id, candidate = await self._acquire(supplied, excluded_key_ids=excluded)
                break
            except LLMCapacityError:
                if not wait:
                    raise
                await self.wait_for_capacity(supplied, excluded_key_ids=excluded)

        try:
            yield candidate
        except BaseException as exc:
            await self.release(key_id, error=exc)
            raise
        else:
            await self.release(key_id)

    async def release(
        self,
        key_id: str,
        *,
        tokens_input: int | None = None,
        tokens_output: int | None = None,
        error: BaseException | None = None,
    ) -> None:
        now = time.monotonic()
        async with self._lock:
            state = self._states.get(key_id)
            if state is None:
                return
            self._refresh_window(state, now)
            state.in_flight = False
            if tokens_input is not None:
                state.window_input_tokens += max(0, tokens_input)
            if tokens_output is not None:
                state.window_output_tokens += max(0, tokens_output)
            if error is None:
                state.last_success_at = now
                state.consecutive_errors = 0
                state.last_error_code = None
                logger.debug(
                    "llm_key_lease_released scheduler=%s key_id=%s outcome=success",
                    self.name,
                    key_id,
                )
            else:
                self._apply_error_locked(state, error, now)
            self._changed.set()

    def _apply_error_locked(self, state: KeyState, error: BaseException, now: float) -> None:
        policy = classify_error(error)
        state.last_error_at = now
        state.last_error_code = policy.status_code
        if policy.action is ErrorAction.NO_PENALTY:
            return
        state.consecutive_errors += 1
        if policy.action is ErrorAction.QUARANTINE:
            state.disabled = True
            logger.error("LLM key quarantined after 401 key_id=%s scheduler=%s", state.key_id, self.name)
            return
        if policy.action is ErrorAction.MANUAL_REVIEW:
            state.disabled = True
            logger.error("LLM key disabled for manual review after 403 key_id=%s scheduler=%s", state.key_id, self.name)
            return
        if policy.action is ErrorAction.RATE_LIMIT:
            cooldown = max(self._rate_limit_cooldown_seconds, policy.retry_after_seconds or 0.0)
        elif policy.action is ErrorAction.MEDIUM_COOLDOWN:
            cooldown = self._timeout_cooldown_seconds
        elif policy.action is ErrorAction.SHORT_COOLDOWN:
            cooldown = self._connection_cooldown_seconds
        else:
            cooldown = min(60.0, 5.0 * 2 ** (state.consecutive_errors - 1))
        state.cooldown_until = max(state.cooldown_until, now + cooldown)
        logger.warning(
            "LLM key cooldown key_id=%s scheduler=%s action=%s cooldown_seconds=%.1f",
            state.key_id,
            self.name,
            policy.action.value,
            cooldown,
        )

    async def record_usage(
        self,
        candidate: object,
        *,
        tokens_input: int | None,
        tokens_output: int | None,
    ) -> None:
        """Attach known provider usage to the current scheduling window."""

        key_id = candidate_key_id(candidate)
        now = time.monotonic()
        async with self._lock:
            state = self._states.get(key_id)
            if state is None:
                return
            self._refresh_window(state, now)
            state.window_input_tokens += max(0, tokens_input or 0)
            state.window_output_tokens += max(0, tokens_output or 0)

    async def wait_for_capacity(
        self,
        candidates: Iterable[object] | None = None,
        *,
        excluded_key_ids: Iterable[str] = (),
    ) -> None:
        """Wait until a leased or cooling key could become selectable.

        This replaces fixed sleeps: it wakes immediately when another request
        releases a key, otherwise at the closest cooldown expiry.
        """

        if candidates is not None:
            await self.register(candidates)
        allowed_key_ids = (
            frozenset(candidate_key_id(candidate) for candidate in candidates)
            if candidates is not None
            else frozenset(self._states)
        )
        excluded = frozenset(excluded_key_ids)
        while True:
            now = time.monotonic()
            async with self._lock:
                # Clear before inspecting state while holding the same lock
                # used by ``release``.  Clearing after the scan can lose a
                # release notification in the tiny gap and wait forever.
                self._changed.clear()
                states = list(self._states.values())
                for state in states:
                    self._refresh_window(state, now)
                available = any(
                    not state.disabled
                    and not state.in_flight
                    and state.cooldown_until <= now
                    and state.key_id in allowed_key_ids
                    and state.key_id not in excluded
                    for state in states
                )
                if available:
                    return
                waiting = [
                    state.cooldown_until
                    for state in states
                    if state.key_id in allowed_key_ids
                    and not state.disabled
                    and not state.in_flight
                    and state.cooldown_until > now
                    and state.key_id not in excluded
                ]
                leased = any(
                    state.key_id in allowed_key_ids
                    and state.in_flight
                    and not state.disabled
                    and state.key_id not in excluded
                    for state in states
                )
                if not waiting and not leased:
                    raise LLMCapacityError(f"All LLM keys in scheduler '{self.name}' are disabled or excluded")
                delay = max(0.01, min(waiting) - now) if waiting else None
            try:
                if delay is None:
                    await self._changed.wait()
                else:
                    await asyncio.wait_for(self._changed.wait(), timeout=delay)
            except TimeoutError:
                pass

    async def state_for(self, candidate: object) -> dict[str, object] | None:
        """Return a secret-free snapshot for tests and diagnostics."""

        key_id = candidate_key_id(candidate)
        async with self._lock:
            state = self._states.get(key_id)
            return state.public_dict() if state else None


class RedisKeyScheduler(InProcessKeyScheduler):
    """Redis-coordinated version of :class:`InProcessKeyScheduler`.

    The selection and lease acquisition are one Lua transaction, so separate
    worker processes cannot lease the same key concurrently.  Redis is only a
    coordination layer.  With Redis enabled it fails closed when Redis is
    unavailable: falling back independently in several workers would silently
    lease the same key twice.  A local fallback remains opt-in only for an
    explicitly single-worker deployment.
    """

    _ACQUIRE_LUA = """
local now = tonumber(ARGV[1])
local window_ms = tonumber(ARGV[2])
local lease_ttl_ms = tonumber(ARGV[3])
local count = tonumber(ARGV[4])
local token = ARGV[5]
local best_index = 0
local best_attempts = nil
local best_selected = nil

for i = 1, count do
  local state_key = KEYS[(i - 1) * 2 + 1]
  local lease_key = KEYS[(i - 1) * 2 + 2]
  local disabled = redis.call('HGET', state_key, 'disabled')
  local cooldown_until = tonumber(redis.call('HGET', state_key, 'cooldown_until_ms') or '0')
  if disabled ~= '1' and cooldown_until <= now and redis.call('EXISTS', lease_key) == 0 then
    local window_started = tonumber(redis.call('HGET', state_key, 'window_started_at_ms') or tostring(now))
    local attempts = tonumber(redis.call('HGET', state_key, 'window_attempts') or '0')
    if now - window_started >= window_ms then
      window_started = now
      attempts = 0
      redis.call('HSET', state_key,
        'window_started_at_ms', window_started,
        'window_attempts', 0,
        'window_input_tokens', 0,
        'window_output_tokens', 0)
    end
    local selected = tonumber(redis.call('HGET', state_key, 'last_selected_at_ms') or '0')
    if best_index == 0 or attempts < best_attempts or (attempts == best_attempts and selected < best_selected) then
      best_index = i
      best_attempts = attempts
      best_selected = selected
    end
  end
end

if best_index == 0 then
  return false
end

local state_key = KEYS[(best_index - 1) * 2 + 1]
local lease_key = KEYS[(best_index - 1) * 2 + 2]
local lifetime = tonumber(redis.call('HGET', state_key, 'lifetime_attempts') or '0') + 1
redis.call('HSET', state_key,
  'window_attempts', best_attempts + 1,
  'lifetime_attempts', lifetime,
  'last_selected_at_ms', now)
redis.call('SET', lease_key, token, 'PX', lease_ttl_ms, 'NX')
return {ARGV[5 + best_index], tostring(best_attempts + 1), tostring(lifetime)}
"""

    _RELEASE_LUA = """
local state_key = KEYS[1]
local lease_key = KEYS[2]
local token = ARGV[1]
if redis.call('GET', lease_key) ~= token then
  return 0
end

local now = tonumber(ARGV[2])
local input_tokens = tonumber(ARGV[3])
local output_tokens = tonumber(ARGV[4])
local outcome = ARGV[5]
local action = ARGV[6]
local status_code = ARGV[7]
local cooldown_ms = tonumber(ARGV[8])

if input_tokens > 0 then redis.call('HINCRBY', state_key, 'window_input_tokens', input_tokens) end
if output_tokens > 0 then redis.call('HINCRBY', state_key, 'window_output_tokens', output_tokens) end

if outcome == 'success' then
  redis.call('HSET', state_key,
    'last_success_at_ms', now,
    'consecutive_errors', 0,
    'last_error_code', '')
else
  redis.call('HSET', state_key,
    'last_error_at_ms', now,
    'last_error_code', status_code)
  if action ~= 'no_penalty' then
    local consecutive = tonumber(redis.call('HINCRBY', state_key, 'consecutive_errors', 1))
    if action == 'quarantine' or action == 'manual_review' then
      redis.call('HSET', state_key, 'disabled', 1)
    else
      if action == 'progressive_cooldown' then
        cooldown_ms = math.min(60000, 5000 * (2 ^ (consecutive - 1)))
      end
      local current = tonumber(redis.call('HGET', state_key, 'cooldown_until_ms') or '0')
      local proposed = now + cooldown_ms
      if proposed > current then
        redis.call('HSET', state_key, 'cooldown_until_ms', proposed)
      end
    end
  end
end
redis.call('DEL', lease_key)
return 1
"""

    _USAGE_LUA = """
local state_key = KEYS[1]
local now = tonumber(ARGV[1])
local window_ms = tonumber(ARGV[2])
local input_tokens = tonumber(ARGV[3])
local output_tokens = tonumber(ARGV[4])
local window_started = tonumber(redis.call('HGET', state_key, 'window_started_at_ms') or tostring(now))
if now - window_started >= window_ms then
  redis.call('HSET', state_key,
    'window_started_at_ms', now,
    'window_attempts', 0,
    'window_input_tokens', 0,
    'window_output_tokens', 0)
end
if input_tokens > 0 then redis.call('HINCRBY', state_key, 'window_input_tokens', input_tokens) end
if output_tokens > 0 then redis.call('HINCRBY', state_key, 'window_output_tokens', output_tokens) end
return 1
"""

    _HYDRATE_LUA = """
local state_key = KEYS[1]
if redis.call('EXISTS', state_key) == 1 then
  return 0
end
redis.call('HSET', state_key,
  'window_started_at_ms', ARGV[1],
  'window_attempts', 0,
  'window_input_tokens', 0,
  'window_output_tokens', 0,
  'lifetime_attempts', 0,
  'last_selected_at_ms', ARGV[5],
  'last_success_at_ms', 0,
  'last_error_at_ms', 0,
  'cooldown_until_ms', ARGV[2],
  'consecutive_errors', ARGV[3],
  'disabled', ARGV[4])
return 1
"""

    _RENEW_LEASE_LUA = """
local lease_key = KEYS[1]
if redis.call('GET', lease_key) ~= ARGV[1] then
  return 0
end
redis.call('PEXPIRE', lease_key, ARGV[2])
return 1
"""

    def __init__(
        self,
        candidates: Iterable[object] = (),
        *,
        redis_url: str,
        client: aioredis.Redis | None = None,
        allow_local_fallback: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(candidates, **kwargs)
        self._redis_url = redis_url
        self._client = client
        self._allow_local_fallback = allow_local_fallback
        self._redis_ready: bool | None = None
        self._candidates_by_key = {
            candidate_key_id(state.candidate): state.candidate for state in self._states.values()
        }
        self._redis_hydrated_key_ids: set[str] = set()
        self._namespace = f"axiom:llm-scheduler:{self.name}"

    def _state_key(self, key_id: str) -> str:
        return f"{self._namespace}:state:{key_id}"

    def _lease_key(self, key_id: str) -> str:
        return f"{self._namespace}:lease:{key_id}"

    async def _ensure_redis(self) -> bool:
        if self._redis_ready is True and self._client is not None:
            return True
        try:
            if self._client is None:
                self._client = aioredis.from_url(
                    self._redis_url,
                    decode_responses=True,
                    socket_connect_timeout=1,
                    socket_timeout=2,
                )
            await self._client.ping()
            self._redis_ready = True
            return True
        except Exception as exc:  # Redis can fail with transport RuntimeError too.
            self._redis_ready = False
            self._client = None
            logger.warning(
                "LLM Redis scheduler unavailable; safe lease will fail closed unless local fallback was explicitly enabled "
                "scheduler=%s error=%s",
                self.name,
                exc,
            )
            return False

    async def register(self, candidates: Iterable[object]) -> None:
        values = tuple(candidates)
        await super().register(values)
        for candidate in values:
            self._candidates_by_key.setdefault(candidate_key_id(candidate), candidate)

    async def _hydrate_redis_states(self, candidates: tuple[object, ...]) -> None:
        """Seed missing Redis state from durable, secret-free Admin metadata."""

        if self._state_loader is None:
            return
        key_ids = [candidate_key_id(candidate) for candidate in candidates]
        pending = [key_id for key_id in key_ids if key_id not in self._redis_hydrated_key_ids]
        if not pending:
            return
        try:
            seeds = self._state_loader(pending)
        except Exception as exc:  # Scheduler availability must not depend on an admin-read hiccup.
            logger.warning("Could not hydrate Redis LLM scheduler state scheduler=%s error=%s", self.name, exc)
            self._redis_hydrated_key_ids.update(pending)
            return

        assert self._client is not None
        now_ms = int(time.time() * 1000)
        try:
            for key_id in pending:
                seed = seeds.get(key_id, {})
                await self._client.eval(
                    self._HYDRATE_LUA,
                    1,
                    self._state_key(key_id),
                    now_ms,
                    max(0, int(seed.get("cooldown_until_ms", 0))),
                    max(0, int(seed.get("consecutive_errors", 0))),
                    1 if seed.get("disabled", False) else 0,
                    max(0, int(seed.get("last_selected_at_ms", 0))),
                )
            self._redis_hydrated_key_ids.update(pending)
        except Exception as exc:
            # Do not mark keys hydrated on failure: another safe lease attempt
            # can retry the durable-state read after Redis recovers.
            logger.warning("Could not seed Redis LLM scheduler state scheduler=%s error=%s", self.name, exc)

    async def _redis_acquire(
        self, candidates: tuple[object, ...], excluded: frozenset[str]
    ) -> tuple[str, str, int, int] | None:
        assert self._client is not None
        selected_by_key: dict[str, object] = {}
        for candidate in candidates:
            key_id = candidate_key_id(candidate)
            if key_id not in excluded:
                selected_by_key.setdefault(key_id, candidate)
        selected = tuple(selected_by_key.values())
        if not selected:
            return None
        key_ids = tuple(candidate_key_id(candidate) for candidate in selected)
        keys = [item for key_id in key_ids for item in (self._state_key(key_id), self._lease_key(key_id))]
        token = uuid4().hex
        now_ms = int(time.time() * 1000)
        result = await self._client.eval(
            self._ACQUIRE_LUA,
            len(keys),
            *keys,
            now_ms,
            int(self._window_seconds * 1000),
            int(self.lease_ttl_seconds * 1000),
            len(key_ids),
            token,
            *key_ids,
        )
        if not result:
            return None
        if not isinstance(result, (list, tuple)) or len(result) != 3:
            raise RuntimeError(f"Unexpected Redis LLM lease result: {result!r}")
        key_id = str(result[0])
        window_attempts = int(result[1])
        lifetime_attempts = int(result[2])
        logger.debug(
            "llm_key_lease_acquired scheduler=%s key_id=%s attempt_id=%s window_attempts=%s "
            "lifetime_attempts=%s backend=redis",
            self.name,
            key_id,
            f"{key_id}:{lifetime_attempts}",
            window_attempts,
            lifetime_attempts,
        )
        return key_id, token, window_attempts, lifetime_attempts

    async def _next_redis_retry_at(self, candidates: tuple[object, ...], excluded: frozenset[str]) -> float | None:
        assert self._client is not None
        now_ms = int(time.time() * 1000)
        retry_values: list[int] = []
        usable_candidate_exists = False
        for candidate in candidates:
            key_id = candidate_key_id(candidate)
            if key_id in excluded:
                continue
            values = await self._client.hmget(self._state_key(key_id), "disabled", "cooldown_until_ms")
            disabled = values[0] == "1"
            if disabled:
                continue
            usable_candidate_exists = True
            cooldown = int(values[1] or 0)
            if cooldown > now_ms:
                retry_values.append(cooldown)
            ttl = await self._client.pttl(self._lease_key(key_id))
            if ttl > 0:
                retry_values.append(now_ms + ttl)
            elif cooldown <= now_ms:
                return time.monotonic()
        if not usable_candidate_exists:
            return None
        return time.monotonic() + max(0.01, (min(retry_values) - now_ms) / 1000) if retry_values else None

    async def _redis_release(
        self,
        key_id: str,
        token: str,
        *,
        tokens_input: int | None = None,
        tokens_output: int | None = None,
        error: BaseException | None = None,
    ) -> None:
        assert self._client is not None
        policy = classify_error(error) if error is not None else ErrorPolicy(ErrorAction.NO_PENALTY)
        cooldown_ms = 0
        if policy.action is ErrorAction.RATE_LIMIT:
            cooldown_ms = int(max(self._rate_limit_cooldown_seconds, policy.retry_after_seconds or 0) * 1000)
        elif policy.action is ErrorAction.MEDIUM_COOLDOWN:
            cooldown_ms = int(self._timeout_cooldown_seconds * 1000)
        elif policy.action is ErrorAction.SHORT_COOLDOWN:
            cooldown_ms = int(self._connection_cooldown_seconds * 1000)
        try:
            await self._client.eval(
                self._RELEASE_LUA,
                2,
                self._state_key(key_id),
                self._lease_key(key_id),
                token,
                int(time.time() * 1000),
                max(0, tokens_input or 0),
                max(0, tokens_output or 0),
                "error" if error is not None else "success",
                policy.action.value,
                policy.status_code or "",
                cooldown_ms,
            )
            logger.debug(
                "llm_key_lease_released scheduler=%s key_id=%s outcome=%s backend=redis",
                self.name,
                key_id,
                "error" if error is not None else "success",
            )
            if error is not None and policy.action in {ErrorAction.QUARANTINE, ErrorAction.MANUAL_REVIEW}:
                logger.error(
                    "LLM key disabled in Redis scheduler=%s key_id=%s action=%s",
                    self.name,
                    key_id,
                    policy.action.value,
                )
        except Exception as exc:
            self._redis_ready = False
            logger.warning("Could not release Redis LLM lease scheduler=%s key_id=%s error=%s", self.name, key_id, exc)

    async def _renew_redis_lease(self, key_id: str, token: str, stop: asyncio.Event) -> None:
        """Keep a valid request leased; TTL is then crash recovery only."""

        # A request may legitimately last as long as LLM_TIMEOUT.  Renew well
        # before expiry so a live request never becomes available to another
        # worker merely because it ran longer than the original 90-second TTL.
        interval = max(1.0, self.lease_ttl_seconds / 3)
        while True:
            try:
                await asyncio.wait_for(stop.wait(), timeout=interval)
                return
            except TimeoutError:
                pass
            try:
                assert self._client is not None
                renewed = await self._client.eval(
                    self._RENEW_LEASE_LUA,
                    1,
                    self._lease_key(key_id),
                    token,
                    int(self.lease_ttl_seconds * 1000),
                )
                if renewed:
                    logger.debug("llm_key_lease_renewed scheduler=%s key_id=%s", self.name, key_id)
                    continue
                logger.error(
                    "LLM lease ownership lost before request completed scheduler=%s key_id=%s",
                    self.name,
                    key_id,
                )
                return
            except Exception as exc:  # Existing request cannot be safely retried here.
                self._redis_ready = False
                logger.error(
                    "LLM lease renewal failed; request remains in progress scheduler=%s key_id=%s error=%s",
                    self.name,
                    key_id,
                    exc,
                )
                return

    @asynccontextmanager
    async def lease(
        self,
        candidates: Iterable[object] | None = None,
        *,
        excluded_key_ids: Iterable[str] = (),
        wait: bool = True,
    ) -> AsyncIterator[object]:
        supplied = tuple(candidates) if candidates is not None else tuple(self._candidates_by_key.values())
        excluded = frozenset(excluded_key_ids)
        await self.register(supplied)
        if not await self._ensure_redis():
            if not self._allow_local_fallback:
                raise LLMCapacityError(f"Redis scheduler '{self.name}' is unavailable; refusing an unsafe local lease")
            async with super().lease(supplied, excluded_key_ids=excluded, wait=wait) as candidate:
                yield candidate
            return

        await self._hydrate_redis_states(supplied)

        while True:
            try:
                acquired = await self._redis_acquire(supplied, excluded)
            except Exception as exc:
                self._redis_ready = False
                logger.error("Redis LLM lease acquisition failed scheduler=%s error=%s", self.name, exc)
                if not self._allow_local_fallback:
                    raise LLMCapacityError(
                        f"Redis scheduler '{self.name}' failed; refusing an unsafe local lease"
                    ) from exc
                logger.warning("Using explicitly allowed local LLM scheduler fallback=%s", self.name)
                async with super().lease(supplied, excluded_key_ids=excluded, wait=wait) as candidate:
                    yield candidate
                return
            if acquired is not None:
                key_id, token, _window_attempts, _lifetime_attempts = acquired
                candidate = next(candidate for candidate in supplied if candidate_key_id(candidate) == key_id)
                break
            if not wait:
                retry_at = await self._next_redis_retry_at(supplied, excluded)
                raise LLMCapacityError(f"No available LLM key in scheduler '{self.name}'", retry_at=retry_at)
            await self.wait_for_capacity(supplied, excluded_key_ids=excluded)

        stop_heartbeat = asyncio.Event()
        heartbeat = asyncio.create_task(
            self._renew_redis_lease(key_id, token, stop_heartbeat),
            name=f"llm-lease-renew:{self.name}:{key_id}",
        )
        try:
            yield candidate
        except BaseException as exc:
            stop_heartbeat.set()
            await heartbeat
            await self._redis_release(key_id, token, error=exc)
            raise
        else:
            stop_heartbeat.set()
            await heartbeat
            await self._redis_release(key_id, token)

    async def wait_for_capacity(
        self,
        candidates: Iterable[object] | None = None,
        *,
        excluded_key_ids: Iterable[str] = (),
    ) -> None:
        supplied = tuple(candidates) if candidates is not None else tuple(self._candidates_by_key.values())
        excluded = frozenset(excluded_key_ids)
        if not await self._ensure_redis():
            if not self._allow_local_fallback:
                raise LLMCapacityError(f"Redis scheduler '{self.name}' is unavailable; cannot wait for safe capacity")
            await super().wait_for_capacity(supplied, excluded_key_ids=excluded)
            return
        await self._hydrate_redis_states(supplied)
        while True:
            try:
                retry_at = await self._next_redis_retry_at(supplied, excluded)
            except Exception as exc:
                self._redis_ready = False
                logger.error("Redis capacity check failed scheduler=%s error=%s", self.name, exc)
                if not self._allow_local_fallback:
                    raise LLMCapacityError(f"Redis scheduler '{self.name}' failed while waiting for capacity") from exc
                await super().wait_for_capacity(supplied, excluded_key_ids=excluded)
                return
            if retry_at is None:
                raise LLMCapacityError(f"All LLM keys in scheduler '{self.name}' are disabled or excluded")
            delay = retry_at - time.monotonic()
            if delay <= 0:
                return
            # A lease may be released earlier than its TTL.  Polling the
            # dynamic next-ready deadline avoids a caller-owned fixed sleep.
            await asyncio.sleep(min(delay, 0.25))

    async def record_usage(
        self,
        candidate: object,
        *,
        tokens_input: int | None,
        tokens_output: int | None,
    ) -> None:
        if not await self._ensure_redis():
            await super().record_usage(candidate, tokens_input=tokens_input, tokens_output=tokens_output)
            return
        try:
            assert self._client is not None
            await self._client.eval(
                self._USAGE_LUA,
                1,
                self._state_key(candidate_key_id(candidate)),
                int(time.time() * 1000),
                int(self._window_seconds * 1000),
                max(0, tokens_input or 0),
                max(0, tokens_output or 0),
            )
        except Exception as exc:
            self._redis_ready = False
            logger.warning("Could not record Redis LLM usage scheduler=%s error=%s", self.name, exc)
            await super().record_usage(candidate, tokens_input=tokens_input, tokens_output=tokens_output)

    async def state_for(self, candidate: object) -> dict[str, object] | None:
        if not await self._ensure_redis():
            return await super().state_for(candidate)
        try:
            assert self._client is not None
            values = await self._client.hgetall(self._state_key(candidate_key_id(candidate)))
            if not values:
                return None
            return {
                "key_id": candidate_key_id(candidate),
                "window_attempts": int(values.get("window_attempts", 0)),
                "window_input_tokens": int(values.get("window_input_tokens", 0)),
                "window_output_tokens": int(values.get("window_output_tokens", 0)),
                "lifetime_attempts": int(values.get("lifetime_attempts", 0)),
                "last_selected_at": float(values.get("last_selected_at_ms", 0)) / 1000,
                "last_success_at": float(values.get("last_success_at_ms", 0)) / 1000,
                "last_error_at": float(values.get("last_error_at_ms", 0)) / 1000,
                "cooldown_until": float(values.get("cooldown_until_ms", 0)) / 1000,
                "consecutive_errors": int(values.get("consecutive_errors", 0)),
                "last_error_code": int(values["last_error_code"]) if values.get("last_error_code") else None,
                "disabled": values.get("disabled") == "1",
            }
        except Exception as exc:
            self._redis_ready = False
            logger.warning("Could not read Redis LLM state scheduler=%s error=%s", self.name, exc)
            return await super().state_for(candidate)


class LLMGateway:
    """Small common entry point for call paths that need a scheduler lease."""

    def __init__(self, scheduler: InProcessKeyScheduler) -> None:
        self.scheduler = scheduler

    @asynccontextmanager
    async def lease(
        self,
        candidates: Iterable[object],
        *,
        excluded_key_ids: Iterable[str] = (),
    ) -> AsyncIterator[object]:
        async with self.scheduler.lease(candidates, excluded_key_ids=excluded_key_ids) as candidate:
            yield candidate
