"""Unit contracts for fair API-key leasing; no provider HTTP is used here."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from time import time

import pytest

from src.config import Settings
from src.services import llm
from src.services.llm_scheduler import (
    ErrorAction,
    InProcessKeyScheduler,
    LLMCapacityError,
    RedisKeyScheduler,
    candidate_key_id,
    classify_error,
)


@dataclass
class _Endpoint:
    key_id: str
    provider: str = "google"
    model: str = "gemini-test"
    api_key: str = ""


@dataclass
class _Candidate:
    endpoint: _Endpoint


class _HTTPError(RuntimeError):
    def __init__(self, status_code: int) -> None:
        super().__init__(f"provider returned {status_code}")
        self.status_code = status_code


class _RedisLeaseProtocolStub:
    """Minimal Redis scripting contract without pretending to execute Lua."""

    def __init__(self) -> None:
        self.scripts: list[str] = []

    async def ping(self) -> bool:
        return True

    async def eval(self, script, numkeys, *args):
        self.scripts.append(script)
        if "local best_index = 0" in script:
            # EVAL receives state/lease KEYS before ARGV. Mirror the Redis Lua
            # multi-bulk response introduced for traceable attempt counters.
            return [args[numkeys + 5], "1", "1"]
        return 1


@pytest.mark.asyncio
async def test_least_used_key_is_selected_before_a_key_is_reused():
    candidates = [_Candidate(_Endpoint("key-a")), _Candidate(_Endpoint("key-b")), _Candidate(_Endpoint("key-c"))]
    scheduler = InProcessKeyScheduler(candidates, window_seconds=60)

    selected: list[str] = []
    for _ in range(4):
        async with scheduler.lease() as candidate:
            selected.append(candidate.endpoint.key_id)

    assert selected == ["key-a", "key-b", "key-c", "key-a"]


@pytest.mark.asyncio
async def test_concurrent_leases_never_duplicate_an_inflight_key():
    candidates = [_Candidate(_Endpoint("key-a")), _Candidate(_Endpoint("key-b"))]
    scheduler = InProcessKeyScheduler(candidates)
    entered = asyncio.Event()
    release = asyncio.Event()

    async def occupy() -> str:
        async with scheduler.lease() as candidate:
            entered.set()
            await release.wait()
            return candidate.endpoint.key_id

    first = asyncio.create_task(occupy())
    await entered.wait()
    async with scheduler.lease() as second:
        assert second.endpoint.key_id == "key-b"
    release.set()
    assert await first == "key-a"


@pytest.mark.asyncio
async def test_wait_for_capacity_wakes_when_an_inflight_lease_releases():
    candidate = _Candidate(_Endpoint("key-a"))
    scheduler = InProcessKeyScheduler([candidate])
    entered = asyncio.Event()
    release = asyncio.Event()

    async def hold_lease() -> None:
        async with scheduler.lease():
            entered.set()
            await release.wait()

    holder = asyncio.create_task(hold_lease())
    await entered.wait()
    waiter = asyncio.create_task(scheduler.wait_for_capacity())
    await asyncio.sleep(0)
    release.set()
    await asyncio.wait_for(waiter, timeout=1)
    await holder


@pytest.mark.asyncio
async def test_rate_limit_cools_one_key_and_next_attempt_rotates_to_another():
    first = _Candidate(_Endpoint("key-a"))
    second = _Candidate(_Endpoint("key-b"))
    scheduler = InProcessKeyScheduler([first, second], rate_limit_cooldown_seconds=60)

    with pytest.raises(_HTTPError):
        async with scheduler.lease() as candidate:
            assert candidate is first
            raise _HTTPError(429)

    state = await scheduler.state_for(first)
    assert state is not None
    assert state["cooldown_until"] > 0
    async with scheduler.lease() as candidate:
        assert candidate is second


@pytest.mark.asyncio
async def test_unauthorized_key_is_quarantined_for_the_runtime():
    candidate = _Candidate(_Endpoint("key-a"))
    scheduler = InProcessKeyScheduler([candidate])

    with pytest.raises(_HTTPError):
        async with scheduler.lease() as leased:
            assert leased is candidate
            raise _HTTPError(401)

    state = await scheduler.state_for(candidate)
    assert state is not None and state["disabled"] is True
    with pytest.raises(LLMCapacityError):
        async with scheduler.lease(wait=False):
            pass


def test_error_policy_is_status_specific_and_does_not_penalize_schema_errors():
    assert classify_error(_HTTPError(429)).action is ErrorAction.RATE_LIMIT
    assert classify_error(_HTTPError(408)).action is ErrorAction.MEDIUM_COOLDOWN
    assert classify_error(_HTTPError(503)).action is ErrorAction.PROGRESSIVE_COOLDOWN
    assert classify_error(_HTTPError(403)).action is ErrorAction.MANUAL_REVIEW
    assert classify_error(ValueError("invalid response schema")).action is ErrorAction.NO_PENALTY


def test_same_api_key_for_two_models_has_one_project_identity():
    first = _Candidate(_Endpoint("", model="gemini-flash", api_key="shared-project-key"))
    second = _Candidate(_Endpoint("", model="gemini-pro", api_key="shared-project-key"))

    assert candidate_key_id(first) == candidate_key_id(second)


@pytest.mark.asyncio
async def test_duplicate_project_routes_keep_first_route_but_one_shared_lease():
    first = _Candidate(_Endpoint("", model="gemini-flash", api_key="shared-project-key"))
    second = _Candidate(_Endpoint("", model="gemini-pro", api_key="shared-project-key"))
    scheduler = InProcessKeyScheduler([first, second])

    assert scheduler.size == 1
    async with scheduler.lease([first, second]) as candidate:
        assert candidate is first


@pytest.mark.asyncio
async def test_redis_lease_accepts_traceable_lua_acquire_result():
    candidate = _Candidate(_Endpoint("key-a"))
    client = _RedisLeaseProtocolStub()
    scheduler = RedisKeyScheduler([candidate], redis_url="redis://unused", client=client, name="redis-contract")

    async with scheduler.lease() as leased:
        assert leased is candidate

    assert any("local best_index = 0" in script for script in client.scripts)
    assert any("local state_key = KEYS[1]" in script for script in client.scripts)


def test_redis_restart_state_loader_reserves_a_recently_leased_admin_key(monkeypatch):
    candidate = _Candidate(_Endpoint("key_admin", api_key="admin-project-key"))
    project_id = candidate_key_id(candidate)
    now_ms = int(time() * 1000)

    class _Repository:
        def scheduler_key_states(self, key_ids):
            assert key_ids == ["key_admin"]
            return {
                "key_admin": {
                    "disabled": False,
                    "consecutive_errors": 0,
                    "cooldown_until_ms": 0,
                    "last_selected_at_ms": now_ms,
                    "last_used_at_ms": now_ms,
                }
            }

    settings = Settings(
        _env_file=None,
        llm_scheduler_lease_ttl_seconds=90,
        llm_timeout=60,
    )
    monkeypatch.setattr(llm, "_admin_project_route_ids", {})
    llm._register_admin_scheduler_identities([candidate])
    monkeypatch.setattr(llm, "get_model_configuration_repository", lambda: _Repository())
    monkeypatch.setattr(llm, "get_settings", lambda: settings)

    state = llm._load_admin_scheduler_states([project_id])[project_id]

    assert state["cooldown_until_ms"] >= now_ms + 89_000
