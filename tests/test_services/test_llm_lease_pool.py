from __future__ import annotations

import asyncio

import pytest

from src.services import llm
from src.services.llm import LLMClientCandidate, LLMClientLeasePool, LLMEndpoint


def _candidate(index: int) -> LLMClientCandidate:
    return LLMClientCandidate(
        endpoint=LLMEndpoint("xkiro", "model", f"key-{index}"),
        client=object(),
        native_schema_supported=True,
    )


@pytest.mark.asyncio
async def test_llm_lease_pool_uses_every_idle_key_before_reuse() -> None:
    pool = LLMClientLeasePool([_candidate(index) for index in range(9)])
    release = [asyncio.Event() for _ in range(10)]
    first_wave_started = asyncio.Event()
    tenth_started = asyncio.Event()
    started: list[str] = []
    in_flight: set[str] = set()

    async def worker(index: int) -> None:
        async with pool.lease() as candidate:
            key = candidate.endpoint.api_key
            assert key not in in_flight, f"{key} was leased twice concurrently"
            in_flight.add(key)
            started.append(key)
            if len(started) == 9:
                first_wave_started.set()
            if index == 9:
                tenth_started.set()
            try:
                await release[index].wait()
            finally:
                in_flight.remove(key)

    tasks = [asyncio.create_task(worker(index)) for index in range(10)]
    await asyncio.wait_for(first_wave_started.wait(), timeout=1)

    assert started == [f"key-{index}" for index in range(9)]
    assert not tenth_started.is_set(), "tenth call did not wait for an idle key"

    release[0].set()
    await asyncio.wait_for(tenth_started.wait(), timeout=1)
    assert started[9] == "key-0"

    for event in release[1:]:
        event.set()
    await asyncio.gather(*tasks)


@pytest.mark.asyncio
async def test_llm_lease_pool_counts_one_project_once_across_duplicate_model_routes() -> None:
    pool = LLMClientLeasePool(
        [
            LLMClientCandidate(
                endpoint=LLMEndpoint("google", "gemini-flash", "same-project-key"),
                client=object(),
                native_schema_supported=True,
            ),
            LLMClientCandidate(
                endpoint=LLMEndpoint("google", "gemini-pro", "same-project-key"),
                client=object(),
                native_schema_supported=True,
            ),
        ]
    )

    assert pool.size == 1
    async with pool.lease() as candidate:
        assert candidate.endpoint.model == "gemini-flash"


def test_graphrag_providers_pool_every_key_of_each_named_provider(monkeypatch) -> None:
    """RESEARCH_GRAPHRAG_PROVIDERS pools several providers for batch work while
    LLM_PROVIDER keeps pinning the single interactive route."""
    settings = llm.get_settings()
    monkeypatch.setattr(settings, "llm_provider", "xkiro", raising=False)
    monkeypatch.setattr(settings, "research_graphrag_providers", "xkiro,google", raising=False)
    monkeypatch.setattr(settings, "xkiro_api_keys", "xk-1,xk-2", raising=False)
    monkeypatch.setattr(settings, "xkiro_api_key", "", raising=False)
    monkeypatch.setattr(settings, "google_api_keys", "g-1", raising=False)
    monkeypatch.setattr(settings, "google_api_key", "", raising=False)

    endpoints = llm._graphrag_endpoints(settings)

    assert [(item.provider, item.api_key) for item in endpoints] == [
        ("xkiro", "xk-1"),
        ("xkiro", "xk-2"),
        ("google", "g-1"),
    ]
    # The interactive route is untouched by the GraphRAG-only setting.
    assert {item.provider for item in llm._configured_endpoints(settings)} == {"xkiro"}


def test_graphrag_providers_skip_an_incomplete_provider_instead_of_failing(monkeypatch) -> None:
    settings = llm.get_settings()
    monkeypatch.setattr(settings, "research_graphrag_providers", "xkiro,openai", raising=False)
    monkeypatch.setattr(settings, "xkiro_api_keys", "xk-1", raising=False)
    monkeypatch.setattr(settings, "xkiro_api_key", "", raising=False)
    monkeypatch.setattr(settings, "openai_api_keys", "", raising=False)
    monkeypatch.setattr(settings, "openai_api_key", "", raising=False)
    monkeypatch.setattr(settings, "llm_api_key", "", raising=False)

    endpoints = llm._graphrag_endpoints(settings)

    assert [item.provider for item in endpoints] == ["xkiro"]

    monkeypatch.setattr(settings, "research_graphrag_providers", "openai", raising=False)
    with pytest.raises(ValueError, match="No fully configured GraphRAG provider"):
        llm._graphrag_endpoints(settings)


def test_graphrag_providers_reject_an_unknown_provider_name(monkeypatch) -> None:
    settings = llm.get_settings()
    # "gemini" is the model family; the provider is called "google".
    monkeypatch.setattr(settings, "research_graphrag_providers", "xkiro,gemini", raising=False)

    with pytest.raises(ValueError, match="gemini"):
        llm._graphrag_endpoints(settings)


@pytest.mark.asyncio
async def test_graphrag_jobs_share_one_process_wide_pool(monkeypatch) -> None:
    candidates = [_candidate(index) for index in range(9)]
    llm._graphrag_pools.clear()
    monkeypatch.setattr(llm, "get_flat_endpoint_pool", lambda: candidates)

    first = llm.get_graphrag_lease_pool(limit=32)
    second = llm.get_graphrag_lease_pool(limit=32)

    assert first is second
    assert first.size == 9
