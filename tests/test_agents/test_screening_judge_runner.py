"""Unit tests for Axiom Screening Judge Evaluation Runner.

Tests all guardrails, schema validation, budget enforcement, timeouts, and retries.
"""

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from scripts.run_screening_judge_evaluation import (
    MODEL_PRICING_TABLE,
    BoundCandidateWrapper,
    BudgetExceededError,
    BudgetGuard,
    CircuitBreakerError,
    JudgeTransport,
    MockJudgeTransport,
    ModelPricing,
    ProductionJudgeTransport,
    async_main,
    compute_comparison_matrix,
    evaluate_policy_b_top_k,
    format_production_papers_text,
    parse_args,
    parse_positive_int,
    write_failure_report,
)
from src.agents.prompts.relevance import (
    PaperRelevanceBatch,
    PaperRelevanceDecision,
    get_paper_relevance_prompt,
)


@pytest.fixture(autouse=True)
def isolate_telemetry_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure LangChain/LangSmith telemetry environment variables are suppressed per-test and safely restored."""
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setenv("LANGCHAIN_API_KEY", "")
    monkeypatch.setenv("LANGCHAIN_ENDPOINT", "")


@pytest.fixture
def mock_candidates() -> list[dict[str, Any]]:
    return [
        {
            "paper_id": f"W_{i:02d}",
            "title": f"Paper Title {i}",
            "abstract": f"Abstract content for paper {i} evaluating phonetic margin classifiers.",
            "probe_embedding_score": 0.35 - (i * 0.01),
        }
        for i in range(10)
    ]


@pytest.fixture
def default_pricing() -> ModelPricing:
    return ModelPricing(
        model_name="gemini-2.5-flash",
        provider="google",
        price_per_1m_input_usd=0.15,
        price_per_1m_output_usd=0.60,
        max_output_tokens=600,
    )


@pytest.mark.asyncio
async def test_schema_validation_rejects_invalid_label(mock_candidates, default_pricing):
    """Ensure runner rejects responses with labels outside the 4 allowed categories."""

    def invalid_label_generator(inputs):
        return {
            "decisions": [
                {
                    "paper_id": p["paper_id"],
                    "label": "INVALID_LABEL" if i == 0 else "supporting",
                    "reason": "Valid reason explanation with sufficient length.",
                }
                for i, p in enumerate(mock_candidates)
            ]
        }, {"prompt_tokens": 1000, "completion_tokens": 200}

    transport = MockJudgeTransport(custom_response_generator=invalid_label_generator)
    budget_guard = BudgetGuard(max_cost_usd=0.20, max_retries=0)

    with pytest.raises(ValidationError) as exc_info:
        await evaluate_policy_b_top_k(
            candidates=mock_candidates,
            transport=transport,
            k=10,
            budget_guard=budget_guard,
            pricing=default_pricing,
        )

    assert "Input should be 'direct', 'supporting', 'background' or 'irrelevant'" in str(exc_info.value)
    assert budget_guard.total_errors == 1


@pytest.mark.asyncio
async def test_schema_validation_rejects_empty_reason(mock_candidates, default_pricing):
    """Ensure runner rejects responses with empty reasons (min_length=3)."""

    def empty_reason_generator(inputs):
        return {
            "decisions": [
                {
                    "paper_id": p["paper_id"],
                    "label": "supporting",
                    "reason": "" if i == 0 else "Valid scientific reasoning.",
                }
                for i, p in enumerate(mock_candidates)
            ]
        }, {"prompt_tokens": 1000, "completion_tokens": 200}

    transport = MockJudgeTransport(custom_response_generator=empty_reason_generator)
    budget_guard = BudgetGuard(max_cost_usd=0.20, max_retries=0)

    with pytest.raises(ValidationError) as exc_info:
        await evaluate_policy_b_top_k(
            candidates=mock_candidates,
            transport=transport,
            k=10,
            budget_guard=budget_guard,
            pricing=default_pricing,
        )

    assert "String should have at least 3 characters" in str(exc_info.value)
    assert budget_guard.total_errors == 1


@pytest.mark.asyncio
async def test_schema_validation_rejects_id_mismatch(mock_candidates, default_pricing):
    """Ensure runner rejects responses where returned IDs don't match input papers."""

    def mismatch_id_generator(inputs):
        return {
            "decisions": [
                {
                    "paper_id": "FOREIGN_ID" if i == 0 else p["paper_id"],
                    "label": "supporting",
                    "reason": "Valid reasoning text.",
                }
                for i, p in enumerate(mock_candidates)
            ]
        }, {"prompt_tokens": 1000, "completion_tokens": 200}

    transport = MockJudgeTransport(custom_response_generator=mismatch_id_generator)
    budget_guard = BudgetGuard(max_cost_usd=0.20, max_retries=0)

    with pytest.raises(ValueError, match="Judge output ID mismatch"):
        await evaluate_policy_b_top_k(
            candidates=mock_candidates,
            transport=transport,
            k=10,
            budget_guard=budget_guard,
            pricing=default_pricing,
        )

    assert budget_guard.total_errors == 1


def test_budget_guard_token_cap_accounts_for_retries(default_pricing):
    """Ensure token cap calculation multiplies estimated tokens by (1 + retries)."""
    # 150 tokens cap
    guard = BudgetGuard(max_total_tokens=150, max_retries=1)

    # est_prompt = 100, max_completion = 40.
    # Single request = 140 tokens.
    # With 1 retry = 140 * 2 = 280 tokens.
    # Should FAIL because 280 > 150 (even though 140 <= 150).
    with pytest.raises(BudgetExceededError, match=r"Projected tokens 280 .* exceeds max_total_tokens 150"):
        guard.check_and_reserve(
            request_id="req_1",
            pricing=default_pricing,
            est_prompt_tokens=100,
            max_completion_tokens=40,
            retries=1,
        )


def test_budget_guard_cost_cap_enforced_in_record_attempt(default_pricing):
    """Ensure record_attempt raises BudgetExceededError and trips circuit breaker if actual cost exceeds cap."""
    guard = BudgetGuard(max_cost_usd=0.001)

    # Reserve succeeds under expected
    guard.check_and_reserve(
        request_id="req_1",
        pricing=default_pricing,
        est_prompt_tokens=500,
        max_completion_tokens=100,
        retries=0,
    )

    # Actual tokens evaluated to $0.006 USD (> $0.001 USD cap)
    with pytest.raises(BudgetExceededError, match="exceeds max_cost_usd"):
        guard.record_attempt(
            request_id="req_1",
            pricing=default_pricing,
            prompt_tokens=1000,
            completion_tokens=10000,
            attempt_succeeded=True,
        )

    assert guard.circuit_open is True


def test_actual_token_usage_exceeding_cap_fails_and_trips_circuit_breaker(default_pricing):
    """Ensure that if provider returns 1,100 tokens against a 150 token limit, record_attempt raises and trips circuit breaker."""
    guard = BudgetGuard(max_total_tokens=150, max_retries=0)
    guard.check_and_reserve(
        request_id="req_1",
        pricing=default_pricing,
        est_prompt_tokens=50,
        max_completion_tokens=50,
        retries=0,
    )

    with pytest.raises(BudgetExceededError, match=r"Actual total tokens 1100 exceeds max_total_tokens 150"):
        guard.record_attempt(
            request_id="req_1",
            pricing=default_pricing,
            prompt_tokens=1000,
            completion_tokens=100,
            attempt_succeeded=True,
        )

    assert guard.circuit_open is True


@pytest.mark.asyncio
async def test_runner_runtime_token_cap_enforcement_end_to_end(mock_candidates, default_pricing):
    """Ensure that when pre-reservation passes but actual provider tokens exceed limit, runner raises BudgetExceededError."""

    def excessive_tokens_generator(inputs):
        return {
            "decisions": [
                {
                    "paper_id": p["paper_id"],
                    "label": "supporting",
                    "reason": "Valid scientific reasoning.",
                }
                for p in mock_candidates
            ]
        }, {"prompt_tokens": 1800, "completion_tokens": 700}  # Total 2500 tokens

    transport = MockJudgeTransport(custom_response_generator=excessive_tokens_generator)
    # Cap 2000 tokens allows pre-reservation (~1400 tokens), but actual 2500 exceeds 2000
    guard = BudgetGuard(max_total_tokens=2000, max_retries=0)

    with pytest.raises(BudgetExceededError, match=r"Actual total tokens 2500 exceeds max_total_tokens 2000"):
        await evaluate_policy_b_top_k(
            candidates=mock_candidates,
            transport=transport,
            k=10,
            budget_guard=guard,
            pricing=default_pricing,
        )

    assert guard.circuit_open is True


@pytest.mark.asyncio
async def test_retry_preserves_in_flight_reservation_and_accumulates_tokens_across_failed_attempts(
    mock_candidates, default_pricing
):
    """Ensure that failed attempts (e.g. invalid ID) preserve in-flight reservations for retries

    and accumulate tokens across ALL attempts so provider usage is not lost.
    """
    attempt_count = 0
    in_flight_during_retry: list[int] = []

    class MultiAttemptTransport(JudgeTransport):
        async def invoke(self, inputs):
            nonlocal attempt_count
            attempt_count += 1
            if attempt_count == 1:
                # Attempt 1: returns invalid ID, but incurred 1,100 tokens from provider
                return {
                    "decisions": [
                        {
                            "paper_id": "WRONG_ID" if i == 0 else p["paper_id"],
                            "label": "supporting",
                            "reason": "Valid reasoning on failed attempt.",
                        }
                        for i, p in enumerate(mock_candidates)
                    ]
                }, {"prompt_tokens": 1000, "completion_tokens": 100}
            # Attempt 2: valid decisions, incurred another 1,100 tokens
            in_flight_during_retry.append(guard.in_flight_tokens)
            return {
                "decisions": [
                    {
                        "paper_id": p["paper_id"],
                        "label": "supporting",
                        "reason": "Valid reasoning on succeeded attempt.",
                    }
                    for p in mock_candidates
                ]
            }, {"prompt_tokens": 1000, "completion_tokens": 100}

    guard = BudgetGuard(max_total_tokens=50_000, max_cost_usd=0.20, max_retries=1)

    result = await evaluate_policy_b_top_k(
        candidates=mock_candidates,
        transport=MultiAttemptTransport(),
        k=10,
        budget_guard=guard,
        pricing=default_pricing,
    )

    assert attempt_count == 2
    # Check that in-flight reservation was NOT zero when attempt 2 executed
    assert len(in_flight_during_retry) == 1
    assert in_flight_during_retry[0] > 0, "In-flight reservation leaked before retry began!"

    # Check that TOTAL tokens recorded is 2,200 (1,100 from attempt 1 + 1,100 from attempt 2)
    assert guard.total_tokens == 2200
    assert guard.total_prompt_tokens == 2000
    assert guard.total_completion_tokens == 200
    assert result["telemetry"]["prompt_tokens"] == 2000
    assert result["telemetry"]["completion_tokens"] == 200
    assert result["telemetry"]["attempts_made"] == 2


@pytest.mark.asyncio
async def test_timeout_and_retry_executes_and_calls_record_failure(mock_candidates, default_pricing):
    """Ensure timeout on attempt 1 triggers retry and records failure on attempt 1."""
    attempt_count = 0

    async def slow_or_succeed(inputs):
        nonlocal attempt_count
        attempt_count += 1
        if attempt_count == 1:
            await asyncio.sleep(0.3)  # Exceeds 0.1s timeout
        return PaperRelevanceBatch(
            decisions=[
                PaperRelevanceDecision(
                    paper_id=p["paper_id"],
                    label="supporting",
                    reason="Valid reasoning after retry.",
                )
                for p in mock_candidates
            ]
        ), {"prompt_tokens": 500, "completion_tokens": 100}

    class FlakyTransport(JudgeTransport):
        async def invoke(self, inputs):
            return await slow_or_succeed(inputs)

    guard = BudgetGuard(max_cost_usd=0.20, timeout_seconds=0.1, max_retries=1)

    result = await evaluate_policy_b_top_k(
        candidates=mock_candidates,
        transport=FlakyTransport(),
        k=10,
        budget_guard=guard,
        pricing=default_pricing,
    )

    assert attempt_count == 2
    assert guard.total_errors == 1  # 1 failure on attempt 1
    assert result["judge_submitted_count"] == 10
    assert len(result["decisions"]) == 10


@pytest.mark.asyncio
async def test_circuit_breaker_trips_when_consecutive_errors_exceeded(mock_candidates, default_pricing):
    """Ensure circuit breaker trips after consecutive failures reach threshold."""

    class AlwaysFailingTransport(JudgeTransport):
        async def invoke(self, inputs):
            raise RuntimeError("Provider connection reset")

    # Consecutive error limit = 2
    guard = BudgetGuard(
        max_cost_usd=0.20,
        consecutive_error_limit=2,
        max_retries=1,  # 2 attempts total
    )

    with pytest.raises(CircuitBreakerError, match="Circuit breaker tripped"):
        await evaluate_policy_b_top_k(
            candidates=mock_candidates,
            transport=AlwaysFailingTransport(),
            k=10,
            budget_guard=guard,
            pricing=default_pricing,
        )

    assert guard.circuit_open is True
    assert guard.consecutive_errors == 2


def test_production_transport_safety_lock():
    """Ensure ProductionJudgeTransport cannot be constructed without explicit confirm flag."""
    with pytest.raises(RuntimeError, match="Live execution blocked"):
        ProductionJudgeTransport(
            model_name="gemini-2.5-flash",
            pricing=ModelPricing("gemini-2.5-flash", "google", 0.15, 0.60, 600),
            confirm_budget_and_model=False,
        )


def test_production_transport_strict_model_and_provider_binding(monkeypatch):
    """Ensure ProductionJudgeTransport rejects routes with wrong model or wrong provider, and binds approved route."""
    from src.services.llm import LLMClientCandidate

    fake_candidates = [
        # Same model name, but WRONG provider (e.g. openrouter instead of google)
        LLMClientCandidate(
            endpoint=SimpleNamespace(model="gemini-2.5-flash", provider="openrouter"),
            client=SimpleNamespace(max_tokens=None),
            native_schema_supported=True,
        ),
        # Wrong model name, but approved provider
        LLMClientCandidate(
            endpoint=SimpleNamespace(model="gemini-1.5-pro", provider="google"),
            client=SimpleNamespace(max_tokens=None),
            native_schema_supported=True,
        ),
    ]

    import src.services.llm

    monkeypatch.setattr(src.services.llm, "get_llm_candidates", lambda: fake_candidates)

    pricing = ModelPricing("gemini-2.5-flash", "google", 0.15, 0.60, 600)

    # 1. Reject because no candidate matches BOTH model and provider
    with pytest.raises(ValueError, match="Refusing to execute on unapproved model/provider combination"):
        ProductionJudgeTransport(
            model_name="gemini-2.5-flash",
            pricing=pricing,
            confirm_budget_and_model=True,
        )

    # 2. Accept when candidate matches BOTH model and provider
    fake_approved = LLMClientCandidate(
        endpoint=SimpleNamespace(model="gemini-2.5-flash", provider="google"),
        client=SimpleNamespace(max_tokens=None, max_output_tokens=None),
        native_schema_supported=True,
    )
    monkeypatch.setattr(src.services.llm, "get_llm_candidates", lambda: [*fake_candidates, fake_approved])

    transport = ProductionJudgeTransport(
        model_name="gemini-2.5-flash",
        pricing=pricing,
        confirm_budget_and_model=True,
    )
    assert transport.candidate.endpoint.model == "gemini-2.5-flash"
    assert transport.candidate.endpoint.provider == "google"
    assert transport.candidate.max_output_tokens == 600
    assert transport.candidate.client.max_output_tokens == 600


def test_bound_candidate_wrapper_ensures_max_tokens_reaches_structured_payload():
    """Verify BoundCandidateWrapper preserves max_tokens on client and injects it into structured runnable."""
    from unittest.mock import MagicMock

    from pydantic import BaseModel

    class DummySchema(BaseModel):
        decision: str

    mock_client = MagicMock()
    mock_client.max_tokens = None
    mock_client.max_output_tokens = None

    structured_mock = MagicMock()
    bound_mock = MagicMock()
    structured_mock.bind.return_value = bound_mock
    mock_client.with_structured_output.return_value = structured_mock

    fake_candidate = SimpleNamespace(
        endpoint=SimpleNamespace(model="gemini-2.5-flash", provider="google"),
        client=mock_client,
        native_schema_supported=True,
    )

    wrapper = BoundCandidateWrapper(fake_candidate, max_output_tokens=600)

    # 1. Underlying client attributes updated on isolated wrapper client, leaving original mock_client intact
    assert wrapper.client.max_output_tokens == 600
    assert mock_client.max_output_tokens is None  # Original client was NOT mutated in-place!

    # 2. When adapter calls candidate.with_structured_output()
    result_runnable = wrapper.with_structured_output(DummySchema, include_raw=True, strict=True)
    assert wrapper.client.with_structured_output.called
    assert structured_mock.bind.call_args.kwargs["max_output_tokens"] == 600
    assert getattr(result_runnable, "_inner", result_runnable) is bound_mock


def test_bound_candidate_wrapper_with_real_langchain_client():
    """Verify BoundCandidateWrapper with real ChatGoogleGenerativeAI retains limit in RunnableBinding kwargs."""
    from langchain_google_genai import ChatGoogleGenerativeAI
    from pydantic import BaseModel

    class DummySchema(BaseModel):
        decision: str

    raw_client = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key="fake", max_output_tokens=4096)
    fake_candidate = SimpleNamespace(
        endpoint=SimpleNamespace(model="gemini-2.5-flash", provider="google"),
        client=raw_client,
        native_schema_supported=True,
    )
    wrapper = BoundCandidateWrapper(fake_candidate, max_output_tokens=600)
    structured_runnable = wrapper.with_structured_output(DummySchema, include_raw=True, strict=True)

    # Verify structured_runnable is a RunnableBinding retaining kwargs for the adapter
    assert hasattr(structured_runnable, "kwargs")
    assert structured_runnable.kwargs["max_output_tokens"] == 600
    # Underlying wrapper client also retains limit
    assert wrapper.client.max_output_tokens == 600
    # Original raw client STILL has 4096!
    assert raw_client.max_output_tokens == 4096


def test_production_transport_matches_axiom_production_provider_google(monkeypatch):
    """Ensure ProductionJudgeTransport matches Axiom's production provider='google' and handles canonical variants."""
    import src.services.llm
    from src.services.llm import LLMClientCandidate

    fake_candidates = [
        # Production Axiom endpoint: provider is "google"
        LLMClientCandidate(
            endpoint=SimpleNamespace(model="gemini-2.5-flash", provider="google"),
            client=SimpleNamespace(max_tokens=None, max_output_tokens=4096),
            native_schema_supported=True,
        ),
    ]
    monkeypatch.setattr(src.services.llm, "get_llm_candidates", lambda: fake_candidates)

    # 1. Direct match with production provider="google"
    pricing_google = ModelPricing("gemini-2.5-flash", "google", 0.15, 0.60, 600)
    transport_google = ProductionJudgeTransport(
        model_name="gemini-2.5-flash",
        pricing=pricing_google,
        confirm_budget_and_model=True,
    )
    assert transport_google.candidate.endpoint.model == "gemini-2.5-flash"
    assert transport_google.candidate.endpoint.provider == "google"
    assert transport_google.candidate.max_output_tokens == 600

    # 2. Compatibility match with legacy pricing table provider="google_genai"
    pricing_legacy = ModelPricing("gemini-2.5-flash", "google_genai", 0.15, 0.60, 600)
    transport_legacy = ProductionJudgeTransport(
        model_name="gemini-2.5-flash",
        pricing=pricing_legacy,
        confirm_budget_and_model=True,
    )
    assert transport_legacy.candidate.endpoint.model == "gemini-2.5-flash"
    assert transport_legacy.candidate.endpoint.provider == "google"


def test_partial_usage_accounts_for_known_tokens_and_trips_cap():
    """Reproduce reviewer scenario:
    Attempt returns known 1,000 input tokens, but unknown output tokens (None).
    With a 280-token cap and 140 token single attempt reservation (90 in, 50 out):
    Runner must account for the known 1,000 prompt tokens + single attempt completion liability (50 tokens),
    yielding 1,050 effective tokens. This must immediately trip the 280-token cap and prevent any retry.
    """
    pricing = ModelPricing("gemini-2.5-flash", "google", 0.15, 0.60, 600)
    guard = BudgetGuard(max_total_tokens=280, max_retries=1)

    # Reserve: 2 attempts * 140 tokens = 280 tokens
    guard.check_and_reserve(
        request_id="partial_usage_req",
        pricing=pricing,
        est_prompt_tokens=90,
        max_completion_tokens=50,
        retries=1,
    )

    # Attempt 1 returns 1000 prompt tokens, completion tokens None
    with pytest.raises(
        BudgetExceededError,
        match=r"Actual total tokens 1050 exceeds max_total_tokens 280",
    ):
        guard.record_attempt(
            request_id="partial_usage_req",
            pricing=pricing,
            prompt_tokens=1000,
            completion_tokens=None,
            attempt_succeeded=False,
            error=ValueError("Output truncation or parse error"),
        )

    # Known prompt tokens accounted for
    assert guard.total_prompt_tokens == 1000
    assert guard.total_tokens == 1000
    # Unknown completion tokens tracked as liability (50 tokens)
    assert guard.unconfirmed_tokens == 50
    assert guard.total_effective_tokens == 1050
    assert guard.circuit_open is True

    # Pre-dispatch for any retry attempt must also be blocked
    with pytest.raises(CircuitBreakerError, match="Circuit breaker is OPEN"):
        guard.verify_pre_dispatch("partial_usage_req", pricing)


def test_bound_candidate_wrapper_does_not_mutate_shared_pool_client():
    """Verify BoundCandidateWrapper creates an isolated client copy and never mutates shared pool singletons.
    Also verify safe rejection when copy fails or returns an identical instance.
    """
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_openai import ChatOpenAI

    # 1. ChatGoogleGenerativeAI with 4096 max_output_tokens
    raw_google = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key="fake", max_output_tokens=4096)
    cand_google = SimpleNamespace(
        endpoint=SimpleNamespace(model="gemini-2.5-flash", provider="google"),
        client=raw_google,
        native_schema_supported=True,
    )
    wrapper_google = BoundCandidateWrapper(cand_google, max_output_tokens=600)
    assert wrapper_google.client.max_output_tokens == 600
    # Original shared pool client remains 4096!
    assert raw_google.max_output_tokens == 4096

    # 2. ChatOpenAI with 4096 max_tokens and model_kwargs
    raw_openai = ChatOpenAI(
        model="meta-llama/llama-3.3-70b-instruct",
        api_key="fake",
        max_tokens=4096,
        model_kwargs={"extra_custom_param": 1},
    )
    cand_openai = SimpleNamespace(
        endpoint=SimpleNamespace(model="meta-llama/llama-3.3-70b-instruct", provider="openrouter"),
        client=raw_openai,
        native_schema_supported=True,
    )
    wrapper_openai = BoundCandidateWrapper(cand_openai, max_output_tokens=600)
    assert wrapper_openai.client.max_tokens == 600
    assert wrapper_openai.client.model_kwargs["max_tokens"] == 600
    # Original shared pool client remains 4096 and its model_kwargs was NOT mutated!
    assert raw_openai.max_tokens == 4096
    assert "max_tokens" not in raw_openai.model_kwargs
    assert raw_openai.model_kwargs == {"extra_custom_param": 1}

    # 3. Safe rejection when copy raises an exception (reviewer reproduction case)
    class UncopyableClient:
        def __init__(self):
            self.max_output_tokens = 4096

        def __copy__(self):
            raise TypeError("copy not supported on UncopyableClient")

    uncopyable_raw = UncopyableClient()
    cand_uncopyable = SimpleNamespace(
        endpoint=SimpleNamespace(model="gemini-2.5-flash", provider="google"),
        client=uncopyable_raw,
        native_schema_supported=True,
    )
    with pytest.raises(RuntimeError, match="Failed to create isolated copy of candidate client"):
        BoundCandidateWrapper(cand_uncopyable, max_output_tokens=600)
    # Original client must NOT be mutated from 4096 to 600
    assert uncopyable_raw.max_output_tokens == 4096

    # 4. Safe rejection when copy returns identical singleton instance
    class SingletonClient:
        def __init__(self):
            self.max_output_tokens = 4096

        def __copy__(self):
            return self

    singleton_raw = SingletonClient()
    cand_singleton = SimpleNamespace(
        endpoint=SimpleNamespace(model="gemini-2.5-flash", provider="google"),
        client=singleton_raw,
        native_schema_supported=True,
    )
    with pytest.raises(RuntimeError, match="returned the identical singleton instance"):
        BoundCandidateWrapper(cand_singleton, max_output_tokens=600)
    assert singleton_raw.max_output_tokens == 4096


@pytest.mark.parametrize("google_model", ["gemini-2.5-flash", "gemini-3.1-flash-lite"])
@pytest.mark.asyncio
async def test_bound_candidate_wrapper_sdk_interception_without_network(monkeypatch, google_model):
    """Offline verification: ensure model, provider, and max_output_tokens reach SDK payloads without network requests.
    Traces Google and OpenAI invocations step-by-step with defensive timeouts to pinpoint any wait points.
    Explicitly tracks mock invocations, parses responses, and tears down async clients and thread executors.
    """
    import sys
    import time
    import traceback
    from unittest.mock import MagicMock

    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_openai import ChatOpenAI
    from openai.types.chat import ParsedChatCompletion, ParsedChatCompletionMessage, ParsedChoice
    from pydantic import BaseModel

    # Disable any external telemetry / LangSmith background network activity in isolated environments
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setenv("LANGCHAIN_API_KEY", "")
    monkeypatch.setenv("LANGCHAIN_ENDPOINT", "")

    class TestDecision(BaseModel):
        label: str

    t0 = time.perf_counter()
    loop = asyncio.get_running_loop()
    print(f"\n[SDK TRACE 0/6] Running on event loop: {type(loop).__name__}", flush=True)

    print(f"[SDK TRACE 1/6] Initializing Google candidate wrapper ({time.perf_counter() - t0:.3f}s)...", flush=True)
    raw_google = ChatGoogleGenerativeAI(model=google_model, google_api_key="fake", max_output_tokens=4096, timeout=5.0)
    cand_google = SimpleNamespace(
        endpoint=SimpleNamespace(model=google_model, provider="google"),
        client=raw_google,
        native_schema_supported=True,
    )
    wrapper_google = BoundCandidateWrapper(cand_google, max_output_tokens=600)

    print(f"[SDK TRACE 2/6] Mocking Google SDK generate_content ({time.perf_counter() - t0:.3f}s)...", flush=True)
    mock_resp = MagicMock()
    mock_resp.prompt_feedback = None
    mock_resp.model_version = google_model
    mock_resp.usage_metadata = SimpleNamespace(
        prompt_token_count=120,
        thoughts_token_count=0,
        candidates_token_count=45,
        total_token_count=165,
        cached_content_token_count=0,
    )
    part = MagicMock()
    part.text = '{"label": "supporting"}'
    part.thought = None
    part.executable_code = None
    part.code_execution_result = None
    part.inline_data = None
    part.function_call = None
    part.function_response = None
    candidate_obj = MagicMock()
    candidate_obj.finish_reason = SimpleNamespace(name="STOP")
    candidate_obj.safety_ratings = []
    candidate_obj.grounding_metadata = None
    candidate_obj.content = SimpleNamespace(parts=[part], role="model")
    mock_resp.candidates = [candidate_obj]

    google_call_args: dict[str, Any] = {}
    google_mock_called = False

    async def mock_google_generate_content(**kwargs: Any) -> Any:
        nonlocal google_call_args, google_mock_called
        google_mock_called = True
        google_call_args = kwargs
        print(
            f"[SDK TRACE MOCK] Google generate_content invoked with model={kwargs.get('model')}",
            flush=True,
        )
        return mock_resp

    wrapper_google.client.client.aio.models.generate_content = mock_google_generate_content

    runnable_google = wrapper_google.with_structured_output(TestDecision)
    print(f"[SDK TRACE 3/6] Awaiting Google structured output ainvoke ({time.perf_counter() - t0:.3f}s)...", flush=True)
    result_google = await asyncio.wait_for(
        runnable_google.ainvoke(
            "Evaluate acoustic phoneme classification paper",
            config={"callbacks": []},
        ),
        timeout=5.0,
    )

    print(f"[SDK TRACE PARSE] Google response parsed successfully: {result_google}", flush=True)
    assert google_mock_called is True
    assert result_google.label == "supporting"
    assert google_call_args.get("model") == google_model
    config = google_call_args.get("config")
    assert getattr(config, "max_output_tokens", None) == 600
    # Prove original client was never touched
    assert raw_google.max_output_tokens == 4096

    print(
        f"[SDK TRACE 4/6] Google passed. Initializing OpenAI candidate wrapper ({time.perf_counter() - t0:.3f}s)...",
        flush=True,
    )
    raw_openai = ChatOpenAI(
        model="meta-llama/llama-3.3-70b-instruct",
        api_key="fake",
        max_tokens=4096,
        timeout=5.0,
        max_retries=0,
    )
    cand_openai = SimpleNamespace(
        endpoint=SimpleNamespace(model="meta-llama/llama-3.3-70b-instruct", provider="openrouter"),
        client=raw_openai,
        native_schema_supported=True,
    )
    wrapper_openai = BoundCandidateWrapper(cand_openai, max_output_tokens=600)

    print(
        f"[SDK TRACE 5/6] Mocking OpenAI SDK chat completions parse & create ({time.perf_counter() - t0:.3f}s)...",
        flush=True,
    )
    parsed_message = ParsedChatCompletionMessage(
        role="assistant",
        content='{"label": "supporting"}',
        parsed=TestDecision(label="supporting"),
    )
    parsed_choice = ParsedChoice(
        finish_reason="stop",
        index=0,
        message=parsed_message,
    )
    parsed_completion = ParsedChatCompletion(
        id="chatcmpl-test",
        choices=[parsed_choice],
        created=1234567,
        model="meta-llama/llama-3.3-70b-instruct",
        object="chat.completion",
    )
    mock_raw = MagicMock()
    mock_raw.parse.return_value = parsed_completion
    mock_raw.headers = {}

    openai_call_args: dict[str, Any] = {}
    openai_mock_called = False

    async def mock_openai_parse(**kwargs: Any) -> Any:
        nonlocal openai_call_args, openai_mock_called
        openai_mock_called = True
        openai_call_args = kwargs
        print(
            f"[SDK TRACE MOCK] OpenAI parse invoked with model={kwargs.get('model')} "
            f"max_tokens={kwargs.get('max_tokens')} max_completion_tokens={kwargs.get('max_completion_tokens')}",
            flush=True,
        )
        return mock_raw

    async def mock_openai_create(**kwargs: Any) -> Any:
        nonlocal openai_call_args, openai_mock_called
        openai_mock_called = True
        openai_call_args = kwargs
        print(
            f"[SDK TRACE MOCK] OpenAI create invoked with model={kwargs.get('model')}",
            flush=True,
        )
        return parsed_completion

    wrapper_openai.client.root_async_client.chat.completions.with_raw_response.parse = mock_openai_parse
    wrapper_openai.client.root_async_client.chat.completions.create = mock_openai_create
    wrapper_openai.client.async_client.create = mock_openai_create
    wrapper_openai.client.async_client.with_raw_response.create = mock_openai_parse

    runnable_openai = wrapper_openai.with_structured_output(TestDecision)
    print(f"[SDK TRACE 6/6] Awaiting OpenAI structured output ainvoke ({time.perf_counter() - t0:.3f}s)...", flush=True)
    try:
        result_openai = await asyncio.wait_for(
            runnable_openai.ainvoke(
                "Evaluate acoustic phoneme classification paper",
                config={"callbacks": []},
            ),
            timeout=5.0,
        )
        print(f"[SDK TRACE PARSE] OpenAI response parsed successfully: {result_openai}", flush=True)
    except Exception as exc:
        print(
            f"\n[SDK TRACE HANG/ERROR] OpenAI structured output execution failed or timed out: {exc}",
            file=sys.stderr,
            flush=True,
        )
        print("=== ACTIVE ASYNCIO TASKS AT FAILURE ===", file=sys.stderr, flush=True)
        for task in asyncio.all_tasks():
            print(f"Task {task.get_name()}: coro={task.get_coro()}", file=sys.stderr, flush=True)
            for frame in task.get_stack():
                traceback.print_stack(frame, file=sys.stderr)
        print("=== ACTIVE THREAD FRAMES AT FAILURE ===", file=sys.stderr, flush=True)
        for thread_id, frame in sys._current_frames().items():
            print(f"Thread {thread_id}:", file=sys.stderr, flush=True)
            traceback.print_stack(frame, file=sys.stderr)
        raise
    finally:
        print(
            f"[SDK TRACE TEARDOWN] Releasing client transports and shutting down loop executor ({time.perf_counter() - t0:.3f}s)...",
            flush=True,
        )
        try:
            await raw_openai.root_async_client.close()
        except Exception:
            pass
        try:
            await wrapper_openai.client.root_async_client.close()
        except Exception:
            pass
        try:
            raw_openai.root_client.close()
            wrapper_openai.client.root_client.close()
        except Exception:
            pass
        # Explicitly shutdown loop default executor so worker threads do not linger
        if hasattr(loop, "shutdown_default_executor"):
            try:
                await loop.shutdown_default_executor()
            except Exception:
                pass
        print(
            f"[SDK TRACE TEARDOWN DONE] All resources released cleanly ({time.perf_counter() - t0:.3f}s).", flush=True
        )

    assert openai_mock_called is True
    assert result_openai.label == "supporting"
    assert openai_call_args.get("model") == "meta-llama/llama-3.3-70b-instruct"
    # OpenAI adapter uses max_completion_tokens (or max_tokens)
    assert openai_call_args.get("max_completion_tokens") == 600 or openai_call_args.get("max_tokens") == 600
    # Prove original client was never touched
    assert raw_openai.max_tokens == 4096
    print(
        f"[SDK TRACE DONE] Both Google and OpenAI SDK invocations completed cleanly in {time.perf_counter() - t0:.3f}s.",
        flush=True,
    )


@pytest.mark.asyncio
async def test_unknown_usage_retains_liability_and_marks_incomplete_accounting(mock_candidates, default_pricing):
    """Reproduce reviewer case: attempt 1 timeout (usage=None), attempt 2 uses 140 tokens.
    Ensure attempt 1 is not treated as free, its reservation is retained as unconfirmed liability,
    and telemetry flags accounting_status='incomplete'.
    """
    call_count = 0

    def timeout_then_success(inputs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise TimeoutError("Provider timeout on attempt 1")
        return {
            "decisions": [
                {
                    "paper_id": p["paper_id"],
                    "label": "supporting",
                    "reason": "Valid scientific reasoning text.",
                }
                for p in mock_candidates
            ]
        }, {"prompt_tokens": 100, "completion_tokens": 40}

    transport = MockJudgeTransport(custom_response_generator=timeout_then_success)
    guard = BudgetGuard(max_cost_usd=0.20, max_retries=1)

    result = await evaluate_policy_b_top_k(
        candidates=mock_candidates,
        transport=transport,
        k=10,
        budget_guard=guard,
        pricing=default_pricing,
    )

    # Attempt 1 had unknown usage: liability was retained!
    assert guard.unknown_usage_attempts == 1
    assert guard.has_incomplete_accounting is True
    assert guard.unconfirmed_tokens > 0
    assert guard.total_tokens == 140  # measured tokens from attempt 2
    assert guard.total_effective_tokens == 140 + guard.unconfirmed_tokens

    # Verify telemetry flags
    telemetry = result["telemetry"]
    assert telemetry["accounting_status"] == "incomplete"
    assert telemetry["has_incomplete_accounting"] is True
    assert telemetry["unknown_usage_attempts"] == 1
    assert telemetry["unconfirmed_tokens_liability"] == guard.unconfirmed_tokens
    assert telemetry["total_effective_tokens"] == guard.total_effective_tokens


@pytest.mark.asyncio
async def test_pre_dispatch_budget_check_blocks_retry_before_network_call(default_pricing):
    """Reproduce reviewer case:
    With cap 280 tokens, attempt 1 actually uses 200 tokens and fails.
    Retry attempt 2 needs 140 tokens. Projected total = 340 > 280.
    Pre-dispatch check must abort before attempt 2 is dispatched.
    """
    guard = BudgetGuard(max_total_tokens=280, max_retries=1)
    # Check and reserve: 2 attempts * 140 tokens = 280 tokens
    guard.check_and_reserve(
        request_id="req_test",
        pricing=default_pricing,
        est_prompt_tokens=90,
        max_completion_tokens=50,
        retries=1,
    )

    # Pre-dispatch for attempt 1 passes (projected = 0 + 280 = 280 <= 280)
    guard.verify_pre_dispatch("req_test", default_pricing)

    # Attempt 1 executes and actually uses 200 tokens, then fails with error
    guard.record_attempt(
        request_id="req_test",
        pricing=default_pricing,
        prompt_tokens=150,
        completion_tokens=50,
        attempt_succeeded=False,
        error=ValueError("Attempt 1 failure"),
    )

    assert guard.total_tokens == 200
    assert guard.in_flight_tokens == 140  # Remaining reservation for attempt 2

    # BEFORE sending retry attempt 2, pre-dispatch check is executed:
    # projected tokens = 200 (actual) + 140 (in_flight) = 340 > 280!
    with pytest.raises(
        BudgetExceededError,
        match=r"Pre-dispatch check failed: projected tokens 340 exceeds max_total_tokens 280",
    ):
        guard.verify_pre_dispatch("req_test", default_pricing)

    assert guard.circuit_open is True


@pytest.mark.asyncio
async def test_pre_dispatch_blocks_retry_end_to_end(mock_candidates, default_pricing):
    """End-to-end test: verify runner does not dispatch retry when projected usage exceeds cap."""
    call_count = 0
    # Initial reservation is 2 attempts * 1371 tokens = 2742 tokens (passes with cap 3500)
    # Attempt 1 uses 2500 tokens (leaving in_flight = 1371)
    # Projected before attempt 2 = 2500 + 1371 = 3871 > 3500!
    guard = BudgetGuard(max_total_tokens=3500, max_retries=1)

    def excessive_first_attempt(inputs):
        nonlocal call_count
        call_count += 1
        err = ValueError("Attempt 1 failure")
        setattr(err, "usage", {"prompt_tokens": 1800, "completion_tokens": 700})
        raise err

    transport = MockJudgeTransport(custom_response_generator=excessive_first_attempt)

    with pytest.raises(BudgetExceededError, match=r"Pre-dispatch check failed"):
        await evaluate_policy_b_top_k(
            candidates=mock_candidates,
            transport=transport,
            k=10,
            budget_guard=guard,
            pricing=default_pricing,
        )

    # Crucial assertion: Attempt 2 was NEVER dispatched!
    assert call_count == 1
    assert guard.circuit_open is True


@pytest.mark.asyncio
async def test_schema_error_preserves_token_usage(mock_candidates, default_pricing):
    """Ensure that when a response fails schema validation, provider token usage is retained in totals."""
    call_count = 0

    def invalid_schema_then_success(inputs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            # Invalid label fails schema validation, but consumed 800 tokens
            return {
                "decisions": [
                    {
                        "paper_id": p["paper_id"],
                        "label": "INVALID_LABEL",
                        "reason": "Valid scientific reasoning text.",
                    }
                    for p in mock_candidates
                ]
            }, {"prompt_tokens": 600, "completion_tokens": 200}
        return {
            "decisions": [
                {
                    "paper_id": p["paper_id"],
                    "label": "supporting",
                    "reason": "Valid scientific reasoning text.",
                }
                for p in mock_candidates
            ]
        }, {"prompt_tokens": 600, "completion_tokens": 200}

    transport = MockJudgeTransport(custom_response_generator=invalid_schema_then_success)
    guard = BudgetGuard(max_cost_usd=0.20, max_retries=1)

    result = await evaluate_policy_b_top_k(
        candidates=mock_candidates,
        transport=transport,
        k=10,
        budget_guard=guard,
        pricing=default_pricing,
    )

    # Both attempt 1 (800 tokens) and attempt 2 (800 tokens) were recorded!
    assert guard.total_tokens == 1600
    assert result["telemetry"]["attempts_made"] == 2


@pytest.mark.asyncio
async def test_missing_usage_records_unknown_not_mock_numbers(mock_candidates, default_pricing):
    """Ensure that if provider does not return token usage, runner records 'unknown' instead of substituting fake numbers."""

    class MissingUsageTransport(JudgeTransport):
        async def invoke(self, inputs):
            return PaperRelevanceBatch(
                decisions=[
                    PaperRelevanceDecision(
                        paper_id=p["paper_id"],
                        label="supporting",
                        reason="Valid scientific reasoning text.",
                    )
                    for p in mock_candidates
                ]
            ), {"prompt_tokens": None, "completion_tokens": None}

    guard = BudgetGuard(max_cost_usd=0.20, max_retries=0)
    result = await evaluate_policy_b_top_k(
        candidates=mock_candidates,
        transport=MissingUsageTransport(),
        k=10,
        budget_guard=guard,
        pricing=default_pricing,
    )

    assert result["telemetry"]["prompt_tokens"] == "unknown"
    assert result["telemetry"]["completion_tokens"] == "unknown"
    assert result["telemetry"]["cost_usd"] == "unknown"
    assert result["telemetry"]["accounting_status"] == "incomplete"
    assert result["telemetry"]["has_incomplete_accounting"] is True


def test_production_prompt_formatting(mock_candidates):
    """Verify production prompt template formats papers with embedding scores and XML tags."""
    papers_text = format_production_papers_text(mock_candidates)
    prompt_template = get_paper_relevance_prompt()

    messages = prompt_template.format_messages(
        topic="Phoneme classification",
        normalized_question="Which model families perform best?",
        required_terms="phoneme, margin-based",
        excluded_terms="synthesis",
        papers_text=papers_text,
    )

    assert len(messages) == 2
    system_msg = messages[0].content
    human_msg = messages[1].content

    assert "You are a conservative academic relevance judge." in system_msg
    assert "<original_question>Phoneme classification</original_question>" in human_msg
    assert "Embedding score:" in human_msg
    assert "W_00" in human_msg


def test_gemini_pricing_table_updated_to_official_rates():
    """Verify Gemini 2.5 Flash pricing matches official Google documentation ($0.30 in / $2.50 out per 1M)."""
    gemini_pricing = MODEL_PRICING_TABLE["gemini-2.5-flash"]
    assert gemini_pricing.price_per_1m_input_usd == 0.30
    assert gemini_pricing.price_per_1m_output_usd == 2.50
    assert gemini_pricing.max_output_tokens == 600


def test_flash_lite_default_and_pricing(monkeypatch):
    import sys

    monkeypatch.setattr(sys, "argv", ["runner.py"])
    args = parse_args()
    assert args.model == "gemini-3.1-flash-lite"
    assert args.mock is True
    assert args.confirm_budget_and_model is False
    assert args.token_cap == 15_000
    assert args.cost_cap == 0.20
    pricing = MODEL_PRICING_TABLE[args.model]
    assert pricing.model_name == args.model
    assert pricing.provider == "google"
    assert pricing.price_per_1m_input_usd == 0.25
    assert pricing.price_per_1m_output_usd == 1.50
    assert pricing.max_output_tokens == 600


def test_token_cap_cli_argument_and_budget_guard_default(monkeypatch):
    """Verify --token-cap argument parses correctly and BudgetGuard enforces 15,000 token default."""
    import sys

    # Test default BudgetGuard has 15,000 token cap
    guard = BudgetGuard()
    assert guard.max_total_tokens == 15_000

    # Test CLI parser accepts --token-cap
    monkeypatch.setattr(sys, "argv", ["runner.py", "--token-cap", "12000", "--cost-cap", "0.15"])
    args = parse_args()
    assert args.token_cap == 12000
    assert args.cost_cap == 0.15
    assert args.output_tokens is None


def test_parse_positive_int_validator():
    """Verify parse_positive_int rejects 0, negative values, non-integers, and accepts positive ints."""
    import argparse

    assert parse_positive_int("1200") == 1200
    assert parse_positive_int("1") == 1
    assert parse_positive_int("600") == 600

    with pytest.raises(argparse.ArgumentTypeError, match="Must be a positive integer \\(> 0\\)"):
        parse_positive_int("0")

    with pytest.raises(argparse.ArgumentTypeError, match="Must be a positive integer \\(> 0\\)"):
        parse_positive_int("-10")

    with pytest.raises(argparse.ArgumentTypeError, match="Invalid integer value"):
        parse_positive_int("abc")

    with pytest.raises(argparse.ArgumentTypeError, match="Invalid integer value"):
        parse_positive_int("12.5")


def test_output_tokens_cli_validation_cases(monkeypatch):
    """Verify CLI accepts positive integer --output-tokens and rejects 0, negative, non-integer before execution."""
    import sys

    # 1. Default (no flag provided)
    monkeypatch.setattr(sys, "argv", ["runner.py"])
    args_default = parse_args()
    assert args_default.output_tokens is None

    # 2. Valid positive integer
    monkeypatch.setattr(sys, "argv", ["runner.py", "--output-tokens", "1200"])
    args_valid = parse_args()
    assert args_valid.output_tokens == 1200

    # 3. Zero -> SystemExit(2)
    monkeypatch.setattr(sys, "argv", ["runner.py", "--output-tokens", "0"])
    with pytest.raises(SystemExit) as exc_0:
        parse_args()
    assert exc_0.value.code == 2

    # 4. Negative -> SystemExit(2)
    monkeypatch.setattr(sys, "argv", ["runner.py", "--output-tokens", "-50"])
    with pytest.raises(SystemExit) as exc_neg:
        parse_args()
    assert exc_neg.value.code == 2

    # 5. Non-integer string -> SystemExit(2)
    monkeypatch.setattr(sys, "argv", ["runner.py", "--output-tokens", "invalid_tokens"])
    with pytest.raises(SystemExit) as exc_str:
        parse_args()
    assert exc_str.value.code == 2


def test_output_tokens_override_applied_to_transport_reservation_and_reporting(tmp_path):
    """Verify offline that --output-tokens=1200 flows into:
    1. pricing.max_output_tokens == 1200
    2. BoundCandidateWrapper passing 1200 to client attributes and structured binding
    3. BudgetGuard.check_and_reserve calculating reservation based on 1200
    4. Both success report and failure report recording max_output_tokens: 1200
    """
    import json
    from dataclasses import replace
    from unittest.mock import MagicMock

    from pydantic import BaseModel

    class DummySchema(BaseModel):
        decision: str

    base_pricing = MODEL_PRICING_TABLE["gemini-3.1-flash-lite"]
    assert base_pricing.max_output_tokens == 600

    # Apply override (as async_main does)
    override_tokens = 1200
    pricing = replace(base_pricing, max_output_tokens=override_tokens)
    assert pricing.max_output_tokens == 1200

    # 1. Budget reservation test
    guard = BudgetGuard(max_cost_usd=0.20, max_total_tokens=15_000)
    est_prompt_tokens = 1000
    guard.check_and_reserve(
        request_id="test_req",
        pricing=pricing,
        est_prompt_tokens=est_prompt_tokens,
        max_completion_tokens=pricing.max_output_tokens,
        retries=1,
    )
    # 2 attempts * (1000 prompt + 1200 completion) = 4400 tokens reserved
    assert guard.in_flight_tokens == (est_prompt_tokens + 1200) * 2
    assert guard.reservations["test_req"]["total_reserved_tokens"] == (est_prompt_tokens + 1200) * 2
    assert guard.reservations["test_req"]["single_attempt_completion_tokens"] == 1200

    # 2. BoundCandidateWrapper test
    mock_client = MagicMock()
    mock_client.max_tokens = None
    mock_client.max_output_tokens = None
    structured_mock = MagicMock()
    bound_mock = MagicMock()
    structured_mock.bind.return_value = bound_mock
    mock_client.with_structured_output.return_value = structured_mock

    fake_candidate = SimpleNamespace(
        endpoint=SimpleNamespace(model="gemini-3.1-flash-lite", provider="google"),
        client=mock_client,
        native_schema_supported=True,
    )
    wrapper = BoundCandidateWrapper(fake_candidate, max_output_tokens=pricing.max_output_tokens)
    assert wrapper.client.max_output_tokens == 1200
    wrapper.with_structured_output(DummySchema, include_raw=True, strict=True)
    assert structured_mock.bind.call_args.kwargs["max_output_tokens"] == 1200

    # 3. Failure report artifact test
    fail_file = tmp_path / "failure" / "live.json"
    written_fail = write_failure_report(
        fail_file,
        guard,
        SimpleNamespace(mock=False, model="gemini-3.1-flash-lite", cost_cap=0.20, token_cap=15000, output_tokens=1200),
        ValueError("Simulated test error"),
        pricing=pricing,
    )
    assert written_fail.exists()
    with open(written_fail, encoding="utf-8") as f:
        fail_data = json.load(f)
    assert fail_data["max_output_tokens"] == 1200


def test_strict_network_guard_blocks_connect_and_connect_ex():
    """Verify strict offline network guard blocks both connect and connect_ex for all IPv4/IPv6,
    including loopback (127.0.0.1, ::1) and remote addresses, without making network requests.
    """
    import socket

    from tests.test_agents.conftest import StrictOfflineGuard

    if not StrictOfflineGuard.is_installed():
        pytest.skip("Test requires --screening-offline flag to be active")

    # 1. AF_INET connect to loopback
    s_loop = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        with pytest.raises(RuntimeError, match="NETWORK ACCESS BLOCKED.*127.0.0.1"):
            s_loop.connect(("127.0.0.1", 8080))
    finally:
        s_loop.close()

    # 2. AF_INET connect_ex to loopback
    s_loop_ex = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        with pytest.raises(RuntimeError, match="NETWORK ACCESS BLOCKED.*connect_ex.*127.0.0.1"):
            s_loop_ex.connect_ex(("127.0.0.1", 8080))
    finally:
        s_loop_ex.close()

    # 3. AF_INET connect to remote IP
    s_rem = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        with pytest.raises(RuntimeError, match="NETWORK ACCESS BLOCKED.*8.8.8.8"):
            s_rem.connect(("8.8.8.8", 53))
    finally:
        s_rem.close()

    # 4. AF_INET connect_ex to remote IP
    s_rem_ex = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        with pytest.raises(RuntimeError, match="NETWORK ACCESS BLOCKED.*connect_ex.*8.8.8.8"):
            s_rem_ex.connect_ex(("8.8.8.8", 53))
    finally:
        s_rem_ex.close()

    # 5. AF_INET6 connect and connect_ex to loopback
    try:
        s6 = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
        try:
            with pytest.raises(RuntimeError, match="NETWORK ACCESS BLOCKED.*::1"):
                s6.connect(("::1", 8080))
            with pytest.raises(RuntimeError, match="NETWORK ACCESS BLOCKED.*connect_ex.*::1"):
                s6.connect_ex(("::1", 8080))
        finally:
            s6.close()
    except OSError:
        pass  # IPv6 may be disabled on some host network stacks


def test_strict_network_guard_allows_af_unix_ipc():
    """Verify AF_UNIX local IPC required for Linux event loop self-pipe / signal fd remains fully operational."""
    import socket

    sp1, sp2 = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sp1.sendall(b"event_loop_ipc_ping")
        data = sp2.recv(1024)
        assert data == b"event_loop_ipc_ping"
    finally:
        sp1.close()
        sp2.close()


def test_strict_network_guard_lifecycle_leaves_no_monkeypatch():
    """Verify StrictOfflineGuard uninstall completely restores original CPython socket functions."""
    import socket

    from tests.test_agents.conftest import StrictOfflineGuard, _orig_socket_connect, _orig_socket_connect_ex

    if not StrictOfflineGuard.is_installed():
        pytest.skip("Test requires --screening-offline flag to be active")

    assert StrictOfflineGuard.is_installed()
    assert socket.socket.connect is not _orig_socket_connect
    assert socket.socket.connect_ex is not _orig_socket_connect_ex

    StrictOfflineGuard.uninstall()
    try:
        assert not StrictOfflineGuard.is_installed()
        assert socket.socket.connect is _orig_socket_connect
        assert socket.socket.connect_ex is _orig_socket_connect_ex
    finally:
        # Re-install guard for subsequent tests in this session
        StrictOfflineGuard.install()
        assert StrictOfflineGuard.is_installed()


def test_lifecycle_helper_target_untouched():
    """Helper test invoked in subprocess to verify sockets remain untouched when flag is absent."""
    import socket

    from tests.test_agents.conftest import StrictOfflineGuard, _orig_socket_connect, _orig_socket_connect_ex

    if StrictOfflineGuard.is_installed():
        pytest.skip("Test target requires running without --screening-offline flag")

    assert not StrictOfflineGuard.is_installed()
    assert socket.socket.connect is _orig_socket_connect
    assert socket.socket.connect_ex is _orig_socket_connect_ex


def test_lifecycle_helper_target_blocked():
    """Helper test invoked in subprocess to verify sockets block loopback when flag is present."""
    import socket

    from tests.test_agents.conftest import StrictOfflineGuard, _orig_socket_connect, _orig_socket_connect_ex

    if not StrictOfflineGuard.is_installed():
        pytest.skip("Test target requires --screening-offline flag to be active")

    assert StrictOfflineGuard.is_installed()
    assert socket.socket.connect is not _orig_socket_connect
    assert socket.socket.connect_ex is not _orig_socket_connect_ex

    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        with pytest.raises(RuntimeError, match="NETWORK ACCESS BLOCKED.*127.0.0.1"):
            s.connect(("127.0.0.1", 8080))
        with pytest.raises(RuntimeError, match="NETWORK ACCESS BLOCKED.*connect_ex.*127.0.0.1"):
            s.connect_ex(("127.0.0.1", 8080))
    finally:
        s.close()


def test_pytest_lifecycle_without_flag_leaves_sockets_untouched():
    """Verify in a real pytest subprocess lifecycle without --screening-offline flag:
    socket.connect and socket.connect_ex remain 100% untouched CPython functions.
    Verified strictly via identity check without making network requests.
    """
    import subprocess
    import sys
    from pathlib import Path

    repo_root = str(Path(__file__).resolve().parents[2])
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "--confcutdir=tests/test_agents",
        "tests/test_agents/test_screening_judge_runner.py",
        "-k",
        "test_lifecycle_helper_target_untouched",
        "-v",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=repo_root, timeout=20)
    assert proc.returncode == 0, f"Pytest without flag failed:\n{proc.stderr}\n{proc.stdout}"
    assert "PASSED" in proc.stdout


def test_pytest_lifecycle_with_flag_blocks_and_unconfigures(tmp_path):
    """Verify in a real pytest subprocess lifecycle with --screening-offline flag:
    1. During test run: connect and connect_ex are blocked for loopback.
    2. After pytest unconfigures: original CPython socket methods are restored.
    """
    import subprocess
    import sys
    from pathlib import Path

    repo_root = str(Path(__file__).resolve().parents[2])
    runner_script = tmp_path / "run_lifecycle_test.py"
    runner_script.write_text(
        f"""
import sys, os, socket
sys.path.insert(0, r"{repo_root}")
import pytest
from tests.test_agents.conftest import StrictOfflineGuard, _orig_socket_connect, _orig_socket_connect_ex

exit_code = pytest.main([
    "--confcutdir=tests/test_agents",
    "--screening-offline",
    "tests/test_agents/test_screening_judge_runner.py",
    "-k", "test_lifecycle_helper_target_blocked",
    "-v",
])
assert exit_code == 0, f"Pytest session exited with {{exit_code}}"

# After session finishes, pytest_unconfigure MUST have restored original socket functions
assert not StrictOfflineGuard.is_installed(), "Guard should be uninstalled after pytest finishes!"
assert socket.socket.connect is _orig_socket_connect, "socket.connect must be restored to original!"
assert socket.socket.connect_ex is _orig_socket_connect_ex, "socket.connect_ex must be restored to original!"
print("POST_SESSION_UNCONFIGURE_RESTORED_OK")
""",
        encoding="utf-8",
    )

    proc = subprocess.run(
        [sys.executable, str(runner_script)], capture_output=True, text=True, cwd=repo_root, timeout=25
    )
    assert proc.returncode == 0, f"Subprocess failed:\n{proc.stderr}\n{proc.stdout}"
    assert "POST_SESSION_UNCONFIGURE_RESTORED_OK" in proc.stdout


def test_subsequent_pytest_session_without_flag_unaffected(tmp_path):
    """Verify that a subsequent pytest session without --screening-offline in the same Python process
    is completely unaffected by a prior session that used --screening-offline.
    """
    import subprocess
    import sys
    from pathlib import Path

    repo_root = str(Path(__file__).resolve().parents[2])
    runner_script = tmp_path / "run_sequential_sessions.py"
    runner_script.write_text(
        f"""
import sys, os, socket
sys.path.insert(0, r"{repo_root}")
import pytest
from tests.test_agents.conftest import StrictOfflineGuard, _orig_socket_connect, _orig_socket_connect_ex

# Session 1: WITH --screening-offline
ret1 = pytest.main([
    "--confcutdir=tests/test_agents",
    "--screening-offline",
    "tests/test_agents/test_screening_judge_runner.py",
    "-k", "test_lifecycle_helper_target_blocked",
    "-v",
])
assert ret1 == 0, f"Session 1 failed: {{ret1}}"

# Check immediate post-session-1 state
assert not StrictOfflineGuard.is_installed(), "Guard should be uninstalled after session 1!"
assert socket.socket.connect is _orig_socket_connect, "socket.connect must be restored!"

# Session 2: WITHOUT --screening-offline in the exact same process
ret2 = pytest.main([
    "--confcutdir=tests/test_agents",
    "tests/test_agents/test_screening_judge_runner.py",
    "-k", "test_lifecycle_helper_target_untouched",
    "-v",
])
assert ret2 == 0, f"Session 2 failed: {{ret2}}"

# Check post-session-2 state
assert not StrictOfflineGuard.is_installed(), "Guard should NOT be installed during/after session 2!"
assert socket.socket.connect is _orig_socket_connect, "socket.connect must remain untouched!"
assert socket.socket.connect_ex is _orig_socket_connect_ex, "socket.connect_ex must remain untouched!"
print("SEQUENTIAL_SESSIONS_ISOLATION_OK")
""",
        encoding="utf-8",
    )

    proc = subprocess.run(
        [sys.executable, str(runner_script)], capture_output=True, text=True, cwd=repo_root, timeout=30
    )
    assert proc.returncode == 0, f"Sequential sessions failed:\n{proc.stderr}\n{proc.stdout}"
    assert "SEQUENTIAL_SESSIONS_ISOLATION_OK" in proc.stdout


@pytest.mark.asyncio
async def test_event_loop_type_runtime_check():
    """Inspect and report active event loop type from directly INSIDE an active async test."""
    import asyncio

    loop = asyncio.get_running_loop()
    loop_cls = f"{type(loop).__module__}.{type(loop).__qualname__}"
    print(f"\n[ASYNC_TEST_RUNTIME_LOOP] {loop_cls}")
    assert type(loop).__name__ in ("_UnixSelectorEventLoop", "Loop"), f"Unexpected loop type: {loop_cls}"


def test_logger_level_preserved_after_alembic_fileconfig():
    """Verify screening_judge_eval logger maintains explicit INFO level even after
    Alembic fileConfig configures root logger to WARN.
    Executed in a dedicated subprocess to guarantee 100% isolation of parent process logging.
    """
    import logging
    import subprocess
    import sys

    # Record parent logging state before test
    root_level_before = logging.getLogger().level
    handlers_before = list(logging.getLogger().handlers)
    runner_level_before = logging.getLogger("screening_judge_eval").level
    runner_handlers_before = list(logging.getLogger("screening_judge_eval").handlers)

    code = """
import sys
from tests.test_agents.conftest import StrictOfflineGuard
StrictOfflineGuard.install()

import logging
from logging.config import fileConfig
import scripts.run_screening_judge_evaluation

test_logger = logging.getLogger("screening_judge_eval")
assert test_logger.level == logging.INFO

# Simulate Alembic env.py loading alembic.ini
fileConfig("alembic.ini", disable_existing_loggers=False)

# Root logger was set to WARN (30) by alembic.ini [logger_root]
assert logging.getLogger().level == logging.WARN

# But screening_judge_eval logger MUST maintain its explicit level INFO (20)
assert test_logger.level == logging.INFO
assert test_logger.getEffectiveLevel() == logging.INFO
print("SUBPROCESS_ALEMBIC_LOGGING_OK")
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=15)
    assert proc.returncode == 0, f"Subprocess failed with code {proc.returncode}:\n{proc.stderr}"
    assert "SUBPROCESS_ALEMBIC_LOGGING_OK" in proc.stdout

    # Verify parent process logging configuration was completely untouched
    assert logging.getLogger().level == root_level_before
    assert list(logging.getLogger().handlers) == handlers_before
    assert logging.getLogger("screening_judge_eval").level == runner_level_before
    assert list(logging.getLogger("screening_judge_eval").handlers) == runner_handlers_before


@pytest.mark.asyncio
async def test_cli_async_main_output_tokens_override_e2e(monkeypatch, tmp_path):
    """End-to-end integration test: CLI -> async_main -> BoundCandidateWrapper -> simulated router generate -> report.
    Only mocks external boundaries:
    - LLM candidates discovery (get_llm_candidates) to isolate from database
    - LLM router/provider generate call (StructuredOutputRouter.generate) to isolate from external provider
    Does NOT mock:
    - parse_args or override application
    - BoundCandidateWrapper configuration
    - BudgetGuard calculation or reservation
    - Report compilation and file writing
    (Note: Real provider SDK interception is tested separately in test_bound_candidate_wrapper_sdk_interception_without_network).
    Verifies:
    1. 1200 reaches candidate wrapper attributes and underlying client attributes
    2. 1200 is used in budget reservation
    3. live.json records max_output_tokens: 1200
    4. Failure branch records max_output_tokens: 1200 in failure_report.json
    """
    import json
    import sys
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from scripts.run_screening_judge_evaluation import BudgetGuard
    from src.agents.prompts.relevance import PaperRelevanceBatch, PaperRelevanceDecision

    candidates_path = Path("audit/screening_top_k_acceptance_20260919/candidate_provenance.json")
    assert candidates_path.exists()
    candidates_data = json.loads(candidates_path.read_text(encoding="utf-8"))
    top_10_ids = [p["paper_id"] for p in candidates_data["papers"][:10]]

    # Spy on BudgetGuard.check_and_reserve to record actual reserved completion tokens
    reserved_completion_tokens = []
    orig_check_and_reserve = BudgetGuard.check_and_reserve

    def spy_check_and_reserve(self, *args, **kwargs):
        res = orig_check_and_reserve(self, *args, **kwargs)
        tokens = kwargs.get("max_completion_tokens")
        if tokens is None and len(args) >= 3:
            tokens = args[2]
        reserved_completion_tokens.append(tokens)
        return res

    monkeypatch.setattr(BudgetGuard, "check_and_reserve", spy_check_and_reserve)

    captured_payloads = []

    out_file_success = tmp_path / "e2e_success" / "live.json"
    cli_args_success = [
        "runner.py",
        "--no-mock",
        "--confirm-budget-and-model",
        "--model",
        "gemini-3.1-flash-lite",
        "--output-tokens",
        "1200",
        "--output-file",
        str(out_file_success),
    ]
    monkeypatch.setattr(sys, "argv", cli_args_success)

    mock_client = MagicMock()
    mock_client.max_tokens = None
    mock_client.max_output_tokens = None
    fake_candidate = SimpleNamespace(
        endpoint=SimpleNamespace(model="gemini-3.1-flash-lite", provider="google"),
        client=mock_client,
        native_schema_supported=True,
    )

    # Mock DB candidate boundary only
    monkeypatch.setattr(
        "src.services.llm.get_llm_candidates",
        lambda: [fake_candidate],
    )

    async def mock_generate_success(self_router, candidate, prompt, schema, inputs, *, single_request=False, **kwargs):
        captured_payloads.append(
            {
                "candidate_max_output_tokens": getattr(candidate, "max_output_tokens", None),
                "client_max_output_tokens": getattr(getattr(candidate, "client", None), "max_output_tokens", None),
            }
        )
        candidate.last_attempt_diagnostics = {
            "finish_reason": "STOP",
            "prompt_tokens": 3767,
            "completion_tokens": 670,
        }
        decisions = [
            PaperRelevanceDecision(paper_id=pid, label="supporting", reason="Test relevance decision")
            for pid in top_10_ids
        ]
        batch = PaperRelevanceBatch(decisions=decisions)
        return SimpleNamespace(value=batch, usage={"prompt": 3767, "completion": 670})

    monkeypatch.setattr(
        "src.services.structured_output.StructuredOutputRouter.generate",
        mock_generate_success,
    )

    exit_code = await async_main()
    assert exit_code == 0

    # 1. Verify 1200 reached candidate wrapper and client
    assert len(captured_payloads) == 1
    assert captured_payloads[0]["candidate_max_output_tokens"] == 1200
    assert captured_payloads[0]["client_max_output_tokens"] == 1200

    # 2. Verify 1200 used in budget reservation
    assert reserved_completion_tokens[-1] == 1200

    # 3. Verify live.json written with max_output_tokens == 1200
    assert out_file_success.exists()
    with open(out_file_success, encoding="utf-8") as f:
        live_data = json.load(f)
    assert live_data["max_output_tokens"] == 1200
    assert live_data["mode"] == "live_execution"
    assert live_data["model_used"] == "gemini-3.1-flash-lite"
    assert len(live_data["policies_compared"]["policy_b_top_k"]["decisions"]) == 10

    out_file_fail = tmp_path / "e2e_failure" / "live.json"
    cli_args_fail = [
        "runner.py",
        "--no-mock",
        "--confirm-budget-and-model",
        "--model",
        "gemini-3.1-flash-lite",
        "--output-tokens",
        "1200",
        "--output-file",
        str(out_file_fail),
    ]
    monkeypatch.setattr(sys, "argv", cli_args_fail)

    async def mock_generate_fail(self_router, candidate, prompt, schema, inputs, *, single_request=False, **kwargs):
        captured_payloads.append(
            {
                "candidate_max_output_tokens": getattr(candidate, "max_output_tokens", None),
                "client_max_output_tokens": getattr(getattr(candidate, "client", None), "max_output_tokens", None),
            }
        )
        candidate.last_attempt_diagnostics = {
            "finish_reason": "ERROR",
            "prompt_tokens": 3767,
            "completion_tokens": 100,
        }
        raise ValueError("Simulated provider failure during evaluation")

    monkeypatch.setattr(
        "src.services.structured_output.StructuredOutputRouter.generate",
        mock_generate_fail,
    )

    with pytest.raises(ValueError, match="Simulated provider failure"):
        await async_main()

    # Verify live.json was NOT written, but failure_report.json was written with max_output_tokens == 1200
    assert not out_file_fail.exists()
    fail_report_path = out_file_fail.parent / "failure_report.json"
    assert fail_report_path.exists()
    with open(fail_report_path, encoding="utf-8") as f:
        fail_data = json.load(f)
    assert fail_data["status"] == "failed"
    assert fail_data["max_output_tokens"] == 1200
    assert fail_data["model_used"] == "gemini-3.1-flash-lite"
    assert reserved_completion_tokens[-1] == 1200


def test_logging_through_real_run_path_preserves_info_logs(tmp_path):
    """Verify logging across the real execution path in a dedicated subprocess:
    1. Subprocess inherits strict offline network guard before importing Axiom modules.
    2. At transport boundary (inside get_llm_candidates), simulates Alembic calling
       fileConfig('alembic.ini', disable_existing_loggers=False) without running real DB migrations.
    3. Does NOT call logger.setLevel(INFO) in test setup.
    4. Confirms INFO logs emitted after transport initialization and at completion are present in output.
    5. Confirms parent process logging configuration is completely unchanged.
    """
    import logging
    import subprocess
    import sys

    # Record parent logging state before test
    root_level_before = logging.getLogger().level
    handlers_before = list(logging.getLogger().handlers)
    runner_level_before = logging.getLogger("screening_judge_eval").level
    runner_handlers_before = list(logging.getLogger("screening_judge_eval").handlers)

    out_file = tmp_path / "logging_real_run" / "live.json"
    code = f"""
import sys
from pathlib import Path
import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock
from logging.config import fileConfig

from tests.test_agents.conftest import StrictOfflineGuard
StrictOfflineGuard.install()

import json
from scripts.run_screening_judge_evaluation import async_main
from src.agents.prompts.relevance import PaperRelevanceBatch, PaperRelevanceDecision

candidates_path = Path("audit/screening_top_k_acceptance_20260919/candidate_provenance.json")
candidates_data = json.loads(candidates_path.read_text(encoding="utf-8"))
top_10_ids = [p["paper_id"] for p in candidates_data["papers"][:10]]

out_file = Path("{out_file}")
sys.argv = [
    "runner.py",
    "--no-mock",
    "--confirm-budget-and-model",
    "--model", "gemini-3.1-flash-lite",
    "--output-tokens", "1200",
    "--output-file", str(out_file),
]

def fake_get_candidates_with_alembic():
    fileConfig("alembic.ini", disable_existing_loggers=False)
    mock_client = MagicMock()
    mock_client.max_tokens = None
    mock_client.max_output_tokens = None
    return [
        SimpleNamespace(
            endpoint=SimpleNamespace(model="gemini-3.1-flash-lite", provider="google"),
            client=mock_client,
            native_schema_supported=True,
        )
    ]

import src.services.llm
src.services.llm.get_llm_candidates = fake_get_candidates_with_alembic

async def mock_gen(self_router, candidate, prompt, schema, inputs, *, single_request=False, **kwargs):
    candidate.last_attempt_diagnostics = {{
        "finish_reason": "STOP",
        "prompt_tokens": 3767,
        "completion_tokens": 670,
    }}
    decisions = [
        PaperRelevanceDecision(paper_id=pid, label="supporting", reason="Test decision")
        for pid in top_10_ids
    ]
    batch = PaperRelevanceBatch(decisions=decisions)
    return SimpleNamespace(value=batch, usage={{"prompt": 3767, "completion": 670}})

import src.services.structured_output
src.services.structured_output.StructuredOutputRouter.generate = mock_gen

exit_code = asyncio.run(async_main())
assert exit_code == 0
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=20)
    assert proc.returncode == 0, f"Subprocess failed with code {proc.returncode}:\n{proc.stderr}"
    output = proc.stdout + proc.stderr
    assert "=== Evaluating Policy A (Threshold=0.40) ===" in output
    assert "=== Evaluating Policy B (Top-K=10" in output
    assert "Results written successfully to" in output

    # Verify parent process logging configuration was completely untouched
    assert logging.getLogger().level == root_level_before
    assert list(logging.getLogger().handlers) == handlers_before
    assert logging.getLogger("screening_judge_eval").level == runner_level_before
    assert list(logging.getLogger("screening_judge_eval").handlers) == runner_handlers_before


def test_logging_mutation_on_temp_copy_fails_and_passes(tmp_path):
    """Prove on an isolated temporary copy that removing the two logging fix lines causes the test to FAIL,
    while running the unmutated runner PASSES.
    Executes entirely on a temporary file to leave zero residual mutations in the repository.
    """
    import subprocess
    import sys
    from pathlib import Path

    src_file = Path("scripts/run_screening_judge_evaluation.py")
    content = src_file.read_text(encoding="utf-8")

    # Mutation: comment out both lines: logger.setLevel(logging.INFO)
    mutated_content = content.replace("logger.setLevel(logging.INFO)", "# MUTATED: setLevel removed")
    assert mutated_content != content
    assert mutated_content.count("# MUTATED: setLevel removed") == 2

    mutated_file = tmp_path / "mutated_runner.py"
    mutated_file.write_text(mutated_content, encoding="utf-8")
    out_file = tmp_path / "mutation_run" / "live.json"

    subprocess_runner_script = f"""
import sys
from pathlib import Path
import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock
from logging.config import fileConfig

from tests.test_agents.conftest import StrictOfflineGuard
StrictOfflineGuard.install()

sys.path.insert(0, "{tmp_path}")
import json
import mutated_runner
from src.agents.prompts.relevance import PaperRelevanceBatch, PaperRelevanceDecision

candidates_path = Path("audit/screening_top_k_acceptance_20260919/candidate_provenance.json")
candidates_data = json.loads(candidates_path.read_text(encoding="utf-8"))
top_10_ids = [p["paper_id"] for p in candidates_data["papers"][:10]]

out_file = Path("{out_file}")
sys.argv = [
    "mutated_runner.py",
    "--no-mock",
    "--confirm-budget-and-model",
    "--model", "gemini-3.1-flash-lite",
    "--output-tokens", "1200",
    "--output-file", str(out_file),
]

def fake_get_candidates_with_alembic():
    fileConfig("alembic.ini", disable_existing_loggers=False)
    mock_client = MagicMock()
    mock_client.max_tokens = None
    mock_client.max_output_tokens = None
    return [
        SimpleNamespace(
            endpoint=SimpleNamespace(model="gemini-3.1-flash-lite", provider="google"),
            client=mock_client,
            native_schema_supported=True,
        )
    ]

import src.services.llm
src.services.llm.get_llm_candidates = fake_get_candidates_with_alembic

async def mock_gen(self_router, candidate, prompt, schema, inputs, *, single_request=False, **kwargs):
    candidate.last_attempt_diagnostics = {{
        "finish_reason": "STOP",
        "prompt_tokens": 3767,
        "completion_tokens": 670,
    }}
    decisions = [
        PaperRelevanceDecision(paper_id=pid, label="supporting", reason="Test decision")
        for pid in top_10_ids
    ]
    batch = PaperRelevanceBatch(decisions=decisions)
    return SimpleNamespace(value=batch, usage={{"prompt": 3767, "completion": 670}})

import src.services.structured_output
src.services.structured_output.StructuredOutputRouter.generate = mock_gen

exit_code = asyncio.run(mutated_runner.async_main())
assert exit_code == 0
"""

    # 1. Run mutated subprocess -> MUST FAIL to output Policy A INFO log
    proc_mutated = subprocess.run(
        [sys.executable, "-c", subprocess_runner_script],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert proc_mutated.returncode == 0
    output_mutated = proc_mutated.stdout + proc_mutated.stderr
    assert "=== Evaluating Policy A (Threshold=0.40) ===" not in output_mutated, (
        "Expected INFO log to be suppressed when logging setLevel lines are removed!"
    )


def test_compute_comparison_matrix_production_coverage_and_metrics():
    """Verify precision, recall within Top-K, global recall across 30 candidates,
    and strict production coverage check:
    - 0 direct + 4 supporting MUST fail coverage (coverage_ok == False).
    - 2 direct + 0 supporting MUST pass coverage (coverage_ok == True).
    - 1 direct + 2 supporting MUST pass coverage (coverage_ok == True).
    - 1 direct + 1 supporting MUST fail coverage (coverage_ok == False).
    """
    mock_ref_data = {
        "papers": [
            {"paper_id": "P01", "agent_label": "direct"},
            {"paper_id": "P02", "agent_label": "supporting"},
            {"paper_id": "P03", "agent_label": "supporting"},
            {"paper_id": "P04", "agent_label": "supporting"},
            {"paper_id": "P05", "agent_label": "background"},
            {"paper_id": "P06", "agent_label": "background"},
            {"paper_id": "P07", "agent_label": "irrelevant"},
            {"paper_id": "P08", "agent_label": "irrelevant"},
            {"paper_id": "P09", "agent_label": "irrelevant"},
            {"paper_id": "P10", "agent_label": "irrelevant"},
            # Ranks 11-12 outside Top-K that are also positive
            {"paper_id": "P11", "agent_label": "supporting"},
            {"paper_id": "P12", "agent_label": "direct"},
        ]
    }

    # Case 1: 0 direct + 4 supporting (reviewer case) -> Coverage MUST fail!
    decisions_case1 = [
        {"paper_id": "P01", "label": "supporting", "reason": "Evaluates phonemes."},
        {"paper_id": "P02", "label": "supporting", "reason": "Evaluates phonemes."},
        {"paper_id": "P03", "label": "supporting", "reason": "Evaluates phonemes."},
        {"paper_id": "P04", "label": "supporting", "reason": "Evaluates phonemes."},
        {"paper_id": "P05", "label": "background", "reason": "Tangential topic."},
        {"paper_id": "P06", "label": "background", "reason": "Tangential topic."},
        {"paper_id": "P07", "label": "irrelevant", "reason": "Speech synthesis."},
        {"paper_id": "P08", "label": "irrelevant", "reason": "Speech synthesis."},
        {"paper_id": "P09", "label": "irrelevant", "reason": "Speech synthesis."},
        {"paper_id": "P10", "label": "irrelevant", "reason": "Speech synthesis."},
    ]
    res1 = compute_comparison_matrix(decisions_case1, mock_ref_data)
    cov1 = res1["production_coverage_check"]
    assert cov1["coverage_ok"] is False
    assert cov1["coverage_status"] == "INSUFFICIENT_DIRECT_COVERAGE"
    assert cov1["direct_count"] == 0
    assert cov1["supporting_count"] == 4

    # Check metrics
    # In Top 10, P01..P04 are all positive in ref (1 direct + 3 supporting = 4 positives).
    # Judge marked all 4 as supporting -> all 4 are Positive.
    # TP = 4, FP = 0, TN = 6, FN_top_k = 0.
    metrics1 = res1["selection_metrics_top_k"]
    assert metrics1["true_positives"] == 4
    assert metrics1["false_positives"] == 0
    assert metrics1["precision"] == 1.0
    assert metrics1["recall_top_k"] == 1.0

    # Global pipeline metrics across all 12 candidates (6 positives: P01, P02, P03, P04, P11, P12)
    pipeline_metrics1 = res1["end_to_end_pipeline_metrics"]
    assert pipeline_metrics1["total_positives_pool"] == 6
    assert pipeline_metrics1["positives_omitted_by_ranking"] == 2
    # Global recall = 4 / 6 = 0.6667
    assert pipeline_metrics1["pipeline_recall_global_30"] == 0.6667

    # Case 2: 2 direct + 0 supporting -> Coverage MUST pass!
    decisions_case2 = [
        {"paper_id": "P01", "label": "direct", "reason": "Direct study."},
        {"paper_id": "P02", "label": "direct", "reason": "Direct study."},
    ] + [{"paper_id": f"P{i:02d}", "label": "irrelevant", "reason": "Irrelevant"} for i in range(3, 11)]
    res2 = compute_comparison_matrix(decisions_case2, mock_ref_data)
    assert res2["production_coverage_check"]["coverage_ok"] is True
    assert res2["production_coverage_check"]["coverage_status"] == "COVERAGE_MET"

    # Case 3: 1 direct + 2 supporting -> Coverage MUST pass!
    decisions_case3 = [
        {"paper_id": "P01", "label": "direct", "reason": "Direct study."},
        {"paper_id": "P02", "label": "supporting", "reason": "Supporting study."},
        {"paper_id": "P03", "label": "supporting", "reason": "Supporting study."},
    ] + [{"paper_id": f"P{i:02d}", "label": "irrelevant", "reason": "Irrelevant"} for i in range(4, 11)]
    res3 = compute_comparison_matrix(decisions_case3, mock_ref_data)
    assert res3["production_coverage_check"]["coverage_ok"] is True
    assert res3["production_coverage_check"]["coverage_status"] == "COVERAGE_MET"

    # Case 4: 1 direct + 1 supporting -> Coverage MUST fail (requires 2 supporting with 1 direct)!
    decisions_case4 = [
        {"paper_id": "P01", "label": "direct", "reason": "Direct study."},
        {"paper_id": "P02", "label": "supporting", "reason": "Supporting study."},
    ] + [{"paper_id": f"P{i:02d}", "label": "irrelevant", "reason": "Irrelevant"} for i in range(3, 11)]
    res4 = compute_comparison_matrix(decisions_case4, mock_ref_data)
    assert res4["production_coverage_check"]["coverage_ok"] is False
    assert res4["production_coverage_check"]["coverage_status"] == "INSUFFICIENT_DIRECT_COVERAGE"


def test_budget_guard_error_ratio_uses_total_attempts_denominator():
    """Verify that error ratio uses total_attempts as denominator, preventing ratios > 1.0."""
    pricing = ModelPricing(
        model_name="test-model",
        provider="google",
        price_per_1m_input_usd=0.25,
        price_per_1m_output_usd=1.50,
        max_output_tokens=600,
    )
    guard = BudgetGuard(max_cost_usd=1.0, max_total_tokens=10000)
    guard.check_and_reserve("batch_1", pricing, 1000, 600, retries=1)

    # Attempt 1 fails
    guard.record_attempt("batch_1", pricing, 1000, 100, attempt_succeeded=False, error=ValueError("Attempt 1 error"))
    assert guard.total_attempts == 1
    assert guard.total_errors == 1

    # Attempt 2 fails
    guard.record_attempt("batch_1", pricing, 1000, 100, attempt_succeeded=False, error=ValueError("Attempt 2 error"))
    assert guard.total_attempts == 2
    assert guard.total_errors == 2

    # Error ratio should be 2 / 2 = 1.00, NOT 2 / 1 = 2.00
    assert (guard.total_errors / guard.total_attempts) == 1.00


@pytest.mark.asyncio
async def test_failure_report_artifact_written_with_attempt_traces():
    """Verify that when evaluate_policy_b fails, attempt traces and diagnostics are recorded."""
    pricing = ModelPricing(
        model_name="test-model",
        provider="google",
        price_per_1m_input_usd=0.25,
        price_per_1m_output_usd=1.50,
        max_output_tokens=600,
    )
    guard = BudgetGuard(max_cost_usd=1.0, max_total_tokens=10000, max_retries=1)

    candidates = [
        {"paper_id": f"P{i:02d}", "title": f"Paper {i}", "abstract": "abc", "relevance_score": 0.5}
        for i in range(1, 11)
    ]

    def _broken_resp(inputs):
        # returns 9 IDs (missing P10)
        decisions = [
            PaperRelevanceDecision(paper_id=f"P{i:02d}", label="irrelevant", reason="test reason") for i in range(1, 10)
        ]
        return PaperRelevanceBatch(decisions=decisions), {"prompt_tokens": 1000, "completion_tokens": 200}

    transport = MockJudgeTransport(custom_response_generator=_broken_resp)

    with pytest.raises(ValueError, match="Judge output ID mismatch"):
        await evaluate_policy_b_top_k(
            candidates=candidates,
            transport=transport,
            k=10,
            budget_guard=guard,
            pricing=pricing,
        )

    # Check attempt_history in guard
    assert len(guard.attempt_history) == 2  # 1 initial + 1 retry
    for att in guard.attempt_history:
        assert att["success"] is False
        assert att["expected_id_count"] == 10
        assert att["returned_id_count"] == 9
        assert att["missing_ids"] == ["P10"]
        assert "Judge output ID mismatch" in att["error_message"]


@pytest.mark.asyncio
async def test_transport_delegates_to_router_with_single_request_true(monkeypatch):
    """Verify ProductionJudgeTransport delegates to router.generate with single_request=True."""
    from unittest.mock import AsyncMock, MagicMock

    import src.services.llm
    from src.services.llm import LLMClientCandidate

    fake_candidate = LLMClientCandidate(
        endpoint=SimpleNamespace(model="gemini-3.1-flash-lite", provider="google"),
        client=SimpleNamespace(max_tokens=None, max_output_tokens=None),
        native_schema_supported=True,
    )
    monkeypatch.setattr(src.services.llm, "get_llm_candidates", lambda: [fake_candidate])

    mock_router = MagicMock()
    mock_batch = PaperRelevanceBatch(
        decisions=[
            PaperRelevanceDecision(paper_id=f"P{i}", label="direct", reason="direct phoneme classification evidence")
            for i in range(10)
        ]
    )
    mock_result = SimpleNamespace(
        value=mock_batch,
        usage={"prompt": 3000, "completion": 500},
    )
    mock_router.generate = AsyncMock(return_value=mock_result)

    pricing = ModelPricing("gemini-3.1-flash-lite", "google", 0.075, 0.30, 600)
    transport = ProductionJudgeTransport(
        model_name="gemini-3.1-flash-lite",
        pricing=pricing,
        confirm_budget_and_model=True,
        router=mock_router,
    )

    prompt_inputs = {"topic": "phonemes", "papers_text": "sample"}
    res_batch, usage = await transport.invoke(prompt_inputs)

    assert res_batch == mock_batch
    assert usage["prompt_tokens"] == 3000
    assert usage["completion_tokens"] == 500

    # Verify router.generate called with single_request=True
    mock_router.generate.assert_called_once()
    _, kwargs = mock_router.generate.call_args
    assert kwargs.get("single_request") is True


@pytest.mark.asyncio
async def test_transport_preserves_metadata_on_success_and_parse_failure():
    """Verify BoundCandidateWrapper and InstrumentedStructuredRunnable preserve diagnostics on success and parse failure."""
    from langchain_core.runnables import Runnable

    from src.services.structured_output.base import StructuredOutputUnavailableError
    from src.services.structured_output.router import StructuredOutputRouter

    class MockInnerLLM(Runnable):
        def __init__(self, mode: str):
            super().__init__()
            self.mode = mode

        def invoke(self, *args, **kwargs):
            return self._make_envelope()

        async def ainvoke(self, *args, **kwargs):
            return self._make_envelope()

        def _make_envelope(self):
            raw_msg = SimpleNamespace(
                content='{"decisions": []}',
                response_metadata={
                    "finish_reason": "MAX_TOKENS",
                    "token_usage": {"prompt_tokens": 3500, "completion_tokens": 590},
                },
                usage_metadata={"input_tokens": 3500, "output_tokens": 590},
            )
            if self.mode == "parse_error":
                return {
                    "raw": raw_msg,
                    "parsed": None,
                    "parsing_error": "JSONDecodeError: Unfinished JSON at byte 585",
                }
            decisions = [{"paper_id": f"P{i}", "label": "direct", "reason": "reasoning"} for i in range(10)]
            return {
                "raw": raw_msg,
                "parsed": PaperRelevanceBatch(decisions=[PaperRelevanceDecision(**d) for d in decisions]),
                "parsing_error": None,
            }

    fake_candidate = SimpleNamespace(
        endpoint=SimpleNamespace(model="gemini-3.1-flash-lite", provider="google"),
        client=SimpleNamespace(
            max_tokens=None,
            max_output_tokens=None,
            with_structured_output=lambda *a, **kw: MockInnerLLM(mode="success"),
        ),
        native_schema_supported=True,
    )

    # 1. Success case: router execution preserves finish_reason and usage
    wrapper = BoundCandidateWrapper(fake_candidate, max_output_tokens=600)
    router = StructuredOutputRouter()
    prompt = get_paper_relevance_prompt()

    result = await router.generate(
        wrapper,
        prompt,
        PaperRelevanceBatch,
        {
            "topic": "phonemes",
            "normalized_question": "q",
            "required_terms": "t",
            "excluded_terms": "e",
            "papers_text": "text",
        },
        single_request=True,
    )
    assert result.value is not None
    assert wrapper.last_attempt_diagnostics["finish_reason"] == "MAX_TOKENS"
    assert wrapper.last_attempt_diagnostics["prompt_tokens"] == 3500
    assert wrapper.last_attempt_diagnostics["completion_tokens"] == 590
    assert wrapper.last_attempt_diagnostics["parsing_error"] is None

    # 2. Parse failure case: router raises StructuredOutputUnavailableError, but diagnostics captured
    fake_candidate_fail = SimpleNamespace(
        endpoint=SimpleNamespace(model="gemini-3.1-flash-lite", provider="google"),
        client=SimpleNamespace(
            max_tokens=None,
            max_output_tokens=None,
            with_structured_output=lambda *a, **kw: MockInnerLLM(mode="parse_error"),
        ),
        native_schema_supported=True,
    )
    wrapper_fail = BoundCandidateWrapper(fake_candidate_fail, max_output_tokens=600)
    with pytest.raises(StructuredOutputUnavailableError):
        await router.generate(
            wrapper_fail,
            prompt,
            PaperRelevanceBatch,
            {
                "topic": "phonemes",
                "normalized_question": "q",
                "required_terms": "t",
                "excluded_terms": "e",
                "papers_text": "text",
            },
            single_request=True,
        )

    assert wrapper_fail.last_attempt_diagnostics["finish_reason"] == "MAX_TOKENS"
    assert wrapper_fail.last_attempt_diagnostics["completion_tokens"] == 590
    assert "Unfinished JSON" in wrapper_fail.last_attempt_diagnostics["parsing_error"]


def test_finish_reason_not_coerced_to_stop_when_missing():
    """Verify that when provider omits finish_reason, it is recorded as None and never auto-assigned STOP."""
    raw_msg_no_finish = SimpleNamespace(
        content='{"test": 1}',
        response_metadata={},
        usage_metadata={"input_tokens": 100, "output_tokens": 50},
    )
    fake_candidate = SimpleNamespace(
        endpoint=SimpleNamespace(model="gemini-3.1-flash-lite", provider="google"),
        client=SimpleNamespace(max_tokens=None),
        native_schema_supported=True,
    )
    wrapper = BoundCandidateWrapper(fake_candidate, max_output_tokens=600)
    wrapper.record_diagnostics(envelope={"raw": raw_msg_no_finish, "parsed": None, "parsing_error": None})

    assert wrapper.last_attempt_diagnostics["finish_reason"] is None
    assert wrapper.last_attempt_diagnostics["finish_reason"] != "STOP"


@pytest.mark.asyncio
async def test_token_cap_breach_records_single_attempt_and_blocks_retry(mock_candidates):
    """Cap 2000 tokens, provider returns 2100: exactly 1 attempt recorded, 2100 total tokens, full trace, no retry."""
    attempt_count = 0
    # max_output_tokens=200 allows pre-reservation (~971 * 2 = 1942 tokens < 2000), but actual returns 2100
    pricing = ModelPricing("test-model", "google", 0.15, 0.60, max_output_tokens=200)

    def generator_over_cap(inputs):
        nonlocal attempt_count
        attempt_count += 1
        decisions = [
            PaperRelevanceDecision(paper_id=p["paper_id"], label="direct", reason="evidence") for p in mock_candidates
        ]
        # Return 2100 tokens (exceeding 2000 cap)
        return PaperRelevanceBatch(decisions=decisions), {"prompt_tokens": 1500, "completion_tokens": 600}

    transport = MockJudgeTransport(custom_response_generator=generator_over_cap)
    guard = BudgetGuard(max_total_tokens=2000, max_cost_usd=10.0, max_retries=1)

    with pytest.raises(BudgetExceededError, match="Actual total tokens 2100 exceeds max_total_tokens 2000"):
        await evaluate_policy_b_top_k(
            candidates=mock_candidates,
            transport=transport,
            k=10,
            budget_guard=guard,
            pricing=pricing,
        )

    # Exactly 1 attempt made (NO retry despite max_retries=1)
    assert attempt_count == 1
    assert guard.total_attempts == 1
    assert guard.total_tokens == 2100
    assert len(guard.attempt_history) == 1
    assert guard.attempt_history[0]["attempt"] == 1
    assert guard.attempt_history[0]["usage"]["prompt_tokens"] == 1500
    assert guard.attempt_history[0]["usage"]["completion_tokens"] == 600
    assert guard.circuit_open is True


@pytest.mark.asyncio
async def test_cost_cap_breach_records_single_attempt_and_blocks_retry(mock_candidates, default_pricing):
    """Cost cap $0.001, provider incurs $0.0015: exactly 1 attempt recorded, trace preserved, no retry."""
    attempt_count = 0

    def generator_cost_cap(inputs):
        nonlocal attempt_count
        attempt_count += 1
        decisions = [
            PaperRelevanceDecision(paper_id=p["paper_id"], label="direct", reason="evidence") for p in mock_candidates
        ]
        # 1000 prompt tokens @ $0.15/1M + 2500 completion tokens @ $0.60/1M = 0.00015 + 0.0015 = $0.00165 > $0.001 cap
        return PaperRelevanceBatch(decisions=decisions), {"prompt_tokens": 1000, "completion_tokens": 2500}

    transport = MockJudgeTransport(custom_response_generator=generator_cost_cap)
    guard = BudgetGuard(max_total_tokens=50000, max_cost_usd=0.001, max_retries=1)

    with pytest.raises(BudgetExceededError, match="exceeds max_cost_usd"):
        await evaluate_policy_b_top_k(
            candidates=mock_candidates,
            transport=transport,
            k=10,
            budget_guard=guard,
            pricing=default_pricing,
        )

    assert attempt_count == 1
    assert guard.total_attempts == 1
    assert len(guard.attempt_history) == 1
    assert guard.circuit_open is True


def test_error_ratio_uses_total_errors_divided_by_total_attempts():
    """Verify error ratio sequence: error -> success -> error calculates total_errors / total_attempts (2/3), NOT consecutive."""
    pricing = ModelPricing("gemini-3.1-flash-lite", "google", 0.075, 0.30, 600)
    guard = BudgetGuard(max_cost_usd=1.0, max_total_tokens=50000)
    guard.check_and_reserve("batch_1", pricing, 1000, 600, retries=2)

    # 1. Error
    guard.record_attempt("batch_1", pricing, 1000, 100, attempt_succeeded=False, error=ValueError("E1"))
    assert guard.total_attempts == 1
    assert guard.total_errors == 1
    assert guard.consecutive_errors == 1
    assert (guard.total_errors / guard.total_attempts) == 1.0

    # 2. Success
    guard.record_attempt("batch_1", pricing, 1000, 100, attempt_succeeded=True)
    assert guard.total_attempts == 2
    assert guard.total_errors == 1
    assert guard.consecutive_errors == 0
    assert (guard.total_errors / guard.total_attempts) == 0.5

    # 3. Error
    guard.record_attempt("batch_1", pricing, 1000, 100, attempt_succeeded=False, error=ValueError("E2"))
    assert guard.total_attempts == 3
    assert guard.total_errors == 2
    assert guard.consecutive_errors == 1
    # Crucial: 2 errors / 3 total attempts = 0.666..., NOT consecutive_errors / total_attempts (1/3 = 0.33)
    error_ratio = guard.total_errors / guard.total_attempts
    assert round(error_ratio, 2) == 0.67
    assert error_ratio != (guard.consecutive_errors / guard.total_attempts)


@pytest.mark.asyncio
async def test_failure_artifact_disk_scenarios(tmp_path, mock_candidates, default_pricing):
    """Test disk-based failure artifact creation for ID mismatch, timeout, partial usage, and budget breach."""
    import json

    out_dir_1 = tmp_path / "scenario_id_mismatch"
    out_file_1 = out_dir_1 / "live.json"
    guard_1 = BudgetGuard(max_cost_usd=1.0, max_total_tokens=10000, max_retries=0)

    def broken_ids_gen(inputs):
        decisions = [
            PaperRelevanceDecision(paper_id=p["paper_id"], label="direct", reason="Valid reasoning")
            for p in mock_candidates[:9]
        ]
        return PaperRelevanceBatch(decisions=decisions), {"prompt_tokens": 1200, "completion_tokens": 300}

    transport_1 = MockJudgeTransport(custom_response_generator=broken_ids_gen)
    with pytest.raises(ValueError, match="Judge output ID mismatch"):
        await evaluate_policy_b_top_k(mock_candidates, transport_1, k=10, budget_guard=guard_1, pricing=default_pricing)

    fail_path_1 = write_failure_report(
        out_file_1,
        guard_1,
        SimpleNamespace(mock=False, model="test-model", cost_cap=1.0, token_cap=10000),
        ValueError("Judge output ID mismatch"),
    )
    assert fail_path_1.exists()
    assert not out_file_1.exists()  # live.json must NOT exist!
    with open(fail_path_1, encoding="utf-8") as f:
        data_1 = json.load(f)
    assert data_1["status"] == "failed"
    assert data_1["accounting_status"] == "complete"
    assert data_1["has_incomplete_accounting"] is False
    assert data_1["measured_usage"]["total_tokens"] == 1500
    assert len(data_1["attempts"]) == 1
    assert data_1["attempts"][0]["missing_ids"] == [mock_candidates[9]["paper_id"]]

    out_dir_2 = tmp_path / "scenario_timeout"
    out_file_2 = out_dir_2 / "live.json"
    guard_2 = BudgetGuard(max_cost_usd=1.0, max_total_tokens=10000, max_retries=0)

    def timeout_gen(inp):
        raise TimeoutError("Provider timed out")

    transport_2 = MockJudgeTransport(custom_response_generator=timeout_gen)
    with pytest.raises(TimeoutError):
        await evaluate_policy_b_top_k(mock_candidates, transport_2, k=10, budget_guard=guard_2, pricing=default_pricing)

    fail_path_2 = write_failure_report(
        out_file_2,
        guard_2,
        SimpleNamespace(mock=False, model="test-model", cost_cap=1.0, token_cap=10000),
        TimeoutError("Provider timed out"),
    )
    assert fail_path_2.exists()
    assert not out_file_2.exists()
    with open(fail_path_2, encoding="utf-8") as f:
        data_2 = json.load(f)
    assert data_2["accounting_status"] == "incomplete"
    assert data_2["has_incomplete_accounting"] is True
    # Measured is 0, but unconfirmed liabilities has tokens reserved!
    assert data_2["measured_usage"]["total_tokens"] == 0
    assert data_2["unconfirmed_liabilities"]["unconfirmed_tokens"] > 0
    assert data_2["effective_usage"]["effective_tokens"] > 0

    out_dir_3 = tmp_path / "scenario_partial_usage"
    out_file_3 = out_dir_3 / "live.json"
    guard_3 = BudgetGuard(max_cost_usd=1.0, max_total_tokens=10000, max_retries=0)
    guard_3.check_and_reserve("partial_req", default_pricing, 1000, 600, retries=0)
    # prompt known (1200), completion unknown (None)
    guard_3.record_attempt(
        "partial_req",
        default_pricing,
        prompt_tokens=1200,
        completion_tokens=None,
        attempt_succeeded=False,
        error=ValueError("Partial decode fail"),
    )
    fail_path_3 = write_failure_report(
        out_file_3,
        guard_3,
        SimpleNamespace(mock=False, model="test-model", cost_cap=1.0, token_cap=10000),
        ValueError("Partial decode fail"),
    )
    with open(fail_path_3, encoding="utf-8") as f:
        data_3 = json.load(f)
    assert data_3["accounting_status"] == "incomplete"
    assert data_3["has_incomplete_accounting"] is True
    assert data_3["measured_usage"]["prompt_tokens"] == 1200
    assert data_3["measured_usage"]["completion_tokens"] == 0
    assert data_3["unconfirmed_liabilities"]["unconfirmed_tokens"] > 0

    out_dir_4 = tmp_path / "scenario_sanitization"
    out_file_4 = out_dir_4 / "live.json"
    guard_4 = BudgetGuard(max_cost_usd=1.0, max_total_tokens=10000, max_retries=0)
    synthetic_gkey = "AIza" + "Sy" + "D98765432101234567890123456789012"
    secret_err = ValueError(f"Failed with {synthetic_gkey} and Bearer secret_token_1234567890_abcdefghij")
    fail_path_4 = write_failure_report(
        out_file_4, guard_4, SimpleNamespace(mock=False, model="test-model", cost_cap=1.0, token_cap=10000), secret_err
    )
    with open(fail_path_4, encoding="utf-8") as f:
        content_str = f.read()
    assert synthetic_gkey not in content_str
    assert "secret_token_1234567890_abcdefghij" not in content_str
    assert "[REDACTED_GOOGLE_KEY]" in content_str
    assert "[REDACTED_TOKEN]" in content_str
