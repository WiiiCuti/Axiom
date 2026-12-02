"""Screening Judge Evaluation Runner.

Evaluates Axiom literature screening policies (Policy A: Threshold=0.40 vs Policy B: Top-K=10)
using the exact production screening judge prompt (get_paper_relevance_prompt),
schema (PaperRelevanceBatch / PaperRelevanceDecision), and candidate paper formatting.

Guardrails enforced by code:
1. Pre-request hard-stop budget checks (estimated prompt + completion + retries for both tokens and USD).
2. Per-attempt token and cost accounting: records provider usage even on schema/ID failures.
3. Preserves in-flight reservations across retries until request completion.
4. Hard caps enforced on both token count and USD expenditure after every attempt.
5. Strict execution loop with per-attempt timeout and exponential backoff retry.
6. Circuit breaker: trips immediately on consecutive failures (>=3) or cap breach.
7. Strict schema validation via Pydantic model PaperRelevanceBatch; rejects invalid labels, short reasons, and ID discrepancies.
8. Pluggable transport architecture:
   - MockJudgeTransport: Offline simulation with production prompt validation.
   - ProductionJudgeTransport: Strictly binds the approved model, provider, output limit, and single-request execution.
9. Safety lock: live calls blocked unless explicit --confirm-budget-and-model and --no-mock are provided.
"""

from __future__ import annotations

import abc
import argparse
import asyncio
import copy
import hashlib
import json
import logging
import re
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

# Ensure repo root is in sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from langchain_core.runnables import Runnable  # noqa: E402
from pydantic import ValidationError  # noqa: E402

from src.agents.prompts.relevance import (  # noqa: E402
    PaperRelevanceBatch,
    PaperRelevanceDecision,
    get_paper_relevance_prompt,
)

# Setup logger
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("screening_judge_eval")
logger.setLevel(logging.INFO)

# Production Prompt & Question Constants
RESEARCH_TOPIC = "phoneme classification model families and failure conditions from numeric acoustic features"
NORMALIZED_QUESTION = (
    "In phoneme classification from numeric acoustic features, which model families—margin-based "
    "classifiers (e.g., support vector machines), ensembles (e.g., random forests, boosting), and "
    "probabilistic models (e.g., Gaussian or logistic regression)—have been shown to improve over "
    "nearest-centroid baselines, and under what conditions (e.g., class overlap, non-linear decision "
    "boundaries, feature scaling) do these models fail or underperform?"
)
REQUIRED_TERMS = [
    "phoneme classification",
    "margin-based",
    "ensemble",
    "probabilistic",
    "nearest-centroid",
]
EXCLUDED_TERMS = ["speech synthesis", "speaker verification", "text-to-speech"]


class BudgetExceededError(Exception):
    """Raised when an operation would exceed financial or token budgets."""


class CircuitBreakerError(Exception):
    """Raised when error thresholds trip circuit breaker protection."""


@dataclass
class ModelPricing:
    model_name: str
    provider: str
    price_per_1m_input_usd: float
    price_per_1m_output_usd: float
    max_output_tokens: int = 600


def canonical_provider(provider: str | None) -> str:
    """Normalize provider names across Axiom conventions and runner pricing tables."""
    if not provider:
        return ""
    p = provider.strip().lower()
    if p in ("google", "google_genai", "gemini"):
        return "google"
    return p


DEFAULT_JUDGE_MODEL = "gemini-3.1-flash-lite"

MODEL_PRICING_TABLE: dict[str, ModelPricing] = {
    DEFAULT_JUDGE_MODEL: ModelPricing(
        model_name=DEFAULT_JUDGE_MODEL,
        provider="google",
        price_per_1m_input_usd=0.25,
        price_per_1m_output_usd=1.50,
        max_output_tokens=600,
    ),
    "gemini-2.5-flash": ModelPricing(
        model_name="gemini-2.5-flash",
        provider="google",
        price_per_1m_input_usd=0.30,  # Official Google Gemini 2.5 Flash Standard pricing (prompts <= 128k)
        price_per_1m_output_usd=2.50,  # Output tokens (includes thinking tokens)
        max_output_tokens=600,
    ),
    "meta-llama/llama-3.3-70b-instruct": ModelPricing(
        model_name="meta-llama/llama-3.3-70b-instruct",
        provider="openrouter",
        price_per_1m_input_usd=0.12,
        price_per_1m_output_usd=0.30,
        max_output_tokens=600,
    ),
}


@dataclass
class BudgetGuard:
    """Pre-request hard budget enforcer and circuit breaker with per-attempt accounting."""

    max_cost_usd: float = 0.20
    max_total_tokens: int = 15_000
    timeout_seconds: float = 20.0
    max_retries: int = 1
    consecutive_error_limit: int = 3
    max_error_ratio: float = 0.20
    total_spent_usd: float = 0.0
    in_flight_usd: float = 0.0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    in_flight_tokens: int = 0
    unknown_usage_attempts: int = 0
    unconfirmed_tokens: int = 0
    unconfirmed_cost_usd: float = 0.0
    consecutive_errors: int = 0
    total_errors: int = 0
    total_requests: int = 0
    total_attempts: int = 0
    circuit_open: bool = False
    reservations: dict[str, dict[str, Any]] = field(default_factory=dict)
    attempt_history: list[dict[str, Any]] = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        """Total known/measured tokens."""
        return self.total_prompt_tokens + self.total_completion_tokens

    @property
    def has_incomplete_accounting(self) -> bool:
        """True if any attempt had unknown usage, making total spending an incomplete lower bound."""
        return self.unknown_usage_attempts > 0

    @property
    def total_effective_tokens(self) -> int:
        """Total measured tokens plus unconfirmed liabilities from attempts with unknown usage."""
        return self.total_tokens + self.unconfirmed_tokens

    @property
    def total_effective_cost_usd(self) -> float:
        """Total measured cost plus unconfirmed liabilities from attempts with unknown usage."""
        return self.total_spent_usd + self.unconfirmed_cost_usd

    def estimate_cost(
        self,
        pricing: ModelPricing,
        est_prompt_tokens: int,
        max_completion_tokens: int,
        retries: int = 1,
    ) -> float:
        single_req_cost = (
            est_prompt_tokens * pricing.price_per_1m_input_usd + max_completion_tokens * pricing.price_per_1m_output_usd
        ) / 1_000_000.0
        return single_req_cost * (1 + retries)

    def check_and_reserve(
        self,
        request_id: str,
        pricing: ModelPricing,
        est_prompt_tokens: int,
        max_completion_tokens: int,
        retries: int | None = None,
    ) -> float:
        if self.circuit_open:
            raise CircuitBreakerError("Circuit breaker is OPEN. Refusing new requests.")

        if retries is None:
            retries = self.max_retries

        # 1. Token limit check: MUST factor in retries and unconfirmed liabilities
        expected_tokens = (est_prompt_tokens + max_completion_tokens) * (1 + retries)
        projected_tokens = self.total_effective_tokens + self.in_flight_tokens + expected_tokens
        if projected_tokens > self.max_total_tokens:
            raise BudgetExceededError(
                f"Projected tokens {projected_tokens} (incl. {retries} retries) exceeds max_total_tokens {self.max_total_tokens} "
                f"(effective: {self.total_effective_tokens}, in-flight: {self.in_flight_tokens}, expected: {expected_tokens})"
            )

        # 2. Financial cost check: MUST factor in retries and unconfirmed liabilities
        expected_cost = self.estimate_cost(pricing, est_prompt_tokens, max_completion_tokens, retries=retries)
        projected_cost = self.total_effective_cost_usd + self.in_flight_usd + expected_cost
        if projected_cost > self.max_cost_usd:
            raise BudgetExceededError(
                f"Projected cost ${projected_cost:.5f} exceeds hard cap ${self.max_cost_usd:.5f} "
                f"(effective spent: ${self.total_effective_cost_usd:.5f}, in-flight: ${self.in_flight_usd:.5f}, expected: ${expected_cost:.5f})"
            )

        self.in_flight_usd += expected_cost
        self.in_flight_tokens += expected_tokens
        single_attempt_prompt_tokens = est_prompt_tokens
        single_attempt_completion_tokens = max_completion_tokens
        single_attempt_tokens = est_prompt_tokens + max_completion_tokens
        single_attempt_prompt_cost = (est_prompt_tokens * pricing.price_per_1m_input_usd) / 1_000_000.0
        single_attempt_completion_cost = (max_completion_tokens * pricing.price_per_1m_output_usd) / 1_000_000.0
        single_attempt_cost = single_attempt_prompt_cost + single_attempt_completion_cost

        self.reservations[request_id] = {
            "total_reserved_cost": expected_cost,
            "total_reserved_tokens": expected_tokens,
            "retries": retries,
            "remaining_attempts": 1 + retries,
            "single_attempt_cost": single_attempt_cost,
            "single_attempt_tokens": single_attempt_tokens,
            "single_attempt_prompt_tokens": single_attempt_prompt_tokens,
            "single_attempt_completion_tokens": single_attempt_completion_tokens,
            "single_attempt_prompt_cost": single_attempt_prompt_cost,
            "single_attempt_completion_cost": single_attempt_completion_cost,
        }
        self.total_requests += 1
        logger.info(
            "Budget reserved for %s: $%.5f, %d tokens (projected total: $%.5f, %d tokens)",
            request_id,
            expected_cost,
            expected_tokens,
            projected_cost,
            projected_tokens,
        )
        return expected_cost

    def verify_pre_dispatch(self, request_id: str, pricing: ModelPricing) -> None:
        """Verify that current effective usage + remaining reservation does not exceed caps.

        Must be called BEFORE every dispatch (initial attempt and all retries) to ensure
        the cap is not breached before the network request is initiated.
        """
        if self.circuit_open:
            raise CircuitBreakerError("Circuit breaker is OPEN. Refusing dispatch.")

        res = self.reservations.get(request_id)
        if not res:
            raise BudgetExceededError(f"No active reservation found for request '{request_id}'")

        # Projected usage before sending this attempt
        projected_tokens = self.total_effective_tokens + self.in_flight_tokens
        projected_cost = self.total_effective_cost_usd + self.in_flight_usd

        if projected_tokens > self.max_total_tokens:
            self.circuit_open = True
            logger.critical(
                "PRE-DISPATCH TOKEN CAP BREACHED: projected %d > cap %d before attempt dispatch",
                projected_tokens,
                self.max_total_tokens,
            )
            raise BudgetExceededError(
                f"Pre-dispatch check failed: projected tokens {projected_tokens} exceeds max_total_tokens {self.max_total_tokens}"
            )

        if projected_cost > self.max_cost_usd:
            self.circuit_open = True
            logger.critical(
                "PRE-DISPATCH COST CAP BREACHED: projected $%.5f > cap $%.5f before attempt dispatch",
                projected_cost,
                self.max_cost_usd,
            )
            raise BudgetExceededError(
                f"Pre-dispatch check failed: projected cost ${projected_cost:.5f} exceeds max_cost_usd ${self.max_cost_usd:.5f}"
            )

    def record_attempt(
        self,
        request_id: str,
        pricing: ModelPricing,
        prompt_tokens: int | None,
        completion_tokens: int | None,
        attempt_succeeded: bool = True,
        error: Exception | None = None,
        attempt_trace: dict[str, Any] | None = None,
    ) -> float:
        """Record usage and outcome of one attempt, preserving reservation for future retries."""
        res = self.reservations.get(request_id)
        single_cost = 0.0
        single_tokens = 0
        single_prompt_tokens = 0
        single_completion_tokens = 0
        single_prompt_cost = 0.0
        single_completion_cost = 0.0
        if res and res["remaining_attempts"] > 0:
            # Deduct one attempt's worth of reservation from in-flight
            single_cost = res["single_attempt_cost"]
            single_tokens = res["single_attempt_tokens"]
            single_prompt_tokens = res.get("single_attempt_prompt_tokens", single_tokens // 2)
            single_completion_tokens = res.get("single_attempt_completion_tokens", single_tokens - single_prompt_tokens)
            single_prompt_cost = res.get("single_attempt_prompt_cost", single_cost / 2.0)
            single_completion_cost = res.get("single_attempt_completion_cost", single_cost - single_prompt_cost)
            self.in_flight_usd = max(0.0, self.in_flight_usd - single_cost)
            self.in_flight_tokens = max(0, self.in_flight_tokens - single_tokens)
            res["remaining_attempts"] -= 1

        actual_prompt_cost = 0.0
        if prompt_tokens is not None:
            actual_prompt_cost = (prompt_tokens * pricing.price_per_1m_input_usd) / 1_000_000.0
            self.total_spent_usd += actual_prompt_cost
            self.total_prompt_tokens += prompt_tokens
        else:
            self.unconfirmed_tokens += single_prompt_tokens
            self.unconfirmed_cost_usd += single_prompt_cost

        actual_completion_cost = 0.0
        if completion_tokens is not None:
            actual_completion_cost = (completion_tokens * pricing.price_per_1m_output_usd) / 1_000_000.0
            self.total_spent_usd += actual_completion_cost
            self.total_completion_tokens += completion_tokens
        else:
            self.unconfirmed_tokens += single_completion_tokens
            self.unconfirmed_cost_usd += single_completion_cost

        if prompt_tokens is None or completion_tokens is None:
            self.unknown_usage_attempts += 1
            logger.warning(
                "Attempt on %s produced partial or unknown usage (prompt=%s, completion=%s). "
                "Retaining unconfirmed liabilities (prompt=%s, completion=%s). Accounting marked incomplete.",
                request_id,
                prompt_tokens,
                completion_tokens,
                "known" if prompt_tokens is not None else f"{single_prompt_tokens} tokens",
                "known" if completion_tokens is not None else f"{single_completion_tokens} tokens",
            )

        actual_cost = actual_prompt_cost + actual_completion_cost

        # 1. Update attempt count, counters, and error ratio FIRST
        self.total_attempts += 1
        if attempt_succeeded:
            self.consecutive_errors = 0
            logger.info(
                "Attempt on %s succeeded: tokens (%s in, %s out), cost $%.5f (total spent: $%.5f, %d tokens)",
                request_id,
                prompt_tokens,
                completion_tokens,
                actual_cost,
                self.total_spent_usd,
                self.total_tokens,
            )
        else:
            self.consecutive_errors += 1
            self.total_errors += 1
            error_ratio = self.total_errors / max(1, self.total_attempts)
            logger.warning(
                "Attempt on %s failed (%s: %s). Consecutive errors: %d, Error ratio: %.2f (%d/%d)",
                request_id,
                type(error).__name__ if error else "Unknown",
                error,
                self.consecutive_errors,
                error_ratio,
                self.total_errors,
                self.total_attempts,
            )
            if self.consecutive_errors >= self.consecutive_error_limit:
                self.circuit_open = True
                logger.critical("CIRCUIT BREAKER TRIPPED: %d consecutive errors!", self.consecutive_errors)
            elif self.total_attempts >= 5 and error_ratio > self.max_error_ratio:
                self.circuit_open = True
                logger.critical(
                    "CIRCUIT BREAKER TRIPPED: error ratio %.2f > %.2f!",
                    error_ratio,
                    self.max_error_ratio,
                )

        # 2. Append attempt trace to attempt_history BEFORE checking caps
        if attempt_trace is not None:
            self.attempt_history.append(attempt_trace)

        # 3. Hard Cap Check: Immediately fail and trip circuit breaker if effective tokens or cost caps breached
        if self.total_effective_tokens > self.max_total_tokens:
            self.circuit_open = True
            logger.critical(
                "TOKEN CAP BREACHED: effective total %d (known %d + unconfirmed %d) > cap %d",
                self.total_effective_tokens,
                self.total_tokens,
                self.unconfirmed_tokens,
                self.max_total_tokens,
            )
            raise BudgetExceededError(
                f"Actual total tokens {self.total_effective_tokens} exceeds max_total_tokens {self.max_total_tokens}"
            )

        if self.total_effective_cost_usd > self.max_cost_usd:
            self.circuit_open = True
            logger.critical(
                "HARD COST CAP BREACHED: effective spent $%.5f (known $%.5f + unconfirmed $%.5f) > cap $%.5f",
                self.total_effective_cost_usd,
                self.total_spent_usd,
                self.unconfirmed_cost_usd,
                self.max_cost_usd,
            )
            raise BudgetExceededError(
                f"Actual total cost ${self.total_effective_cost_usd:.5f} exceeds max_cost_usd ${self.max_cost_usd:.5f}"
            )

        return actual_cost

    def finalize_reservation(self, request_id: str) -> None:
        """Release any leftover in-flight reservation once all attempts for request_id finish."""
        res = self.reservations.pop(request_id, None)
        if res and res["remaining_attempts"] > 0:
            leftover_cost = res["single_attempt_cost"] * res["remaining_attempts"]
            leftover_tokens = res["single_attempt_tokens"] * res["remaining_attempts"]
            self.in_flight_usd = max(0.0, self.in_flight_usd - leftover_cost)
            self.in_flight_tokens = max(0, self.in_flight_tokens - leftover_tokens)


class JudgeTransport(abc.ABC):
    """Abstract interface for executing structured judge calls."""

    @abc.abstractmethod
    async def invoke(self, prompt_inputs: dict[str, Any]) -> tuple[PaperRelevanceBatch, dict[str, Any]]:
        """Invoke judge. Returns (PaperRelevanceBatch, usage_dict with prompt_tokens and completion_tokens)."""


class MockJudgeTransport(JudgeTransport):
    """Offline mock transport that validates prompt formatting and returns structured decisions."""

    def __init__(
        self,
        custom_response_generator: Callable[
            [dict[str, Any]], tuple[dict[str, Any] | PaperRelevanceBatch, dict[str, Any]]
        ]
        | None = None,
        latency_seconds: float = 0.05,
    ):
        self.custom_response_generator = custom_response_generator
        self.latency_seconds = latency_seconds
        self.prompt_template = get_paper_relevance_prompt()

    async def invoke(self, prompt_inputs: dict[str, Any]) -> tuple[PaperRelevanceBatch, dict[str, Any]]:
        # Exercise production prompt formatting to catch template bugs
        formatted_messages = self.prompt_template.format_messages(**prompt_inputs)
        assert len(formatted_messages) == 2, "Expected system + human prompt messages"

        if self.latency_seconds > 0:
            await asyncio.sleep(self.latency_seconds)

        if self.custom_response_generator is not None:
            raw_batch, usage = self.custom_response_generator(prompt_inputs)
            if isinstance(raw_batch, Exception):
                setattr(raw_batch, "usage", usage)
                raise raw_batch
            if isinstance(raw_batch, PaperRelevanceBatch):
                return raw_batch, usage
            try:
                # Validate through Pydantic to ensure schema enforcement
                validated_batch = PaperRelevanceBatch.model_validate(raw_batch)
                return validated_batch, usage
            except Exception as exc:
                setattr(exc, "usage", usage)
                raise exc

        # Default realistic mock responses matching production taxonomy
        default_decisions = [
            PaperRelevanceDecision(
                paper_id="W2914277910",
                label="supporting",
                reason="Presents CNN + SVM hierarchy for acoustic phoneme classification with theoretical guarantees on TIMIT, comparing against HMM baselines.",
            ),
            PaperRelevanceDecision(
                paper_id="W2929836470",
                label="supporting",
                reason="Uses SVM classifier with Mellin transform representations for phoneme classification on TIMIT dataset.",
            ),
            PaperRelevanceDecision(
                paper_id="W2733417325",
                label="irrelevant",
                reason="Covers general acoustic analysis without evaluating comparative phoneme classification models.",
            ),
            PaperRelevanceDecision(
                paper_id="W633406765",
                label="irrelevant",
                reason="Focuses on speech synthesis and prosody rather than phonetic classifier comparisons.",
            ),
            PaperRelevanceDecision(
                paper_id="W1634752325",
                label="irrelevant",
                reason="Focuses on speaker identification and voice pathology rather than phoneme classification models.",
            ),
            PaperRelevanceDecision(
                paper_id="W2079674300",
                label="irrelevant",
                reason="Investigates auditory filterbanks for noise robustness in speech recognition generally.",
            ),
            PaperRelevanceDecision(
                paper_id="W4200633270",
                label="irrelevant",
                reason="Studies keyword spotting in continuous audio streams rather than phoneme boundary classification.",
            ),
            PaperRelevanceDecision(
                paper_id="W215523972",
                label="irrelevant",
                reason="Evaluates pitch estimation algorithms on music signals without acoustic phonetic models.",
            ),
            PaperRelevanceDecision(
                paper_id="W2098905873",
                label="irrelevant",
                reason="Presents speech enhancement preprocessing without evaluating phoneme classification failure boundaries.",
            ),
            PaperRelevanceDecision(
                paper_id="W1498180239",
                label="irrelevant",
                reason="Discusses speech corpus collection methodology without empirical classifier benchmarks.",
            ),
        ]
        return PaperRelevanceBatch(decisions=default_decisions), {
            "prompt_tokens": 3250,
            "completion_tokens": 480,
        }


class InstrumentedStructuredRunnable(Runnable):
    """LangChain Runnable wrapper intercepting structured output execution to preserve diagnostics.

    Delegates all runnable behavior to the inner runnable while capturing envelope/diagnostics
    on candidate wrapper, preserving finish_reason, usage, raw snippets, and parsing errors
    through router/adapter boundaries.
    """

    def __init__(self, inner: Any, candidate_wrapper: BoundCandidateWrapper):
        super().__init__()
        self._inner = inner
        self._candidate_wrapper = candidate_wrapper

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    async def ainvoke(self, input_val: Any, config: Any = None, **kwargs: Any) -> Any:
        try:
            if config is not None:
                kwargs["config"] = config
            envelope = await self._inner.ainvoke(input_val, **kwargs)
        except Exception as exc:
            self._candidate_wrapper.record_diagnostics(error=exc)
            raise exc

        self._candidate_wrapper.record_diagnostics(envelope=envelope)
        return envelope

    def invoke(self, input_val: Any, config: Any = None, **kwargs: Any) -> Any:
        try:
            if config is not None:
                kwargs["config"] = config
            envelope = self._inner.invoke(input_val, **kwargs)
        except Exception as exc:
            self._candidate_wrapper.record_diagnostics(error=exc)
            raise exc

        self._candidate_wrapper.record_diagnostics(envelope=envelope)
        return envelope


class BoundCandidateWrapper:
    """Wraps LLMClientCandidate to guarantee output token limits reach the final execution payload.

    Under LangChain, client.bind(max_tokens=...) produces a RunnableBinding that loses its kwargs
    when the structured output adapter calls candidate.with_structured_output().
    BoundCandidateWrapper creates an isolated shallow copy of the underlying client so shared
    singleton pool clients are never mutated in-place, configures output token limits on the copy,
    and intercepts with_structured_output() to re-bind max_tokens directly on the resulting structured runnable,
    ensuring max_output_tokens reaches the payload even through native JSON schema adapters.
    It returns an InstrumentedStructuredRunnable that transparently records diagnostics (finish_reason,
    usage, sanitized response snippet, and parsing errors) across router and adapter boundaries.
    """

    def __init__(self, candidate: Any, max_output_tokens: int):
        self._candidate = candidate
        self.endpoint = getattr(candidate, "endpoint", None)
        self.native_schema_supported = getattr(candidate, "native_schema_supported", True)
        self.max_output_tokens = max_output_tokens
        self.last_attempt_diagnostics: dict[str, Any] = {}

        raw_client = getattr(candidate, "client", candidate)
        # Isolate client via copy.copy to avoid mutating shared pool singletons
        try:
            client = copy.copy(raw_client)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to create isolated copy of candidate client ({type(raw_client).__name__}): {exc}. "
                "Refusing to use shared pool client to prevent process-wide mutation."
            ) from exc

        if client is raw_client:
            raise RuntimeError(
                f"Client copy of ({type(raw_client).__name__}) returned the identical singleton instance. "
                "Refusing to use shared pool client to prevent process-wide mutation."
            )

        provider_str = canonical_provider(getattr(self.endpoint, "provider", None))
        is_google = provider_str == "google" or hasattr(client, "max_output_tokens")

        if hasattr(client, "model_kwargs") and isinstance(client.model_kwargs, dict):
            client.model_kwargs = copy.copy(client.model_kwargs)
            if not is_google:
                client.model_kwargs["max_tokens"] = max_output_tokens

        if hasattr(client, "max_output_tokens"):
            try:
                setattr(client, "max_output_tokens", max_output_tokens)
            except Exception:
                pass
        if not is_google and hasattr(client, "max_tokens"):
            try:
                setattr(client, "max_tokens", max_output_tokens)
            except Exception:
                pass
        if hasattr(client, "max_completion_tokens"):
            try:
                setattr(client, "max_completion_tokens", max_output_tokens)
            except Exception:
                pass

        self.client = client
        self.is_google = is_google

    def record_diagnostics(self, envelope: Any = None, error: Exception | None = None) -> None:
        """Capture attempt diagnostics from envelope or exception without defaulting finish_reason to STOP."""
        finish_reason = None
        raw_snippet = None
        prompt_tokens = None
        completion_tokens = None
        parsing_error = None

        if error is not None:
            err_diag = getattr(error, "diagnostics", {}) or {}
            finish_reason = err_diag.get("finish_reason")
            raw_snippet = err_diag.get("raw_response_snippet")
            prompt_tokens = err_diag.get("prompt_tokens")
            completion_tokens = err_diag.get("completion_tokens")
            parsing_error = sanitize_text_snippet(str(error))

        if isinstance(envelope, dict):
            raw_msg = envelope.get("raw")
            if raw_msg is not None:
                resp_meta = getattr(raw_msg, "response_metadata", {}) or {}
                finish_reason = (
                    resp_meta.get("finish_reason")
                    or resp_meta.get("stop_reason")
                    or getattr(raw_msg, "finish_reason", None)
                    or (getattr(raw_msg, "additional_kwargs", {}) or {}).get("finish_reason")
                )
                raw_content = getattr(raw_msg, "content", "")
                raw_snippet = sanitize_text_snippet(str(raw_content))
                usage_meta = getattr(raw_msg, "usage_metadata", {}) or {}
                prompt_tokens = usage_meta.get("input_tokens")
                completion_tokens = usage_meta.get("output_tokens")
                if prompt_tokens is None:
                    t_usage = resp_meta.get("token_usage") or resp_meta.get("usage") or {}
                    prompt_tokens = t_usage.get("prompt_tokens") or t_usage.get("input_tokens")
                    completion_tokens = t_usage.get("completion_tokens") or t_usage.get("output_tokens")

            if envelope.get("parsing_error"):
                parsing_error = sanitize_text_snippet(str(envelope["parsing_error"]))

        # Never auto-assign STOP when missing - record as None (serializes to null) or unknown
        self.last_attempt_diagnostics = {
            "finish_reason": finish_reason if finish_reason else None,
            "raw_response_snippet": raw_snippet,
            "prompt_tokens": int(prompt_tokens) if prompt_tokens is not None else None,
            "completion_tokens": int(completion_tokens) if completion_tokens is not None else None,
            "parsing_error": parsing_error,
        }

    def with_structured_output(self, *args: Any, **kwargs: Any) -> Any:
        structured = self.client.with_structured_output(*args, **kwargs)
        if hasattr(structured, "bind"):
            try:
                if self.is_google:
                    structured = structured.bind(max_output_tokens=self.max_output_tokens)
                else:
                    structured = structured.bind(
                        max_tokens=self.max_output_tokens,
                        max_completion_tokens=self.max_output_tokens,
                    )
            except Exception:
                pass
        return InstrumentedStructuredRunnable(structured, self)

    async def ainvoke(self, *args: Any, **kwargs: Any) -> Any:
        if hasattr(self.client, "ainvoke"):
            return await self.client.ainvoke(*args, **kwargs)
        raise NotImplementedError("ainvoke not supported on candidate client")


def sanitize_text_snippet(text: str, max_chars: int = 2000) -> str:
    """Sanitize and truncate LLM text snippet for safe auditing.

    Removes any pattern resembling API keys, auth headers, or bearer tokens.
    """
    if not text:
        return ""
    sanitized = re.sub(r"AIza[0-9A-Za-z_-]{35}", "[REDACTED_GOOGLE_KEY]", text)
    sanitized = re.sub(r"AQ\.[0-9A-Za-z_-]{30,}", "[REDACTED_KEY]", sanitized)
    sanitized = re.sub(r"sk-[0-9A-Za-z_-]{20,}", "[REDACTED_API_KEY]", sanitized)
    sanitized = re.sub(r"(Bearer\s+)[A-Za-z0-9_\-\.]{20,}", r"\1[REDACTED_TOKEN]", sanitized)
    if len(sanitized) > max_chars:
        return sanitized[:max_chars] + f"... [truncated, total {len(sanitized)} chars]"
    return sanitized


class ProductionJudgeTransport(JudgeTransport):
    """Production judge transport strictly bound to the approved model, provider, output limit, and router."""

    def __init__(
        self,
        model_name: str,
        pricing: ModelPricing,
        job_id: str = "screening_eval_top_k",
        confirm_budget_and_model: bool = False,
        router: Any = None,
    ):
        if not confirm_budget_and_model:
            raise RuntimeError(
                "Live execution blocked: confirm_budget_and_model must be True to initialize ProductionJudgeTransport."
            )
        self.model_name = model_name
        self.pricing = pricing
        self.job_id = job_id
        self.last_attempt_diagnostics: dict[str, Any] = {}

        if router is not None:
            self.router = router
        else:
            from src.services.structured_output import StructuredOutputRouter

            self.router = StructuredOutputRouter.from_settings()

        # 1. Retrieve all runtime candidates from Axiom configuration
        from src.services.llm import get_llm_candidates

        all_candidates = get_llm_candidates()

        # 2. Strict model & provider binding: ONLY candidates matching approved model AND approved provider
        matched = [
            c
            for c in all_candidates
            if getattr(getattr(c, "endpoint", None), "model", None) == model_name
            and canonical_provider(getattr(getattr(c, "endpoint", None), "provider", None))
            == canonical_provider(pricing.provider)
        ]
        if not matched:
            available = [
                f"{getattr(getattr(c, 'endpoint', None), 'provider', 'unknown')}:{getattr(getattr(c, 'endpoint', None), 'model', 'unknown')}"
                for c in all_candidates
            ]
            raise ValueError(
                f"Configured LLM candidates do not include approved model '{model_name}' "
                f"with approved provider '{pricing.provider}'. "
                f"Available routes: {available}. "
                "Refusing to execute on unapproved model/provider combination."
            )

        candidate = matched[0]

        # 3. Bind max_output_tokens so it survives adapter.with_structured_output() and reaches the final payload
        self.candidate = BoundCandidateWrapper(candidate, pricing.max_output_tokens)

    async def invoke(self, prompt_inputs: dict[str, Any]) -> tuple[PaperRelevanceBatch, dict[str, Any]]:
        self.last_attempt_diagnostics = {}
        if hasattr(self.candidate, "last_attempt_diagnostics"):
            self.candidate.last_attempt_diagnostics = {}

        prompt = get_paper_relevance_prompt()
        try:
            routed = await self.router.generate(
                self.candidate,
                prompt,
                PaperRelevanceBatch,
                prompt_inputs,
                single_request=True,
            )
            diag = getattr(self.candidate, "last_attempt_diagnostics", {}) or {}
            self.last_attempt_diagnostics = diag
            p_tokens = diag.get("prompt_tokens")
            c_tokens = diag.get("completion_tokens")
            if p_tokens is None and routed.usage:
                p_tokens = routed.usage.get("prompt")
            if c_tokens is None and routed.usage:
                c_tokens = routed.usage.get("completion")

            usage = {
                "prompt_tokens": p_tokens,
                "completion_tokens": c_tokens,
            }
            batch_val = (
                routed.value
                if isinstance(routed.value, PaperRelevanceBatch)
                else PaperRelevanceBatch.model_validate(routed.value)
            )
            return batch_val, usage

        except Exception as exc:
            diag = getattr(self.candidate, "last_attempt_diagnostics", {}) or {}
            self.last_attempt_diagnostics = diag
            setattr(exc, "diagnostics", diag)
            setattr(
                exc,
                "usage",
                {
                    "prompt_tokens": diag.get("prompt_tokens"),
                    "completion_tokens": diag.get("completion_tokens"),
                },
            )
            raise exc


def format_production_papers_text(papers: list[dict[str, Any]]) -> str:
    """Format papers exactly as src/agents/nodes/axiom.py:1701 does."""
    return "\n\n".join(
        f"ID: {p['paper_id']}\nTitle: {p['title']}\n"
        f"Embedding score: {float(p.get('relevance_score', p.get('probe_embedding_score', 0.0))):.4f}\n"
        f"Abstract: {p['abstract']}"
        for p in papers
    )


def evaluate_policy_a_threshold(candidates: list[dict[str, Any]], threshold: float = 0.40) -> dict[str, Any]:
    """Policy A: Strict embedding threshold filter (production default)."""
    ranked = sorted(
        candidates,
        key=lambda p: float(p.get("relevance_score", p.get("probe_embedding_score", 0.0))),
        reverse=True,
    )
    passed = [p for p in ranked if float(p.get("relevance_score", p.get("probe_embedding_score", 0.0))) >= threshold]
    max_score = float(ranked[0].get("relevance_score", ranked[0].get("probe_embedding_score", 0.0))) if ranked else 0.0

    return {
        "policy": "threshold_0.40",
        "mode": "threshold",
        "threshold": threshold,
        "total_candidates": len(candidates),
        "judge_submitted_count": len(passed),
        "passed_candidates": passed,
        "diagnostics": {
            "reason": "below_embedding_threshold" if not passed else "threshold_met",
            "max_score_observed": max_score,
            "threshold_required": threshold,
            "screening_outcome": "pipeline_stopped_closed" if not passed else "sent_to_judge",
        },
    }


async def evaluate_policy_b_top_k(
    candidates: list[dict[str, Any]],
    transport: JudgeTransport,
    k: int = 10,
    budget_guard: BudgetGuard | None = None,
    pricing: ModelPricing | None = None,
) -> dict[str, Any]:
    """Policy B: Top-K filter with robust retry loop, per-attempt accounting, and schema validation."""
    if budget_guard is None:
        budget_guard = BudgetGuard()
    if pricing is None:
        pricing = MODEL_PRICING_TABLE[DEFAULT_JUDGE_MODEL]

    ranked = sorted(
        candidates,
        key=lambda p: float(p.get("relevance_score", p.get("probe_embedding_score", 0.0))),
        reverse=True,
    )
    selected = ranked[:k]
    scores = [float(p.get("relevance_score", p.get("probe_embedding_score", 0.0))) for p in selected]

    papers_text = format_production_papers_text(selected)
    est_prompt_tokens = int(len(papers_text) / 3.6) + 400
    max_output_tokens = pricing.max_output_tokens

    prompt_inputs = {
        "topic": RESEARCH_TOPIC,
        "normalized_question": NORMALIZED_QUESTION,
        "required_terms": ", ".join(REQUIRED_TERMS) or "(none)",
        "excluded_terms": ", ".join(EXCLUDED_TERMS) or "(none)",
        "papers_text": papers_text,
    }

    request_id = f"batch_eval_top_{k}"

    # 1. Pre-request Hard Budget Check & Reservation
    budget_guard.check_and_reserve(
        request_id=request_id,
        pricing=pricing,
        est_prompt_tokens=est_prompt_tokens,
        max_completion_tokens=max_output_tokens,
        retries=budget_guard.max_retries,
    )

    max_attempts = 1 + budget_guard.max_retries
    last_exc: Exception | None = None
    batch_result: PaperRelevanceBatch | None = None

    t0 = time.time()

    # 2. Execution Call Path with Timeout, Retry, Per-Attempt Accounting, and Failure Recording
    try:
        for attempt in range(1, max_attempts + 1):
            attempt_usage: dict[str, Any] = {"prompt_tokens": None, "completion_tokens": None}
            returned_ids: list[str] = []
            expected_ids_list = [p["paper_id"] for p in selected]
            expected_ids = set(expected_ids_list)
            # Pre-dispatch budget verification before sending attempt or retry
            budget_guard.verify_pre_dispatch(request_id, pricing)
            try:
                logger.info(
                    "Dispatching judge request %s (attempt %d/%d)",
                    request_id,
                    attempt,
                    max_attempts,
                )
                raw_batch, usage = await asyncio.wait_for(
                    transport.invoke(prompt_inputs),
                    timeout=budget_guard.timeout_seconds,
                )
                attempt_usage = usage or attempt_usage

                # Strict Pydantic Schema Validation
                if isinstance(raw_batch, PaperRelevanceBatch):
                    batch_obj = raw_batch
                else:
                    batch_obj = PaperRelevanceBatch.model_validate(raw_batch)

                # Strict ID Verification: every selected ID must appear exactly once
                returned_ids = [d.paper_id for d in batch_obj.decisions]
                missing_ids = [pid for pid in expected_ids_list if pid not in returned_ids]
                extra_ids = [pid for pid in returned_ids if pid not in expected_ids]
                duplicate_ids = [pid for pid in set(returned_ids) if returned_ids.count(pid) > 1]

                diag = getattr(transport, "last_attempt_diagnostics", {}) or {}
                finish_reason = diag.get("finish_reason")
                raw_snippet = diag.get("raw_response_snippet")

                if set(returned_ids) != expected_ids or len(returned_ids) != len(expected_ids):
                    logger.warning(
                        "Attempt %d ID mismatch: expected %d IDs, got %d. Missing: %s, Extra: %s, Duplicates: %s, Finish reason: %s",
                        attempt,
                        len(expected_ids_list),
                        len(returned_ids),
                        missing_ids,
                        extra_ids,
                        duplicate_ids,
                        finish_reason,
                    )
                    raise ValueError(
                        f"Judge output ID mismatch: expected {len(expected_ids)} IDs, got {len(returned_ids)}. "
                        f"Missing: {missing_ids}. Finish reason: {finish_reason}."
                    )

                # Build attempt trace for successful judge response
                attempt_trace = {
                    "attempt": attempt,
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "success": True,
                    "finish_reason": finish_reason if finish_reason else None,
                    "usage": {
                        "prompt_tokens": attempt_usage.get("prompt_tokens"),
                        "completion_tokens": attempt_usage.get("completion_tokens"),
                    },
                    "expected_id_count": len(expected_ids_list),
                    "returned_id_count": len(returned_ids),
                    "returned_ids": returned_ids,
                    "missing_ids": [],
                    "extra_ids": [],
                    "duplicate_ids": [],
                    "error_type": None,
                    "error_message": None,
                    "raw_response_snippet": raw_snippet,
                }

                # Record attempt success in budget guard (updates totals, releases attempt in-flight, saves trace, checks caps)
                budget_guard.record_attempt(
                    request_id=request_id,
                    pricing=pricing,
                    prompt_tokens=attempt_usage.get("prompt_tokens"),
                    completion_tokens=attempt_usage.get("completion_tokens"),
                    attempt_succeeded=True,
                    attempt_trace=attempt_trace,
                )

                batch_result = batch_obj
                break

            except (BudgetExceededError, CircuitBreakerError):
                raise
            except (TimeoutError, ValidationError, ValueError, Exception) as exc:
                last_exc = exc
                # If usage was attached to the exception (e.g. from failed parse/schema response), prioritize it
                exc_usage = getattr(exc, "usage", None)
                if isinstance(exc_usage, dict):
                    if exc_usage.get("prompt_tokens") is not None or exc_usage.get("completion_tokens") is not None:
                        attempt_usage = exc_usage

                diag = getattr(exc, "diagnostics", None) or getattr(transport, "last_attempt_diagnostics", {}) or {}
                finish_reason = diag.get("finish_reason")
                expected_ids_list = [p["paper_id"] for p in selected]
                expected_ids = set(expected_ids_list)
                missing_ids = [pid for pid in expected_ids_list if pid not in returned_ids]
                extra_ids = [pid for pid in returned_ids if pid not in expected_ids]
                duplicate_ids = [pid for pid in set(returned_ids) if returned_ids.count(pid) > 1]

                attempt_trace = {
                    "attempt": attempt,
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "success": False,
                    "finish_reason": finish_reason if finish_reason else None,
                    "usage": {
                        "prompt_tokens": attempt_usage.get("prompt_tokens"),
                        "completion_tokens": attempt_usage.get("completion_tokens"),
                    },
                    "expected_id_count": len(expected_ids_list),
                    "returned_id_count": len(returned_ids),
                    "returned_ids": returned_ids,
                    "missing_ids": missing_ids,
                    "extra_ids": extra_ids,
                    "duplicate_ids": duplicate_ids,
                    "error_type": type(exc).__name__,
                    "error_message": sanitize_text_snippet(str(exc)),
                    "raw_response_snippet": diag.get("raw_response_snippet"),
                }

                # Even on failure, provider may have incurred usage charges.
                # record_attempt records attempt_trace and checks hard caps before tripping circuit breaker
                budget_guard.record_attempt(
                    request_id=request_id,
                    pricing=pricing,
                    prompt_tokens=attempt_usage.get("prompt_tokens"),
                    completion_tokens=attempt_usage.get("completion_tokens"),
                    attempt_succeeded=False,
                    error=exc,
                    attempt_trace=attempt_trace,
                )

                logger.warning(
                    "Judge call attempt %d/%d failed (%s: %s)",
                    attempt,
                    max_attempts,
                    type(exc).__name__,
                    exc,
                )
                if budget_guard.circuit_open:
                    raise CircuitBreakerError(f"Circuit breaker tripped after attempt {attempt}: {exc}") from exc
                if attempt < max_attempts:
                    await asyncio.sleep(0.5 * attempt)

        if batch_result is None:
            assert last_exc is not None
            raise last_exc

    finally:
        # Release any leftover unused reservations (e.g. unused retry reservations)
        budget_guard.finalize_reservation(request_id)

    latency_ms = int((time.time() - t0) * 1000)

    # Compile decisions dict
    decisions_list = [{"paper_id": d.paper_id, "label": d.label, "reason": d.reason} for d in batch_result.decisions]

    label_counts: dict[str, int] = {}
    for d in batch_result.decisions:
        lbl = d.label
        label_counts[lbl] = label_counts.get(lbl, 0) + 1

    prompt_tok = budget_guard.total_prompt_tokens if budget_guard.total_prompt_tokens > 0 else "unknown"
    comp_tok = budget_guard.total_completion_tokens if budget_guard.total_completion_tokens > 0 else "unknown"
    spent_usd = round(budget_guard.total_spent_usd, 6) if budget_guard.total_spent_usd > 0 else "unknown"

    return {
        "policy": f"top_k_{k}",
        "mode": "top_k",
        "top_k": k,
        "total_candidates": len(candidates),
        "judge_submitted_count": len(selected),
        "selected_score_range": {
            "min": min(scores) if scores else 0.0,
            "max": max(scores) if scores else 0.0,
        },
        "decisions": decisions_list,
        "label_counts": label_counts,
        "telemetry": {
            "mock": isinstance(transport, MockJudgeTransport),
            "attempts_made": attempt,
            "latency_ms": latency_ms,
            "prompt_tokens": prompt_tok,
            "completion_tokens": comp_tok,
            "cost_usd": spent_usd,
            "has_incomplete_accounting": budget_guard.has_incomplete_accounting,
            "accounting_status": "incomplete" if budget_guard.has_incomplete_accounting else "complete",
            "unknown_usage_attempts": budget_guard.unknown_usage_attempts,
            "unconfirmed_tokens_liability": budget_guard.unconfirmed_tokens,
            "unconfirmed_cost_usd_liability": round(budget_guard.unconfirmed_cost_usd, 6),
            "total_effective_tokens": budget_guard.total_effective_tokens,
            "total_effective_cost_usd": round(budget_guard.total_effective_cost_usd, 6),
        },
    }


def compute_comparison_matrix(
    policy_b_decisions: list[dict[str, Any]],
    reference_labels: dict[str, Any],
) -> dict[str, Any]:
    """Compute comparison matrix between Policy B LLM Judge and Agent Reference Labels.

    Calculates:
    1. Exact label agreement rate across Top-K evaluated batch.
    2. Precision, Recall, and F1 within Top-K (Judge Selection Metrics).
    3. Global Recall across all 30 candidate papers (End-to-End Pipeline Recall),
       capturing pre-screening omissions from ranking/filtering before the judge.
    4. Axiom Production Coverage Rule: requires at least 2 direct papers,
       or 1 direct and req_supporting (default 2) supporting papers.
       (Note: 0 direct + 4 supporting evaluates to False under production policy).
    5. Categorized breakdown of misclassifications (FP, FN within Top-K, and pre-screening omissions).
    """
    ref_papers = reference_labels.get("papers", reference_labels.get("evaluations", []))
    ref_map = {item["paper_id"]: item.get("agent_label", item.get("label", "unknown")) for item in ref_papers}
    ref_rationale_map = {item["paper_id"]: item.get("labeling_rationale", "") for item in ref_papers}

    # Identify all positive papers across entire 30 candidates (direct or supporting)
    positives_all_30 = [
        item["paper_id"]
        for item in ref_papers
        if item.get("agent_label", item.get("label")) in ("direct", "supporting")
    ]
    total_positives_all_30 = len(positives_all_30)

    top_k_ids = [dec["paper_id"] for dec in policy_b_decisions]
    positives_top_k = [pid for pid in top_k_ids if ref_map.get(pid) in ("direct", "supporting")]
    total_positives_top_k = len(positives_top_k)

    aligned = 0
    total = 0
    comparison_rows = []

    tp_items = []
    fp_items = []
    tn_items = []
    fn_top_k_items = []

    for dec in policy_b_decisions:
        pid = dec["paper_id"]
        judge_label = dec["label"]
        ref_label = ref_map.get(pid, "unknown")
        is_match = judge_label == ref_label
        if is_match:
            aligned += 1
        total += 1

        judge_is_positive = judge_label in ("direct", "supporting")
        ref_is_positive = ref_label in ("direct", "supporting")

        if judge_is_positive and ref_is_positive:
            category = "TP"
            tp_items.append(pid)
        elif judge_is_positive and not ref_is_positive:
            category = "FP"
            fp_items.append(
                {
                    "paper_id": pid,
                    "judge_label": judge_label,
                    "ref_label": ref_label,
                    "judge_reason": dec.get("reason", ""),
                    "ref_rationale": ref_rationale_map.get(pid, ""),
                }
            )
        elif not judge_is_positive and not ref_is_positive:
            category = "TN"
            tn_items.append(pid)
        else:  # not judge_is_positive and ref_is_positive
            category = "FN"
            fn_top_k_items.append(
                {
                    "paper_id": pid,
                    "judge_label": judge_label,
                    "ref_label": ref_label,
                    "judge_reason": dec.get("reason", ""),
                    "ref_rationale": ref_rationale_map.get(pid, ""),
                }
            )

        comparison_rows.append(
            {
                "paper_id": pid,
                "judge_label": judge_label,
                "agent_reference_label": ref_label,
                "agreement": is_match,
                "classification_category": category,
                "judge_reason": dec.get("reason", ""),
            }
        )

    tp_count = len(tp_items)
    fp_count = len(fp_items)
    tn_count = len(tn_items)
    fn_top_k_count = len(fn_top_k_items)

    precision = round(tp_count / max(1, tp_count + fp_count), 4) if (tp_count + fp_count) > 0 else 0.0
    recall_top_k = round(tp_count / max(1, total_positives_top_k), 4) if total_positives_top_k > 0 else 0.0
    f1_top_k = (
        round(2 * precision * recall_top_k / max(1e-9, precision + recall_top_k), 4)
        if (precision + recall_top_k) > 0
        else 0.0
    )

    # Pre-screening omissions: papers that were positive in the 30 candidates, but ranked outside Top-K
    pre_screening_omissions = [
        {
            "paper_id": pid,
            "ref_label": ref_map.get(pid, ""),
            "ref_rationale": ref_rationale_map.get(pid, ""),
            "omission_stage": "ranked_outside_top_k",
        }
        for pid in positives_all_30
        if pid not in top_k_ids
    ]
    recall_global_30 = round(tp_count / max(1, total_positives_all_30), 4) if total_positives_all_30 > 0 else 0.0

    # Production Coverage Rule (src/agents/literature_policy.py): direct >= 2 or (direct >= 1 and supporting >= req_supporting)
    direct_count = sum(1 for dec in policy_b_decisions if dec["label"] == "direct")
    supporting_count = sum(1 for dec in policy_b_decisions if dec["label"] == "supporting")
    req_supporting = 2
    coverage_ok = direct_count >= 2 or (direct_count >= 1 and supporting_count >= req_supporting)
    if coverage_ok:
        coverage_status = "COVERAGE_MET"
        coverage_message = (
            f"Production coverage satisfied: {direct_count} direct papers and {supporting_count} supporting papers."
        )
    else:
        coverage_status = "INSUFFICIENT_DIRECT_COVERAGE"
        coverage_message = (
            f"INSUFFICIENT_DIRECT_COVERAGE: Production requires at least 2 direct papers, "
            f"or 1 direct and {req_supporting} supporting papers. "
            f"Observed: {direct_count} direct, {supporting_count} supporting papers."
        )

    return {
        "total_compared": total,
        "total_agreed": aligned,
        "agreement_rate": round(aligned / max(1, total), 4),
        "selection_metrics_top_k": {
            "true_positives": tp_count,
            "false_positives": fp_count,
            "true_negatives": tn_count,
            "false_negatives_top_k": fn_top_k_count,
            "precision": precision,
            "recall_top_k": recall_top_k,
            "f1_score_top_k": f1_top_k,
        },
        "end_to_end_pipeline_metrics": {
            "total_candidates_pool": len(ref_papers),
            "total_positives_pool": total_positives_all_30,
            "positives_forwarded_to_judge": total_positives_top_k,
            "positives_omitted_by_ranking": len(pre_screening_omissions),
            "pipeline_recall_global_30": recall_global_30,
        },
        "production_coverage_check": {
            "coverage_ok": coverage_ok,
            "coverage_status": coverage_status,
            "direct_count": direct_count,
            "supporting_count": supporting_count,
            "required_supporting_with_one_direct": req_supporting,
            "rule_description": "direct >= 2 or (direct >= 1 and supporting >= 2)",
            "coverage_message": coverage_message,
        },
        "misclassifications": {
            "false_positives": fp_items,
            "false_negatives_top_k": fn_top_k_items,
            "pre_screening_omissions": pre_screening_omissions,
        },
        "comparison_rows": comparison_rows,
    }


def parse_positive_int(value: str) -> int:
    """Parse positive integer for CLI arguments, rejecting 0, negative values, and non-integers."""
    try:
        val = int(value)
    except (ValueError, TypeError):
        raise argparse.ArgumentTypeError(f"Invalid integer value: {value!r}. Must be a positive integer.")
    if val <= 0:
        raise argparse.ArgumentTypeError(f"Invalid output tokens: {val}. Must be a positive integer (> 0).")
    return val


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Axiom Screening Judge Evaluation Runner")
    parser.add_argument(
        "--candidates-file",
        type=Path,
        default=Path("audit/screening_top_k_acceptance_20260919/candidate_provenance.json"),
        help="Path to 30 candidates provenance file.",
    )
    parser.add_argument(
        "--reference-labels-file",
        type=Path,
        default=Path("audit/screening_top_k_acceptance_20260919/independent_labels.json"),
        help="Path to agent reference labels file.",
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        default=Path("audit/graph_repair_fix_and_judge_prep_20260919/judge_evaluation_results.json"),
        help="Destination path for evaluation results JSON.",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        default=True,
        help="Run in offline mock mode (default: True).",
    )
    parser.add_argument(
        "--no-mock",
        dest="mock",
        action="store_false",
        help="Disable mock mode (requires --confirm-budget-and-model).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_JUDGE_MODEL,
        choices=list(MODEL_PRICING_TABLE.keys()),
        help="LLM model for evaluation.",
    )
    parser.add_argument(
        "--cost-cap",
        type=float,
        default=0.20,
        help="Hard spending cap in USD (default: $0.20).",
    )
    parser.add_argument(
        "--token-cap",
        type=int,
        default=15_000,
        help="Hard total token cap (default: 15,000 tokens).",
    )
    parser.add_argument(
        "--output-tokens",
        type=parse_positive_int,
        default=None,
        help="Override max_output_tokens per request (default: from pricing table). Must be a positive integer.",
    )
    parser.add_argument(
        "--confirm-budget-and-model",
        action="store_true",
        default=False,
        help="Explicit confirmation required to run non-mock live evaluation.",
    )
    return parser.parse_args()


def write_failure_report(
    output_file: Path,
    budget_guard: BudgetGuard,
    args: Any,
    exc: Exception,
    pricing: ModelPricing | None = None,
) -> Path:
    """Write standardized failure_report.json artifact to output directory before exiting on error."""
    failure_file = output_file.parent / "failure_report.json"
    failure_file.parent.mkdir(parents=True, exist_ok=True)

    has_incomplete = (
        budget_guard.unknown_usage_attempts > 0
        or budget_guard.unconfirmed_tokens > 0
        or budget_guard.unconfirmed_cost_usd > 0
    )
    accounting_status = "incomplete" if has_incomplete else "complete"

    error_msg = sanitize_text_snippet(str(exc))
    error_type = type(exc).__name__

    report = {
        "evaluation_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "failed",
        "mode": "mock_simulation" if getattr(args, "mock", False) else "live_execution",
        "model_used": getattr(args, "model", "unknown"),
        "cost_cap_usd": getattr(args, "cost_cap", None),
        "token_cap": getattr(args, "token_cap", None),
        "max_output_tokens": (
            pricing.max_output_tokens if pricing is not None else getattr(args, "output_tokens", None)
        ),
        "accounting_status": accounting_status,
        "has_incomplete_accounting": has_incomplete,
        "measured_usage": {
            "total_tokens": budget_guard.total_tokens,
            "total_spent_usd": round(budget_guard.total_spent_usd, 6),
            "prompt_tokens": budget_guard.total_prompt_tokens,
            "completion_tokens": budget_guard.total_completion_tokens,
        },
        "unconfirmed_liabilities": {
            "unconfirmed_tokens": budget_guard.unconfirmed_tokens,
            "unconfirmed_cost_usd": round(budget_guard.unconfirmed_cost_usd, 6),
            "unknown_usage_attempts": budget_guard.unknown_usage_attempts,
        },
        "effective_usage": {
            "effective_tokens": budget_guard.total_effective_tokens,
            "effective_cost_usd": round(budget_guard.total_effective_cost_usd, 6),
        },
        "total_spent_usd": round(budget_guard.total_spent_usd, 6),
        "total_tokens": budget_guard.total_tokens,
        "total_attempts": budget_guard.total_attempts,
        "total_errors": budget_guard.total_errors,
        "error_type": error_type,
        "error_message": error_msg,
        "attempts": budget_guard.attempt_history,
    }

    try:
        with open(failure_file, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        logger.info("Saved failure report artifact to %s", failure_file)
    except Exception as write_exc:
        logger.error("Failed to write failure report artifact: %s", write_exc)
    return failure_file


async def async_main() -> int:
    args = parse_args()

    if not args.candidates_file.exists():
        logger.error("Candidates file not found: %s", args.candidates_file)
        return 1

    if not args.mock and not args.confirm_budget_and_model:
        logger.critical(
            "SAFETY LOCK ACTIVE: Live evaluation blocked. You must provide --confirm-budget-and-model "
            "and obtain explicit user authorization before making live provider calls."
        )
        return 2

    # Load candidates
    with open(args.candidates_file, encoding="utf-8") as f:
        candidates_data = json.load(f)

    papers = candidates_data.get("papers", [])
    if len(papers) != 30:
        logger.error("Expected exactly 30 candidate papers, found %d", len(papers))
        return 1

    logger.info("Loaded %d candidate papers from %s", len(papers), args.candidates_file)

    # Initialize Budget Guard
    pricing = MODEL_PRICING_TABLE[args.model]
    if getattr(args, "output_tokens", None) is not None:
        pricing = replace(pricing, max_output_tokens=args.output_tokens)
        logger.info("Overriding max_output_tokens to %d via CLI", pricing.max_output_tokens)
    budget_guard = BudgetGuard(
        max_cost_usd=args.cost_cap,
        max_total_tokens=args.token_cap,
    )

    # Select Transport
    if args.mock:
        transport: JudgeTransport = MockJudgeTransport()
    else:
        transport = ProductionJudgeTransport(
            model_name=args.model,
            pricing=pricing,
            confirm_budget_and_model=args.confirm_budget_and_model,
        )
        # Ensure logger remains at INFO level even if transport/Alembic reconfigured root logger
        logger.setLevel(logging.INFO)

    # 1. Evaluate Policy A (Threshold=0.40)
    logger.info("=== Evaluating Policy A (Threshold=0.40) ===")
    policy_a_res = evaluate_policy_a_threshold(papers, threshold=0.40)
    logger.info(
        "Policy A: Submitted %d / %d papers to judge. Diagnostics: %s",
        policy_a_res["judge_submitted_count"],
        policy_a_res["total_candidates"],
        policy_a_res["diagnostics"]["reason"],
    )

    # 2. Evaluate Policy B (Top-K=10)
    logger.info("=== Evaluating Policy B (Top-K=10, mock=%s) ===", args.mock)
    try:
        policy_b_res = await evaluate_policy_b_top_k(
            candidates=papers,
            transport=transport,
            k=10,
            budget_guard=budget_guard,
            pricing=pricing,
        )
    except Exception as exc:
        logger.error("Policy B evaluation failed: %s", exc)
        write_failure_report(args.output_file, budget_guard, args, exc, pricing=pricing)
        raise exc

    logger.info(
        "Policy B: Submitted %d / %d papers to judge. Decisions: %s",
        policy_b_res["judge_submitted_count"],
        policy_b_res["total_candidates"],
        policy_b_res["label_counts"],
    )

    # 3. Reference Label Comparison (if file exists)
    comparison_meta = None
    if args.reference_labels_file.exists():
        with open(args.reference_labels_file, encoding="utf-8") as f:
            ref_data = json.load(f)
        comparison_meta = compute_comparison_matrix(policy_b_res["decisions"], ref_data)
        logger.info(
            "Reference Agreement Rate: %.1f%% (%d / %d agreed)",
            comparison_meta["agreement_rate"] * 100,
            comparison_meta["total_agreed"],
            comparison_meta["total_compared"],
        )
        cov = comparison_meta.get("production_coverage_check", {})
        logger.info(
            "Production Coverage: %s (%s)",
            "PASS" if cov.get("coverage_ok") else "FAIL",
            cov.get("coverage_message", ""),
        )

    # 4. Compile Output Report
    actual_cost_report: float | str = (
        round(budget_guard.total_spent_usd, 6)
        if budget_guard.total_spent_usd > 0
        else ("unknown" if not args.mock else 0.0)
    )
    report = {
        "evaluation_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mode": "mock_simulation" if args.mock else "live_execution",
        "model_used": args.model,
        "cost_cap_usd": args.cost_cap,
        "token_cap": args.token_cap,
        "max_output_tokens": pricing.max_output_tokens,
        "actual_cost_usd": actual_cost_report,
        "attempts": budget_guard.attempt_history,
        "candidate_source": {
            "path": str(args.candidates_file),
            "sha256": hashlib.sha256(args.candidates_file.read_bytes()).hexdigest(),
            "count": len(papers),
        },
        "policies_compared": {
            "policy_a_threshold": policy_a_res,
            "policy_b_top_k": policy_b_res,
        },
        "reference_label_comparison": comparison_meta,
        "guardrail_status": {
            "circuit_breaker_tripped": budget_guard.circuit_open,
            "consecutive_errors": budget_guard.consecutive_errors,
            "total_errors": budget_guard.total_errors,
            "total_tokens_consumed": budget_guard.total_tokens,
            "budget_spent_ratio": (
                round(budget_guard.total_spent_usd / args.cost_cap, 4)
                if isinstance(actual_cost_report, float)
                else "unknown"
            ),
        },
    }

    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    logger.info("Results written successfully to %s", args.output_file)
    return 0


def main() -> None:
    sys.exit(asyncio.run(async_main()))


if __name__ == "__main__":
    main()
