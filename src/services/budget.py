"""Cost accounting and spend ceilings for autonomous runs.

An autonomous loop that downloads papers and calls an LLM can burn money
quietly, so the ceiling has to land in the same change that removes the
hard-coded retry caps — not in a later one.

Four ceilings, because a money ceiling alone is not enough: a loop that never
converges can spend the whole daily allowance and still return a weak report.

===============  ==========================================================
Ceiling          Failure it prevents
===============  ==========================================================
daily USD        runaway across every run (last line of defence)
per-run USD      one run swallowing the whole day
remedy rounds    a critic/remedy pair that oscillates without improving
wall clock       a run hanging on a slow or stalled provider
===============  ==========================================================

Accounting reads ``ai_interaction_logs``.  Token counts must come from the
provider's own usage metadata: a ``len // 4`` estimate is fine for *predicting*
a call, but accumulating estimates makes a dollar ceiling meaningless.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

from sqlalchemy import func, select

logger = logging.getLogger(__name__)


def _utc_now() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True)
class ModelPrice:
    """USD per 1M tokens.  Lives in configuration, never hard-coded here.

    Provider prices change and the configured model changes with them; a price
    baked into code silently becomes wrong instead of loudly missing.
    """

    input_per_1m: float
    output_per_1m: float

    def cost(self, tokens_prompt: int, tokens_completion: int) -> float:
        return (tokens_prompt * self.input_per_1m + tokens_completion * self.output_per_1m) / 1_000_000


def parse_price_table(raw: str) -> dict[str, ModelPrice]:
    """Parse ``model:input_per_1m:output_per_1m`` entries separated by commas.

    An unparseable entry is skipped with a warning rather than raising: a typo
    in a price string must not stop research runs, and an unpriced model is
    caught by :meth:`BudgetGuard.check` reporting unknown spend.
    """

    table: dict[str, ModelPrice] = {}
    for entry in (raw or "").split(","):
        entry = entry.strip()
        if not entry:
            continue
        parts = entry.split(":")
        if len(parts) != 3:
            logger.warning("Skipping invalid price entry: %r", entry)
            continue
        model, raw_in, raw_out = (part.strip() for part in parts)
        try:
            table[model] = ModelPrice(float(raw_in), float(raw_out))
        except ValueError:
            logger.warning("Skipping price entry with invalid number: %r", entry)
    return table


@dataclass(frozen=True)
class BudgetLimits:
    daily_usd: float = 10.0
    per_run_usd: float = 2.0
    max_remedy_rounds: int = 3
    max_wall_clock_seconds: int = 1800


@dataclass(frozen=True)
class BudgetStatus:
    """Whether the run may continue, and what stopped it if not."""

    allowed: bool
    reason: str | None
    daily_usd: float
    run_usd: float
    remedy_rounds: int
    elapsed_seconds: float

    def as_event(self) -> dict[str, Any]:
        """Payload for a ``budget/*`` session event."""

        return {
            "allowed": self.allowed,
            "reason": self.reason,
            "daily_usd": round(self.daily_usd, 4),
            "run_usd": round(self.run_usd, 4),
            "remedy_rounds": self.remedy_rounds,
            "elapsed_seconds": round(self.elapsed_seconds, 1),
        }


class LLMUsageRecorder:
    """Write one ``ai_interaction_logs`` row per model call.

    Writes are fail-soft.  Losing an accounting row is bad; killing a research
    run because the accounting write failed is worse, and the daily ceiling
    still holds from the rows that did land.
    """

    def __init__(self, database_url: str) -> None:
        self._database_url = database_url

    def record(
        self,
        *,
        job_id: str,
        node_name: str,
        provider: str,
        model: str,
        status: str,
        attempt: int = 1,
        tokens_prompt: int | None = None,
        tokens_completion: int | None = None,
        latency_ms: int | None = None,
        error_type: str | None = None,
        error_message: str | None = None,
        trace_id: str | None = None,
        event_type: str = "llm_call",
        structured_output_mode: str | None = None,
        parse_success: bool | None = None,
        validation_success: bool | None = None,
        retry_count: int | None = None,
    ) -> None:
        try:
            from src.db.models import AIInteractionLog
            from src.db.session import session_scope
            from src.services.observability import redact_secrets

            with session_scope(self._database_url) as session:
                session.add(
                    AIInteractionLog(
                        id=f"ail_{uuid4().hex}",
                        job_id=job_id,
                        trace_id=trace_id or job_id,
                        node_name=node_name,
                        provider=provider,
                        model=model,
                        event_type=event_type,
                        attempt=attempt,
                        status=status,
                        tokens_prompt=tokens_prompt,
                        tokens_completion=tokens_completion,
                        latency_ms=latency_ms,
                        error_type=error_type,
                        # Provider HTTP errors can embed URLs containing API keys;
                        # never persist those raw.
                        error_message=(redact_secrets(error_message) or "")[:2000] or None,
                        structured_output_mode=structured_output_mode,
                        parse_success=parse_success,
                        validation_success=validation_success,
                        retry_count=retry_count,
                        created_at=_utc_now().isoformat(),
                    )
                )
        except Exception as exc:  # noqa: BLE001 - accounting must never break a run
            logger.warning("Could not write ai_interaction_logs for job=%s node=%s: %s", job_id, node_name, exc)


class BudgetGuard:
    """Answer one question: may this run spend more?"""

    def __init__(
        self,
        database_url: str,
        limits: BudgetLimits,
        prices: dict[str, ModelPrice],
    ) -> None:
        self._database_url = database_url
        self._limits = limits
        self._prices = prices

    def _spend(self, *, since: datetime, job_id: str | None = None) -> float:
        """Sum USD spend from recorded token counts.

        A model with no price entry contributes 0.  That is visible in the logs
        as a priced-row count lower than the total, and is preferable to
        inventing a price.
        """

        from src.db.models import AIInteractionLog
        from src.db.session import session_scope

        query = (
            select(
                AIInteractionLog.model,
                func.coalesce(func.sum(AIInteractionLog.tokens_prompt), 0),
                func.coalesce(func.sum(AIInteractionLog.tokens_completion), 0),
            )
            .where(AIInteractionLog.created_at >= since.isoformat())
            .group_by(AIInteractionLog.model)
        )
        if job_id is not None:
            query = query.where(AIInteractionLog.job_id == job_id)

        total = 0.0
        with session_scope(self._database_url) as session:
            for model, prompt_tokens, completion_tokens in session.execute(query).all():
                price = self._prices.get(model)
                if price is None:
                    logger.warning("Model %r not in price table; counting as 0 USD.", model)
                    continue
                total += price.cost(int(prompt_tokens), int(completion_tokens))
        return total

    def check(
        self,
        *,
        job_id: str,
        started_at: datetime,
        remedy_rounds: int,
    ) -> BudgetStatus:
        """Evaluate all four ceilings.

        A read failure denies the request.  If spend cannot be measured it
        cannot be bounded, and an unbounded autonomous loop is exactly the
        failure this class exists to prevent.
        """

        now = _utc_now()
        elapsed = (now - started_at).total_seconds()

        if not self._prices:
            # Without prices every call costs 0 and the two dollar ceilings can
            # never trigger. Say so loudly: the round and wall-clock ceilings
            # still hold, but the money ceiling is not actually in force.
            logger.error(
                "LLM_PRICE_TABLE trống — trần tiền KHÔNG có hiệu lực. Chỉ còn trần số vòng (%s) và thời gian (%ss).",
                self._limits.max_remedy_rounds,
                self._limits.max_wall_clock_seconds,
            )

        try:
            daily = self._spend(since=now - timedelta(days=1))
            run = self._spend(since=started_at, job_id=job_id)
        except Exception as exc:  # noqa: BLE001 - deny rather than run unmetered
            logger.error("Could not read spend; denying next expensive step: %s", exc)
            return BudgetStatus(
                allowed=False,
                reason="budget_unreadable",
                daily_usd=0.0,
                run_usd=0.0,
                remedy_rounds=remedy_rounds,
                elapsed_seconds=elapsed,
            )

        reason: str | None = None
        if daily >= self._limits.daily_usd:
            reason = "daily_usd_exhausted"
        elif run >= self._limits.per_run_usd:
            reason = "run_usd_exhausted"
        elif remedy_rounds >= self._limits.max_remedy_rounds:
            reason = "remedy_rounds_exhausted"
        elif elapsed >= self._limits.max_wall_clock_seconds:
            reason = "wall_clock_exhausted"

        return BudgetStatus(
            allowed=reason is None,
            reason=reason,
            daily_usd=daily,
            run_usd=run,
            remedy_rounds=remedy_rounds,
            elapsed_seconds=elapsed,
        )


def build_budget_guard(settings: Any) -> BudgetGuard:
    """Construct the guard from settings, so limits stay operator-controlled."""

    return BudgetGuard(
        database_url=getattr(settings, "database_url", ""),
        limits=BudgetLimits(
            daily_usd=getattr(settings, "budget_daily_usd", 10.0),
            per_run_usd=getattr(settings, "budget_per_run_usd", 2.0),
            max_remedy_rounds=getattr(settings, "budget_max_remedy_rounds", 3),
            max_wall_clock_seconds=getattr(settings, "budget_max_wall_clock_seconds", 1800),
        ),
        prices=parse_price_table(getattr(settings, "llm_price_table", "")),
    )
