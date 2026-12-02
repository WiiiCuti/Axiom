"""Generate offline mock failure artifacts for audit/screening_runner_trace_fix_20260920.

Covers 4 key failure modes:
1. scenario_id_mismatch
2. scenario_timeout
3. scenario_partial_usage
4. scenario_budget_exceeded
"""

import asyncio
from pathlib import Path
from types import SimpleNamespace

from scripts.run_screening_judge_evaluation import (
    BudgetGuard,
    ModelPricing,
    PaperRelevanceBatch,
    PaperRelevanceDecision,
    evaluate_policy_b_top_k,
    write_failure_report,
)


class CustomMockTransport:
    def __init__(self, response_func):
        self.response_func = response_func
        self.last_attempt_diagnostics = {}

    async def invoke(self, inputs):
        return await self.response_func(inputs)


async def main():
    base_dir = Path("audit/screening_runner_trace_fix_20260920/mock_failure_artifacts")
    candidates = [
        {"paper_id": f"P{i:02d}", "title": f"Mock Paper {i}", "abstract": "Mock text", "relevance_score": 0.5}
        for i in range(1, 11)
    ]
    pricing = ModelPricing("gemini-3.1-flash-lite", "google", 0.075, 0.30, 600)

    # Scenario 1: ID Mismatch
    dir_1 = base_dir / "scenario_id_mismatch"
    dir_1.mkdir(parents=True, exist_ok=True)
    out_file_1 = dir_1 / "live.json"
    guard_1 = BudgetGuard(max_cost_usd=0.20, max_total_tokens=15000, max_retries=0)

    async def id_mismatch_func(inp):
        # returns only 9 decisions, missing P10
        decisions = [
            PaperRelevanceDecision(paper_id=f"P{i:02d}", label="irrelevant", reason="Offline mock reasoning")
            for i in range(1, 10)
        ]
        return PaperRelevanceBatch(decisions=decisions), {"prompt_tokens": 1400, "completion_tokens": 350}

    try:
        await evaluate_policy_b_top_k(
            candidates=candidates,
            transport=CustomMockTransport(id_mismatch_func),
            k=10,
            budget_guard=guard_1,
            pricing=pricing,
        )
    except Exception as exc:
        args_1 = SimpleNamespace(mock=True, model="gemini-3.1-flash-lite", cost_cap=0.20, token_cap=15000)
        write_failure_report(out_file_1, guard_1, args_1, exc)

    # Scenario 2: Timeout with Missing Usage
    dir_2 = base_dir / "scenario_timeout"
    dir_2.mkdir(parents=True, exist_ok=True)
    out_file_2 = dir_2 / "live.json"
    guard_2 = BudgetGuard(max_cost_usd=0.20, max_total_tokens=15000, max_retries=0)

    async def timeout_func(inp):
        raise TimeoutError("Provider request timed out after 20.0s (mock offline simulation)")

    try:
        await evaluate_policy_b_top_k(
            candidates=candidates,
            transport=CustomMockTransport(timeout_func),
            k=10,
            budget_guard=guard_2,
            pricing=pricing,
        )
    except Exception as exc:
        args_2 = SimpleNamespace(mock=True, model="gemini-3.1-flash-lite", cost_cap=0.20, token_cap=15000)
        write_failure_report(out_file_2, guard_2, args_2, exc)

    # Scenario 3: Partial Usage (Prompt known, completion unknown)
    dir_3 = base_dir / "scenario_partial_usage"
    dir_3.mkdir(parents=True, exist_ok=True)
    out_file_3 = dir_3 / "live.json"
    guard_3 = BudgetGuard(max_cost_usd=0.20, max_total_tokens=15000, max_retries=0)
    guard_3.check_and_reserve("partial_req", pricing, 1400, 600, retries=0)
    # Prompt is known (1400), completion is None
    exc_3 = ValueError("Failed parsing partial chunk (mock offline simulation)")
    guard_3.record_attempt(
        "partial_req",
        pricing,
        prompt_tokens=1400,
        completion_tokens=None,
        attempt_succeeded=False,
        error=exc_3,
        attempt_trace={"raw_snippet": "Incomplete raw tokens...", "finish_reason": "MAX_TOKENS"},
    )
    args_3 = SimpleNamespace(mock=True, model="gemini-3.1-flash-lite", cost_cap=0.20, token_cap=15000)
    write_failure_report(out_file_3, guard_3, args_3, exc_3)

    # Scenario 4: Budget Exceeded (Cap 2000 tokens, provider returns 2100)
    dir_4 = base_dir / "scenario_budget_exceeded"
    dir_4.mkdir(parents=True, exist_ok=True)
    out_file_4 = dir_4 / "live.json"
    guard_4 = BudgetGuard(max_cost_usd=0.20, max_total_tokens=2000, max_retries=0)

    async def over_budget_func(inp):
        decisions = [
            PaperRelevanceDecision(paper_id=f"P{i:02d}", label="direct", reason="Mock reasoning") for i in range(1, 11)
        ]
        return PaperRelevanceBatch(decisions=decisions), {"prompt_tokens": 1500, "completion_tokens": 600}

    try:
        await evaluate_policy_b_top_k(
            candidates=candidates,
            transport=CustomMockTransport(over_budget_func),
            k=10,
            budget_guard=guard_4,
            pricing=pricing,
        )
    except Exception as exc:
        args_4 = SimpleNamespace(mock=True, model="gemini-3.1-flash-lite", cost_cap=0.20, token_cap=2000)
        write_failure_report(out_file_4, guard_4, args_4, exc)

    print("All 4 mock failure artifacts generated successfully.")


if __name__ == "__main__":
    asyncio.run(main())
