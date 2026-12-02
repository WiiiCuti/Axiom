"""P1 tests: the autonomous loop is closed by the critic and the budget guard.

Locks the wiring contracts from docs/design/REPLAN_AUTONOMOUS_AGENT.md §3.2/§4:
- the critic returns deficiencies with remedies, and next_remedy follows repair
  cost order (corpus problems before claim problems);
- BudgetGuard.check names the exact ceiling that stopped the run and denies
  when spend cannot be read;
- the autonomous branch of human_review_node routes a weak run into a remedy
  round instead of approving it, and finalizes honestly when a ceiling hits;
- graph routers translate hitl_decision="remedy" into the verdict's node.
"""

from typing import Any

from src.agents import graph
from src.agents.critic import Deficiency, RuleBasedCritic, Verdict
from src.services.budget import BudgetGuard, BudgetLimits, BudgetStatus, ModelPrice


def _paper(year: int, paper_id: str = "W") -> dict[str, Any]:
    return {"paper_id": paper_id, "title": "t", "year": year}


def _claim(claim_id: str, valid: bool, papers: list[str]) -> dict[str, Any]:
    return {
        "claim_id": claim_id,
        "text": "c",
        "validation_status": "valid" if valid else "unsupported",
        "supporting_paper_ids": papers,
    }


def _healthy_state() -> dict[str, Any]:
    papers = [_paper(2020, f"W{i}") for i in range(4)]
    papers += [_paper(2022, f"X{i}") for i in range(4)]
    papers += [_paper(2024, f"Y{i}") for i in range(4)]
    claims = [_claim(f"c{i}", True, ["W0", "X0"]) for i in range(4)]
    return {"papers": papers, "claims": claims, "rejected_claims": [], "potential_gaps": []}


def test_critic_passes_healthy_run():
    verdict = RuleBasedCritic().assess(_healthy_state())
    assert verdict.passed is True
    assert verdict.blocking == ()
    assert verdict.next_remedy == "accept"


def test_critic_flags_thin_corpus_before_weak_claims():
    state = {"papers": [_paper(2024)], "claims": [], "rejected_claims": [], "potential_gaps": []}
    verdict = RuleBasedCritic().assess(state)
    codes = [d.code for d in verdict.blocking]
    assert "INSUFFICIENT_CORPUS" in codes
    # Corpus repair wins over claim repair regardless of deficiency order.
    assert verdict.next_remedy == "refine_query"


def test_critic_flags_low_grounding_rate_with_revise_claims_remedy():
    state = _healthy_state()
    state["claims"] = [_claim(f"c{i}", True, ["W0", "X0"]) for i in range(3)]
    state["rejected_claims"] = [_claim(f"r{i}", False, ["W1"]) for i in range(5)]
    verdict = RuleBasedCritic().assess(state)
    blocking_codes = {d.code for d in verdict.blocking}
    assert blocking_codes == {"LOW_GROUNDING_RATE"}
    assert verdict.next_remedy == "revise_claims"


def test_critic_verdict_is_json_serializable_for_state():
    verdict = RuleBasedCritic().assess(_healthy_state())
    serialized = verdict.as_dict()
    assert serialized["passed"] is True
    assert serialized["next_remedy"] == "accept"
    assert serialized["signals"]["papers"] == 12


def _guard(monkeypatch, spend: float, *, limits: BudgetLimits | None = None) -> BudgetGuard:
    guard = BudgetGuard(
        database_url="postgresql://unused",
        limits=limits
        or BudgetLimits(daily_usd=10.0, per_run_usd=2.0, max_remedy_rounds=3, max_wall_clock_seconds=1800),
        prices={"some-model": ModelPrice(input_per_1m=1.0, output_per_1m=2.0)},
    )
    monkeypatch.setattr(BudgetGuard, "_spend", lambda self, *, since, job_id=None: spend)
    return guard


def test_budget_guard_allows_within_all_ceilings(monkeypatch):
    from datetime import UTC, datetime

    guard = _guard(monkeypatch, spend=0.5)
    status = guard.check(
        job_id="job_1",
        started_at=datetime.now(UTC),
        remedy_rounds=1,
    )
    assert status.allowed is True
    assert status.reason is None


def test_budget_guard_names_the_ceiling_that_stops_the_run(monkeypatch):
    from datetime import UTC, datetime, timedelta

    started = datetime.now(UTC) - timedelta(seconds=2000)
    cases = [
        ({"spend": 10.0, "remedy_rounds": 0, "started": started}, "daily_usd_exhausted"),
        ({"spend": 2.0, "remedy_rounds": 0, "started": started}, "run_usd_exhausted"),
        ({"spend": 0.1, "remedy_rounds": 3, "started": started}, "remedy_rounds_exhausted"),
        ({"spend": 0.1, "remedy_rounds": 0, "started": started}, "wall_clock_exhausted"),
    ]
    for kwargs, expected_reason in cases:
        guard = _guard(monkeypatch, **{"spend": kwargs["spend"]})
        status = guard.check(job_id="job_1", started_at=kwargs["started"], remedy_rounds=kwargs["remedy_rounds"])
        assert status.allowed is False, expected_reason
        assert status.reason == expected_reason


def test_budget_guard_denies_when_spend_unreadable(monkeypatch):
    from datetime import UTC, datetime

    def _boom(*, since, job_id=None):
        raise RuntimeError("db down")

    guard = _guard(monkeypatch, spend=0.0)
    monkeypatch.setattr(BudgetGuard, "_spend", _boom)
    status = guard.check(job_id="job_1", started_at=datetime.now(UTC), remedy_rounds=0)
    assert status.allowed is False
    assert status.reason == "budget_unreadable"


class _FakeCritic:
    def __init__(self, verdict: Verdict) -> None:
        self._verdict = verdict

    def assess(self, state: dict[str, Any]) -> Verdict:
        return self._verdict


class _FakeGuard:
    def __init__(self, status: BudgetStatus) -> None:
        self._status = status

    def check(self, *, job_id: str, started_at: Any, remedy_rounds: int) -> BudgetStatus:
        return self._status


def _ok_status(allowed: bool = True, reason: str | None = None) -> BudgetStatus:
    return BudgetStatus(
        allowed=allowed, reason=reason, daily_usd=0.0, run_usd=0.0, remedy_rounds=0, elapsed_seconds=1.0
    )


def _weak_verdict() -> Verdict:
    return Verdict(
        passed=False,
        deficiencies=(
            Deficiency(
                code="LOW_GROUNDING_RATE",
                severity="blocking",
                remedy="revise_claims",
                detail="2/5 claims grounded.",
                measured={},
            ),
        ),
        signals={"papers": 10},
    )


async def test_autonomous_weak_run_routes_to_remedy_not_approve(monkeypatch):
    from src.agents.nodes import axiom

    monkeypatch.setattr(axiom, "build_critic", lambda settings: _FakeCritic(_weak_verdict()))
    monkeypatch.setattr(axiom, "build_budget_guard", lambda settings: _FakeGuard(_ok_status()))

    result = await axiom.human_review_node(
        {
            "execution_mode": "autonomous",
            "job_id": "job_t1",
            "remedy_rounds": 0,
            "run_started_at": "2026-08-22T00:00:00+00:00",
        }
    )

    assert result["hitl_decision"] == "remedy"
    assert result["remedy_rounds"] == 1
    assert result["revision_source"] == "critic"
    assert result["critic_verdict"]["next_remedy"] == "revise_claims"
    assert result["current_node"] == "revise_claims"
    assert result["status"] == "running"


async def test_autonomous_budget_stop_finalizes_honestly(monkeypatch):
    from src.agents.nodes import axiom

    monkeypatch.setattr(axiom, "build_critic", lambda settings: _FakeCritic(_weak_verdict()))
    monkeypatch.setattr(
        axiom,
        "build_budget_guard",
        lambda settings: _FakeGuard(_ok_status(allowed=False, reason="daily_usd_exhausted")),
    )

    result = await axiom.human_review_node({"execution_mode": "autonomous", "job_id": "job_t2", "remedy_rounds": 0})

    assert result["hitl_decision"] == "approve"
    assert result["budget_status"]["reason"] == "daily_usd_exhausted"
    assert result["current_node"] == "finalize"
    assert "Budget stop" in result["decisions"][-1]["reason"]


async def test_autonomous_passed_run_approves(monkeypatch):
    from src.agents.nodes import axiom

    good = Verdict(passed=True, deficiencies=(), signals={})
    monkeypatch.setattr(axiom, "build_critic", lambda settings: _FakeCritic(good))
    monkeypatch.setattr(axiom, "build_budget_guard", lambda settings: _FakeGuard(_ok_status()))

    result = await axiom.human_review_node({"execution_mode": "autonomous", "job_id": "job_t3", "remedy_rounds": 2})
    assert result["hitl_decision"] == "approve"
    assert result["current_node"] == "finalize"


def test_after_human_review_routes_remedy_to_verdict_node():
    state = {"hitl_decision": "remedy", "critic_verdict": {"next_remedy": "refine_query"}}
    assert graph.after_human_review(state) == "refine_query"

    state["critic_verdict"] = {"next_remedy": "analyze_research_gaps"}
    assert graph.after_human_review(state) == "analyze_research_gaps"


def test_after_human_review_unknown_remedy_falls_back_to_finalize():
    state = {"hitl_decision": "remedy", "critic_verdict": {"next_remedy": "accept"}}
    assert graph.after_human_review(state) == "finalize"

    state = {"hitl_decision": "remedy", "critic_verdict": {}}
    assert graph.after_human_review(state) == "finalize"


def test_after_human_review_review_mode_unchanged():
    assert graph.after_human_review({"hitl_decision": "approve"}) == "finalize"
    assert (
        graph.after_human_review({"hitl_decision": "request_changes", "review_revision_attempt": 0}) == "revise_claims"
    )
    assert graph.after_human_review({"hitl_decision": "request_changes", "review_revision_attempt": 1}) == "finalize"


def test_after_assess_sources_uses_state_ceiling():
    assert graph.after_assess_sources({"papers": [], "search_attempt": 4, "max_search_attempts": 4}) == "fail"
    assert (
        graph.after_assess_sources({"papers": [{}] * 5, "search_attempt": 1, "max_search_attempts": 4})
        == "refine_query"
    )
    assert (
        graph.after_assess_sources({"papers": [{}] * 12, "search_attempt": 1, "max_search_attempts": 4})
        == "screen_papers"
    )


def test_after_assess_sources_falls_back_to_settings_ceiling(monkeypatch):
    from src.config import get_settings

    monkeypatch.setattr(get_settings(), "budget_max_remedy_rounds", 3, raising=False)
    assert graph.after_assess_sources({"papers": [], "search_attempt": 4}) == "fail"
    assert graph.after_assess_sources({"papers": [{}] * 5, "search_attempt": 3}) == "refine_query"


async def test_revise_claims_accepts_critic_source(monkeypatch):
    """A critic-driven revision takes the grounding path over rejected claims."""
    from src.agents.nodes import axiom
    from src.agents.prompts.revision import RevisionResult

    class _FakeInvoker:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def ainvoke(self, payload: dict[str, Any]) -> RevisionResult:
            return RevisionResult(
                revised_claims=[
                    {
                        "claim_id": "c1",
                        "action": "revise",
                        "revised_text": "narrower claim",
                        "action_taken": "critic loop",
                    }
                ]
            )

    monkeypatch.setattr(axiom, "_StructuredLLMInvoker", _FakeInvoker)

    rejected = [
        {
            "claim_id": "c1",
            "claim_type": "contribution",
            "text": "too broad",
            "supporting_paper_ids": ["W0"],
            "evidence": [{"paper_id": "W0", "quote": "q", "section": "abstract"}],
            "validation_errors": ["quote not found"],
        }
    ]
    state = {
        "revision_source": "critic",
        "rejected_claims": rejected,
        "claims": [],
        "grounding_revision_attempt": 0,
        "review_revision_attempt": 0,
        "revision_log": [],
        "decisions": [],
    }
    result = await axiom.revise_claims_node(state)
    assert result["grounding_revision_attempt"] == 1
    assert result["revision_source"] is None
    assert result["claim_candidates"][0]["text"] == "narrower claim"
