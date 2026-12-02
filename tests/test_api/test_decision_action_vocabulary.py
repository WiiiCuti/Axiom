"""Regression: decision actions must stay inside the DecisionAction vocabulary.

The P1 autonomous wiring wrote compound "remedy:<node>" actions into the
decision trace. Stored reports are immutable, so the read model heals legacy
values instead of 500-ing the whole result payload; new runs write plain
vocabulary actions.
"""

from src.models.schemas.reviews import AgentDecisionResponse


def _weak_run(monkeypatch):
    from src.agents.critic import Deficiency, Verdict
    from src.agents.nodes import axiom
    from src.services.budget import BudgetStatus

    verdict = Verdict(
        passed=False,
        deficiencies=(
            Deficiency(
                code="LOW_GROUNDING_RATE", severity="blocking", remedy="revise_claims", detail="2/5", measured={}
            ),
            Deficiency(
                code="INSUFFICIENT_CORPUS", severity="blocking", remedy="refine_query", detail="3 papers", measured={}
            ),
        ),
        signals={},
    )

    class _Critic:
        def assess(self, state):
            return verdict

    class _Guard:
        def check(self, **kwargs):
            return BudgetStatus(allowed=True, reason=None, daily_usd=0, run_usd=0, remedy_rounds=0, elapsed_seconds=1)

    monkeypatch.setattr(axiom, "build_critic", lambda settings: _Critic())
    monkeypatch.setattr(axiom, "build_budget_guard", lambda settings: _Guard())
    return axiom


async def test_autonomous_remedy_decision_uses_vocabulary_actions(monkeypatch):
    axiom = _weak_run(monkeypatch)
    result = await axiom.human_review_node({"execution_mode": "autonomous", "job_id": "job_vocab", "remedy_rounds": 0})
    actions = [d["action"] for d in result["decisions"]]
    assert "remedy:revise_claims" not in actions
    assert "remedy:refine_query" not in actions
    # next_remedy is refine_query (corpus repair wins cost priority) — a plain
    # vocabulary action.
    assert actions[-1] == "refine_query"


def test_read_model_heals_legacy_remedy_actions():
    healed = AgentDecisionResponse.model_validate(
        {"decision_id": "d1", "node": "human_review", "action": "remedy:refine_query", "reason": "r", "created_at": "t"}
    )
    assert healed.action == "refine_query"

    healed_unknown = AgentDecisionResponse.model_validate(
        {
            "decision_id": "d2",
            "node": "human_review",
            "action": "remedy:analyze_research_gaps",
            "reason": "r",
            "created_at": "t",
        }
    )
    assert healed_unknown.action == "continue"

    plain = AgentDecisionResponse.model_validate(
        {"decision_id": "d3", "node": "screen_papers", "action": "continue", "reason": "r", "created_at": "t"}
    )
    assert plain.action == "continue"
