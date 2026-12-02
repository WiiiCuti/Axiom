from types import SimpleNamespace

import pytest

from src.services import research_planning


class _Router:
    def __init__(self, values):
        self.values = iter(values)
        self.calls = []

    async def generate(self, candidate, prompt, schema, inputs, **kwargs):
        self.calls.append((candidate, prompt, schema, inputs, kwargs))
        return SimpleNamespace(value=next(self.values))


@pytest.mark.asyncio
async def test_planning_paths_delegate_to_router_and_keep_business_results(monkeypatch):
    router = _Router(
        [
            research_planning.WorkspaceIntent(intent="paper_lookup", lookup_query="10.1/example", reason="doi"),
            research_planning.PaperCandidateSelection(selected_index=0, confidence="high", reason="exact title"),
            research_planning.ResearchIntentPlan(
                intent="research",
                normalized_question="RAG reliability",
                sub_queries=["RAG reliability", "RAG reliability"],
                sources=["openalex"],
            ),
        ]
    )

    async def scheduled_generate(prompt, schema, inputs, **kwargs):
        router.calls.append((prompt, schema, inputs, kwargs))
        return SimpleNamespace(value=next(router.values))

    monkeypatch.setattr(research_planning, "generate_structured", scheduled_generate)
    service = research_planning.ResearchPlanningService()

    intent, source = await service.classify_workspace_intent("find this DOI")
    selection = await service.select_paper_candidate("paper", [{"title": "Paper"}])
    plan, plan_source = await service.plan("research RAG reliability")

    assert (intent.intent, source) == ("paper_lookup", "llm")
    assert selection.selected_index == 0
    assert (plan.intent, plan_source, plan.sub_queries) == ("research", "llm", ["RAG reliability"])
    assert [call[1] for call in router.calls] == [
        research_planning.WorkspaceIntent,
        research_planning.PaperCandidateSelection,
        research_planning.ResearchIntentPlan,
    ]
    assert all(callable(call[3]["on_event"]) for call in router.calls)


@pytest.mark.asyncio
async def test_planning_router_failure_keeps_existing_fallbacks(monkeypatch):
    async def failing_generate(*_args, **_kwargs):
        raise RuntimeError("unavailable")

    monkeypatch.setattr(research_planning, "generate_structured", failing_generate)
    service = research_planning.ResearchPlanningService()

    intent, source = await service.classify_workspace_intent("anything")
    selection = await service.select_paper_candidate("paper", [])
    plan, plan_source = await service.plan("research topic")

    assert (intent.intent, source) == ("clarify", "unavailable")
    assert selection.selected_index is None
    assert (plan.intent, plan_source) == ("research", "fallback")
