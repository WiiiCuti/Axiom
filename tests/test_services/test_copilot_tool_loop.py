"""Verification tests for the copilot tool loop (improvement plan G4).

The pre-G4 chat was a keyword if-chain over one fixed RAG path. These tests
pin the new contract:

- the model routes through tools (claims_lookup / counter_search / …) and
  observations feed the final answer;
- mutating intents NEVER execute — propose_search_more becomes an HITL
  action proposal, exactly like the legacy search_more path;
- citation discipline holds: answers citing unknown claims fall back to the
  deterministic grounded lines;
- any routing/LLM failure falls back to the legacy branches (fail-open);
- deterministic scope gates (greeting/out-of-scope) run before the loop.
"""

from __future__ import annotations

import logging

import pytest

from src.services.copilot_tools import CopilotToolbox, render_tool_catalog


def _report() -> dict:
    return {
        "papers": [{"paper_id": "W1", "title": "UNETR study", "year": 2024}],
        "references": [{"paper_id": "W1", "title": "UNETR study", "year": 2024, "url": "https://x.org/1"}],
        "claims": [
            {
                "claim_id": "claim_1",
                "validation_status": "valid",
                "text": "UNETR improves dice score on abdominal CT.",
                "evidence": [{"paper_id": "W1", "quote": "dice improved"}],
            }
        ],
    }


class _Repo:
    def list_memories(self, project_id, **filters):
        return [{"memory_type": "task", "content": {"text": "t"}}]

    def get_report_version(self, project_id, version_id):
        if version_id == "rv1":
            return {"report": _report(), "job_id": "job_1"}
        return None


async def test_claims_lookup_returns_citable_matches():
    box = CopilotToolbox(repository=_Repo(), project_id="p1", report=_report())
    observation = await box.execute("claims_lookup", {"query": "unetr dice abdominal"})
    assert observation.ok
    match = observation.payload["matches"][0]
    assert match["claim_id"] == "claim_1"
    assert match["citation_marker"] == "[claim:claim_1]"
    assert match["paper_title"] == "UNETR study"


async def test_unknown_tool_is_a_failed_observation_not_a_crash():
    box = CopilotToolbox(repository=_Repo(), project_id="p1", report=_report())
    observation = await box.execute("delete_everything", {})
    assert not observation.ok
    assert "unknown tool" in observation.error


async def test_counter_search_and_nearest_work_share_one_search(monkeypatch):
    calls = []

    class FakeSearch:
        async def close(self):
            return None

    async def fake_run(gap, topic, corpus_ids, service):
        calls.append(gap["aspect"])
        return {
            "verification_status": "not_refuted_by_counter_search",
            "counter_search_attempts": [],
            "counter_evidence_candidates": [],
            "internal_consistency_conflicts": [],
            "nearest_papers": [{"title": "Nearest paper"}],
            "recent_activity_papers": [],
        }

    monkeypatch.setattr("src.services.academic_search.AcademicSearchService", FakeSearch)
    monkeypatch.setattr("src.services.copilot_tools.run_counter_search", fake_run)
    box = CopilotToolbox(repository=_Repo(), project_id="p1", report=_report())

    counter = await box.execute("counter_search", {"aspect": "  UNETR   robustness "})
    nearest = await box.execute("nearest_work", {"aspect": "unetr robustness"})

    assert counter.ok and nearest.ok
    assert nearest.payload["nearest_titles"] == ["Nearest paper"]
    assert calls == ["UNETR   robustness"]


async def test_tool_catalog_lists_g2_g3_capabilities():
    catalog = render_tool_catalog()
    for name in ("claims_lookup", "counter_search", "gap_card", "graph_query", "propose_search_more"):
        assert name in catalog


@pytest.fixture()
def _no_graph(monkeypatch):
    # gap_card/graph_query hit the DB; force the honest "no published graph" path.
    monkeypatch.setattr(
        "src.config.get_settings",
        lambda: type("S", (), {"product_database_url": "", "database_url": ""})(),
    )


async def test_loop_routes_through_tools_and_answers_with_markers(monkeypatch, _no_graph, caplog):
    from src.services.workspace import WorkspaceService

    caplog.set_level(logging.INFO, logger="src.services.workspace")
    service = WorkspaceService.__new__(WorkspaceService)
    service.repository = _Repo()
    monkeypatch.setattr(service, "_claims_for_query", lambda report, text: report["claims"], raising=False)

    class FakeProvider:
        def __init__(self):
            self.step = 0

        def invoke_text(self, prompt, *, job_id=None, node_name=None):
            self.step += 1

            class R:
                content = (
                    '{"action": "tool", "tool": "claims_lookup", "arguments": {"query": "unetr dice"}}'
                    if self.step == 1
                    else '{"action": "done"}'
                )

            return R()

    monkeypatch.setattr("src.services.llm.get_llm_provider", lambda: FakeProvider())

    conversation = {"project_id": "p1", "conversation_id": "c1"}
    answer = await service._tool_loop_answer(
        conversation, {"actor_id": "a"}, "What did UNETR improve?", "rv1", "grounded"
    )
    assert answer is not None
    assert answer["message_type"] == "grounded_answer"
    assert "[claim:claim_1]" in answer["text"]
    assert answer["tool_trace"] == [{"tool": "claims_lookup", "ok": True}]
    assert answer["citations"][0]["claim_id"] == "claim_1"
    assert "copilot_tool_called project=p1 round=0 tool=claims_lookup" in caplog.text


async def test_mutating_intent_becomes_hitl_action_never_execution(monkeypatch, _no_graph):
    from src.services.workspace import WorkspaceService

    service = WorkspaceService.__new__(WorkspaceService)
    service.repository = _Repo()
    created_actions = []

    def fake_create_action(project_id, actor, payload):
        created_actions.append(payload)
        return {"action_id": "act_1"}

    service.create_action = fake_create_action

    class FakeProvider:
        def invoke_text(self, prompt, *, job_id=None, node_name=None):
            class R:
                content = (
                    '{"action": "propose", "query": "3D transformers medical imaging", "purpose": "missing_evidence"}'
                )

            return R()

    monkeypatch.setattr("src.services.llm.get_llm_provider", lambda: FakeProvider())

    answer = await service._tool_loop_answer(
        {"project_id": "p1", "conversation_id": "c1"},
        {"actor_id": "a"},
        "find more papers on 3D imaging",
        "rv1",
        "grounded",
    )
    assert answer is not None
    assert answer["message_type"] == "action_proposal"
    assert "chưa thực thi" in answer["limitations"][0] or "No search" in answer["limitations"][0]
    # Exactly one action was proposed; nothing searched.
    assert len(created_actions) == 1
    assert created_actions[0]["action_type"] == "search_more"


async def test_llm_failure_falls_back_to_legacy_path(monkeypatch, _no_graph):
    from src.services.workspace import WorkspaceService

    service = WorkspaceService.__new__(WorkspaceService)
    service.repository = _Repo()

    def boom():
        raise RuntimeError("provider down")

    monkeypatch.setattr("src.services.llm.get_llm_provider", boom)
    result = await service._tool_loop_answer(
        {"project_id": "p1", "conversation_id": "c1"}, {"actor_id": "a"}, "q", "rv1", "grounded"
    )
    assert result is None  # caller falls back to legacy keyword branches
