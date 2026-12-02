"""Axiom test revise claims node module."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

from src.agents.nodes.axiom import revise_claims_node
from src.agents.state import AgentState


def _make_claim(claim_id: str, text: str = "Original text", valid: bool = True) -> dict:
    return {
        "claim_id": claim_id,
        "claim_type": "contribution",
        "text": text,
        "supporting_paper_ids": ["W001"],
        "evidence": [{"paper_id": "W001", "quote": "A grounded test abstract.", "section": "abstract"}],
        "validation_status": "valid" if valid else "rejected",
        "validation_errors": [] if valid else ["Quote not found in abstract"],
    }


def _base_state(**kwargs) -> AgentState:
    base: AgentState = {
        "grounding_revision_attempt": 0,
        "review_revision_attempt": 0,
        "revision_log": [],
        "claims": [],
        "rejected_claims": [],
        "review_decisions": [],
        "hitl_decision": None,
        "revision_source": None,
        "decisions": [],
    }
    base.update(kwargs)
    return base


def _make_revision_result(claim_id: str, action: str = "revise", revised_text: str = "Revised text"):
    """Execute make revision result."""
    from src.agents.prompts.revision import RevisedClaim, RevisionResult

    return RevisionResult(
        revised_claims=[
            RevisedClaim(
                claim_id=claim_id,
                action=action,
                revised_text=revised_text,
                action_taken=f"Test {action} action",
            )
        ]
    )


def _mock_structured_invoker(fake_invoke):
    """Patch the node boundary, not the retired prompt|LLM implementation.

    ``_StructuredLLMInvoker`` now owns routing, key leases, and structured
    output parsing.  These node tests exercise revision state transitions, so
    their fake belongs at that boundary rather than at ``get_llm``.
    """

    return patch("src.agents.nodes.axiom._StructuredLLMInvoker.ainvoke", side_effect=fake_invoke)


@pytest.mark.asyncio
async def test_a_grounding_uses_validation_errors_as_feedback():
    """Execute test a grounding uses validation errors as feedback."""
    rejected_claim = _make_claim("C01", valid=False)
    rejected_claim["validation_errors"] = ["Quote 'X' not found in abstract of W001"]

    state = _base_state(
        revision_source="grounding",
        rejected_claims=[rejected_claim],
        claims=[],
    )

    captured_input: list[str] = []

    async def fake_invoke(inputs):
        captured_input.append(inputs["feedback_text"])
        return _make_revision_result("C01", action="revise", revised_text="Narrowed claim text")

    with _mock_structured_invoker(fake_invoke):
        result = await revise_claims_node(state)

    assert "error" not in result, f"Unexpected error: {result.get('error')}"
    assert len(captured_input) == 1
    assert "grounding validation" in captured_input[0], (
        "Feedback source label must say 'grounding validation', not 'human reviewer'"
    )
    assert "Quote 'X' not found" in captured_input[0], (
        "validation_errors must be included in the LLM prompt for grounding revisions"
    )
    assert result["grounding_revision_attempt"] == 1
    assert result["review_revision_attempt"] == 0


@pytest.mark.asyncio
async def test_b_grounding_revise_returns_claim_to_candidates():
    """Execute test b grounding revise returns claim to candidates."""
    rejected_claim = _make_claim("C02", valid=False)

    state = _base_state(
        revision_source="grounding",
        rejected_claims=[rejected_claim],
        claims=[],
    )

    async def fake_invoke(inputs):
        return _make_revision_result("C02", action="revise", revised_text="Revised text for C02")

    with _mock_structured_invoker(fake_invoke):
        result = await revise_claims_node(state)

    assert "error" not in result
    candidates = result["claim_candidates"]
    assert len(candidates) == 1
    assert candidates[0]["claim_id"] == "C02"
    assert candidates[0]["text"] == "Revised text for C02"
    log = result["revision_log"]
    assert len(log) == 1
    assert log[0]["claim_id"] == "C02"
    assert log[0]["action"] == "revise"
    assert log[0]["source"] == "grounding"


@pytest.mark.asyncio
async def test_c_grounding_discard_removes_claim_and_records_lineage():
    """Execute test c grounding discard removes claim and records lineage."""
    rejected_claim = _make_claim("C03", valid=False)

    state = _base_state(
        revision_source="grounding",
        rejected_claims=[rejected_claim],
        claims=[],
    )

    async def fake_invoke(inputs):
        return _make_revision_result("C03", action="discard", revised_text="")

    with _mock_structured_invoker(fake_invoke):
        result = await revise_claims_node(state)

    assert "error" not in result
    assert len(result["claim_candidates"]) == 0, "Discarded claim must not be in candidates"
    log = result["revision_log"]
    assert len(log) == 1
    assert log[0]["claim_id"] == "C03"
    assert log[0]["action"] == "discard"
    assert log[0]["previous_text"] == rejected_claim["text"]


@pytest.mark.asyncio
async def test_d_reviewer_only_increments_review_revision_attempt():
    """Execute test d reviewer only increments review revision attempt."""
    valid_claim = _make_claim("C04")
    unsupported_claim = _make_claim("C05")

    state = _base_state(
        revision_source="reviewer",
        claims=[valid_claim, unsupported_claim],
        rejected_claims=[],
        review_decisions=[
            {"claim_id": "C05", "verdict": "unsupported", "note": "Not enough evidence"},
        ],
        hitl_decision="request_changes",
    )

    async def fake_invoke(inputs):
        return _make_revision_result("C05", action="narrow", revised_text="Narrowed C05")

    with _mock_structured_invoker(fake_invoke):
        result = await revise_claims_node(state)

    assert "error" not in result
    assert result["review_revision_attempt"] == 1
    assert result["grounding_revision_attempt"] == 0, "grounding counter must not change"
    candidate_ids = {c["claim_id"] for c in result["claim_candidates"]}
    assert "C04" in candidate_ids, "Supported claim must pass through"
    assert "C05" in candidate_ids, "Revised claim must appear in candidates"
    log = result["revision_log"]
    assert any(r["source"] == "reviewer" for r in log)


@pytest.mark.asyncio
async def test_e_request_changes_without_unsupported_returns_422(postgres_test_url, monkeypatch, client):
    """Execute test e request changes without unsupported returns 422."""

    from src.api.routers import reviews as routes
    from src.services.repositories.reviews import JobRepository

    repository = JobRepository(postgres_test_url)
    monkeypatch.setattr(routes, "repository", repository)
    monkeypatch.setattr(routes.job_service, "repository", repository)
    monkeypatch.setattr(routes.job_service, "run", AsyncMock())
    monkeypatch.setattr(routes.job_service, "resume", AsyncMock())

    result = {
        "papers": [
            {
                "paper_id": "W001",
                "title": "T",
                "authors": ["A"],
                "year": 2024,
                "doi": None,
                "url": "https://openalex.org/W001",
                "abstract": "abs",
                "cited_by_count": 1,
                "is_open_access": True,
            }
        ],
        "claims": [
            {
                "claim_id": "claim_1",
                "claim_type": "contribution",
                "text": "Claim text.",
                "supporting_paper_ids": ["W001"],
                "evidence": [{"paper_id": "W001", "quote": "abs", "section": "abstract"}],
                "validation_status": "valid",
                "validation_errors": [],
            }
        ],
        "evidence_rows": [
            {
                "paper_id": "W001",
                "citation_label": "A (2024)",
                "title": "T",
                "year": 2024,
                "url": "https://openalex.org/W001",
                "method_claim_id": None,
                "dataset_claim_id": None,
                "contribution_claim_id": "claim_1",
                "limitation_claim_id": None,
            }
        ],
        "themes": [],
        "potential_gaps": [],
        "references": [
            {
                "paper_id": "W001",
                "title": "T",
                "authors": ["A"],
                "year": 2024,
                "doi": None,
                "url": "https://openalex.org/W001",
                "source": "openalex",
                "metadata_valid": True,
            }
        ],
        "scope_disclaimer": "test",
        "decision_trace": [
            {
                "decision_id": "d01",
                "node": "validate_grounding",
                "action": "wait_for_human",
                "reason": "ok",
                "created_at": "2026-01-01T00:00:00+00:00",
            }
        ],
        "validation_warnings": [],
        "papers_count": 1,
    }
    repository.create_job("job_E", "user_E", "researcher", "AI topic", 10)
    repository.complete_job("job_E", result)

    response = await client.post(
        "/api/v1/reviews/job_E/review",
        json={
            "reviewer_id": "rev_E",
            "role": "reviewer",
            "decisions": [{"claim_id": "claim_1", "verdict": "supported", "note": "OK"}],
            "reference_checks": [{"paper_id": "W001", "verdict": "valid", "note": "OK"}],
            "report_decision": "request_changes",
            "report_note": "Overall structure needs work.",
        },
    )
    assert response.status_code == 422, (
        f"Expected 422 when request_changes has no unsupported claims, got {response.status_code}: {response.json()}"
    )
    assert "unsupported" in response.json()["detail"].lower()


@pytest.mark.asyncio
async def test_f_llm_missing_claim_returns_error_not_discard():
    """Execute test f llm missing claim returns error not discard."""
    from src.agents.prompts.revision import RevisionResult

    rejected = _make_claim("C06", valid=False)

    state = _base_state(
        revision_source="grounding",
        rejected_claims=[rejected],
        claims=[],
    )

    async def fake_invoke(inputs):
        return RevisionResult(revised_claims=[])

    with _mock_structured_invoker(fake_invoke):
        result = await revise_claims_node(state)

    assert "error" in result, "Missing LLM output must produce an error, not silent discard"
    assert "REVISION_LLM_INCOMPLETE" in result["error"]
    assert "C06" in result["error"]


@pytest.mark.asyncio
async def test_g_revise_claims_node_runs_in_isolation():
    """Execute test g revise claims node runs in isolation."""
    rejected = _make_claim("C07", valid=False)
    rejected["validation_errors"] = ["Evidence quote not found in abstract"]

    state: AgentState = {
        "grounding_revision_attempt": 0,
        "review_revision_attempt": 0,
        "revision_log": [],
        "revision_source": "grounding",
        "rejected_claims": [rejected],
        "claims": [],
        "review_decisions": [],
        "hitl_decision": None,
        "decisions": [],
    }

    async def fake_invoke(inputs):
        return _make_revision_result("C07", action="narrow", revised_text="Narrowed text after grounding")

    with _mock_structured_invoker(fake_invoke):
        result = await revise_claims_node(state)

    assert "error" not in result
    assert result["revision_source"] is None, "revision_source must be reset to None after use"
    candidates = result["claim_candidates"]
    assert len(candidates) == 1
    assert candidates[0]["claim_id"] == "C07"
    assert candidates[0]["text"] == "Narrowed text after grounding"
    log = result["revision_log"]
    assert len(log) == 1
    assert log[0]["revision_id"] == "C07-R1"
    assert log[0]["review_round"] == 1
    assert log[0]["previous_text"] == rejected["text"]


@pytest.mark.asyncio
async def test_h_compiled_production_graph_e2e():
    """Execute test h compiled production graph e2e."""
    from langgraph.checkpoint.memory import MemorySaver
    from langgraph.graph import END, START, StateGraph

    from src.agents.graph import after_human_review, after_validate_grounding
    from src.agents.nodes.axiom import (
        human_review_node,
        revise_claims_node,
        validate_grounding_node,
    )

    workflow = StateGraph(AgentState)
    workflow.add_node("validate_grounding", validate_grounding_node)
    workflow.add_node("revise_claims", revise_claims_node)
    workflow.add_node("human_review", human_review_node)
    workflow.add_node("analyze_research_gaps", lambda state: {"gap_analysis_completed": True})
    workflow.add_node("synthesize_claims", lambda state: {"synthesis_completed": True})
    workflow.add_node("fail", lambda state: {"status": "error", "current_node": "fail"})
    workflow.add_node("finalize", lambda state: {"status": "approved", "current_node": "finalize"})

    workflow.add_edge(START, "validate_grounding")
    workflow.add_conditional_edges("validate_grounding", after_validate_grounding)
    workflow.add_edge("revise_claims", "validate_grounding")
    workflow.add_edge("synthesize_claims", "validate_grounding")
    workflow.add_edge("analyze_research_gaps", "human_review")
    workflow.add_conditional_edges("human_review", after_human_review)
    workflow.add_edge("fail", END)
    workflow.add_edge("finalize", END)

    checkpointer = MemorySaver()
    graph = workflow.compile(checkpointer=checkpointer)

    rejected_claim = _make_claim("C08", valid=False)
    rejected_claim["validation_errors"] = ["Quote missing"]

    valid_claim = _make_claim("C09", valid=True)

    initial_state = _base_state(
        current_node="synthesize_claims",
        synthesis_completed=True,
        claim_candidates=[],
        claims=[valid_claim],
        rejected_claims=[rejected_claim],
        papers=[
            {
                "paper_id": f"W{i:03d}",
                "abstract": "Test abstract. A grounded test abstract.",
                "url": "http://test.com",
                "title": "Test Title",
            }
            for i in range(10)
        ],
        themes=[],
        potential_gaps=[],
        references=[],
    )

    # Mock at the structured invoker boundary so the graph test stays offline
    # while production keeps its scheduler/router implementation.
    async def fake_invoke(inputs):
        if "feedback_text" in inputs:
            return _make_revision_result("C08", action="narrow", revised_text="E2E Narrowed")
        from src.agents.prompts.validation import EntailmentResult

        return EntailmentResult(entails=True, reason="Mock E2E support")

    with _mock_structured_invoker(fake_invoke):
        # The flow should be: validate_grounding -> revise_claims ->
        # validate_grounding -> human_review -> interrupt.
        config = {"configurable": {"thread_id": "test_e2e_thread"}}
        try:
            async for _event in graph.astream(initial_state, config=config, stream_mode="values"):
                pass
        except Exception as exc:
            pytest.fail(f"Graph execution failed unexpectedly: {exc}")

    state_tuple = graph.get_state(config)
    assert "human_review" in state_tuple.next

    state_values = state_tuple.values
    assert "revision_log" in state_values
    assert len(state_values["revision_log"]) == 1

    log = state_values["revision_log"][0]
    assert log["claim_id"] == "C08"
    assert log["action"] == "narrow"
    assert log["source"] == "grounding"
    assert log["revised_text"] == "E2E Narrowed"
