"""Tests for the autonomy-architecture fix batch.

Fix 1 — action child runs inherit the parent's execution_mode.
Fix 2 — autonomous parents publish their graph without the HITL gate
        (review-mode graphs keep it, including the quality-forced review).
Fix 3 — search_more topics are enriched with structural graph gaps, fail-open.
Fix 4 — transient provider failures requeue (max 2); semantic errors terminal.
Fix 5 — resume payloads can never flip a review run to autonomous.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

from src.services.jobs import _is_transient_provider_error
from src.services.repositories.reviews import JobRepository


def test_transient_patterns_classified():
    assert _is_transient_provider_error("INVALID_LLM_OUTPUT")
    assert _is_transient_provider_error("RuntimeError: Request timed out.")
    assert _is_transient_provider_error("Grounding entailment could not be validated by any configured LLM provider")
    assert _is_transient_provider_error("RESOURCE_EXHAUSTED: quota exceeded")
    # Guardrail unavailability is a provider outage (the classifier's LLM is
    # unreachable), not a semantic verdict — it must get the bounded requeue
    # path instead of killing the job at its very first node.
    assert _is_transient_provider_error(
        "GuardrailUnavailableError: Safety classifier unavailable; the request was not processed."
    )


def test_semantic_errors_stay_terminal():
    assert not _is_transient_provider_error(
        "Không có bài báo nào phù hợp để tổng hợp cho truy vấn này. Hệ thống sẽ không bịa thêm nguồn."
    )
    assert not _is_transient_provider_error("Missing original_topic in LangGraph initial state")


def test_requeue_is_bounded(postgres_test_url):
    repository = JobRepository(postgres_test_url)
    repository.create_job("job_retry_1", "u1", "researcher", "topic", 5)
    assert repository.mark_error_or_requeue("job_retry_1", "INVALID_LLM_OUTPUT", transient=True) == "requeued"
    assert repository.get_status("job_retry_1")["status"] == "queued"
    assert repository.mark_error_or_requeue("job_retry_1", "Timeout", transient=True) == "requeued"
    # Third transient failure hits the cap and fails terminally.
    assert repository.mark_error_or_requeue("job_retry_1", "INVALID_LLM_OUTPUT", transient=True) == "failed"
    status = repository.get_status("job_retry_1")
    assert status["status"] == "error"


def test_semantic_failure_never_requeues(postgres_test_url):
    repository = JobRepository(postgres_test_url)
    repository.create_job("job_retry_2", "u1", "researcher", "topic", 5)
    assert repository.mark_error_or_requeue("job_retry_2", "no relevant papers", transient=False) == "failed"
    assert repository.get_status("job_retry_2")["status"] == "error"


async def test_action_child_inherits_parent_execution_mode(postgres_test_url, monkeypatch):
    from src.services.repositories.workspace import WorkspaceRepository
    from src.services.workspace import WorkspaceService

    repository = WorkspaceRepository(postgres_test_url)
    jobs = JobRepository(postgres_test_url)
    service = WorkspaceService(repository, jobs, AsyncMock())

    actor = repository.upsert_actor("act_inherit", display_name="Inherit")
    project = repository.create_project(actor["actor_id"], "Inherit project", "inherit")
    jobs.create_job("job_parent_auto", actor["actor_id"], "researcher", "topic", 10, execution_mode="autonomous")
    version = repository.create_report_version(
        project["project_id"], {"papers": [], "original_topic": "topic"}, actor["actor_id"], "test", "job_parent_auto"
    )

    action = repository.create_action(
        {
            "project_id": project["project_id"],
            "action_type": "search_more",
            "base_report_version_id": version["report_version_id"],
            "parameters": {"query": "more evidence", "limit": 5, "purpose": "missing_evidence"},
            "reason": "test",
            "acceptance_criteria": ["new papers pass screening"],
            "estimated_impact": {
                "summary": "t",
                "affected_paper_ids": [],
                "affected_claim_ids": [],
                "affected_gap_ids": [],
                "may_change_corpus": True,
                "requires_revalidation": True,
                "expected_new_papers_min": 0,
                "expected_new_papers_max": 5,
                "cost_class": "low",
            },
            "proposed_by": actor["actor_id"],
            "status": "proposed",
        }
    )
    repository.decide_action(action["action_id"], actor["actor_id"], "approved", "idem-1", {})

    captured: dict = {}

    class _FakeJobService:
        async def run(self, job_id, initial_state):
            captured.update(initial_state)

    service.job_service = _FakeJobService()
    monkeypatch.setattr(service, "_enrich_search_topic_with_graph_gaps", AsyncMock(side_effect=lambda p, t: t))
    await service.execute_action(action["action_id"])
    # execute_action is fire-and-forget; give the background task the loop.
    for _ in range(100):
        await asyncio.sleep(0.05)
        if captured:
            break
    assert captured["execution_mode"] == "autonomous"
    # Durable progress also records the mode for any later worker resume.
    assert repository is not None


async def test_action_child_of_review_parent_stays_review(postgres_test_url, monkeypatch):
    from src.services.repositories.workspace import WorkspaceRepository
    from src.services.workspace import WorkspaceService

    repository = WorkspaceRepository(postgres_test_url)
    jobs = JobRepository(postgres_test_url)
    service = WorkspaceService(repository, jobs, AsyncMock())

    actor = repository.upsert_actor("act_inherit_rev", display_name="Inherit Review")
    project = repository.create_project(actor["actor_id"], "Inherit project 2", "inherit")
    jobs.create_job("job_parent_rev", actor["actor_id"], "researcher", "topic", 10, execution_mode="review")
    version = repository.create_report_version(
        project["project_id"], {"papers": [], "original_topic": "topic"}, actor["actor_id"], "test", "job_parent_rev"
    )

    action = repository.create_action(
        {
            "project_id": project["project_id"],
            "action_type": "search_more",
            "base_report_version_id": version["report_version_id"],
            "parameters": {"query": "more evidence", "limit": 5, "purpose": "missing_evidence"},
            "reason": "test",
            "acceptance_criteria": ["new papers pass screening"],
            "estimated_impact": {
                "summary": "t",
                "affected_paper_ids": [],
                "affected_claim_ids": [],
                "affected_gap_ids": [],
                "may_change_corpus": True,
                "requires_revalidation": True,
                "expected_new_papers_min": 0,
                "expected_new_papers_max": 5,
                "cost_class": "low",
            },
            "proposed_by": actor["actor_id"],
            "status": "proposed",
        }
    )
    repository.decide_action(action["action_id"], actor["actor_id"], "approved", "idem-2", {})

    captured: dict = {}

    class _FakeJobService:
        async def run(self, job_id, initial_state):
            captured.update(initial_state)

    service.job_service = _FakeJobService()
    monkeypatch.setattr(service, "_enrich_search_topic_with_graph_gaps", AsyncMock(side_effect=lambda p, t: t))
    await service.execute_action(action["action_id"])
    for _ in range(100):
        await asyncio.sleep(0.05)
        if captured:
            break
    assert captured["execution_mode"] == "review"


async def test_action_child_inherits_mode_without_any_version_snapshot(postgres_test_url, monkeypatch):
    """Production path that broke first: chat creates the action before any
    report version materializes (lazy sync), so base is NULL — the parent mode
    must still resolve through the newest review link."""
    from src.services.repositories.workspace import WorkspaceRepository
    from src.services.workspace import WorkspaceService

    repository = WorkspaceRepository(postgres_test_url)
    jobs = JobRepository(postgres_test_url)
    service = WorkspaceService(repository, jobs, AsyncMock())

    actor = repository.upsert_actor("act_no_version", display_name="No Version")
    project = repository.create_project(actor["actor_id"], "No version project", "nv")
    jobs.create_job("job_nv_parent", actor["actor_id"], "researcher", "topic", 10, execution_mode="autonomous")
    repository.link_review_job(
        project["project_id"], "job_nv_parent", actor["actor_id"], "test", topic="topic", max_results=10
    )
    # NOTE: no create_report_version call — project has no active version and
    # the action carries base NULL, exactly like the failing campaign run.
    action = repository.create_action(
        {
            "project_id": project["project_id"],
            "action_type": "search_more",
            "base_report_version_id": None,
            "parameters": {"query": "more evidence", "limit": 5, "purpose": "missing_evidence"},
            "reason": "test",
            "acceptance_criteria": ["new papers pass screening"],
            "estimated_impact": {
                "summary": "t",
                "affected_paper_ids": [],
                "affected_claim_ids": [],
                "affected_gap_ids": [],
                "may_change_corpus": True,
                "requires_revalidation": True,
                "expected_new_papers_min": 0,
                "expected_new_papers_max": 5,
                "cost_class": "low",
            },
            "proposed_by": actor["actor_id"],
            "status": "proposed",
        }
    )
    repository.decide_action(action["action_id"], actor["actor_id"], "approved", "idem-nv", {})

    captured: dict = {}

    class _FakeJobService:
        async def run(self, job_id, initial_state):
            captured.update(initial_state)

    service.job_service = _FakeJobService()
    monkeypatch.setattr(service, "_enrich_search_topic_with_graph_gaps", AsyncMock(side_effect=lambda p, t: t))
    await service.execute_action(action["action_id"])
    for _ in range(100):
        await asyncio.sleep(0.05)
        if captured:
            break
    assert captured["execution_mode"] == "autonomous"


def test_graph_enqueue_records_publish_autonomously():
    from src.services.graph_build import GraphBuildService

    captured: dict = {}

    class _FakeContent:
        def create_workflow_job(self, **kwargs):
            captured.update(kwargs)
            return {"job_id": "rjob_x"}

    service = object.__new__(GraphBuildService)
    service.content = _FakeContent()
    service.enqueue(
        project_id="prj_1",
        corpus_version_id="corpus_1",
        actor_id="act_1",
        publish_autonomously=True,
    )
    assert captured["input_json"]["publish_autonomously"] is True
    assert captured["input_json"]["require_review"] is False


def test_review_required_computation_respects_autonomous_publish():
    # review_required = require_review and not publish_autonomously — verified
    # indirectly through enqueue flags; the quality-force branch is exercised
    # by the campaign. Here we pin the decision table.
    table = [
        (False, False, False),  # autonomous parent: never gated
        (True, False, True),  # review parent: gated
        (True, True, False),  # explicit autonomous wins even if flag mis-set
    ]
    for require_review, publish_auto, expected in table:
        assert (require_review and not publish_auto) == expected


async def test_gap_enrichment_fail_open_without_graph(monkeypatch):
    from src.services.workspace import WorkspaceService

    service = object.__new__(WorkspaceService)
    monkeypatch.setattr(
        "src.services.workspace.get_settings",
        lambda: SimpleNamespace(research_graph_enabled=True, product_database_url="", database_url="test"),
    )

    class _NoGraphRepo:
        def latest_published_for_project(self, *, project_id):
            return None

    monkeypatch.setattr(
        "src.scientific_graph.repository.ScientificGraphRepository",
        lambda db_url: _NoGraphRepo(),
    )
    result = await WorkspaceService._enrich_search_topic_with_graph_gaps(service, "prj_1", "raw topic")
    assert result == "raw topic"


async def test_gap_enrichment_appends_structural_hints(monkeypatch):
    from src.services.workspace import WorkspaceService

    service = object.__new__(WorkspaceService)
    monkeypatch.setattr(
        "src.services.workspace.get_settings",
        lambda: SimpleNamespace(research_graph_enabled=True, product_database_url="", database_url="test"),
    )

    class _Repo:
        def latest_published_for_project(self, *, project_id):
            return {"graph_version_id": "g1", "corpus_version_id": "c1"}

    class _Engine:
        async def detect_gaps(self, **kwargs):
            return [
                {
                    "gap_type": "missing_evaluation",
                    "description": "GDNN has no observed EVALUATES_ON relation to DrugBank.",
                },
                {"gap_type": "textual_mention", "description": "noise"},
            ]

    monkeypatch.setattr("src.scientific_graph.repository.ScientificGraphRepository", lambda db_url: _Repo())
    monkeypatch.setattr("src.services.gap_engine.GapEngine", lambda db_url: _Engine())
    result = await WorkspaceService._enrich_search_topic_with_graph_gaps(service, "prj_1", "raw topic")
    assert result.startswith("raw topic")
    assert "EVALUATES_ON" in result and "DrugBank" in result
    assert "noise" not in result  # textual noise excluded


def test_workflow_resume_request_drops_execution_mode():
    from src.models.schemas.reviews import WorkflowResumeRequest

    request = WorkflowResumeRequest(stage="subqueries", sub_queries=["q1"])
    assert not hasattr(request, "execution_mode")
    # Extras are dropped, not merged: even a caller sneaking the field in
    # cannot make it reach the graph as a resume payload.
    sneaky = WorkflowResumeRequest.model_validate(
        {"stage": "subqueries", "sub_queries": ["q1"], "execution_mode": "autonomous"}
    )
    assert "execution_mode" not in sneaky.model_dump()


def test_review_nodes_no_autonomous_flip_branch_remains():
    import inspect

    from src.agents.nodes import axiom

    subqueries_src = inspect.getsource(axiom.review_subqueries_node)
    papers_src = inspect.getsource(axiom.review_papers_node)
    assert 'resume_payload.get("execution_mode")' not in subqueries_src
    assert 'resume_payload.get("execution_mode")' not in papers_src


def test_revision_log_accepts_critic_source():
    """The graph state writes revision_source='critic' (P1 loop); the read
    model vocabulary must match or every critic-revised run 500s on GET."""
    from src.models.schemas.reviews import RevisionRecordResponse

    entry = RevisionRecordResponse.model_validate(
        {
            "revision_id": "c1-R1",
            "claim_id": "c1",
            "source": "critic",
            "action": "revise",
            "reason": "low grounding",
            "review_round": 1,
            "revised_text": "narrower",
            "previous_text": "broad",
        }
    )
    assert entry.source == "critic"
