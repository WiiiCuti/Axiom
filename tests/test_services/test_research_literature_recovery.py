"""Failure classification and durable recovery without live search/provider calls."""

import importlib.util
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy import inspect, text

from src.db.session import get_engine, session_scope
from src.research_programs.adapters import LiteratureAdapter
from src.research_programs.literature_outcome import classify_failure
from src.research_programs.models import ResearchProgram
from tests.test_services.test_research_campaign import setup_campaign
from tests.test_services.test_research_programs import LiteratureFixture, drive


def snapshot(error="No papers found from OpenAlex.", **changes):
    return {
        "status": "error",
        "error": error,
        "warnings": [],
        "search_health": [
            {"attempt": 1, "successful_sources": ["openalex", "arxiv"], "failed_sources": [], "warnings": []}
        ],
    } | changes


@pytest.mark.parametrize(
    "status, expected",
    [
        (snapshot(), "unproductive"),
        (snapshot("Không có bài báo nào phù hợp để tổng hợp cho truy vấn này."), "unproductive"),
        (snapshot("503 UNAVAILABLE"), "retryable_failure"),
        (snapshot("Request timed out"), "retryable_failure"),
        (snapshot("401 Unauthorized"), "permanent_failure"),
        (snapshot("Embedding screening chưa được cấu hình"), "permanent_failure"),
        (snapshot("Unexpected programming failure"), "permanent_failure"),
        (snapshot(search_health=[]), "permanent_failure"),
        (snapshot(status="cancelled", error="429 Too many requests"), "permanent_failure"),
    ],
)
def test_failure_classification_requires_evidence(status, expected):
    assert classify_failure(status) == expected


def test_partial_source_outage_is_not_no_progress_and_old_outage_does_not_poison_recovery():
    status = snapshot(
        search_health=[
            {
                "attempt": 1,
                "successful_sources": ["openalex"],
                "failed_sources": ["semantic_scholar"],
                "warnings": ["HTTP 429"],
            }
        ]
    )
    assert classify_failure(status) == "retryable_failure"
    status["warnings"] = ["old HTTP 429 warning"]
    status["search_health"].append(
        {"attempt": 2, "successful_sources": ["openalex", "semantic_scholar"], "failed_sources": [], "warnings": []}
    )
    assert classify_failure(status) == "unproductive"


@pytest.mark.parametrize(
    "gaps, health, blocked, outcome",
    [
        (
            [],
            [{"failed_sources": ["semantic_scholar"], "warnings": ["HTTP 429"]}],
            "literature_search_incomplete",
            "retryable_failure",
        ),
        (
            [],
            [{"failed_sources": ["openalex"], "warnings": ["401 Unauthorized"]}],
            "literature_search_incomplete",
            "permanent_failure",
        ),
        (
            [{"verification_status": "counter_search_incomplete"}],
            [],
            "literature_countersearch_incomplete",
            "retryable_failure",
        ),
    ],
)
def test_completed_report_with_no_eligible_gap_does_not_hide_provider_failure(gaps, health, blocked, outcome):
    adapter = LiteratureAdapter.__new__(LiteratureAdapter)
    adapter.jobs = SimpleNamespace(
        get_status=lambda _: {"status": "completed", "search_health": health},
        get_result=lambda _: {"potential_gaps": gaps, "papers_count": 1},
    )
    result = adapter.result({}, {"review_job_id": "job_fixture"})
    # f0cd03d added category/reason/diagnostics to every blocked result; blocked/outcome are unchanged.
    assert {k: result[k] for k in ("blocked", "outcome")} == {"blocked": blocked, "outcome": outcome}
    assert result["category"] == "search_source_or_infrastructure"
    assert result["reason"] and result["diagnostics"] == {}


class FailedLiterature(LiteratureFixture):
    def __init__(self, url, version, outcome):
        super().__init__(url, version)
        self.outcome = outcome

    def result(self, program, cycle):
        if self.outcome == "no_gaps":
            return {"report_version_id": self.version, "report": {"potential_gaps": []}}
        return {"blocked": "literature_did_not_complete", "outcome": self.outcome, "job_status": "error"}


@pytest.mark.parametrize("outcome", ["unproductive", "no_gaps"])
async def test_five_unproductive_questions_really_stop_at_five(postgres_test_url, monkeypatch, outcome):
    repo, program, spec, _, _, worker, executor, _ = setup_campaign(
        postgres_test_url, monkeypatch, max_questions=10, max_stagnant_proposals=5
    )
    literature = FailedLiterature(postgres_test_url, spec.report_version_id, outcome)
    worker.service.literature = literature
    result = await drive(repo, program, worker, executor)
    assert result["status"] == "resource_blocked"
    assert result["state"]["blocked_reason"] == "research_stagnated"
    assert result["state"]["unproductive_literature_cycles"] == 5
    assert result["state"]["usage"]["questions"] == len(literature.submissions) == 5
    assert result["state"]["policy_events"][-1]["unproductive_literature_cycles"] == 5
    assert not executor.service.runner.calls


async def test_transient_retries_keep_question_have_backoff_and_are_bounded(postgres_test_url, monkeypatch):
    repo, program, spec, _, _, worker, executor, _ = setup_campaign(
        postgres_test_url, monkeypatch, max_literature_retries=2
    )
    literature = FailedLiterature(postgres_test_url, spec.report_version_id, "retryable_failure")
    worker.service.literature = literature
    for _ in range(3):
        await worker.run_once()
    saved = repo.get(program["project_id"], program["program_id"])
    assert saved["state"]["phase"] == "literature_dispatch"
    cycle = saved["state"]["cycles"][0]
    assert cycle["literature_retries"] == 1
    assert cycle["review_job_id"] != cycle["review_job_history"][0]
    with session_scope(repo.database_url) as session:
        assert session.get(ResearchProgram, program["program_id"]).next_tick > datetime.now(UTC) + timedelta(seconds=45)
    assert repo.claim() is None
    result = await drive(repo, program, worker, executor)
    assert result["state"]["blocked_reason"] == "literature_retries_exhausted"
    assert result["state"]["usage"]["questions"] == 1
    assert result["state"]["usage"]["advisor_calls"] == 1
    assert result["state"].get("unproductive_literature_cycles", 0) == 0
    assert len(literature.submissions) == 3
    assert len(result["state"]["cycles"][0]["review_job_history"]) == 2


async def test_permanent_failure_blocks_without_pivot_or_retry(postgres_test_url, monkeypatch):
    repo, program, spec, _, _, worker, executor, _ = setup_campaign(postgres_test_url, monkeypatch)
    worker.service.literature = FailedLiterature(postgres_test_url, spec.report_version_id, "permanent_failure")
    result = await drive(repo, program, worker, executor)
    assert result["status"] == "resource_blocked"
    assert result["state"]["usage"]["questions"] == 1
    assert result["state"].get("unproductive_literature_cycles", 0) == 0
    assert result["state"]["cycles"][0].get("literature_retries", 0) == 0


async def test_productive_literature_resets_only_literature_streak(postgres_test_url, monkeypatch):
    repo, program, _, _, _, worker, _, _ = setup_campaign(postgres_test_url, monkeypatch)
    with session_scope(repo.database_url) as session:
        row = session.get(ResearchProgram, program["program_id"])
        row.state_json = row.state_json | {"unproductive_literature_cycles": 4}
    await worker.run_once()  # a new question alone is not evidence of progress
    assert repo.get(program["project_id"], program["program_id"])["state"]["unproductive_literature_cycles"] == 4
    await worker.run_once()
    await worker.run_once()
    assert repo.get(program["project_id"], program["program_id"])["state"]["unproductive_literature_cycles"] == 0


async def test_search_node_preserves_partial_provider_failure_in_progress(monkeypatch):
    from src.agents.nodes import axiom
    from src.services.jobs import _progress_payload

    async def search(payload):
        assert payload["include_health"] is True
        return {
            "papers": [],
            "warnings": ["HTTP 429"],
            "health": {
                "successful_sources": ["openalex"],
                "failed_sources": ["semantic_scholar"],
                "warnings": ["HTTP 429"],
            },
        }

    monkeypatch.setattr(axiom, "search_academic_sources", SimpleNamespace(ainvoke=search))
    result = await axiom.search_academic_sources_node({"search_query": "sensor drift", "search_attempt": 0})
    progress = _progress_payload(result)
    assert progress["search_health"][0]["failed_sources"] == ["semantic_scholar"]
    assert progress["search_health"][0]["attempt"] == 1
    assert "HTTP 429" in progress["warnings"]


async def test_search_exception_cannot_reuse_old_success_as_evidence_of_absence(monkeypatch):
    from src.agents.nodes import axiom

    async def search(payload):
        raise RuntimeError("503 UNAVAILABLE")

    monkeypatch.setattr(axiom, "search_academic_sources", SimpleNamespace(ainvoke=search))
    result = await axiom.search_academic_sources_node(
        {"search_query": "sensor drift", "search_attempt": 1, "search_health": snapshot()["search_health"]}
    )
    # Even if a later node replaces the error with a no-papers message, the
    # newest search's failure must remain visible in persisted health.
    assert classify_failure(snapshot(search_health=result["search_health"])) == "retryable_failure"
    assert result["search_health"][-1]["attempt"] == 2


def test_schema_repair_handles_missing_and_already_present_column(postgres_test_url, monkeypatch):
    path = Path(__file__).resolve().parents[2] / "alembic/versions/82c95bd4fac1_repair_exposed_flags.py"
    spec = importlib.util.spec_from_file_location("repair_migration", path)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    # This fixture exclusively uses *_test. Transaction rollback restores schema
    # if an assertion fails, including the deliberate missing-column simulation.
    with get_engine(postgres_test_url).begin() as connection:
        operations = Operations(MigrationContext.configure(connection))
        monkeypatch.setattr(migration, "op", operations)
        connection.execute(text("ALTER TABLE research_program_datasets DROP COLUMN development_exposed"))
        migration.upgrade()
        migration.upgrade()
        migration.downgrade()
        column = next(
            c
            for c in inspect(connection).get_columns("research_program_datasets")
            if c["name"] == "development_exposed"
        )
        assert column["nullable"] is False
        assert "false" in str(column["default"]).lower()


class SequenceLiterature(LiteratureFixture):
    def __init__(self, url, version, sequence):
        super().__init__(url, version)
        self.sequence = list(sequence)
        self.calls = 0

    def result(self, program, cycle):
        if self.calls < len(self.sequence):
            res = self.sequence[self.calls]
        else:
            res = self.sequence[-1]
        self.calls += 1
        if isinstance(res, dict) and "report_version_id" in res:
            return res
        if res == "retryable_failure":
            return {"blocked": "literature_did_not_complete", "outcome": "retryable_failure", "job_status": "error"}
        return {
            "report_version_id": self.version,
            "report": {"potential_gaps": [{"gap_id": "gap_1", "verification_status": "not_refuted_by_counter_search"}]},
        }


async def test_continue_on_failure_skips_exhausted_retries_and_pivots_question(postgres_test_url, monkeypatch):
    repo, program, spec, _, _, worker, executor, _ = setup_campaign(
        postgres_test_url,
        monkeypatch,
        continue_on_failure=True,
        max_literature_retries=1,
        max_questions=3,
    )
    # Cycle 1: call 1 (fails), retry 1 (fails, exhausted -> skip!)
    # Cycle 2: call 3 (succeeds with not-refuted gap)
    literature = SequenceLiterature(
        postgres_test_url,
        spec.report_version_id,
        ["retryable_failure", "retryable_failure", "success"],
    )
    worker.service.literature = literature
    result = await drive(repo, program, worker, executor)
    assert result["status"] == "completed"
    cycles = result["state"]["cycles"]
    assert len(cycles) >= 2
    # Exhausted provider retries do not scientifically discredit the question.
    assert cycles[0]["literature_outcome"]["outcome"] == "infrastructure_skipped"
    assert "retries exhausted" in cycles[0]["literature_outcome"]["reason"].lower()
    # Campaign did not stall, it successfully progressed to Cycle 2 and completed
    assert result["state"]["usage"]["experiments"] >= 1
