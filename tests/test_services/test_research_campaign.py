"""Regression contracts for early completion; fixtures are not discovered gaps."""

from datetime import UTC, datetime, timedelta

import pytest

from src.config import get_settings
from src.db.session import session_scope
from src.research_programs.campaign import confirmation_candidate
from src.research_programs.models import ResearchProgram
from src.research_programs.repository import ProgramLeaseError
from src.research_programs.schemas import ResearchPlan
from src.research_programs.service import ResearchProgramService
from src.workers.experiment_worker import ExperimentWorker
from src.workers.research_program_worker import ResearchProgramWorker
from tests.test_services.test_experiments import GOOD_CODE, Generator, Runner
from tests.test_services.test_research_programs import Advisor, LiteratureFixture, drive, due, setup_program


def setup_campaign(url, monkeypatch, **mission):
    repo, program, spec, dataset_id, experiments, actor = setup_program(
        url, completion_policy="budget", experiment_rounds=1, **mission
    )
    monkeypatch.setattr(get_settings(), "research_programs_enabled", True)
    monkeypatch.setattr(get_settings(), "research_experiments_enabled", True)
    literature = LiteratureFixture(url, spec.report_version_id)
    worker = ResearchProgramWorker(url)
    worker.service = ResearchProgramService(repo, advisor=Advisor(dataset_id, ["confirm"] * 20), literature=literature)
    executor = ExperimentWorker(url)
    executor.service.generator, executor.service.runner = Generator([GOOD_CODE, "majority"]), Runner()
    return repo, program, spec, dataset_id, experiments, worker, executor, literature


@pytest.mark.parametrize("suggestion", ["confirm", "conclude"])
async def test_early_terminal_advice_continues_and_finally_confirms_best_prior_cycle(
    postgres_test_url, monkeypatch, suggestion
):
    repo, program, spec, dataset_id, experiments, worker, executor, literature = setup_campaign(
        postgres_test_url, monkeypatch, max_experiments=3, experiments_per_question=2
    )
    worker.service.advisor = Advisor(dataset_id, [suggestion] * 10)
    result = await drive(repo, program, worker, executor)
    state = result["state"]
    assert result["status"] == "completed", state.get("errors")
    assert state["usage"]["experiments"] == 3
    assert state["usage"]["confirmations"] == 1
    assert state["exploration_stop_reason"] == "experiments_budget_exhausted"
    assert len(literature.submissions) == len(state["cycles"]) == 2
    assert any(e["proposed"] == suggestion for e in state["policy_events"])
    first = state["cycles"][0]["experiments"][0]
    assert state["confirmation_trial_job_id"] == first["job_id"]
    confirmation = experiments.get(project_id=program["project_id"], job_id=state["confirmation_job_id"])
    assert confirmation["spec"]["confirmation_of"] == first["job_id"]
    assert state["confirmation"]["final_test"]["target_met"] is False  # baseline is perfect on this fixture
    assert len(executor.service.generator.histories) == 3  # none in confirmation
    calls = executor.service.runner.calls
    assert len(calls) == 12
    assert all(call["eval_x"] == [r.features for r in spec.dataset.validation] for call in calls[:9])
    assert all(call["eval_x"] == [r.features for r in spec.dataset.test] for call in calls[9:])
    for cycle in state["cycles"]:
        for trial in cycle["experiments"]:
            assert "dataset" not in trial["spec"]
            assert all("code" not in r and "executions" not in r for r in trial["result"]["rounds"])
    assert '"final_test"' not in str(worker.service.advisor.packets)


@pytest.mark.parametrize("suggestion", ["conclude", "wait_resource"])
async def test_plan_conclusion_researches_again_but_real_resource_block_stays_blocked(
    postgres_test_url, monkeypatch, suggestion
):
    repo, program, _, dataset_id, _, worker, executor, literature = setup_campaign(
        postgres_test_url, monkeypatch, max_questions=2
    )

    class Planner(Advisor):
        async def plan(self, packet):
            return ResearchPlan(
                action=suggestion,
                reason="Fixture evidence requires a different research direction",
                evidence_ids=packet["available_evidence_ids"][:1],
            )

    worker.service.advisor = Planner(dataset_id, [])
    result = await drive(repo, program, worker, executor)
    if suggestion == "conclude":
        assert result["status"] == "completed"
        assert len(literature.submissions) == 2
        assert result["state"]["stop_reason"] == "questions_budget_exhausted"
    else:
        assert result["status"] == "resource_blocked"
        assert len(literature.submissions) == 1
    assert result["state"]["usage"]["experiments"] == 0
    assert not executor.service.runner.calls


async def test_repeated_question_is_retried_then_blocked_without_consuming_holdout(postgres_test_url, monkeypatch):
    repo, program, _, dataset_id, _, worker, executor, _ = setup_campaign(
        postgres_test_url, monkeypatch, experiments_per_question=1, max_stagnant_proposals=2
    )

    class Repeater(Advisor):
        async def question(self, packet):
            self.questions = 0
            return await super().question(packet)

    worker.service.advisor = Repeater(dataset_id, ["confirm"] * 10)
    result = await drive(repo, program, worker, executor)
    assert result["status"] == "resource_blocked"
    assert result["state"]["blocked_reason"] == "research_stagnated"
    assert result["state"]["stagnant_proposals"] == 2
    assert result["state"]["usage"]["questions"] == 1
    assert repo.catalog(program["project_id"])[0]["holdout_available"] is True


async def test_advisor_budget_closes_after_inflight_exploration_finishes(postgres_test_url, monkeypatch):
    repo, program, _, _, _, worker, executor, _ = setup_campaign(postgres_test_url, monkeypatch, max_advisor_calls=4)
    result = await drive(repo, program, worker, executor)
    assert result["status"] == "completed", result["state"]["errors"]
    assert result["state"]["usage"]["advisor_calls"] == 4
    assert result["state"]["usage"]["experiments"] == 2
    assert result["state"]["exploration_stop_reason"] == "advisor_calls_budget_exhausted"
    assert result["state"]["confirmation"]["quality_status"] == "valid_result"


async def test_compact_dispatch_rehydrates_dataset_and_replays_after_parent_crash(postgres_test_url, monkeypatch):
    repo, program, _, _, experiments, worker, _, _ = setup_campaign(postgres_test_url, monkeypatch)
    for _ in range(4):
        await worker.run_once()
    saved = repo.get(program["project_id"], program["program_id"])
    assert saved["state"]["phase"] == "experiment_dispatch"
    assert "dataset" not in saved["state"]["cycles"][-1]["experiments"][-1]["spec"]
    save = repo.save

    def crash(record, **kwargs):
        if record["state"]["phase"] == "experiment_wait":
            raise ProgramLeaseError("Injected process interruption after child enqueue")
        return save(record, **kwargs)

    monkeypatch.setattr(repo, "save", crash)
    await worker.run_once()
    assert experiments.metrics(program["project_id"])["total_runs"] == 1
    with session_scope(repo.database_url) as session:
        session.get(ResearchProgram, program["program_id"]).lease_until = datetime.now(UTC) - timedelta(seconds=1)
    restarted = ResearchProgramWorker(postgres_test_url)
    await restarted.run_once()
    assert experiments.metrics(program["project_id"])["total_runs"] == 1
    assert repo.get(program["project_id"], program["program_id"])["state"]["phase"] == "experiment_wait"


async def test_deadline_still_stops_campaign_without_new_dispatch(postgres_test_url, monkeypatch):
    repo, program, _, _, _, worker, executor, _ = setup_campaign(postgres_test_url, monkeypatch)
    with session_scope(repo.database_url) as session:
        session.get(ResearchProgram, program["program_id"]).deadline = datetime.now(UTC) - timedelta(seconds=1)
    due(repo, program["program_id"])
    await worker.run_once()
    result = repo.get(program["project_id"], program["program_id"])
    assert result["state"]["stop_reason"] == "deadline_reached"
    assert result["state"]["usage"]["advisor_calls"] == 0
    assert not executor.service.runner.calls


def test_final_selection_never_compares_accuracy_across_datasets():
    def trial(job_id, dataset_id, score):
        return {
            "job_id": job_id,
            "dataset_id": dataset_id,
            "spec": {"metric": "accuracy", "baseline": "nearest_centroid", "seeds": [1, 2, 3], "timeout_seconds": 30},
            "result": {
                "quality_status": "valid_exploration",
                "best_round": 1,
                "rounds": [{"round": 1, "status": "valid", "metrics": {"mean": score}}],
            },
        }

    a, b = trial("a", "dataset_a", 0.99), trial("b", "dataset_b", 0.5)
    program = {"state": {"cycles": [{"experiments": [a, b]}], "nominated_job_id": "b"}}
    assert confirmation_candidate(program) == b
