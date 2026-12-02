"""Campaign conclusions: honoured only when no confirmation can follow and valid evidence exists."""

import pytest

from src.config import get_settings
from src.research_programs.service import ResearchProgramService
from src.workers.experiment_worker import ExperimentWorker
from src.workers.research_program_worker import ResearchProgramWorker
from tests.test_services.test_experiments import Generator, Runner
from tests.test_services.test_research_programs import Advisor, LiteratureFixture, drive, setup_program


class FakeRepo:
    def __init__(self, holdout_available):
        self.holdout_available = holdout_available
        self.saved = []

    def catalog(self, project_id):
        return [{"dataset_id": "ds1", "holdout_available": self.holdout_available}]

    def save(self, program, status="running", release=False, delay=0):
        self.saved.append(status)

    def stop_children(self, program):
        pass


def make_program(*, exploration_only, quality="valid_exploration", exploratory=False):
    trials = []
    if quality:
        trials.append(
            {
                "job_id": "j1",
                "dataset_id": "ds1",
                "spec": {"source_kind": "exploratory" if exploratory else "gap"},
                "result": {"quality_status": quality},
            }
        )
    return {
        "program_id": "p1",
        "project_id": "pr1",
        "mission": {
            "objective": "obj",
            "completion_policy": "budget",
            "exploration_only": exploration_only,
            "baseline_dataset_id": "ds1",
        },
        "state": {
            "phase": "scope",
            "cycles": [{"number": 1, "experiments": trials, "literature_outcome": {}}],
            "decisions": [],
            "usage": {},
        },
    }


def service(holdout_available=True):
    return ResearchProgramService(
        FakeRepo(holdout_available), literature=object(), advisor=object(), experiments=object()
    )


@pytest.mark.parametrize(
    "exploration_only,holdout,quality,expected",
    [
        (True, True, "valid_exploration", True),
        (False, False, "valid_exploration", True),  # development-only dataset
        (False, True, "valid_exploration", False),  # confirmation still possible
        (True, True, "invalid", False),
        (True, True, None, False),
    ],
)
def test_conclusion_allowed_condition(exploration_only, holdout, quality, expected):
    svc = service(holdout)
    assert svc.conclusion_allowed(make_program(exploration_only=exploration_only, quality=quality)) is expected


def test_stagnation_finishes_when_condition_met():
    svc = service()
    program = make_program(exploration_only=True)
    svc.block(program, "research_stagnated")
    assert svc.repository.saved[-1] == "completed"
    assert program["state"]["report"]["terminal_status"] == "completed"
    assert program["state"]["stop_reason"] == "research_stagnated_with_evidence"
    assert "blocked_reason" not in program["state"]


def test_block_writes_partial_report_without_conclusion():
    svc = service()
    program = make_program(exploration_only=False, exploratory=True)
    svc.block(program, "research_stagnated")
    assert svc.repository.saved[-1] == "resource_blocked"
    report = program["state"]["report"]
    assert report["terminal_status"] == "blocked"
    assert report["blocked_reason"] == "research_stagnated"
    assert "no conclusion" in report["conclusion"]
    assert report["research_outcome"]["experiments_valid"] == 1
    assert report["is_exploratory"] is True and report["exploratory_study"]["label"]


def test_finish_report_carries_exploratory_label():
    svc = service()
    program = make_program(exploration_only=True, exploratory=True)
    svc.finish(program, "advisor_conclusion")
    report = program["state"]["report"]
    assert report["terminal_status"] == "completed"
    assert report["is_exploratory"] is True
    assert report["conclusion"].startswith(report["exploratory_study"]["label"])


def _campaign(url, monkeypatch, decisions, **mission):
    repo, program, spec, dataset_id, _, _ = setup_program(
        url, completion_policy="budget", experiment_rounds=1, **mission
    )
    monkeypatch.setattr(get_settings(), "research_programs_enabled", True)
    monkeypatch.setattr(get_settings(), "research_experiments_enabled", True)
    worker = ResearchProgramWorker(url)
    worker.service = ResearchProgramService(
        repo, advisor=Advisor(dataset_id, decisions), literature=LiteratureFixture(url, spec.report_version_id)
    )
    executor = ExperimentWorker(url)
    return repo, program, worker, executor


async def test_decide_conclude_honoured_under_exploration_only(postgres_test_url, monkeypatch):
    repo, program, worker, executor = _campaign(
        postgres_test_url,
        monkeypatch,
        ["conclude"] * 10,
        max_experiments=3,
        exploration_only=True,
        # Rigor floor disabled: this test isolates the exploration_only conclusion policy.
        rigor_min_method_families=0,
        rigor_min_seeds=0,
        rigor_min_ablation_trials=0,
    )
    executor.service.generator, executor.service.runner = Generator(["majority"] * 5), Runner()
    result = await drive(repo, program, worker, executor)
    state = result["state"]
    assert result["status"] == "completed"
    assert state["stop_reason"] == "advisor_conclusion"
    assert state["usage"]["experiments"] == 1
    assert state["report"]["terminal_status"] == "completed"
    assert not state.get("confirmation")
    assert repo.catalog(program["project_id"])[0]["holdout_available"] is True


async def test_decide_conclude_refused_by_default_rigor_floor_until_budget(postgres_test_url, monkeypatch):
    repo, program, worker, executor = _campaign(
        postgres_test_url, monkeypatch, ["conclude"] * 10, max_experiments=3, exploration_only=True
    )
    executor.service.generator, executor.service.runner = Generator(["majority"] * 5), Runner()
    result = await drive(repo, program, worker, executor)
    state = result["state"]
    assert result["status"] == "completed"
    assert state["stop_reason"] == "experiments_budget_exhausted"
    assert any(e["effective"] == "plan_missing_rigor_trial" for e in state["policy_events"])
    assert state["report"]["rigor_unmet"] and "manuscript" in state["report"]


async def test_decide_conclude_pivots_when_not_exploration_only(postgres_test_url, monkeypatch):
    repo, program, worker, executor = _campaign(
        postgres_test_url, monkeypatch, ["conclude"] * 10, max_experiments=2, experiments_per_question=2
    )
    executor.service.generator, executor.service.runner = Generator(["majority"] * 5), Runner()
    result = await drive(repo, program, worker, executor)
    state = result["state"]
    assert state["usage"]["experiments"] == 2
    assert state["exploration_stop_reason"] == "experiments_budget_exhausted"
    assert any(e["proposed"] == "conclude" and e["effective"] == "pivot_hypothesis" for e in state["policy_events"])


async def test_plan_conclude_honoured_after_valid_trial_under_exploration_only(postgres_test_url, monkeypatch):
    from src.research_programs.schemas import ResearchPlan

    class Planner(Advisor):
        async def plan(self, packet):
            if self.plans >= 1:
                return ResearchPlan(
                    action="conclude",
                    reason="Exploration evidence is sufficient for this mission",
                    evidence_ids=packet["available_evidence_ids"][:1],
                )
            return await super().plan(packet)

    repo, program, worker, executor = _campaign(
        postgres_test_url, monkeypatch, [], max_experiments=3, exploration_only=True
    )
    worker.service.advisor = Planner(worker.service.advisor.dataset_id, ["pivot_hypothesis"] * 5)
    executor.service.generator, executor.service.runner = Generator(["majority"] * 5), Runner()
    result = await drive(repo, program, worker, executor)
    assert result["status"] == "completed", result["state"].get("errors")
    assert result["state"]["stop_reason"] == "advisor_conclusion"
    assert result["state"]["usage"]["experiments"] == 1
