"""Owner policy 2026-10-02 (extended): exploratory fallback only on assessed literature
whose coverage gate was unmet, with direct >= 1 OR supporting >= min_supporting_for_exploratory.
No network, no LLM."""

import copy

import pytest

from src.config import get_settings
from src.research_programs.literature_outcome import (
    EXPLORATORY_LABEL,
    EXPLORATORY_LABEL_DIRECT_PRESENT,
    screening_evidence,
)
from src.research_programs.schemas import ProgramRequest
from src.research_programs.service import ResearchProgramService
from src.workers.experiment_worker import ExperimentWorker
from src.workers.research_program_worker import ResearchProgramWorker
from tests.test_services.test_experiments import Generator, Runner
from tests.test_services.test_research_programs import (
    ASSESSED_ZERO_DIRECT,
    Advisor,
    BlockedLiterature,
    drive,
    due,
    setup_program,
)


def assessed(direct=0, supporting=2, required_supporting=2):
    diagnostics = copy.deepcopy(ASSESSED_ZERO_DIRECT)
    direct_ids = [f"paper_d{i}" for i in range(1, direct + 1)]
    supporting_ids = [f"paper_s{i}" for i in range(1, supporting + 1)]
    diagnostics.update(
        direct=direct,
        supporting=supporting,
        direct_paper_ids=direct_ids,
        supporting_paper_ids=supporting_ids,
        required_supporting=required_supporting,
        judge_decisions=[{"paper_id": p, "label": "direct", "reason": "Both arms"} for p in direct_ids]
        + [{"paper_id": p, "label": "supporting", "reason": "Related"} for p in supporting_ids],
    )
    return diagnostics


EXPLORE_MISSION = dict(
    completion_policy="budget",
    max_literature_retries=0,
    continue_on_failure=True,
    allow_exploratory=True,
)


async def tick(repo, service, program, n):
    for _ in range(n):
        due(repo, program["program_id"])
        lease = repo.claim()
        if lease:
            await service.tick(lease)
    return repo.get(program["project_id"], program["program_id"])


async def run_cycle(url, literature, ticks=4, **mission):
    repo, program, _spec, dataset_id, _experiments, _actor = setup_program(url, **{**EXPLORE_MISSION, **mission})
    advisor = Advisor(dataset_id, ["conclude"])
    service = ResearchProgramService(repo, advisor=advisor, literature=literature)
    result = await tick(repo, service, program, ticks)
    return result, advisor


def assert_not_explored(result):
    cycle = result["state"]["cycles"][0]
    outcome = cycle["literature_outcome"]
    assert outcome.get("fallback") != "exploratory"
    assert not outcome.get("is_exploratory")
    assert not any(
        e["spec"].get("source_kind") == "exploratory" for c in result["state"]["cycles"] for e in c["experiments"]
    )
    return outcome


def test_screening_evidence_requires_judge_decisions():
    assert screening_evidence(assessed())["assessed"] is True
    assert screening_evidence({})["assessed"] is False
    assert screening_evidence({"reason": "relevance_judge_unavailable", "judge_decisions": []})["assessed"] is False
    invalid = {**assessed(), "reason": "invalid_judge_output"}
    assert screening_evidence(invalid)["assessed"] is False


def test_screening_evidence_coverage_gate():
    assert screening_evidence(assessed(direct=0, supporting=5))["coverage_gate_met"] is False
    assert screening_evidence(assessed(direct=1, supporting=1))["coverage_gate_met"] is False
    assert screening_evidence(assessed(direct=1, supporting=2))["coverage_gate_met"] is True
    assert screening_evidence(assessed(direct=2, supporting=0))["coverage_gate_met"] is True
    assert screening_evidence(assessed(direct=1, supporting=0))["direct_paper_ids"] == ["paper_d1"]
    assert screening_evidence({})["coverage_gate_met"] is None


# (a)
async def test_zero_direct_two_supporting_explores_and_is_labelled(postgres_test_url):
    result, advisor = await run_cycle(
        postgres_test_url, BlockedLiterature("unproductive", "no_relevant_papers", assessed())
    )
    state = result["state"]
    assert state["phase"] == "experiment_dispatch"
    outcome = state["cycles"][0]["literature_outcome"]
    assert outcome["fallback"] == "exploratory"
    assert outcome["is_exploratory"] is True
    assert outcome["exploratory_label"] == EXPLORATORY_LABEL
    assert outcome["supporting_paper_ids"] == ["paper_s1", "paper_s2"]
    eligibility = outcome["exploratory_eligibility"]
    assert eligibility["eligible"] is True
    assert eligibility["reason"] == "zero_direct_with_sufficient_supporting"
    assert (eligibility["direct_count"], eligibility["supporting_count"], eligibility["min_supporting"]) == (0, 2, 2)
    event = next(e for e in state["policy_events"] if e["reason"].startswith("Exploratory eligibility"))
    assert event["effective"] == "plan_exploratory"
    assert event["supporting_count"] == 2 and event["direct_count"] == 0
    # Planning context
    plan_packet = advisor.packets[-1]["current_cycle_context"]
    assert plan_packet["is_exploratory"] is True
    assert plan_packet["exploratory_label"] == EXPLORATORY_LABEL
    assert plan_packet["supporting_paper_ids"] == ["paper_s1", "paper_s2"]
    # Experiment record
    trial = state["cycles"][0]["experiments"][0]
    assert trial["spec"]["source_kind"] == "exploratory"
    assert trial["is_exploratory"] is True
    assert trial["exploratory_label"] == EXPLORATORY_LABEL
    assert trial["supporting_paper_ids"] == ["paper_s1", "paper_s2"]


# (b)
async def test_zero_direct_one_supporting_does_not_explore(postgres_test_url):
    result, _ = await run_cycle(
        postgres_test_url, BlockedLiterature("unproductive", "no_relevant_papers", assessed(supporting=1))
    )
    outcome = assert_not_explored(result)
    assert outcome["exploratory_eligibility"]["reason"] == "insufficient_literature_evidence"
    assert outcome["outcome"] == "unproductive"
    assert any(e["effective"] == "no_exploration" for e in result["state"]["policy_events"])


# (c)
@pytest.mark.parametrize(
    "diagnostics",
    [
        None,  # 429 / retries exhausted before screening
        {"reason": "relevance_judge_unavailable", "judge_decisions": [], "received": 40},
        {"reason": "embedding_unavailable", "received": 40},
    ],
)
async def test_infrastructure_failure_without_assessment_does_not_explore(postgres_test_url, diagnostics):
    result, _ = await run_cycle(
        postgres_test_url, BlockedLiterature("retryable_failure", "literature_429", diagnostics)
    )
    outcome = assert_not_explored(result)
    assert outcome["exploratory_eligibility"]["reason"] == "literature_not_assessed"
    assert outcome["exploratory_eligibility"]["assessed"] is False
    assert outcome["outcome"] == "infrastructure_skipped"


async def test_infrastructure_failure_without_assessment_blocks_without_continue(postgres_test_url):
    result, _ = await run_cycle(
        postgres_test_url, BlockedLiterature("retryable_failure", "literature_429"), continue_on_failure=False
    )
    assert result["status"] == "resource_blocked"
    assert_not_explored(result)


# (d)
async def test_allow_exploratory_false_does_not_explore(postgres_test_url):
    result, _ = await run_cycle(
        postgres_test_url, BlockedLiterature("unproductive", "no_relevant_papers", assessed()), allow_exploratory=False
    )
    outcome = assert_not_explored(result)
    assert outcome["exploratory_eligibility"]["reason"] == "allow_exploratory_disabled"
    assert "allow_exploratory" not in result["mission"]


# (e)
async def test_custom_min_supporting_is_honoured(postgres_test_url):
    two, _ = await run_cycle(
        postgres_test_url,
        BlockedLiterature("unproductive", "no_relevant_papers", assessed(supporting=2)),
        min_supporting_for_exploratory=3,
    )
    assert two["mission"]["min_supporting_for_exploratory"] == 3
    outcome = assert_not_explored(two)
    assert outcome["exploratory_eligibility"]["reason"] == "insufficient_literature_evidence"
    assert outcome["exploratory_eligibility"]["min_supporting"] == 3


async def test_custom_min_supporting_three_explores_with_three(postgres_test_url):
    three, _ = await run_cycle(
        postgres_test_url,
        BlockedLiterature("unproductive", "no_relevant_papers", assessed(supporting=3)),
        min_supporting_for_exploratory=3,
    )
    outcome = three["state"]["cycles"][0]["literature_outcome"]
    assert outcome["fallback"] == "exploratory"
    assert outcome["supporting_paper_ids"] == ["paper_s1", "paper_s2", "paper_s3"]


def test_min_supporting_field_defaults_and_bounds(postgres_test_url):
    assert (
        ProgramRequest(
            objective="Investigate low cost numeric classification methods",
            scope="CPU numeric classification using registered datasets",
        ).min_supporting_for_exploratory
        == 2
    )
    with pytest.raises(ValueError):
        ProgramRequest(
            objective="Investigate low cost numeric classification methods",
            scope="CPU numeric classification using registered datasets",
            min_supporting_for_exploratory=0,
        )
    # Default is popped from mission_json so pre-existing missions replay to the same hash.
    _repo, program, *_ = setup_program(postgres_test_url)
    assert "min_supporting_for_exploratory" not in program["mission"]


# (f)
async def test_final_report_carries_exploratory_label(postgres_test_url, monkeypatch):
    repo, program, _spec, dataset_id, _experiments, _ = setup_program(
        postgres_test_url,
        **EXPLORE_MISSION,
        max_experiments=1,
        experiment_rounds=1,
        exploration_only=True,
    )
    monkeypatch.setattr(get_settings(), "research_programs_enabled", True)
    monkeypatch.setattr(get_settings(), "research_experiments_enabled", True)
    worker = ResearchProgramWorker(postgres_test_url)
    worker.service = ResearchProgramService(
        repo,
        advisor=Advisor(dataset_id, ["conclude"]),
        literature=BlockedLiterature("unproductive", "no_relevant_papers", assessed()),
    )
    executor = ExperimentWorker(postgres_test_url)
    executor.service.generator, executor.service.runner = Generator(["majority"]), Runner()
    result = await drive(repo, program, worker, executor)
    assert result["status"] == "completed"
    report = result["state"]["report"]
    assert report["is_exploratory"] is True
    assert report["conclusion"].startswith(EXPLORATORY_LABEL)
    assert "not benchmarked against prior direct evidence" in report["conclusion"]
    assert "paper_s1, paper_s2" in report["conclusion"]
    study = report["exploratory_study"]
    assert study["label"] == EXPLORATORY_LABEL
    assert study["supporting_paper_ids"] == ["paper_s1", "paper_s2"]
    assert study["cycles"] == [1]
    assert report["cycles"][0]["literature_outcome"]["exploratory_label"] == EXPLORATORY_LABEL


async def test_report_without_exploration_has_no_label(postgres_test_url):
    repo, program, *_ = setup_program(postgres_test_url, **EXPLORE_MISSION)
    service = ResearchProgramService(repo, advisor=Advisor("unused", []), literature=BlockedLiterature("unproductive"))
    due(repo, program["program_id"])
    service.finish(repo.claim(), "test_finish")
    report = repo.get(program["project_id"], program["program_id"])["state"]["report"]
    assert report["is_exploratory"] is False
    assert report["exploratory_study"] is None
    assert EXPLORATORY_LABEL not in report["conclusion"]


# (g) Replaces the previous-round test that asserted direct >= 1 does NOT explore
# (reason direct_evidence_present); that encoded the superseded rule.
async def test_one_direct_zero_supporting_explores_with_direct_label(postgres_test_url):
    result, advisor = await run_cycle(
        postgres_test_url, BlockedLiterature("unproductive", "no_relevant_papers", assessed(direct=1, supporting=0))
    )
    state = result["state"]
    assert state["phase"] == "experiment_dispatch"
    outcome = state["cycles"][0]["literature_outcome"]
    assert outcome["fallback"] == "exploratory"
    assert outcome["exploratory_label"] == EXPLORATORY_LABEL_DIRECT_PRESENT
    assert outcome["direct_paper_ids"] == ["paper_d1"]
    assert outcome["supporting_paper_ids"] == []
    eligibility = outcome["exploratory_eligibility"]
    assert eligibility["eligible"] is True
    assert eligibility["reason"] == "direct_present_gate_unmet"
    assert eligibility["coverage_gate_met"] is False
    plan_packet = advisor.packets[-1]["current_cycle_context"]
    assert plan_packet["exploratory_label"] == EXPLORATORY_LABEL_DIRECT_PRESENT
    assert plan_packet["direct_paper_ids"] == ["paper_d1"]
    trial = state["cycles"][0]["experiments"][0]
    assert trial["spec"]["source_kind"] == "exploratory"
    assert trial["exploratory_label"] == EXPLORATORY_LABEL_DIRECT_PRESENT
    assert trial["direct_paper_ids"] == ["paper_d1"]


async def test_one_direct_one_supporting_explores(postgres_test_url):
    result, _ = await run_cycle(
        postgres_test_url, BlockedLiterature("unproductive", "no_relevant_papers", assessed(direct=1, supporting=1))
    )
    outcome = result["state"]["cycles"][0]["literature_outcome"]
    assert outcome["fallback"] == "exploratory"
    assert outcome["exploratory_eligibility"]["reason"] == "direct_present_gate_unmet"
    assert outcome["exploratory_label"] == EXPLORATORY_LABEL_DIRECT_PRESENT
    assert outcome["direct_paper_ids"] == ["paper_d1"]
    assert outcome["supporting_paper_ids"] == ["paper_s1"]


async def test_direct_evidence_without_assessment_does_not_explore(postgres_test_url):
    diagnostics = {**assessed(direct=1, supporting=1), "reason": "invalid_judge_output"}
    result, _ = await run_cycle(postgres_test_url, BlockedLiterature("unproductive", "no_relevant_papers", diagnostics))
    outcome = assert_not_explored(result)
    assert outcome["exploratory_eligibility"]["reason"] == "literature_not_assessed"


async def test_direct_evidence_allow_exploratory_false_does_not_explore(postgres_test_url):
    result, _ = await run_cycle(
        postgres_test_url,
        BlockedLiterature("unproductive", "no_relevant_papers", assessed(direct=1, supporting=0)),
        allow_exploratory=False,
    )
    outcome = assert_not_explored(result)
    assert outcome["exploratory_eligibility"]["reason"] == "allow_exploratory_disabled"


async def test_coverage_gate_met_blocks_without_continue_on_failure(postgres_test_url):
    result, _ = await run_cycle(
        postgres_test_url,
        BlockedLiterature("unproductive", "no_relevant_papers", assessed(direct=1, supporting=3)),
        continue_on_failure=False,
    )
    # docs/research_projects/campaign.md: an unproductive search pivots the question and counts
    # toward research_stagnated; it is not an immediate block (restored in 10230d7).
    assert result["state"].get("blocked_reason") != "no_relevant_papers"
    assert result["state"]["unproductive_literature_cycles"] == 1
    outcome = assert_not_explored(result)
    assert outcome["exploratory_eligibility"]["reason"] == "coverage_gate_met"


async def test_final_report_carries_direct_present_label(postgres_test_url, monkeypatch):
    repo, program, _spec, dataset_id, _experiments, _ = setup_program(
        postgres_test_url,
        **EXPLORE_MISSION,
        max_experiments=1,
        experiment_rounds=1,
        exploration_only=True,
    )
    monkeypatch.setattr(get_settings(), "research_programs_enabled", True)
    monkeypatch.setattr(get_settings(), "research_experiments_enabled", True)
    worker = ResearchProgramWorker(postgres_test_url)
    worker.service = ResearchProgramService(
        repo,
        advisor=Advisor(dataset_id, ["conclude"]),
        literature=BlockedLiterature("unproductive", "no_relevant_papers", assessed(direct=1, supporting=0)),
    )
    executor = ExperimentWorker(postgres_test_url)
    executor.service.generator, executor.service.runner = Generator(["majority"]), Runner()
    result = await drive(repo, program, worker, executor)
    assert result["status"] == "completed"
    report = result["state"]["report"]
    assert report["conclusion"].startswith(EXPLORATORY_LABEL_DIRECT_PRESENT)
    assert "Direct papers: paper_d1." in report["conclusion"]
    study = report["exploratory_study"]
    assert study["label"] == EXPLORATORY_LABEL_DIRECT_PRESENT
    assert study["direct_paper_ids"] == ["paper_d1"]


class NoEligibleGapLiterature:
    """Completed review whose gaps were all refuted."""

    def __init__(self, diagnostics):
        self.diagnostics = diagnostics

    def submit(self, program, cycle):
        pass

    def result(self, program, cycle):
        return {
            "report_version_id": "report_fixture",
            "report": {"potential_gaps": [{"gap_id": "gap_1", "verification_status": "counter_evidence_candidate"}]},
            "diagnostics": self.diagnostics,
        }


async def test_completed_review_gate_met_without_eligible_gap_does_not_explore(postgres_test_url):
    result, _ = await run_cycle(postgres_test_url, NoEligibleGapLiterature(assessed(direct=2, supporting=1)))
    outcome = assert_not_explored(result)
    assert outcome["blocked"] == "no_eligible_gap"
    assert outcome["exploratory_eligibility"]["reason"] == "coverage_gate_met"
    assert outcome["outcome"] == "unproductive"


async def test_completed_review_gate_unmet_with_direct_explores(postgres_test_url):
    result, _ = await run_cycle(postgres_test_url, NoEligibleGapLiterature(assessed(direct=1, supporting=0)))
    outcome = result["state"]["cycles"][0]["literature_outcome"]
    assert outcome["blocked"] == "no_eligible_gap"
    assert outcome["fallback"] == "exploratory"
    assert outcome["exploratory_eligibility"]["reason"] == "direct_present_gate_unmet"
    assert outcome["exploratory_label"] == EXPLORATORY_LABEL_DIRECT_PRESENT
    assert outcome["direct_paper_ids"] == ["paper_d1"]


async def test_completed_review_insufficient_evidence_does_not_explore(postgres_test_url):
    result, _ = await run_cycle(postgres_test_url, NoEligibleGapLiterature(assessed(direct=0, supporting=1)))
    outcome = assert_not_explored(result)
    assert outcome["exploratory_eligibility"]["reason"] == "insufficient_literature_evidence"
