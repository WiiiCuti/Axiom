"""Durable orchestration tests. Advisors/literature are fixtures, not scientific evidence."""

import copy
import json
from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from src.config import get_settings
from src.db.session import session_scope
from src.experiments.evaluation import baseline_predictions
from src.experiments.repository import LeaseLostError
from src.experiments.schemas import Dataset, ExperimentRequest
from src.research_programs.adapters import LiteratureAdapter
from src.research_programs.models import ResearchProgram
from src.research_programs.repository import ProgramLeaseError, ProgramRepository
from src.research_programs.schemas import ProgramRequest, QuestionProposal, ResearchDecision, ResearchPlan
from src.research_programs.service import ResearchProgramService
from src.services.repositories.research_corpus import ResearchContentRepository
from src.services.repositories.workspace import WorkspaceRepository
from src.workers.experiment_worker import ExperimentWorker
from src.workers.research_program_worker import ResearchProgramWorker
from tests.experiment_data import centroid_reference, wine_dataset
from tests.test_services.test_experiments import Generator, Runner, setup_run


def setup_program(url, **mission):
    mission.setdefault("completion_policy", "advisor")
    experiments, project, actor, spec = setup_run(url)
    repo = ProgramRepository(url)
    dataset_id = repo.register_dataset(project["project_id"], spec.dataset)["dataset_id"]
    if mission.get("baseline_dataset_id") is True:
        mission["baseline_dataset_id"] = dataset_id
    request = ProgramRequest(
        objective="Investigate low cost numeric classification methods",
        scope="CPU numeric classification using registered datasets",
        **mission,
    )
    program = repo.create(project["project_id"], actor["actor_id"], request, "program-test")
    return repo, program, spec, dataset_id, experiments, actor


def due(repo, program_id):
    with session_scope(repo.database_url) as session:
        row = session.get(ResearchProgram, program_id)
        row.next_tick = datetime.now(UTC) - timedelta(seconds=1)


def reserve_test_holdout(repo, program, dataset_id):
    due(repo, program["program_id"])
    lease = repo.claim()
    repo.reserve_holdout(lease, dataset_id)
    repo.save(lease, release=True)


class Advisor:
    def __init__(self, dataset_id, decisions):
        self.dataset_id = dataset_id
        self.decisions = iter(decisions)
        self.questions = 0
        self.plans = 0
        self.packets = []

    async def question(self, packet):
        self.packets.append(copy.deepcopy(packet))
        self.questions += 1
        return QuestionProposal(
            question=f"Can numeric classifier variant {self.questions} improve accuracy?",
            rationale="A distinct direction for this engineering fixture",
            within_mission=True,
        )

    async def plan(self, packet):
        self.packets.append(copy.deepcopy(packet))
        self.plans += 1
        return ResearchPlan(
            action="experiment",
            reason="Registered fixture data fits this test protocol",
            evidence_ids=packet["available_evidence_ids"][:1],
            gap_id="gap_1" if packet.get("gaps") else None,
            dataset_id=self.dataset_id,
            hypothesis=f"Hypothesis {self.plans}: learn a numeric boundary",
            method_description=f"Method {self.plans}: fit a numeric threshold using training rows only",
        )

    async def decide(self, packet):
        self.packets.append(copy.deepcopy(packet))
        return ResearchDecision(
            action=next(self.decisions),
            reason="Decision on observed fixture validation scores",
            evidence_ids=packet["available_evidence_ids"][-1:],
        )


class LiteratureFixture:
    def __init__(self, url, version):
        self.url, self.version = url, version
        self.submissions = set()

    def submit(self, program, cycle):
        self.submissions.add(cycle["review_job_id"])

    def result(self, program, cycle):
        return {
            "report_version_id": self.version,
            "report": {
                "potential_gaps": [
                    {
                        "gap_id": "gap_1",
                        "verification_status": "not_refuted_by_counter_search",
                        "scope_statement": "Injected engineering fixture, not a real discovered gap",
                    }
                ]
            },
        }


async def drive(repo, program, worker, experiments):
    for _ in range(70):
        due(repo, program["program_id"])
        await worker.run_once()
        await experiments.run_once()
        result = repo.get(program["project_id"], program["program_id"])
        if result["status"] != "running":
            return result
    pytest.fail("Program did not terminate in bounded ticks")


async def test_program_refines_pivots_research_and_confirms_once(postgres_test_url, monkeypatch):
    repo, program, spec, dataset_id, experiments, _ = setup_program(postgres_test_url, experiment_rounds=1)
    monkeypatch.setattr(get_settings(), "research_programs_enabled", True)
    monkeypatch.setattr(get_settings(), "research_experiments_enabled", True)
    advisor = Advisor(dataset_id, ["pivot_hypothesis", "pivot_question", "confirm"])
    literature = LiteratureFixture(postgres_test_url, spec.report_version_id)
    worker = ResearchProgramWorker(postgres_test_url)
    worker.service = ResearchProgramService(repo, advisor=advisor, literature=literature)
    executor = ExperimentWorker(postgres_test_url)
    generator, runner = Generator(["majority"]), Runner()
    executor.service.generator, executor.service.runner = generator, runner
    result = await drive(repo, program, worker, executor)
    assert result["status"] == "completed", result["state"].get("errors")
    state = result["state"]
    assert len(state["cycles"]) == len(literature.submissions) == 2
    assert state["usage"]["experiments"] == len(generator.histories) == 3
    assert len(state["cycles"][0]["experiments"]) == 2
    assert [d["action"] for d in state["decisions"] if d["action"] != "experiment"] == [
        "pivot_hypothesis",
        "pivot_question",
        "confirm",
    ]
    assert state["confirmation"]["final_test"]["target_met"] is False
    assert state["stop_reason"] == "confirmation_completed"
    # Nine validation executions and one frozen three-seed confirmation, no generation after test.
    test_x = [r.features for r in spec.dataset.test]
    assert len(runner.calls) == 12
    assert [c["eval_x"] for c in runner.calls[-3:]] == [test_x] * 3
    assert all(c["eval_x"] != test_x for c in runner.calls[:-3])
    assert '"test"' not in json.dumps(advisor.packets)
    assert '"features": [' not in json.dumps(advisor.packets)
    for cycle in state["cycles"]:
        for trial in cycle["experiments"]:
            run = experiments.get(project_id=program["project_id"], job_id=trial["job_id"])
            assert "test" not in run["spec"]["dataset"] and "final_test" not in run["state"]
    assert not repo.catalog(program["project_id"])[0]["holdout_available"]


def test_leases_controls_idempotency_and_deadline(postgres_test_url):
    repo, program, _, _, _, actor = setup_program(postgres_test_url)
    replay = repo.create(
        program["project_id"], actor["actor_id"], ProgramRequest(**program["mission"]), " program-test "
    )
    assert replay["program_id"] == program["program_id"]
    with pytest.raises(ValueError):
        repo.create(
            program["project_id"],
            actor["actor_id"],
            ProgramRequest(**(program["mission"] | {"max_questions": 4})),
            "program-test",
        )
    first = repo.claim()
    assert repo.claim() is None
    repo.control(program["project_id"], program["program_id"], "pause")
    with pytest.raises(ProgramLeaseError):
        repo.dispatch(first, lambda: pytest.fail("Stale lease dispatched work"))
    repo.control(program["project_id"], program["program_id"], "resume")
    second = repo.claim()
    assert second["lease_token"] != first["lease_token"]
    with pytest.raises(ProgramLeaseError):
        repo.save(first)
    with session_scope(repo.database_url) as session:
        session.get(ResearchProgram, program["program_id"]).deadline = datetime.now(UTC) - timedelta(seconds=1)
    with pytest.raises(ValueError, match="expired"):
        repo.control(program["project_id"], program["program_id"], "resume")


def test_holdout_rejects_reuse_and_development_overlap(postgres_test_url):
    repo, program, spec, dataset_id, _, _ = setup_program(postgres_test_url)
    altered = spec.dataset.model_dump(mode="json")
    altered["validation"], altered["test"] = altered["test"], altered["validation"]
    other_id = repo.register_dataset(program["project_id"], Dataset(**altered))["dataset_id"]
    assert "test" not in repo.dataset(program["project_id"], other_id)
    lease = repo.claim()
    with pytest.raises(ValueError, match="development"):
        repo.reserve_holdout(lease, dataset_id)
    repo.reserve_holdout(lease, other_id)
    repo.reserve_holdout(lease, other_id)  # same dispatch replay
    renamed = spec.dataset.model_dump(mode="json")
    renamed["name"] = "renamed"
    with pytest.raises(ValueError, match="another dataset definition"):
        repo.register_dataset(program["project_id"], Dataset(**renamed))


@pytest.mark.parametrize("reason", ["budget", "provider", "deadline"])
async def test_failures_and_limits_stop_without_false_success(postgres_test_url, monkeypatch, reason):
    repo, program, _, dataset_id, _, _ = setup_program(postgres_test_url, max_advisor_calls=1)
    monkeypatch.setattr(get_settings(), "research_programs_enabled", True)
    monkeypatch.setattr(get_settings(), "research_experiments_enabled", True)
    worker = ResearchProgramWorker(postgres_test_url)

    class BrokenAdvisor(Advisor):
        async def question(self, packet):
            raise RuntimeError("Injected provider outage")

    worker.service.advisor = BrokenAdvisor(dataset_id, [])
    with session_scope(repo.database_url) as session:
        row = session.get(ResearchProgram, program["program_id"])
        if reason == "provider":
            row.mission_json = row.mission_json | {"max_advisor_calls": 5}
        if reason == "deadline":
            row.deadline = datetime.now(UTC) - timedelta(seconds=1)
    for _ in range(3):
        due(repo, program["program_id"])
        await worker.run_once()
    result = repo.get(program["project_id"], program["program_id"])
    if reason == "provider":
        assert result["status"] == "resource_blocked"
        assert result["state"]["usage"]["advisor_calls"] == 2
    else:
        assert result["status"] == "completed"
        assert result["state"]["stop_reason"] == (
            "advisor_calls_budget_exhausted" if reason == "budget" else "deadline_reached"
        )
    assert "confirmation" not in result["state"]


def test_real_literature_adapter_submission_replay_and_report_pin(postgres_test_url):
    repo, program, _, _, _, _ = setup_program(postgres_test_url)
    adapter = LiteratureAdapter(postgres_test_url)
    cycle = {"review_job_id": "job_program_adapter", "question": "Numeric classification literature evidence"}
    adapter.submit(program, cycle)
    adapter.submit(program, cycle)
    assert adapter.result(program, cycle) is None
    report = {"original_topic": cycle["question"], "potential_gaps": [], "papers": [], "claims": [], "references": []}
    report["papers_count"] = 0
    adapter.jobs.complete_job(cycle["review_job_id"], report)
    assert adapter.result(program, cycle)["blocked"] == "literature_requires_review"
    adapter.jobs.finalize_job(cycle["review_job_id"], {"status": "approved"})
    first = adapter.result(program, cycle)
    second = adapter.result(program, cycle)
    assert first["report_version_id"] == second["report_version_id"]
    assert first["report"]["potential_gaps"] == []  # never fabricate a gap to make progress


def test_nearest_centroid_matches_independent_real_data_reference():
    dataset = wine_dataset()
    expected = centroid_reference(dataset)
    for split in ("validation", "test"):
        assert (
            baseline_predictions(dataset.train, getattr(dataset, split), "nearest_centroid")
            == expected[split]["predictions"]
        )


def test_exploration_schema_forbids_holdout_and_confirmation_requires_one(postgres_test_url):
    _, _, spec, _, _, _ = setup_program(postgres_test_url)
    values = spec.model_dump(mode="json")
    with pytest.raises(ValidationError, match="Exploration"):
        ExperimentRequest(**(values | {"mode": "explore"}))
    values["dataset"].pop("test")
    assert ExperimentRequest(**(values | {"mode": "explore"})).mode == "explore"
    with pytest.raises(ValidationError):
        ExperimentRequest(**values)


async def test_api_membership_flag_dataset_redaction_and_control(postgres_test_url, monkeypatch, client):
    from src.api.routers.workspace import current_actor
    from src.main import app

    repo, program, spec, _, _, actor = setup_program(postgres_test_url)
    monkeypatch.setattr(get_settings(), "research_programs_enabled", True)
    monkeypatch.setattr(get_settings(), "research_experiments_enabled", True)
    app.dependency_overrides[current_actor] = lambda: actor
    base = f"/api/v1/projects/{program['project_id']}"
    url = base + "/research-programs"
    try:
        assert (await client.post(url, json=program["mission"])).status_code == 422
        response = await client.post(url, json=program["mission"], headers={"Idempotency-Key": "api"})
        assert response.status_code == 202
        assert "lease_token" not in response.json()
        target = url + "/" + response.json()["program_id"]
        assert (await client.get(target)).status_code == 200
        catalog = await client.get(base + "/research-datasets")
        assert '"test"' not in catalog.text and '"label"' not in catalog.text
        assert (
            await client.post(base + "/research-datasets", json={"dataset": spec.dataset.model_dump()})
        ).status_code == 201
        for action, status in (("pause", "paused"), ("resume", "running"), ("cancel", "cancelled")):
            response = await client.post(target + "/control", json={"action": action})
            assert response.json()["status"] == status
        assert (await client.post(target + "/control", json={"action": "resume"})).status_code == 422
        outsider = WorkspaceRepository(postgres_test_url).upsert_actor("outsider", display_name="Outsider")
        app.dependency_overrides[current_actor] = lambda: outsider
        assert (await client.get(target)).status_code in (403, 404)
        assert (await client.post(url, json=program["mission"], headers={"Idempotency-Key": "denied"})).status_code in (
            403,
            404,
        )
        app.dependency_overrides[current_actor] = lambda: actor
        monkeypatch.setattr(get_settings(), "research_programs_enabled", False)
        assert (await client.get(target)).status_code == 404
    finally:
        app.dependency_overrides.pop(current_actor, None)


async def prepared_exploration(url, monkeypatch):
    repo, program, spec, dataset_id, experiments, actor = setup_program(url, experiment_rounds=1)
    monkeypatch.setattr(get_settings(), "research_programs_enabled", True)
    monkeypatch.setattr(get_settings(), "research_experiments_enabled", True)
    worker = ResearchProgramWorker(url)
    worker.service = ResearchProgramService(
        repo, advisor=Advisor(dataset_id, ["confirm"]), literature=LiteratureFixture(url, spec.report_version_id)
    )
    for _ in range(4):
        await worker.run_once()
    assert repo.get(program["project_id"], program["program_id"])["state"]["phase"] == "experiment_dispatch"
    return repo, program, spec, dataset_id, experiments, actor, worker


async def test_crash_after_dispatch_replays_child_and_cancel_fences_it(postgres_test_url, monkeypatch):
    repo, program, _, _, experiments, actor, _ = await prepared_exploration(postgres_test_url, monkeypatch)
    stale = repo.claim()
    trial = stale["state"]["cycles"][-1]["experiments"][-1]
    queued = repo.dispatch(
        stale,
        lambda: experiments.enqueue(
            project_id=program["project_id"],
            actor_id=actor["actor_id"],
            spec=ExperimentRequest(**trial["spec"]),
            idempotency_key=trial["key"],
        ),
    )
    # Simulate process death before saving the returned child ID.
    with session_scope(repo.database_url) as session:
        session.get(ResearchProgram, program["program_id"]).lease_until = datetime.now(UTC) - timedelta(seconds=1)
    restarted = ResearchProgramWorker(postgres_test_url)
    assert await restarted.run_once() == 1
    saved = repo.get(program["project_id"], program["program_id"])
    assert saved["state"]["cycles"][-1]["experiments"][-1]["job_id"] == queued["job_id"]
    assert experiments.metrics(program["project_id"])["total_runs"] == 1
    with pytest.raises(ProgramLeaseError):
        repo.save(stale)
    job = ResearchContentRepository(postgres_test_url).claim_queued_workflows(
        worker_id="cancel-test", job_types={"experiment"}, limit=1
    )[0]
    repo.control(program["project_id"], program["program_id"], "cancel")
    assert experiments.get(project_id=program["project_id"], job_id=job["job_id"])["status"] == "cancelled"
    with pytest.raises(LeaseLostError):
        experiments.checkpoint(job=job, worker_id="cancel-test")


async def test_confirmation_rejects_protocol_changes_and_duplicate_and_never_replays_test(
    postgres_test_url, monkeypatch
):
    repo, program, spec, dataset_id, experiments, actor, worker = await prepared_exploration(
        postgres_test_url, monkeypatch
    )
    await worker.run_once()
    executor = ExperimentWorker(postgres_test_url)
    executor.service.generator, executor.service.runner = Generator(), Runner()
    await executor.run_once()
    reserve_test_holdout(repo, program, dataset_id)
    trial = repo.get(program["project_id"], program["program_id"])["state"]["cycles"][-1]["experiments"][-1]
    values = trial["spec"] | {
        "mode": "confirm",
        "confirmation_of": trial["job_id"],
        "dataset": spec.dataset.model_dump(mode="json"),
    }
    with pytest.raises(ValueError, match="preserve"):
        experiments.enqueue(
            project_id=program["project_id"],
            actor_id=actor["actor_id"],
            spec=ExperimentRequest(**(values | {"timeout_seconds": 120})),
            idempotency_key="tampered",
        )
    confirm = ExperimentRequest(**values)
    queued = experiments.enqueue(
        project_id=program["project_id"], actor_id=actor["actor_id"], spec=confirm, idempotency_key="confirm"
    )
    assert (
        experiments.enqueue(
            project_id=program["project_id"], actor_id=actor["actor_id"], spec=confirm, idempotency_key="confirm"
        )["job_id"]
        == queued["job_id"]
    )
    with pytest.raises(ValueError, match="already has a confirmation"):
        experiments.enqueue(
            project_id=program["project_id"], actor_id=actor["actor_id"], spec=confirm, idempotency_key="duplicate"
        )
    job = ResearchContentRepository(postgres_test_url).claim_queued_workflows(
        worker_id="confirm-crash", job_types={"experiment"}, limit=1
    )[0]
    state = experiments.get(project_id=program["project_id"], job_id=job["job_id"])["state"]
    state["phase"] = "test_started"
    experiments.checkpoint(job=job, worker_id="confirm-crash", state=state)
    generator, runner = Generator(), Runner()
    executor.service.generator, executor.service.runner = generator, runner
    result = await executor.service.run_job(job, "confirm-crash")
    assert result["stop_reason"] == "final_test_interrupted"
    assert result["quality_status"] == "inconclusive"
    assert not runner.calls and not generator.histories


def test_confirmation_reservation_blocks_later_overlapping_development(postgres_test_url):
    repo, program, spec, dataset_id, _, _ = setup_program(postgres_test_url)
    lease = repo.claim()
    repo.reserve_holdout(lease, dataset_id)
    altered = spec.dataset.model_dump(mode="json")
    altered["validation"], altered["test"] = altered["test"], altered["validation"]
    other_id = repo.register_dataset(program["project_id"], Dataset(**altered))["dataset_id"]
    with pytest.raises(ValueError, match="reserved"):
        repo.dataset(program["project_id"], other_id)
    second = repo.create(program["project_id"], program["requested_by"], ProgramRequest(**program["mission"]), "other")
    other_lease = repo.claim()
    assert other_lease["program_id"] == second["program_id"]
    with pytest.raises(ValueError, match="another research program"):
        repo.reserve_holdout(other_lease, dataset_id)


def test_program_project_delete_cascades_and_stale_worker_is_fenced(postgres_test_url):
    repo, program, _, _, _, _ = setup_program(postgres_test_url)
    lease = repo.claim()
    WorkspaceRepository(postgres_test_url).delete_project(program["project_id"])
    assert repo.get(program["project_id"], program["program_id"]) is None
    assert repo.catalog(program["project_id"]) == []
    with pytest.raises(ProgramLeaseError):
        repo.save(lease)


async def test_research_program_observability_and_operational_metrics(postgres_test_url, monkeypatch, caplog):
    import logging

    from src.api.routers.research_programs import control_program, get_program_metrics, register_dataset
    from src.research_programs.schemas import ProgramControl, RegisterDataset

    caplog.set_level(logging.INFO, logger="axiom.trace")
    repo, program, spec, dataset_id, experiments, actor = setup_program(postgres_test_url)
    project_id = program["project_id"]

    # 1. Verify metrics initial state
    metrics = repo.metrics(project_id)
    assert metrics["total_programs"] == 1
    assert metrics["status_counts"]["running"] == 1
    assert metrics["completed_programs"] == 0
    assert metrics["avg_cycles"] == 0.0

    # 2. Verify API router metrics endpoint
    monkeypatch.setattr("src.api.routers.research_programs.ws_service.require_membership", lambda *_a, **_kw: None)
    settings = get_settings()
    monkeypatch.setattr(settings, "research_programs_enabled", True)
    monkeypatch.setattr(settings, "research_experiments_enabled", True)
    monkeypatch.setattr(settings, "product_database_url", postgres_test_url)
    api_metrics = await get_program_metrics(project_id, actor)
    assert api_metrics == metrics

    # 3. Verify API router tracing on dataset registration and control
    reg_resp = await register_dataset(project_id, RegisterDataset(dataset=spec.dataset), actor)
    assert reg_resp["dataset_id"]

    ctrl_resp = await control_program(project_id, program["program_id"], ProgramControl(action="pause"), actor)
    assert ctrl_resp["status"] == "paused"

    # 4. Check API traces recorded
    traces = [r.message for r in caplog.records if r.name == "axiom.trace" and "trace_event" in r.message]
    assert any("operation=program_api event=dataset_registered" in t for t in traces)
    assert any("operation=program_api event=controlled" in t for t in traces)

    # 5. Worker tick and advisor tracing
    await control_program(project_id, program["program_id"], ProgramControl(action="resume"), actor)
    worker = ResearchProgramWorker(postgres_test_url)
    due(repo, program["program_id"])
    advisor = Advisor(dataset_id, [])
    worker.service.advisor = advisor
    claimed = await worker.run_once()
    assert claimed == 1

    traces = [r.message for r in caplog.records if r.name == "axiom.trace" and "trace_event" in r.message]
    assert any("operation=program_workflow event=tick_started" in t for t in traces)
    assert any("operation=program_advisor event=call_started" in t for t in traces)
    assert any("operation=program_advisor event=call_completed" in t for t in traces)
    assert any("operation=program_lifecycle event=cycle_started" in t for t in traces)
    assert any("operation=program_workflow event=tick_completed" in t for t in traces)

    # 6. Verify metrics updated after tick
    updated_metrics = repo.metrics(project_id)
    assert updated_metrics["total_programs"] == 1
    assert updated_metrics["avg_cycles"] == 1.0


# Screening diagnostics as written by screen_papers after valid judge decisions:
# 0 direct, 2 supporting. Owner policy (2026-10-02) only permits exploratory
# fallback on literature that was actually assessed like this.
ASSESSED_ZERO_DIRECT = {
    "reason": "insufficient_direct_coverage",
    "judge_decisions": [
        {"paper_id": "paper_s1", "label": "supporting", "reason": "Related method"},
        {"paper_id": "paper_s2", "label": "supporting", "reason": "Related dataset"},
    ],
    "direct": 0,
    "supporting": 2,
    "direct_paper_ids": [],
    "supporting_paper_ids": ["paper_s1", "paper_s2"],
    "required_supporting": 2,
}


class BlockedLiterature:
    """Literature fixture that always returns a blocked result."""

    def __init__(self, outcome, blocked="literature_429", diagnostics=None):
        self.outcome = outcome
        self.blocked = blocked
        self.diagnostics = diagnostics

    def submit(self, program, cycle):
        pass

    def result(self, program, cycle):
        result = {"blocked": self.blocked, "outcome": self.outcome}
        if self.diagnostics is not None:
            result["diagnostics"] = copy.deepcopy(self.diagnostics)
        return result


async def test_retryable_failure_exhausted_falls_to_exploratory(postgres_test_url, monkeypatch):
    """429 errors exhaust retries → exploratory if catalog ready."""
    repo, program, spec, dataset_id, _, _ = setup_program(
        postgres_test_url,
        completion_policy="budget",
        max_literature_retries=0,
        continue_on_failure=True,
        allow_exploratory=True,
    )
    monkeypatch.setattr(get_settings(), "research_programs_enabled", True)
    monkeypatch.setattr(get_settings(), "research_experiments_enabled", True)
    advisor = Advisor(dataset_id, ["conclude"])
    literature = BlockedLiterature("retryable_failure", diagnostics=ASSESSED_ZERO_DIRECT)
    worker = ResearchProgramWorker(postgres_test_url)
    worker.service = ResearchProgramService(repo, advisor=advisor, literature=literature)
    # Tick through: scope → literature_dispatch → literature_wait → plan (exploratory)
    for _ in range(6):
        due(repo, program["program_id"])
        await worker.run_once()
    result = repo.get(program["project_id"], program["program_id"])
    state = result["state"]
    cycle = state["cycles"][0]
    assert cycle.get("literature_outcome", {}).get("fallback") == "exploratory"
    assert cycle.get("literature_outcome", {}).get("outcome") == "retryable_failure"
    assert state["phase"] in {"plan", "experiment_dispatch", "experiment_wait", "scope"}


async def test_unproductive_search_falls_to_exploratory(postgres_test_url, monkeypatch):
    """Empty search (unproductive) → exploratory if catalog ready."""
    repo, program, spec, dataset_id, _, _ = setup_program(
        postgres_test_url,
        completion_policy="budget",
        continue_on_failure=True,
        allow_exploratory=True,
    )
    monkeypatch.setattr(get_settings(), "research_programs_enabled", True)
    monkeypatch.setattr(get_settings(), "research_experiments_enabled", True)
    advisor = Advisor(dataset_id, ["conclude"])
    literature = BlockedLiterature("unproductive", blocked="no_relevant_papers", diagnostics=ASSESSED_ZERO_DIRECT)
    worker = ResearchProgramWorker(postgres_test_url)
    worker.service = ResearchProgramService(repo, advisor=advisor, literature=literature)
    for _ in range(6):
        due(repo, program["program_id"])
        await worker.run_once()
    result = repo.get(program["project_id"], program["program_id"])
    cycle = result["state"]["cycles"][0]
    assert cycle.get("literature_outcome", {}).get("fallback") == "exploratory"
    assert cycle.get("literature_outcome", {}).get("outcome") == "unproductive"


async def test_exploratory_source_rejects_tampered_spec(postgres_test_url, monkeypatch):
    """Keeping plan_identity but changing hypothesis → reject."""
    repo, program, spec, dataset_id, experiments, actor = setup_program(
        postgres_test_url,
        completion_policy="budget",
        max_literature_retries=0,
        continue_on_failure=True,
        allow_exploratory=True,
    )
    monkeypatch.setattr(get_settings(), "research_programs_enabled", True)
    monkeypatch.setattr(get_settings(), "research_experiments_enabled", True)
    advisor = Advisor(dataset_id, ["conclude"])
    literature = BlockedLiterature("retryable_failure", diagnostics=ASSESSED_ZERO_DIRECT)
    worker = ResearchProgramWorker(postgres_test_url)
    worker.service = ResearchProgramService(repo, advisor=advisor, literature=literature, experiments=experiments)
    # Ticks: scope -> literature_dispatch -> literature_wait -> plan -> experiment_dispatch
    for _ in range(4):
        due(repo, program["program_id"])
        await worker.run_once()
    state = repo.get(program["project_id"], program["program_id"])["state"]
    assert state["phase"] == "experiment_dispatch"
    trial = state["cycles"][-1]["experiments"][-1]
    assert trial["spec"]["source_kind"] == "exploratory"

    # Tamper: same plan identity, different hypothesis
    tampered_values = trial["spec"].copy()
    tampered_values["hypothesis"] = "Completely different hypothesis that was not planned"
    tampered_values["dataset"] = spec.dataset.model_dump(mode="json")
    tampered_values["dataset"].pop("test")
    with pytest.raises(ValueError, match="hypothesis does not match"):
        experiments.enqueue(
            project_id=program["project_id"],
            actor_id=actor["actor_id"],
            spec=ExperimentRequest(**tampered_values),
            idempotency_key="tampered-key",
        )

    # Valid enqueue succeeds
    valid_values = trial["spec"].copy()
    valid_values["dataset"] = spec.dataset.model_dump(mode="json")
    valid_values["dataset"].pop("test")
    enqueued = experiments.enqueue(
        project_id=program["project_id"],
        actor_id=actor["actor_id"],
        spec=ExperimentRequest(**valid_values),
        idempotency_key="valid-key-1",
    )
    assert enqueued["job_id"] is not None

    # Duplicate plan under different key is rejected
    with pytest.raises(ValueError, match="already exists"):
        experiments.enqueue(
            project_id=program["project_id"],
            actor_id=actor["actor_id"],
            spec=ExperimentRequest(**valid_values),
            idempotency_key="different-key-duplicate",
        )


async def test_exploration_only_skips_confirmation(postgres_test_url, monkeypatch):
    """exploration_only=True → finish directly on budget exhaust, holdout unused."""
    repo, program, spec, dataset_id, experiments, _ = setup_program(
        postgres_test_url,
        completion_policy="budget",
        max_experiments=1,
        experiment_rounds=1,
        exploration_only=True,
        continue_on_failure=True,
    )
    monkeypatch.setattr(get_settings(), "research_programs_enabled", True)
    monkeypatch.setattr(get_settings(), "research_experiments_enabled", True)
    advisor = Advisor(dataset_id, ["confirm"])
    literature = LiteratureFixture(postgres_test_url, spec.report_version_id)
    worker = ResearchProgramWorker(postgres_test_url)
    worker.service = ResearchProgramService(repo, advisor=advisor, literature=literature)
    executor = ExperimentWorker(postgres_test_url)
    executor.service.generator, executor.service.runner = Generator(["majority"]), Runner()
    result = await drive(repo, program, worker, executor)
    assert result["status"] == "completed"
    assert "confirmation" not in result["state"] or result["state"]["confirmation"] is None
    # Holdout must not have been consumed
    assert repo.catalog(program["project_id"])[0]["holdout_available"]


async def test_exploration_only_allows_gap_backed(postgres_test_url, monkeypatch):
    """exploration_only still permits gap-backed experiments."""
    repo, program, spec, dataset_id, experiments, _ = setup_program(
        postgres_test_url,
        completion_policy="advisor",
        experiment_rounds=1,
        exploration_only=True,
    )
    monkeypatch.setattr(get_settings(), "research_programs_enabled", True)
    monkeypatch.setattr(get_settings(), "research_experiments_enabled", True)
    advisor = Advisor(dataset_id, ["conclude"])
    literature = LiteratureFixture(postgres_test_url, spec.report_version_id)
    worker = ResearchProgramWorker(postgres_test_url)
    worker.service = ResearchProgramService(repo, advisor=advisor, literature=literature)
    executor = ExperimentWorker(postgres_test_url)
    executor.service.generator, executor.service.runner = Generator(["majority"]), Runner()
    result = await drive(repo, program, worker, executor)
    assert result["status"] == "completed"
    assert result["state"]["usage"]["experiments"] >= 1


def test_replay_old_mission_hash_compatible(postgres_test_url):
    """Mission without new fields replays to same program (no hash conflict)."""
    repo, program, _, _, _, actor = setup_program(postgres_test_url)
    # Replay the same mission — new fields default away and hash matches
    replay = repo.create(
        program["project_id"],
        actor["actor_id"],
        ProgramRequest(**program["mission"]),
        "program-test",
    )
    assert replay["program_id"] == program["program_id"]


async def test_finish_reports_research_outcome(postgres_test_url, monkeypatch):
    """Completed program report contains research_outcome with experiment counts."""
    repo, program, spec, dataset_id, experiments, _ = setup_program(postgres_test_url, experiment_rounds=1)
    monkeypatch.setattr(get_settings(), "research_programs_enabled", True)
    monkeypatch.setattr(get_settings(), "research_experiments_enabled", True)
    advisor = Advisor(dataset_id, ["conclude"])
    literature = LiteratureFixture(postgres_test_url, spec.report_version_id)
    worker = ResearchProgramWorker(postgres_test_url)
    worker.service = ResearchProgramService(repo, advisor=advisor, literature=literature)
    executor = ExperimentWorker(postgres_test_url)
    executor.service.generator, executor.service.runner = Generator(["majority"]), Runner()
    result = await drive(repo, program, worker, executor)
    assert result["status"] == "completed"
    outcome = result["state"]["report"]["research_outcome"]
    assert outcome["experiments_attempted"] >= 1
    assert isinstance(outcome["has_experimental_evidence"], bool)


async def test_packet_includes_expected_observation(postgres_test_url, monkeypatch):
    """Evidence packet sent to advisor includes expected_observation and source_kind."""
    repo, program, spec, dataset_id, _, _, worker = await prepared_exploration(postgres_test_url, monkeypatch)
    # After prepared_exploration, advisor has received plan packets
    advisor = worker.service.advisor
    for packet in advisor.packets:
        for cycle in packet.get("cycles", []):
            for exp in cycle.get("experiments", []):
                assert "expected_observation" in exp
                assert "next_discriminating_test" in exp
                assert "source_kind" in exp


async def test_baseline_phase_runs_deterministic(postgres_test_url, monkeypatch):
    """Program with baseline_dataset_id runs baseline phase before scope."""
    repo, program, spec, dataset_id, experiments, _ = setup_program(
        postgres_test_url,
        experiment_rounds=1,
        baseline_dataset_id=None,  # Will be set manually below
    )
    # Re-create with baseline_dataset_id set
    request = ProgramRequest(
        objective="Investigate low cost numeric classification methods",
        scope="CPU numeric classification using registered datasets",
        completion_policy="advisor",
        experiment_rounds=1,
        baseline_dataset_id=dataset_id,
    )
    program2 = repo.create(program["project_id"], program["requested_by"], request, "baseline-test")
    assert program2["state"]["phase"] == "baseline"

    monkeypatch.setattr(get_settings(), "research_programs_enabled", True)
    monkeypatch.setattr(get_settings(), "research_experiments_enabled", True)
    advisor = Advisor(dataset_id, ["conclude"])
    literature = LiteratureFixture(postgres_test_url, spec.report_version_id)
    worker = ResearchProgramWorker(postgres_test_url)
    worker.service = ResearchProgramService(repo, advisor=advisor, literature=literature)

    # First tick: baseline → scope
    due(repo, program2["program_id"])
    await worker.run_once()
    state = repo.get(program2["project_id"], program2["program_id"])["state"]
    assert state["phase"] != "baseline"
    assert state.get("baseline_result") is not None
    assert state["baseline_result"]["baseline_type"] == "nearest_centroid"
    assert "accuracy" in state["baseline_result"]["validation_metrics"]

    # Verify baseline_result appears in advisor packet
    executor = ExperimentWorker(postgres_test_url)
    executor.service.generator, executor.service.runner = Generator(["majority"]), Runner()
    result = await drive(repo, program2, worker, executor)
    assert result["status"] == "completed"
    # Verify advisor saw baseline_result
    baseline_packets = [p for p in advisor.packets if p.get("baseline_result")]
    assert len(baseline_packets) > 0


async def test_exploratory_confirmation_not_blocked_as_duplicate(postgres_test_url, monkeypatch):
    """Confirmation of an exploratory experiment inherits program_id and plan_identity
    from exploration, but must not be rejected as a duplicate by _exploratory_source."""
    repo, program, spec, dataset_id, experiments, actor = setup_program(
        postgres_test_url,
        completion_policy="budget",
        max_literature_retries=0,
        continue_on_failure=True,
        allow_exploratory=True,
    )
    monkeypatch.setattr(get_settings(), "research_programs_enabled", True)
    monkeypatch.setattr(get_settings(), "research_experiments_enabled", True)
    advisor = Advisor(dataset_id, ["confirm", "conclude"])
    literature = BlockedLiterature("retryable_failure", diagnostics=ASSESSED_ZERO_DIRECT)
    worker = ResearchProgramWorker(postgres_test_url)
    worker.service = ResearchProgramService(repo, advisor=advisor, literature=literature, experiments=experiments)
    for _ in range(4):
        due(repo, program["program_id"])
        await worker.run_once()
    state = repo.get(program["project_id"], program["program_id"])["state"]
    assert state["phase"] == "experiment_dispatch"
    trial = state["cycles"][-1]["experiments"][-1]

    # Enqueue and execute the exploration run to completion
    explore_values = trial["spec"].copy()
    explore_values["dataset"] = spec.dataset.model_dump(mode="json")
    explore_values["dataset"].pop("test")
    enqueued = experiments.enqueue(
        project_id=program["project_id"],
        actor_id=actor["actor_id"],
        spec=ExperimentRequest(**explore_values),
        idempotency_key="explore-key-1",
    )
    job_id = enqueued["job_id"]

    # Run the exploration experiment to completion
    executor = ExperimentWorker(postgres_test_url)
    executor.service.generator, executor.service.runner = Generator(["majority"]), Runner()
    await executor.run_once()
    exp_run = experiments.get(project_id=program["project_id"], job_id=job_id)
    assert exp_run["status"] == "completed"
    assert exp_run["state"]["quality_status"] == "valid_exploration"

    # Now create confirmation request inheriting same program_id and plan_identity
    confirm_values = explore_values.copy()
    confirm_values.update(
        mode="confirm",
        confirmation_of=job_id,
        dataset=spec.dataset.model_dump(mode="json"),
        max_rounds=1,
    )
    confirm_req = ExperimentRequest(**confirm_values)

    # Calling enqueue before holdout reservation is rejected!
    with pytest.raises(ValueError, match="Confirmation holdout has not been reserved"):
        experiments.enqueue(
            project_id=program["project_id"],
            actor_id=actor["actor_id"],
            spec=confirm_req,
            idempotency_key="unreserved-confirm-key",
        )

    # Coordinator reserves the holdout
    reserve_test_holdout(repo, program, dataset_id)

    # Enqueue confirmation — must SUCCEED without duplicate error!
    conf_enqueued = experiments.enqueue(
        project_id=program["project_id"],
        actor_id=actor["actor_id"],
        spec=confirm_req,
        idempotency_key="confirm-key-1",
    )
    assert conf_enqueued["job_id"] is not None
    assert conf_enqueued["status"] == "queued"

    # Enqueueing a duplicate confirmation for the same original job is rejected
    with pytest.raises(ValueError, match="already has a confirmation"):
        experiments.enqueue(
            project_id=program["project_id"],
            actor_id=actor["actor_id"],
            spec=confirm_req,
            idempotency_key="confirm-key-different-id",
        )


async def test_exploratory_source_rejects_altered_dataset_data(postgres_test_url, monkeypatch):
    """Altering development rows in spec.dataset must be rejected against catalog data."""
    repo, program, spec, dataset_id, experiments, actor = setup_program(
        postgres_test_url,
        completion_policy="budget",
        max_literature_retries=0,
        continue_on_failure=True,
        allow_exploratory=True,
    )
    monkeypatch.setattr(get_settings(), "research_programs_enabled", True)
    monkeypatch.setattr(get_settings(), "research_experiments_enabled", True)
    advisor = Advisor(dataset_id, ["conclude"])
    literature = BlockedLiterature("retryable_failure", diagnostics=ASSESSED_ZERO_DIRECT)
    worker = ResearchProgramWorker(postgres_test_url)
    worker.service = ResearchProgramService(repo, advisor=advisor, literature=literature, experiments=experiments)
    for _ in range(4):
        due(repo, program["program_id"])
        await worker.run_once()
    state = repo.get(program["project_id"], program["program_id"])["state"]
    trial = state["cycles"][-1]["experiments"][-1]

    # Tamper with dataset rows (modify first feature of first sample)
    tampered_ds = spec.dataset.model_dump(mode="json")
    tampered_ds.pop("test")
    tampered_ds["train"][0]["features"][0] += 999.0

    tampered_values = trial["spec"].copy()
    tampered_values["dataset"] = tampered_ds
    with pytest.raises(ValueError, match="dataset development data does not match the project catalog"):
        experiments.enqueue(
            project_id=program["project_id"],
            actor_id=actor["actor_id"],
            spec=ExperimentRequest(**tampered_values),
            idempotency_key="tampered-ds-key",
        )


async def test_exploratory_source_rejects_altered_protocol_params(postgres_test_url, monkeypatch):
    """Altering seeds, timeout_seconds, or max_rounds must be rejected."""
    repo, program, spec, dataset_id, experiments, actor = setup_program(
        postgres_test_url,
        completion_policy="budget",
        max_literature_retries=0,
        continue_on_failure=True,
        allow_exploratory=True,
    )
    monkeypatch.setattr(get_settings(), "research_programs_enabled", True)
    monkeypatch.setattr(get_settings(), "research_experiments_enabled", True)
    advisor = Advisor(dataset_id, ["conclude"])
    literature = BlockedLiterature("retryable_failure", diagnostics=ASSESSED_ZERO_DIRECT)
    worker = ResearchProgramWorker(postgres_test_url)
    worker.service = ResearchProgramService(repo, advisor=advisor, literature=literature, experiments=experiments)
    for _ in range(4):
        due(repo, program["program_id"])
        await worker.run_once()
    state = repo.get(program["project_id"], program["program_id"])["state"]
    trial = state["cycles"][-1]["experiments"][-1]

    base_values = trial["spec"].copy()
    base_values["dataset"] = spec.dataset.model_dump(mode="json")
    base_values["dataset"].pop("test")

    # Alter seeds
    v_seeds = base_values.copy()
    v_seeds["seeds"] = [101, 102, 103]
    with pytest.raises(ValueError, match="seeds does not match the recorded plan"):
        experiments.enqueue(
            project_id=program["project_id"],
            actor_id=actor["actor_id"],
            spec=ExperimentRequest(**v_seeds),
            idempotency_key="tampered-seeds-key",
        )

    # Alter timeout_seconds
    v_timeout = base_values.copy()
    v_timeout["timeout_seconds"] = 60
    with pytest.raises(ValueError, match="timeout_seconds does not match the recorded plan"):
        experiments.enqueue(
            project_id=program["project_id"],
            actor_id=actor["actor_id"],
            spec=ExperimentRequest(**v_timeout),
            idempotency_key="tampered-timeout-key",
        )

    # Alter max_rounds
    v_rounds = base_values.copy()
    current_rounds = trial["spec"].get("max_rounds", 3)
    v_rounds["max_rounds"] = 2 if current_rounds != 2 else 4
    with pytest.raises(ValueError, match="max_rounds does not match the recorded plan"):
        experiments.enqueue(
            project_id=program["project_id"],
            actor_id=actor["actor_id"],
            spec=ExperimentRequest(**v_rounds),
            idempotency_key="tampered-rounds-key",
        )


async def test_plan_rejects_invalid_gap_id_without_fallback_to_exploratory(postgres_test_url, monkeypatch):
    """If advisor proposes an unknown gap_id, proposal is rejected, not converted to exploratory."""
    repo, program, spec, dataset_id, _, _ = setup_program(
        postgres_test_url,
        completion_policy="budget",
        allow_exploratory=True,
    )
    monkeypatch.setattr(get_settings(), "research_programs_enabled", True)
    monkeypatch.setattr(get_settings(), "research_experiments_enabled", True)

    class BadGapAdvisor(Advisor):
        async def plan(self, packet):
            self.packets.append(copy.deepcopy(packet))
            return ResearchPlan(
                action="experiment",
                reason="Testing invalid gap handling",
                evidence_ids=packet["available_evidence_ids"][:1],
                gap_id="hallucinated_gap_999",
                dataset_id=self.dataset_id,
                hypothesis="Some hypothesis",
                method_description="Some method",
            )

    advisor = BadGapAdvisor(dataset_id, ["conclude"])
    literature = LiteratureFixture(postgres_test_url, spec.report_version_id)
    worker = ResearchProgramWorker(postgres_test_url)
    worker.service = ResearchProgramService(repo, advisor=advisor, literature=literature)

    # Tick: scope -> literature_dispatch -> literature_wait -> plan
    for _ in range(4):
        due(repo, program["program_id"])
        await worker.run_once()

    state = repo.get(program["project_id"], program["program_id"])["state"]
    # Proposal must be rejected with unknown_gap_id and redirected to scope
    assert state["phase"] == "scope"
    assert state["stagnant_proposals"] == 1
    cycle = state["cycles"][0]
    # No experiment should have been created
    assert len(cycle["experiments"]) == 0
    policy_events = state.get("policy_events", [])
    assert any(e.get("reason") == "unknown_gap_id" for e in policy_events)


async def test_plan_enforces_max_two_exploratory_trials(postgres_test_url, monkeypatch):
    """Max 2 exploratory trials per cycle. 3rd exploratory trial must be rejected."""
    repo, program, spec, dataset_id, _, _ = setup_program(
        postgres_test_url,
        completion_policy="budget",
        max_literature_retries=0,
        continue_on_failure=True,
        allow_exploratory=True,
        experiments_per_question=5,
    )
    monkeypatch.setattr(get_settings(), "research_programs_enabled", True)
    monkeypatch.setattr(get_settings(), "research_experiments_enabled", True)
    advisor = Advisor(dataset_id, ["conclude"])
    literature = BlockedLiterature("retryable_failure", diagnostics=ASSESSED_ZERO_DIRECT)
    worker = ResearchProgramWorker(postgres_test_url)
    worker.service = ResearchProgramService(repo, advisor=advisor, literature=literature)

    # Tick into plan
    for _ in range(4):
        due(repo, program["program_id"])
        await worker.run_once()

    state = repo.get(program["project_id"], program["program_id"])["state"]
    cycle = state["cycles"][0]
    assert len(cycle["experiments"]) == 1
    assert cycle["experiments"][0]["spec"]["source_kind"] == "exploratory"

    # Add 2nd exploratory experiment directly into DB and reset phase to plan
    from sqlalchemy import select
    from sqlalchemy.orm.attributes import flag_modified

    from src.research_programs.models import ResearchProgram

    with session_scope(postgres_test_url) as session:
        p_row = session.execute(
            select(ResearchProgram).where(ResearchProgram.program_id == program["program_id"])
        ).scalar_one()
        p_row.state_json["cycles"][0]["experiments"].append(
            {
                "identity": "exp_trial_2",
                "dataset_id": dataset_id,
                "spec": {"source_kind": "exploratory", "hypothesis": "Hyp 2", "method_description": "Meth 2"},
                "key": "prog:exp:2",
            }
        )
        p_row.state_json["phase"] = "plan"
        flag_modified(p_row, "state_json")

    due(repo, program["program_id"])
    await worker.run_once()

    state = repo.get(program["project_id"], program["program_id"])["state"]
    # Should reject proposal because max 2 exploratory limit was reached!
    assert state["phase"] == "scope"
    policy_events = state.get("policy_events", [])
    assert any(e.get("reason") == "exploratory_not_permitted" for e in policy_events)


async def test_fatal_literature_failure_blocks_without_exploratory(postgres_test_url, monkeypatch):
    """Permanent failures and cancelled jobs block immediately, never fallback to exploratory."""
    repo, program, spec, dataset_id, _, _ = setup_program(
        postgres_test_url,
        completion_policy="budget",
        continue_on_failure=True,
        allow_exploratory=True,
    )
    monkeypatch.setattr(get_settings(), "research_programs_enabled", True)
    monkeypatch.setattr(get_settings(), "research_experiments_enabled", True)
    advisor = Advisor(dataset_id, ["conclude"])

    class PermanentFailureLit:
        def submit(self, program, cycle):
            pass

        def result(self, program, cycle):
            return {
                "blocked": "invalid_api_key",
                "outcome": "permanent_failure",
                "job_status": "failed",
            }

    worker = ResearchProgramWorker(postgres_test_url)
    worker.service = ResearchProgramService(repo, advisor=advisor, literature=PermanentFailureLit())

    for _ in range(4):
        due(repo, program["program_id"])
        await worker.run_once()

    prog = repo.get(program["project_id"], program["program_id"])
    # Must be BLOCKED immediately, NOT fell through to plan/exploratory!
    assert prog["status"] == "resource_blocked"
    assert prog["state"]["blocked_reason"] == "invalid_api_key"
    assert prog["state"]["phase"] == "literature_wait"


async def test_literature_diagnostics_preserved_on_exploratory_fallback(postgres_test_url, monkeypatch):
    """Diagnostics, job_status, and blocked reason must be preserved when falling back to exploratory."""
    repo, program, spec, dataset_id, _, _ = setup_program(
        postgres_test_url,
        completion_policy="budget",
        max_literature_retries=0,
        continue_on_failure=True,
        allow_exploratory=True,
    )
    monkeypatch.setattr(get_settings(), "research_programs_enabled", True)
    monkeypatch.setattr(get_settings(), "research_experiments_enabled", True)
    advisor = Advisor(dataset_id, ["conclude"])

    diagnostics = {"screened": 85, "lexical_filtered": 80, "llm_rejected": 5, **ASSESSED_ZERO_DIRECT}

    class DiagnosticsLit:
        def submit(self, program, cycle):
            pass

        def result(self, program, cycle):
            return {
                "blocked": "no_relevant_papers",
                "outcome": "unproductive",
                "job_status": "completed",
                "diagnostics": diagnostics,
            }

    worker = ResearchProgramWorker(postgres_test_url)
    worker.service = ResearchProgramService(repo, advisor=advisor, literature=DiagnosticsLit())

    for _ in range(4):
        due(repo, program["program_id"])
        await worker.run_once()

    result = repo.get(program["project_id"], program["program_id"])
    cycle = result["state"]["cycles"][0]
    lit_outcome = cycle["literature_outcome"]

    # All original diagnostics must be preserved!
    assert lit_outcome["diagnostics"] == diagnostics
    assert lit_outcome["job_status"] == "completed"
    assert lit_outcome["blocked"] == "no_relevant_papers"
    assert lit_outcome["outcome"] == "unproductive"
    # Redirection must be recorded cleanly
    assert lit_outcome["fallback"] == "exploratory"
    assert "exploratory trial permitted" in lit_outcome["fallback_reason"]


async def test_confirmation_rejected_when_program_paused(postgres_test_url, monkeypatch):
    """Direct confirmation enqueue must be rejected if the research program is paused."""
    repo, program, spec, dataset_id, experiments, actor = setup_program(
        postgres_test_url,
        completion_policy="budget",
        max_literature_retries=0,
        continue_on_failure=True,
        allow_exploratory=True,
    )
    monkeypatch.setattr(get_settings(), "research_programs_enabled", True)
    monkeypatch.setattr(get_settings(), "research_experiments_enabled", True)
    advisor = Advisor(dataset_id, ["confirm", "conclude"])
    literature = BlockedLiterature("retryable_failure", diagnostics=ASSESSED_ZERO_DIRECT)
    worker = ResearchProgramWorker(postgres_test_url)
    worker.service = ResearchProgramService(repo, advisor=advisor, literature=literature, experiments=experiments)
    for _ in range(4):
        due(repo, program["program_id"])
        await worker.run_once()
    state = repo.get(program["project_id"], program["program_id"])["state"]
    trial = state["cycles"][-1]["experiments"][-1]

    # Enqueue and complete exploration
    explore_values = trial["spec"].copy()
    explore_values["dataset"] = spec.dataset.model_dump(mode="json")
    explore_values["dataset"].pop("test")
    enqueued = experiments.enqueue(
        project_id=program["project_id"],
        actor_id=actor["actor_id"],
        spec=ExperimentRequest(**explore_values),
        idempotency_key="exp-paused-1",
    )
    executor = ExperimentWorker(postgres_test_url)
    executor.service.generator, executor.service.runner = Generator(["majority"]), Runner()
    await executor.run_once()

    # Reserve holdout
    reserve_test_holdout(repo, program, dataset_id)

    # Pause the program via control
    repo.control(program["project_id"], program["program_id"], "pause")
    paused_prog = repo.get(program["project_id"], program["program_id"])
    assert paused_prog["status"] == "paused"

    # Confirmation request
    confirm_values = explore_values.copy()
    confirm_values.update(
        mode="confirm",
        confirmation_of=enqueued["job_id"],
        dataset=spec.dataset.model_dump(mode="json"),
        max_rounds=1,
    )
    with pytest.raises(ValueError, match="Cannot enqueue experiment for program with status 'paused'"):
        experiments.enqueue(
            project_id=program["project_id"],
            actor_id=actor["actor_id"],
            spec=ExperimentRequest(**confirm_values),
            idempotency_key="confirm-while-paused",
        )


async def test_confirmation_rejected_when_exploration_only(postgres_test_url, monkeypatch):
    """Direct confirmation enqueue must be rejected if program has exploration_only=True."""
    repo, program, spec, dataset_id, experiments, actor = setup_program(
        postgres_test_url,
        completion_policy="budget",
        max_literature_retries=0,
        continue_on_failure=True,
        allow_exploratory=True,
        exploration_only=True,
    )
    monkeypatch.setattr(get_settings(), "research_programs_enabled", True)
    monkeypatch.setattr(get_settings(), "research_experiments_enabled", True)
    advisor = Advisor(dataset_id, ["confirm", "conclude"])
    literature = BlockedLiterature("retryable_failure", diagnostics=ASSESSED_ZERO_DIRECT)
    worker = ResearchProgramWorker(postgres_test_url)
    worker.service = ResearchProgramService(repo, advisor=advisor, literature=literature, experiments=experiments)
    for _ in range(4):
        due(repo, program["program_id"])
        await worker.run_once()
    state = repo.get(program["project_id"], program["program_id"])["state"]
    trial = state["cycles"][-1]["experiments"][-1]

    # Enqueue and complete exploration
    explore_values = trial["spec"].copy()
    explore_values["dataset"] = spec.dataset.model_dump(mode="json")
    explore_values["dataset"].pop("test")
    enqueued = experiments.enqueue(
        project_id=program["project_id"],
        actor_id=actor["actor_id"],
        spec=ExperimentRequest(**explore_values),
        idempotency_key="exp-exploratory-only-1",
    )
    executor = ExperimentWorker(postgres_test_url)
    executor.service.generator, executor.service.runner = Generator(["majority"]), Runner()
    await executor.run_once()

    # Reserve holdout
    reserve_test_holdout(repo, program, dataset_id)

    # Confirmation request must fail because exploration_only is True
    confirm_values = explore_values.copy()
    confirm_values.update(
        mode="confirm",
        confirmation_of=enqueued["job_id"],
        dataset=spec.dataset.model_dump(mode="json"),
        max_rounds=1,
    )
    with pytest.raises(ValueError, match="Program is in exploration_only mode; confirmation is not permitted"):
        experiments.enqueue(
            project_id=program["project_id"],
            actor_id=actor["actor_id"],
            spec=ExperimentRequest(**confirm_values),
            idempotency_key="confirm-exploration-only",
        )


async def test_concurrent_exploratory_runs_serialized_against_duplicate(postgres_test_url, monkeypatch):
    """Two concurrent enqueue requests for the same exploratory plan with different idempotency keys
    must be serialized via pg_advisory_xact_lock so only one succeeds and the other is rejected as duplicate."""
    import anyio

    repo, program, spec, dataset_id, experiments, actor = setup_program(
        postgres_test_url,
        completion_policy="budget",
        max_literature_retries=0,
        continue_on_failure=True,
        allow_exploratory=True,
    )
    monkeypatch.setattr(get_settings(), "research_programs_enabled", True)
    monkeypatch.setattr(get_settings(), "research_experiments_enabled", True)
    advisor = Advisor(dataset_id, ["conclude"])
    literature = BlockedLiterature("retryable_failure", diagnostics=ASSESSED_ZERO_DIRECT)
    worker = ResearchProgramWorker(postgres_test_url)
    worker.service = ResearchProgramService(repo, advisor=advisor, literature=literature, experiments=experiments)
    for _ in range(4):
        due(repo, program["program_id"])
        await worker.run_once()
    state = repo.get(program["project_id"], program["program_id"])["state"]
    trial = state["cycles"][-1]["experiments"][-1]

    explore_values = trial["spec"].copy()
    explore_values["dataset"] = spec.dataset.model_dump(mode="json")
    explore_values["dataset"].pop("test")

    results = []
    errors = []

    def enqueue_worker(key: str):
        try:
            res = experiments.enqueue(
                project_id=program["project_id"],
                actor_id=actor["actor_id"],
                spec=ExperimentRequest(**explore_values),
                idempotency_key=key,
            )
            results.append(res)
        except Exception as exc:
            errors.append(exc)

    async with anyio.create_task_group() as tg:
        tg.start_soon(anyio.to_thread.run_sync, enqueue_worker, "concurrent-key-A")
        tg.start_soon(anyio.to_thread.run_sync, enqueue_worker, "concurrent-key-B")

    assert len(results) == 1
    assert len(errors) == 1
    assert "already exists; reuse its idempotency key" in str(errors[0])


async def test_literature_requires_review_blocks_even_with_continue_on_failure(postgres_test_url, monkeypatch):
    """When literature requires human review, program must block even if continue_on_failure is enabled."""
    repo, program, spec, dataset_id, _, _ = setup_program(
        postgres_test_url,
        completion_policy="budget",
        max_literature_retries=2,
        continue_on_failure=True,
        allow_exploratory=True,
    )
    monkeypatch.setattr(get_settings(), "research_programs_enabled", True)
    monkeypatch.setattr(get_settings(), "research_experiments_enabled", True)
    advisor = Advisor(dataset_id, ["conclude"])

    class PendingReviewLit:
        def submit(self, program, cycle):
            pass

        def result(self, program, cycle):
            return {"blocked": "literature_requires_review"}

    worker = ResearchProgramWorker(postgres_test_url)
    worker.service = ResearchProgramService(repo, advisor=advisor, literature=PendingReviewLit())

    for _ in range(4):
        due(repo, program["program_id"])
        await worker.run_once()

    prog = repo.get(program["project_id"], program["program_id"])
    # Must be BLOCKED immediately, NOT skipped to next question or exploratory!
    assert prog["status"] == "resource_blocked"
    assert prog["state"]["blocked_reason"] == "literature_requires_review"
    assert prog["state"]["phase"] == "literature_wait"
    assert len(prog["state"]["cycles"]) == 1


async def test_gap_backed_confirmation_rejects_unreserved_holdout_and_checks_policy(postgres_test_url, monkeypatch):
    """Gap-backed experiment confirmation must enforce program attachment, running state, and holdout reservation."""
    repo, program, spec, dataset_id, experiments, actor = setup_program(
        postgres_test_url,
        completion_policy="advisor",
        experiment_rounds=1,
    )
    monkeypatch.setattr(get_settings(), "research_programs_enabled", True)
    monkeypatch.setattr(get_settings(), "research_experiments_enabled", True)
    advisor = Advisor(dataset_id, ["conclude"])
    literature = LiteratureFixture(postgres_test_url, spec.report_version_id)
    worker = ResearchProgramWorker(postgres_test_url)
    worker.service = ResearchProgramService(repo, advisor=advisor, literature=literature, experiments=experiments)

    # Run ticks to scope, lit dispatch, lit wait, plan, and dispatch gap-backed experiment
    for _ in range(6):
        due(repo, program["program_id"])
        await worker.run_once()

    prog = repo.get(program["project_id"], program["program_id"])
    cycle = prog["state"]["cycles"][0]
    assert len(cycle["experiments"]) >= 1
    exp_record = cycle["experiments"][0]
    exp_spec = exp_record["spec"]
    assert exp_spec["source_kind"] == "gap_backed"
    assert exp_spec["program_id"] == program["program_id"]
    assert exp_spec["plan_identity"] is not None

    # Complete the gap-backed experiment with executor
    executor = ExperimentWorker(postgres_test_url)
    executor.service.generator, executor.service.runner = Generator(["majority"]), Runner()
    await executor.run_once()

    # Direct confirmation before holdout reservation must fail
    confirm_values = exp_spec.copy()
    confirm_values.update(
        mode="confirm",
        confirmation_of=exp_record["job_id"],
        dataset=spec.dataset.model_dump(mode="json"),
        max_rounds=1,
    )
    with pytest.raises(ValueError, match="Confirmation holdout has not been reserved"):
        experiments.enqueue(
            project_id=program["project_id"],
            actor_id=actor["actor_id"],
            spec=ExperimentRequest(**confirm_values),
            idempotency_key="gap-backed-confirm-unreserved",
        )

    # Reserve holdout while program is running
    reserve_test_holdout(repo, program, dataset_id)

    # Pause program
    repo.control(program["project_id"], program["program_id"], "pause")

    # Confirmation while program is paused must fail
    with pytest.raises(ValueError, match="Cannot enqueue.*for program with status 'paused'"):
        experiments.enqueue(
            project_id=program["project_id"],
            actor_id=actor["actor_id"],
            spec=ExperimentRequest(**confirm_values),
            idempotency_key="gap-backed-confirm-paused",
        )

    # Resume program
    repo.control(program["project_id"], program["program_id"], "resume")

    # Direct confirmation now succeeds
    confirmed = experiments.enqueue(
        project_id=program["project_id"],
        actor_id=actor["actor_id"],
        spec=ExperimentRequest(**confirm_values),
        idempotency_key="gap-backed-confirm-valid",
    )
    assert confirmed["status"] == "queued"
    assert confirmed["job_id"] is not None


async def test_concurrent_enqueue_and_cancel_race(postgres_test_url, monkeypatch):
    """Direct enqueue and program cancel racing concurrently must serialize cleanly via row lock without deadlock or orphaned active jobs."""
    import anyio

    from src.db.research_models import ResearchWorkflowJob

    repo, program, spec, dataset_id, experiments, actor = setup_program(
        postgres_test_url,
        completion_policy="budget",
        max_literature_retries=0,
        continue_on_failure=True,
        allow_exploratory=True,
    )
    monkeypatch.setattr(get_settings(), "research_programs_enabled", True)
    monkeypatch.setattr(get_settings(), "research_experiments_enabled", True)
    advisor = Advisor(dataset_id, ["conclude"])
    literature = BlockedLiterature("retryable_failure", diagnostics=ASSESSED_ZERO_DIRECT)
    worker = ResearchProgramWorker(postgres_test_url)
    worker.service = ResearchProgramService(repo, advisor=advisor, literature=literature, experiments=experiments)
    for _ in range(4):
        due(repo, program["program_id"])
        await worker.run_once()
    state = repo.get(program["project_id"], program["program_id"])["state"]
    trial = state["cycles"][-1]["experiments"][-1]

    # Register a new plan identity in state that hasn't been enqueued yet
    new_plan_identity = "race-plan-identity-distinct"
    new_spec = trial["spec"].copy()
    new_spec["plan_identity"] = new_plan_identity
    state["cycles"][-1]["experiments"].append(
        {
            "identity": new_plan_identity,
            "dataset_id": trial["dataset_id"],
            "spec": new_spec,
        }
    )
    with session_scope(repo.database_url) as session:
        p_row = session.get(ResearchProgram, program["program_id"])
        p_row.state_json = state

    explore_values = new_spec.copy()
    explore_values["dataset"] = spec.dataset.model_dump(mode="json")
    explore_values["dataset"].pop("test")
    explore_spec = ExperimentRequest(**explore_values)

    cancel_done = []
    enqueue_res = []
    enqueue_err = []

    def cancel_task():
        try:
            repo.control(program["project_id"], program["program_id"], "cancel")
            cancel_done.append(True)
        except Exception as e:
            cancel_done.append(e)

    def enqueue_task():
        try:
            res = experiments.enqueue(
                project_id=program["project_id"],
                actor_id=actor["actor_id"],
                spec=explore_spec,
                idempotency_key="concurrent-race-enqueue-key",
            )
            enqueue_res.append(res)
        except Exception as e:
            enqueue_err.append(e)

    async with anyio.create_task_group() as tg:
        tg.start_soon(anyio.to_thread.run_sync, cancel_task)
        tg.start_soon(anyio.to_thread.run_sync, enqueue_task)

    assert len(cancel_done) == 1
    assert cancel_done[0] is True

    prog = repo.get(program["project_id"], program["program_id"])
    assert prog["status"] == "cancelled"

    # Verify no active jobs remain queued under the cancelled program
    with session_scope(repo.database_url) as session:
        active_jobs = (
            session.query(ResearchWorkflowJob)
            .filter(
                ResearchWorkflowJob.input_json["program_id"].astext == program["program_id"],
                ResearchWorkflowJob.status.in_(["queued", "running"]),
            )
            .all()
        )
        assert len(active_jobs) == 0, f"Found active jobs under cancelled program: {active_jobs}"


async def test_legacy_mission_without_allow_exploratory_does_not_explore(postgres_test_url, monkeypatch):
    """Legacy missions lacking allow_exploratory preserve legacy behavior: they do not explore on literature failure and replay to identical hash."""
    repo, program, spec, dataset_id, experiments, actor = setup_program(
        postgres_test_url,
        completion_policy="budget",
        max_literature_retries=0,
        continue_on_failure=True,
    )
    monkeypatch.setattr(get_settings(), "research_programs_enabled", True)
    monkeypatch.setattr(get_settings(), "research_experiments_enabled", True)

    # Check that allow_exploratory is not in mission_json (omitted for legacy compatibility)
    assert "allow_exploratory" not in program["mission"]

    advisor = Advisor(dataset_id, ["conclude"])
    literature = BlockedLiterature("retryable_failure")
    worker = ResearchProgramWorker(postgres_test_url)
    worker.service = ResearchProgramService(repo, advisor=advisor, literature=literature, experiments=experiments)

    for _ in range(4):
        due(repo, program["program_id"])
        await worker.run_once()

    prog = repo.get(program["project_id"], program["program_id"])
    state = prog["state"]
    cycle = state["cycles"][0]
    # Must NOT have fallback to exploratory
    assert cycle.get("literature_outcome", {}).get("fallback") != "exploratory"
    # Because continue_on_failure is True, it pivoted to next cycle rather than exploring!
    assert cycle.get("literature_outcome", {}).get("outcome") == "infrastructure_skipped"

    # Verify hash replay: creating with ProgramRequest produces identical program_id
    replayed = repo.create(
        program["project_id"],
        actor["actor_id"],
        ProgramRequest(**program["mission"]),
        "program-test",
    )
    assert replayed["program_id"] == program["program_id"]


async def test_cross_cycle_evidence_resolution_and_foreign_rejection(postgres_test_url):
    """Available evidence must aggregate across all program cycles; foreign IDs must be rejected."""
    repo, program, spec, dataset_id, _, _ = setup_program(postgres_test_url)
    service = ResearchProgramService(repo)

    prog = repo.get(program["project_id"], program["program_id"])
    prog["state"]["cycles"] = [
        {
            "number": 1,
            "question": "Question 1",
            "report_version_id": "rep_cycle1_v1",
            "gaps": [{"gap_id": "gap_cycle1_1"}],
            "experiments": [
                {
                    "job_id": "job_cycle1_exp1",
                    "dataset_id": dataset_id,
                    "spec": {"hypothesis": "Hypothesis 1", "method_description": "Method 1"},
                }
            ],
        },
        {
            "number": 2,
            "question": "Question 2",
            "report_version_id": "rep_cycle2_v1",
            "gaps": [{"gap_id": "gap_cycle2_1"}],
            "experiments": [],
        },
    ]

    packet = service.packet(prog)
    evidence_ids = packet["available_evidence_ids"]

    # Must contain evidence from cycle 1 and cycle 2
    assert "rep_cycle1_v1" in evidence_ids
    assert "gap_cycle1_1" in evidence_ids
    assert "job_cycle1_exp1" in evidence_ids
    assert "rep_cycle2_v1" in evidence_ids
    assert "gap_cycle2_1" in evidence_ids

    # Proposal citing cycle 1 experiment must be accepted
    from src.research_programs.schemas import ResearchPlan

    valid_proposal = ResearchPlan(
        action="experiment",
        reason="Follow up on cycle 1",
        evidence_ids=["job_cycle1_exp1"],
    )
    service.record(prog, valid_proposal)
    assert prog["state"]["decisions"][-1]["evidence_ids"] == ["job_cycle1_exp1"]

    # Proposal citing foreign / hallucinated ID must be rejected
    foreign_proposal = ResearchPlan(
        action="experiment",
        reason="Citing foreign ID",
        evidence_ids=["foreign_job_id_999"],
    )
    import pytest

    with pytest.raises(ValueError, match="Decision cites missing or foreign evidence"):
        service.record(prog, foreign_proposal)


async def test_program_control_resume_resets_blocked_state_preserving_errors(postgres_test_url):
    """Resume action must clear blocked_reason and step_failure counter while preserving errors."""
    repo, program, _, _, _, _ = setup_program(postgres_test_url)

    # Put program into blocked state with prior errors
    with session_scope(repo.database_url) as session:
        from src.research_programs.models import ResearchProgram

        row = session.query(ResearchProgram).filter_by(program_id=program["program_id"]).first()
        row.status = "resource_blocked"
        state = copy.deepcopy(row.state_json or {})
        state["blocked_reason"] = "repeated_step_failure"
        state["step_failure"] = {"phase": "plan", "count": 2}
        state["errors"] = [{"phase": "plan", "type": "ValueError", "message": "Test failure"}]
        row.state_json = state
        session.commit()

    # Call control with resume
    updated = repo.control(program["project_id"], program["program_id"], "resume")
    assert updated["status"] == "running"
    state = updated["state"]
    assert "blocked_reason" not in state
    assert "step_failure" not in state
    assert len(state.get("errors", [])) == 1
    assert state["errors"][0]["type"] == "ValueError"


def test_protocol_violation_rejection_and_campaign_filtering():
    """AST check catches unambiguous library aggregations and campaign valid_score filters protocol violations."""
    from src.experiments.evaluation import check_source_only_ast
    from src.research_programs.campaign import valid_score

    bad_code = """
import numpy as np
def predict(train_x, train_y, eval_x, seed):
    eval_medians = np.median(eval_x, axis=0)
    return [0] * len(eval_x)
"""
    ok, msg = check_source_only_ast(bad_code)
    assert not ok
    assert "transductive call" in msg

    good_code = """
import numpy as np
def predict(train_x, train_y, eval_x, seed):
    train_medians = np.median(train_x, axis=0)
    return [0] * len(eval_x)
"""
    ok, _ = check_source_only_ast(good_code)
    assert ok

    # Campaign valid_score must reject protocol_violation
    violating_trial = {
        "job_id": "rjob_bad",
        "result": {
            "quality_status": "protocol_violation",
            "protocol_violation": True,
            "best_round": 1,
            "rounds": [{"round": 1, "status": "valid", "metrics": {"mean": 0.50}}],
        },
    }
    assert valid_score(violating_trial) is None


def test_pointwise_normalization_ast_and_probe_pass():
    """Point-wise normalization by a constant must not be blocked by AST or runtime probe."""
    from src.experiments.evaluation import check_source_only_ast

    norm_code = """
def normalize(x):
    return [[val / 10.0 for val in row] for row in x]

def predict(train_x, train_y, eval_x, seed=0):
    norm_eval = normalize(eval_x)
    return [0] * len(norm_eval)
"""
    ok, err = check_source_only_ast(norm_code)
    assert ok, f"Valid point-wise normalize falsely blocked by AST: {err}"


def test_user_comprehension_runtime_probe_detection():
    """User comprehension computing mean(eval_x) passes AST but is caught by runtime probe suite."""
    from src.experiments.evaluation import check_source_only_ast
    from src.experiments.runner import WRAPPER

    bad_user_code = """
def predict(train_x, train_y, eval_x, seed=0):
    m = sum(x[0] for x in eval_x) / len(eval_x)
    return [1 if x[0] > m else 0 for x in eval_x]
"""
    # 1. AST does not speculate on user variable names/comprehensions
    ok, err = check_source_only_ast(bad_user_code)
    assert ok, "AST should not speculative-block user comprehensions"

    # 2. Runtime probe catches the sample-2 mismatch (single=0 vs batch=1)
    import json
    import subprocess
    import sys

    payload = json.dumps(
        {
            "code": bad_user_code,
            "train_x": [[0], [1], [2]],
            "train_y": [0, 0, 1],
            "eval_x": [[0], [1], [100]],
            "seed": 0,
        }
    )
    proc = subprocess.run(
        [sys.executable, "-c", WRAPPER],
        input=payload,
        text=True,
        capture_output=True,
    )
    assert proc.returncode == 0
    res = json.loads(proc.stdout)
    assert res["protocol_status"] == "violated"
    assert "Protocol violation: batch dependency detected on eval_x" in res["protocol_reason"]
    assert "single-sample prediction at index 2 differs from batch prediction" in res["protocol_reason"]
    assert "[VIOLATED] Protocol violation: batch dependency detected on eval_x" in proc.stderr


def test_inplace_train_mutation_does_not_trigger_false_positive():
    """In-place normalization on train_x during training must not pollute probe calls."""
    import json
    import subprocess
    import sys

    from src.experiments.runner import WRAPPER

    code_inplace = """
def predict(train_x, train_y, eval_x, seed=0):
    for r in train_x:
        r[0] /= 10.0
    c0 = sum(r[0] for r, y in zip(train_x, train_y) if y == 0) / 2.0
    c1 = sum(r[0] for r, y in zip(train_x, train_y) if y == 1) / 1.0
    return [0 if abs(r[0]/10.0 - c0) <= abs(r[0]/10.0 - c1) else 1 for r in eval_x]
"""
    payload = json.dumps(
        {
            "code": code_inplace,
            "train_x": [[0.0], [20.0]],
            "train_y": [0, 1],
            "eval_x": [[5.0], [15.0], [25.0], [35.0]],
            "seed": 0,
            "timeout_seconds": 30,
        }
    )
    proc = subprocess.run(
        [sys.executable, "-c", WRAPPER],
        input=payload,
        text=True,
        capture_output=True,
    )
    assert proc.returncode == 0, f"In-place train mutation falsely failed: {proc.stderr}"
    result = json.loads(proc.stdout)
    assert result["predictions"] == [0, 1, 1, 1]
    assert "duration_seconds" in result
    assert result["protocol_status"] == "passed"
    assert result["protocol_reason"] is None


def test_multiround_repair_protocol_violation_to_valid():
    """Filter test: trial repaired in round 2 produces valid_score."""
    from src.research_programs.campaign import valid_score

    repaired_trial = {
        "job_id": "rjob_repaired_success",
        "result": {
            "quality_status": "valid_exploration",
            "protocol_violation": False,
            "protocol_violation_rounds": [1],
            "best_round": 2,
            "rounds": [
                {
                    "round": 1,
                    "status": "invalid",
                    "error": "Protocol violation: batch dependency detected on eval_x",
                    "protocol_violation": True,
                },
                {
                    "round": 2,
                    "status": "valid",
                    "code": "def predict(...): ...",
                    "metrics": {"mean": 0.452},
                    "protocol_violation": False,
                },
            ],
        },
    }
    score = valid_score(repaired_trial)
    assert score == 0.452


async def test_service_executes_protocol_repair_loop_to_valid_exploration(postgres_test_url):
    """Full execution test of ExperimentService: round 1 violates protocol, round 2 self-corrects."""
    from src.experiments.repository import ExperimentRepository
    from src.experiments.schemas import CodeProposal, DevelopmentDataset, ExperimentRequest, Sample
    from src.experiments.service import ExperimentService
    from src.research_programs.campaign import valid_score
    from src.services.repositories.research_corpus import ResearchContentRepository
    from src.services.repositories.workspace import WorkspaceRepository

    v2 = WorkspaceRepository(postgres_test_url)
    actor = v2.upsert_actor("act_proto_repair", display_name="Repair Tester")
    project = v2.create_project(actor["actor_id"], "Repair test", "Synthetic test")
    version = v2.create_report_version(
        project["project_id"],
        {
            "original_topic": "Topic",
            "papers": [],
            "claims": [],
            "references": [],
            "potential_gaps": [
                {
                    "gap_id": "gap_1",
                    "aspect": "Gap",
                    "scope_statement": "Fixture",
                    "verification_status": "not_refuted_by_counter_search",
                }
            ],
        },
        actor["actor_id"],
        "test",
    )

    dataset = DevelopmentDataset(
        name="test_dev",
        version="v1",
        provenance="synthetic",
        train=[Sample(sample_id=f"tr{i}", features=[float(i)], label=i % 2) for i in range(4)],
        validation=[Sample(sample_id=f"va{i}", features=[float(i + 10)], label=i % 2) for i in range(4)],
    )
    spec = ExperimentRequest(
        report_version_id=version["report_version_id"],
        gap_id="gap_1",
        hypothesis="Testing self repair of transductive violations in multi round loop",
        method_description="Comparing transductive code with repaired inductive nearest centroid",
        dataset=dataset,
        mode="explore",
        max_rounds=2,
        min_improvement=0.01,
        seeds=[1, 2, 3],
    )

    repo = ExperimentRepository(postgres_test_url)
    repo.enqueue(
        project_id=project["project_id"], actor_id=actor["actor_id"], spec=spec, idempotency_key="proto-repair-e2e"
    )
    jobs = ResearchContentRepository(repo.database_url).claim_queued_workflows(
        worker_id="worker-1", job_types={"experiment"}, limit=1
    )
    job = jobs[0]

    code1 = "import numpy as np\ndef predict(train_x, train_y, eval_x, seed=0):\n    m = np.mean(eval_x, axis=0)\n    return [0] * len(eval_x)\n"
    code2 = "def predict(train_x, train_y, eval_x, seed=0):\n    return [1 if x[0] > 2 else 0 for x in eval_x]\n"

    class MockGenerator:
        def __init__(self, codes):
            self.codes = codes
            self.calls = 0

        async def propose(self, spec, source, history):
            code = self.codes[self.calls]
            self.calls += 1
            return CodeProposal(code=code, rationale=f"Round {self.calls}")

    class MockRunner:
        async def resolve_image(self):
            return "dummy_image"

        async def run(self, **kwargs):
            eval_x = kwargs["eval_x"]
            return {"predictions": [1 if x[0] > 2 else 0 for x in eval_x], "stderr": "", "duration_seconds": 0.01}

    service = ExperimentService(repo, generator=MockGenerator([code1, code2]), runner=MockRunner())
    result = await service.run_job(job, "worker-1")

    # Assert round 1 was marked as protocol violation and invalid
    assert result["rounds"][0]["status"] == "invalid"
    assert result["rounds"][0]["protocol_violation"] is True
    assert "Protocol violation" in result["rounds"][0]["error"]
    assert result["protocol_violation_rounds"] == [1]

    # Assert round 2 succeeded and was selected as best
    assert result["rounds"][1]["status"] == "valid"
    assert result["rounds"][1].get("protocol_violation") is not True
    assert result["best_round"] == 2
    assert result["protocol_violation"] is False
    assert result["quality_status"] == "valid_exploration"

    # Assert campaign valid_score accepts the trial
    trial = {"job_id": job["job_id"], "result": result}
    score = valid_score(trial)
    assert score is not None


def test_slow_probe_budget_exhaustion_marks_inconclusive_in_wrapper():
    """Regression test: when probe budget is exhausted before all checks finish,
    wrapper returns protocol_status='inconclusive' and candidate does not pass."""
    import json
    import subprocess
    import sys

    from src.experiments.runner import WRAPPER

    slow_violating_code = """
def predict(train_x, train_y, eval_x, seed=0):
    if len(eval_x) == 1 and eval_x[0][0] == 0:
        import time
        time.sleep(0.3)
    m = sum(x[0] for x in eval_x) / len(eval_x)
    return [1 if x[0] > m else 0 for x in eval_x]
"""
    payload = json.dumps(
        {
            "code": slow_violating_code,
            "train_x": [[0], [1], [2]],
            "train_y": [0, 0, 1],
            "eval_x": [[0], [1], [100]],
            "seed": 0,
            "timeout_seconds": 10,
            "probe_budget": 0.32,  # Budget sufficient for probe 0, but exhausted before probe 1
        }
    )
    proc = subprocess.run(
        [sys.executable, "-c", WRAPPER],
        input=payload,
        text=True,
        capture_output=True,
    )
    assert proc.returncode == 0
    res = json.loads(proc.stdout)
    assert res["protocol_status"] == "inconclusive"
    assert "probe budget exhausted" in res["protocol_reason"] or "probe step timed out" in res["protocol_reason"]
    assert res["predictions"] == [0, 0, 1]


def test_slow_probe_timeout_interrupted_by_timer_in_wrapper():
    """Regression test: a probe hanging or running too long is interrupted by real timer
    and recorded as inconclusive, not allowed to run indefinitely or pass."""
    import json
    import subprocess
    import sys
    import time

    from src.experiments.runner import WRAPPER

    hanging_probe_code = """
def predict(train_x, train_y, eval_x, seed=0):
    if len(eval_x) == 1:
        import time
        time.sleep(5.0)
    return [0] * len(eval_x)
"""
    payload = json.dumps(
        {
            "code": hanging_probe_code,
            "train_x": [[0], [1]],
            "train_y": [0, 1],
            "eval_x": [[0], [1], [2]],
            "seed": 0,
            "timeout_seconds": 10,
            "probe_budget": 0.25,
        }
    )
    t0 = time.monotonic()
    proc = subprocess.run(
        [sys.executable, "-c", WRAPPER],
        input=payload,
        text=True,
        capture_output=True,
    )
    elapsed = time.monotonic() - t0
    assert elapsed < 2.0, f"Probe should have been interrupted around 0.25s, took {elapsed:.2f}s"
    assert proc.returncode == 0
    res = json.loads(proc.stdout)
    assert res["protocol_status"] == "inconclusive"
    assert "timed out" in res["protocol_reason"] or "budget exhausted" in res["protocol_reason"]


async def test_service_marks_inconclusive_round_as_invalid_and_rejects_candidate(postgres_test_url):
    """ExperimentService rejects inconclusive protocol checks: marked invalid, not selected as best,
    and quality_status becomes 'inconclusive'."""
    from src.experiments.repository import ExperimentRepository
    from src.experiments.schemas import CodeProposal, DevelopmentDataset, ExperimentRequest, Sample
    from src.experiments.service import ExperimentService
    from src.research_programs.campaign import valid_score
    from src.services.repositories.research_corpus import ResearchContentRepository
    from src.services.repositories.workspace import WorkspaceRepository

    v2 = WorkspaceRepository(postgres_test_url)
    actor = v2.upsert_actor("act_inconclusive", display_name="Inconclusive Tester")
    project = v2.create_project(actor["actor_id"], "Inconclusive test", "Synthetic test")
    version = v2.create_report_version(
        project["project_id"],
        {
            "original_topic": "Topic",
            "papers": [],
            "claims": [],
            "references": [],
            "potential_gaps": [
                {
                    "gap_id": "gap_inc",
                    "aspect": "Gap",
                    "scope_statement": "Fixture",
                    "verification_status": "not_refuted_by_counter_search",
                }
            ],
        },
        actor["actor_id"],
        "test",
    )

    dataset = DevelopmentDataset(
        name="test_inc_dev",
        version="v1",
        provenance="synthetic",
        train=[Sample(sample_id=f"tr{i}", features=[float(i)], label=i % 2) for i in range(4)],
        validation=[Sample(sample_id=f"va{i}", features=[float(i + 10)], label=i % 2) for i in range(4)],
    )
    spec = ExperimentRequest(
        report_version_id=version["report_version_id"],
        gap_id="gap_inc",
        hypothesis="Testing inconclusive protocol rejection in ExperimentService",
        method_description="Ensuring inconclusive candidates are marked invalid and never selected",
        dataset=dataset,
        mode="explore",
        max_rounds=1,
        min_improvement=0.01,
        seeds=[1, 2, 3],
    )

    repo = ExperimentRepository(postgres_test_url)
    repo.enqueue(project_id=project["project_id"], actor_id=actor["actor_id"], spec=spec, idempotency_key="inc-e2e")
    jobs = ResearchContentRepository(repo.database_url).claim_queued_workflows(
        worker_id="worker-1", job_types={"experiment"}, limit=1
    )
    job = jobs[0]

    code = "def predict(train_x, train_y, eval_x, seed=0):\n    return [0] * len(eval_x)\n"

    class MockGenerator:
        async def propose(self, spec, source, history):
            return CodeProposal(code=code, rationale="Inconclusive proposal")

    class InconclusiveRunner:
        async def resolve_image(self):
            return "dummy_image"

        async def run(self, **kwargs):
            return {
                "predictions": [0] * len(kwargs["eval_x"]),
                "stderr": "[INCONCLUSIVE] Protocol check inconclusive: probe budget exhausted",
                "duration_seconds": 0.05,
                "protocol_status": "inconclusive",
                "protocol_reason": "Protocol check inconclusive: probe budget exhausted (5.0s) before completing all checks",
            }

    service = ExperimentService(repo, generator=MockGenerator(), runner=InconclusiveRunner())
    result = await service.run_job(job, "worker-1")

    # Round must be marked invalid with protocol_status='inconclusive'
    assert result["rounds"][0]["status"] == "invalid"
    assert result["rounds"][0]["protocol_status"] == "inconclusive"
    assert "Protocol check inconclusive" in result["rounds"][0]["error"]
    assert result.get("best_round") is None

    # Quality status must be 'inconclusive'
    assert result["quality_status"] == "inconclusive"

    # Campaign policy must reject this trial
    trial = {"job_id": job["job_id"], "result": result}
    assert valid_score(trial) is None


async def test_advisor_repeated_conclusion_triggers_repair_loop(postgres_test_url, monkeypatch):
    """When advisor repeats a prior cycle conclusion, service requests repair before concluding."""
    repo, program, spec, dataset_id, _, _ = setup_program(
        postgres_test_url,
        completion_policy="budget",
        max_literature_retries=0,
        continue_on_failure=True,
        allow_exploratory=True,
    )
    monkeypatch.setattr(get_settings(), "research_programs_enabled", True)
    monkeypatch.setattr(get_settings(), "research_experiments_enabled", True)

    old_reason = (
        "The exploratory experiments confirmed that differential normalization is mathematically equivalent to z-score."
    )
    with session_scope(postgres_test_url) as session:
        row = session.get(ResearchProgram, program["program_id"])
        st = dict(row.state_json)
        st["decisions"] = list(st.get("decisions", [])) + [
            {
                "action": "conclude",
                "reason": old_reason,
                "evidence_ids": [dataset_id],
            }
        ]
        st["phase"] = "plan"
        st["cycles"] = [
            {
                "number": 1,
                "question": "Can differential normalization improve accuracy?",
                "experiments": [],
                "literature_outcome": {"fallback": "exploratory", "outcome": "unproductive"},
            }
        ]
        row.state_json = st

    class RepeatingAdvisor:
        def __init__(self):
            self.calls = 0

        async def plan(self, packet):
            self.calls += 1
            if self.calls == 1:
                return ResearchPlan(
                    action="conclude",
                    reason=old_reason,
                    evidence_ids=[dataset_id],
                )
            return ResearchPlan(
                action="experiment",
                reason="Now proposing an RBF kernel mapping for non-linear drift compensation",
                baseline_differentiation="Maps input features into non-linear Hilbert space unlike linear nearest centroid",
                evidence_ids=[dataset_id],
                dataset_id=dataset_id,
                hypothesis="Kernel mapping improves accuracy",
                method_description="Apply RBF kernel before centroid fitting",
            )

    advisor = RepeatingAdvisor()
    service = ResearchProgramService(repo, advisor=advisor)

    due(repo, program["program_id"])
    lease = repo.claim()
    await service.tick(lease)

    updated = repo.get(program["project_id"], program["program_id"])
    cycle = updated["state"]["cycles"][0]

    assert advisor.calls == 2
    assert cycle.get("plan_repairs") == 1
    policy_events = updated["state"].get("policy_events", [])
    assert any(e.get("effective") == "repair_plan" for e in policy_events)
    assert updated["state"]["phase"] == "experiment_dispatch"
    assert len(cycle["experiments"]) == 1
    assert cycle["experiments"][0]["baseline_differentiation"] != ""


async def test_mission_configures_classification_split_and_cpu_ml_experiment(postgres_test_url):
    repo, program, spec, dataset_id, experiments, actor = setup_program(
        postgres_test_url,
        completion_policy="budget",
        max_literature_retries=0,
        continue_on_failure=True,
        allow_exploratory=True,
        experiment_schema_version="classification_split",
        baseline="rbf_svm",
        fit_timeout_seconds=120,
        predict_timeout_seconds=45,
        probe_timeout_seconds=20,
    )
    advisor = Advisor(dataset_id, ["conclude"])
    literature = BlockedLiterature("unproductive", diagnostics=ASSESSED_ZERO_DIRECT)
    service = ResearchProgramService(repo, advisor=advisor, literature=literature, experiments=experiments)

    # scope -> literature_dispatch -> literature_wait -> plan -> experiment_dispatch
    for _ in range(5):
        due(repo, program["program_id"])
        lease = repo.claim()
        if lease:
            await service.tick(lease)

    state = repo.get(program["project_id"], program["program_id"])["state"]
    assert state["phase"] == "experiment_wait"
    exp = state["cycles"][0]["experiments"][0]
    spec_dict = exp["spec"]
    assert spec_dict["schema_version"] == "classification_split"
    assert spec_dict["runtime_profile"] == "cpu_ml"
    assert spec_dict["candidate_interface"] == "fit_predict_split"
    assert spec_dict["baseline"] == "rbf_svm"
    assert spec_dict["fit_timeout_seconds"] == 120
    assert spec_dict["predict_timeout_seconds"] == 45
    assert spec_dict["probe_timeout_seconds"] == 20

    # Verify the child experiment actually enqueued into experiments repo
    enqueued_job = experiments.get(project_id=program["project_id"], job_id=exp["job_id"])
    assert enqueued_job is not None
    assert enqueued_job["spec"]["schema_version"] == "classification_split"
    assert enqueued_job["spec"]["runtime_profile"] == "cpu_ml"
    assert enqueued_job["spec"]["candidate_interface"] == "fit_predict_split"
    assert enqueued_job["spec"]["baseline"] == "rbf_svm"


def test_program_request_validation_rejects_incompatible_configs():
    import pytest
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match="classification_single does not support ML baseline"):
        ProgramRequest(
            objective="Evaluate test objective that is long enough.",
            scope="Scope that is long enough for test.",
            experiment_schema_version="classification_single",
            baseline="logistic_regression",
        )

    with pytest.raises(ValidationError, match="classification_single does not support runtime_profile='cpu_ml'"):
        ProgramRequest(
            objective="Evaluate test objective that is long enough.",
            scope="Scope that is long enough for test.",
            experiment_schema_version="classification_single",
            runtime_profile="cpu_ml",
        )

    with pytest.raises(ValidationError, match="classification_split requires candidate_interface='fit_predict_split'"):
        ProgramRequest(
            objective="Evaluate test objective that is long enough.",
            scope="Scope that is long enough for test.",
            experiment_schema_version="classification_split",
            candidate_interface="predict_single",
        )

    # budget: experiments_per_question cannot exceed max_experiments
    with pytest.raises(ValidationError, match="cannot exceed max_experiments"):
        ProgramRequest(
            objective="Evaluate test objective that is long enough.",
            scope="Scope that is long enough for test.",
            experiments_per_question=5,
            max_experiments=2,
        )

    # timeouts: probe_timeout_seconds cannot exceed predict_timeout_seconds
    with pytest.raises(ValidationError, match="cannot exceed predict_timeout_seconds"):
        ProgramRequest(
            objective="Evaluate test objective that is long enough.",
            scope="Scope that is long enough for test.",
            predict_timeout_seconds=20,
            probe_timeout_seconds=30,
        )


def test_program_repository_create_validates_baseline_dataset(postgres_test_url):
    import pytest

    repo = ProgramRepository(postgres_test_url)
    req = ProgramRequest(
        objective="Evaluate test objective that is long enough.",
        scope="Scope that is long enough for test.",
        baseline_dataset_id="non_existent_dataset_12345",
    )
    with pytest.raises(ValueError, match="Dataset is not in the project catalog"):
        repo.create("prj_test_123", "actor_test", req, "key-test-missing-ds")


async def test_program_baseline_phase_executes_v2_sandbox(postgres_test_url):
    repo, program, spec, dataset_id, experiments, actor = setup_program(
        postgres_test_url,
        baseline_dataset_id=True,
        experiment_schema_version="classification_split",
        runtime_profile="cpu_ml",
        candidate_interface="fit_predict_split",
        baseline="nearest_centroid",
    )
    advisor = Advisor(dataset_id, ["conclude"])
    literature = BlockedLiterature("unproductive")
    service = ResearchProgramService(repo, advisor=advisor, literature=literature, experiments=experiments)

    # Verify initial phase is baseline
    init_state = repo.get(program["project_id"], program["program_id"])["state"]
    assert init_state["phase"] == "baseline"

    # Tick baseline phase
    lease = repo.claim()
    assert lease is not None
    await service.tick(lease)

    after_state = repo.get(program["project_id"], program["program_id"])["state"]
    assert after_state["phase"] == "scope"
    base_res = after_state["baseline_result"]
    assert base_res is not None
    assert base_res["baseline_type"] == "nearest_centroid"
    assert base_res["runtime_profile"] == "cpu_ml"
    assert "image_id" in base_res
    assert base_res["protocol_status"] == "passed"
    assert "accuracy" in base_res["validation_metrics"]
