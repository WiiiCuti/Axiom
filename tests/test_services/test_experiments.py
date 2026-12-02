"""Real persistence and loop contracts; Docker tests are explicitly opted in."""

from __future__ import annotations

import asyncio
import copy
import json
import os
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from src.db.models import WorkspaceReportVersion
from src.db.research_models import ResearchWorkflowJob
from src.db.session import session_scope
from src.experiments.codegen import CodeGenerator
from src.experiments.decision import decide
from src.experiments.evaluation import accuracy
from src.experiments.repository import ExperimentRepository, LeaseLostError
from src.experiments.runner import DockerRunner, SandboxError
from src.experiments.schemas import CodeProposal, ExperimentPlanRequest, ExperimentRequest, HypothesisDraft
from src.experiments.service import ExperimentService
from src.services.repositories.research_corpus import ResearchContentRepository
from src.services.repositories.workspace import WorkspaceRepository

GOOD_CODE = "def predict(train_x, train_y, eval_x, seed):\n    return [int(x[0] > 0) for x in eval_x]\n"


def request_values():
    def rows(prefix, values):
        return [{"sample_id": f"{prefix}{i}", "features": [x], "label": int(x > 0)} for i, x in enumerate(values)]

    return {
        "report_version_id": "unused",
        "gap_id": "gap_1",
        "hypothesis": "A sign classifier outperforms a majority baseline on these supplied data.",
        "method_description": "Learn a decision boundary from the numeric training features.",
        "dataset": {
            "name": "synthetic-sign",
            "version": "1",
            "provenance": "Synthetic integration fixture, not a research result",
            "train": rows("tr", [-5, -3, -1, 1, 3, 5]),
            "validation": rows("va", [-4, -2, 2, 4]),
            "test": rows("te", [-6, -0.5, 0.5, 6]),
        },
        "max_rounds": 3,
    }


def setup_run(url, *, gap_status="not_refuted_by_counter_search", changes=None):
    v2 = WorkspaceRepository(url)
    actor = v2.upsert_actor("act_experiments", display_name="Experiment Tester")
    project = v2.create_project(actor["actor_id"], "Experiment test", "Synthetic test only")
    version = v2.create_report_version(
        project["project_id"],
        {
            "original_topic": "Synthetic classification test",
            "papers": [],
            "claims": [],
            "references": [],
            "potential_gaps": [
                {
                    "gap_id": "gap_1",
                    "aspect": "Synthetic test gap",
                    "scope_statement": "Fixture only",
                    "verification_status": gap_status,
                }
            ],
        },
        actor["actor_id"],
        "test",
    )
    values = request_values() | {"report_version_id": version["report_version_id"]} | (changes or {})
    return ExperimentRepository(url), project, actor, ExperimentRequest.model_validate(values)


def enqueue_and_claim(repo, project, actor, spec):
    queued = repo.enqueue(
        project_id=project["project_id"], actor_id=actor["actor_id"], spec=spec, idempotency_key="run-1"
    )
    jobs = ResearchContentRepository(repo.database_url).claim_queued_workflows(
        worker_id="worker-1", job_types={"experiment"}, limit=1
    )
    assert jobs[0]["job_id"] == queued["job_id"]
    return jobs[0]


class Generator:
    def __init__(self, codes=None):
        self.codes = codes or [GOOD_CODE]
        self.histories = []

    async def propose(self, spec, source, history):
        self.histories.append(copy.deepcopy(history))
        return CodeProposal(
            code=self.codes[min(len(self.histories) - 1, len(self.codes) - 1)], rationale="Test proposal"
        )


class Runner:
    def __init__(self):
        self.calls = []

    async def resolve_image(self):
        return "sha256:" + "a" * 64

    async def run(self, **values):
        self.calls.append(values)
        assert "eval_y" not in values and "test" not in values and "label" not in values
        if values["code"] == "broken":
            raise SandboxError("SyntaxError from fixture")
        predictions = [0 if values["code"] == "majority" else int(x[0] > 0) for x in values["eval_x"]]
        res = {"predictions": predictions, "stderr": ""}
        if values.get("fit_timeout") is not None:
            res["fit_seconds"] = 0.05
            res["predict_seconds"] = 0.01
            res["protocol_status"] = "passed"
        return res


@pytest.mark.parametrize(
    "case", ["duplicate_id", "duplicate_features", "nan", "dimensions", "unknown_class", "seed", "bool_label"]
)
def test_invalid_experiment_inputs(case):
    values = request_values()
    if case == "duplicate_id":
        values["dataset"]["test"][0]["sample_id"] = "tr0"
    elif case == "duplicate_features":
        values["dataset"]["test"][0]["features"] = [-5]
    elif case == "nan":
        values["dataset"]["train"][0]["features"] = [float("nan")]
    elif case == "dimensions":
        values["dataset"]["train"][0]["features"] = [1, 2]
    elif case == "unknown_class":
        values["dataset"]["test"][0]["label"] = 3
    elif case == "seed":
        values["seeds"] = [1, 1, 2]
    else:
        values["dataset"]["train"][0]["label"] = True
    with pytest.raises(ValidationError):
        ExperimentRequest.model_validate(values)


def test_metrics_reject_short_and_unknown_predictions():
    spec = ExperimentRequest.model_validate(request_values())
    with pytest.raises(ValueError, match="count"):
        accuracy([1], spec.dataset.test, {0, 1})
    with pytest.raises(ValueError, match="outside"):
        accuracy([8] * 4, spec.dataset.test, {0, 1})
    assert decide(score=0.4, baseline=0.5, min_improvement=0.01, rounds=3, limit=3) == "round_limit"


def test_enqueue_is_idempotent_and_source_is_project_scoped(postgres_test_url):
    repo, project, actor, spec = setup_run(postgres_test_url)
    args = {
        "project_id": project["project_id"],
        "actor_id": actor["actor_id"],
        "spec": spec,
        "idempotency_key": "run-1",
    }
    first = repo.enqueue(**args)
    assert repo.enqueue(**args) == first
    with pytest.raises(ValueError, match="Idempotency"):
        repo.enqueue(**(args | {"spec": spec.model_copy(update={"max_rounds": 2})}))
    assert repo.get(project_id="another-project", job_id=first["job_id"]) is None
    with pytest.raises(ValueError, match="belong"):
        repo.enqueue(**(args | {"project_id": "another-project", "idempotency_key": "other"}))


@pytest.mark.parametrize(
    "status", ["under_sampled", "counter_search_incomplete", "counter_evidence_candidate", "grounded"]
)
def test_unready_gap_is_not_promoted_to_executable_experiment(postgres_test_url, status):
    repo, project, actor, spec = setup_run(postgres_test_url, gap_status=status)
    with pytest.raises(ValueError, match="not-refuted"):
        enqueue_and_claim(repo, project, actor, spec)


async def test_repair_then_success_records_test_without_mutating_report(postgres_test_url):
    repo, project, actor, spec = setup_run(postgres_test_url)
    job = enqueue_and_claim(repo, project, actor, spec)
    with session_scope(postgres_test_url) as session:
        before = session.get(WorkspaceReportVersion, spec.report_version_id).report_json
    generator, runner = Generator(["broken", GOOD_CODE]), Runner()
    result = await ExperimentService(repo, generator=generator, runner=runner).run_job(job, "worker-1")
    assert result["quality_status"] == "valid_result"
    assert result["best_round"] == 2
    assert result["rounds"][0]["decision"] == "repair"
    assert "SyntaxError" in generator.histories[1][0]["error"]
    assert result["final_test"]["metrics"]["mean"] == 1
    assert result["final_test"]["baseline_accuracy"] == 0.5
    assert len(runner.calls) == 7  # failed first seed, three validation, three final test
    assert repo.get(project_id=project["project_id"], job_id=job["job_id"])["status"] == "completed"
    with session_scope(postgres_test_url) as session:
        assert session.get(WorkspaceReportVersion, spec.report_version_id).report_json == before


async def test_negative_result_is_retained_and_stops_at_budget(postgres_test_url):
    repo, project, actor, spec = setup_run(postgres_test_url)
    job = enqueue_and_claim(repo, project, actor, spec)
    generator = Generator(["majority"])
    result = await ExperimentService(repo, generator=generator, runner=Runner()).run_job(job, "worker-1")
    assert len(generator.histories) == spec.max_rounds
    assert result["stop_reason"] == "round_limit"
    assert result["quality_status"] == "valid_result"
    assert result["final_test"]["target_met"] is False


async def test_best_validated_code_survives_a_later_bad_round(postgres_test_url):
    repo, project, actor, spec = setup_run(postgres_test_url, changes={"min_improvement": 0.9, "max_rounds": 2})
    job = enqueue_and_claim(repo, project, actor, spec)
    runner = Runner()
    result = await ExperimentService(repo, generator=Generator([GOOD_CODE, "broken"]), runner=runner).run_job(
        job, "worker-1"
    )
    assert result["best_round"] == 1
    assert all(c["code"] == GOOD_CODE for c in runner.calls[-3:])


async def test_interrupted_round_consumes_budget_on_resume(postgres_test_url):
    repo, project, actor, spec = setup_run(postgres_test_url, changes={"max_rounds": 1})
    job = enqueue_and_claim(repo, project, actor, spec)
    state = repo.get(project_id=project["project_id"], job_id=job["job_id"])["state"]
    state["rounds"] = [{"round": 1, "status": "running"}]
    repo.checkpoint(job=job, worker_id="worker-1", state=state)
    generator = Generator()
    result = await ExperimentService(repo, generator=generator, runner=Runner()).run_job(job, "worker-1")
    assert result["stop_reason"] == "no_valid_experiment"
    assert generator.histories == []


async def test_interrupted_final_test_is_never_rerun(postgres_test_url):
    repo, project, actor, spec = setup_run(postgres_test_url)
    job = enqueue_and_claim(repo, project, actor, spec)
    state = repo.get(project_id=project["project_id"], job_id=job["job_id"])["state"]
    state["phase"] = "test_started"
    repo.checkpoint(job=job, worker_id="worker-1", state=state)
    runner = Runner()
    result = await ExperimentService(repo, generator=Generator(), runner=runner).run_job(job, "worker-1")
    assert result["stop_reason"] == "final_test_interrupted"
    assert runner.calls == []


def test_expired_and_stale_workers_cannot_write_or_requeue(postgres_test_url):
    repo, project, actor, spec = setup_run(postgres_test_url)
    job = enqueue_and_claim(repo, project, actor, spec)
    with pytest.raises(LeaseLostError):
        repo.checkpoint(job=job, worker_id="another-worker", error="bad")
    with session_scope(postgres_test_url) as session:
        session.get(ResearchWorkflowJob, job["job_id"]).lease_expires_at = datetime.now(UTC) - timedelta(seconds=1)
    with pytest.raises(LeaseLostError):
        repo.checkpoint(job=job, worker_id="worker-1")
    content = ResearchContentRepository(postgres_test_url)
    content.requeue_expired_workflows(job_types={"experiment"})
    next_job = content.claim_queued_workflows(worker_id="worker-2", job_types={"experiment"}, limit=1)[0]
    assert next_job["attempt"] == 2
    with pytest.raises(LeaseLostError):
        repo.checkpoint(job=job, worker_id="worker-1", error="late failure")
    repo.checkpoint(job=next_job, worker_id="worker-2", error="infrastructure unavailable")
    assert repo.get(project_id=project["project_id"], job_id=job["job_id"])["status"] == "failed"


async def test_codegen_does_not_send_holdout_rows_to_llm(monkeypatch):
    spec = ExperimentRequest.model_validate(request_values())
    captured = {}

    async def generate(prompt, schema, inputs, **kwargs):
        captured.update(json.loads(inputs["context"]))
        return SimpleNamespace(value=CodeProposal(code=GOOD_CODE, rationale="test"))

    monkeypatch.setattr("src.services.llm.generate_structured", generate)
    await CodeGenerator().propose(spec, {"aspect": "a gap"}, [])
    assert captured["dataset"]["training_rows"] == 6
    assert "train" not in captured["dataset"]
    assert "test" not in captured["dataset"] and "validation" not in captured["dataset"]


@pytest.mark.parametrize("suitable", [True, False])
async def test_gap_planner_can_decline_an_unsuitable_dataset(monkeypatch, suitable):
    async def generate(prompt, schema, inputs, **kwargs):
        context = json.loads(inputs["context"])
        assert "test" not in context["dataset"]
        return SimpleNamespace(
            value=HypothesisDraft(
                hypothesis="The proposed method improves accuracy on the supplied dataset.",
                method_description="Implement a threshold classifier using the training features.",
                suitable_for_dataset=suitable,
                rationale="Test suitability decision",
                limitations=["Fixture only"],
            )
        )

    monkeypatch.setattr("src.services.llm.generate_structured", generate)
    values = request_values()
    request = ExperimentPlanRequest(**{k: values[k] for k in ("report_version_id", "gap_id", "dataset")})
    result = await CodeGenerator().plan(request, {"aspect": "classification"})
    if suitable:
        assert ExperimentRequest.model_validate(result["experiment_request"]).gap_id == "gap_1"
    else:
        assert result["status"] == "needs_data_or_scope" and result["experiment_request"] is None


async def test_api_requires_membership_flag_and_idempotency(client, postgres_test_url, monkeypatch):
    from src.api.routers.workspace import current_actor
    from src.config import get_settings
    from src.main import app

    repo, project, actor, spec = setup_run(postgres_test_url)
    monkeypatch.setattr(get_settings(), "research_experiments_enabled", True)
    app.dependency_overrides[current_actor] = lambda: actor
    url = f"/api/v1/projects/{project['project_id']}/experiments"
    try:
        response = await client.post(url, json=spec.model_dump(mode="json"))
        assert response.status_code == 422
        response = await client.post(url, json=spec.model_dump(mode="json"), headers={"Idempotency-Key": "api-run"})
        assert response.status_code == 202
        job_id = response.json()["job_id"]
        assert (await client.get(f"{url}/{job_id}")).status_code == 200
        metrics_resp = await client.get(f"{url}/metrics")
        assert metrics_resp.status_code == 200
        assert metrics_resp.json()["total_runs"] >= 1
        outsider = WorkspaceRepository(postgres_test_url).upsert_actor("outsider", display_name="Outsider")
        app.dependency_overrides[current_actor] = lambda: outsider
        assert (await client.get(f"{url}/{job_id}")).status_code in (403, 404)
        response = await client.post(url, json=spec.model_dump(mode="json"), headers={"Idempotency-Key": "denied"})
        assert response.status_code in (403, 404)
        app.dependency_overrides[current_actor] = lambda: actor
        monkeypatch.setattr(get_settings(), "research_experiments_enabled", False)
        assert (await client.get(f"{url}/{job_id}")).status_code == 404
    finally:
        app.dependency_overrides.pop(current_actor, None)


async def test_experiment_observability_and_operational_metrics(postgres_test_url, monkeypatch, client, caplog):
    import logging

    from src.api.routers.workspace import current_actor
    from src.config import get_settings
    from src.main import app
    from src.workers.experiment_worker import ExperimentWorker

    caplog.set_level(logging.INFO, logger="axiom.trace")
    monkeypatch.setattr(get_settings(), "research_experiments_enabled", True)

    repo, project, actor, spec = setup_run(postgres_test_url)
    app.dependency_overrides[current_actor] = lambda: actor
    try:
        url = f"/api/v1/projects/{project['project_id']}/experiments"
        resp = await client.post(url, json=spec.model_dump(mode="json"), headers={"Idempotency-Key": "obs-test"})
        assert resp.status_code == 202
        job_id = resp.json()["job_id"]

        worker = ExperimentWorker(postgres_test_url)
        worker.service.generator, worker.service.runner = Generator(), Runner()
        claimed = await worker.run_once()
        assert claimed == 1

        events = [record.message for record in caplog.records]
        assert any("operation=experiment_api event=enqueued" in e and f"job_id={job_id}" in e for e in events)
        assert any("operation=experiment_workflow event=started" in e for e in events)
        assert any("operation=experiment_workflow event=completed" in e for e in events)
        assert any("operation=experiment_job event=started" in e for e in events)
        assert any("operation=experiment_job event=completed" in e for e in events)
        assert any("operation=experiment_round event=started" in e for e in events)
        assert any("operation=experiment_round event=evaluated" in e for e in events)
        assert any("operation=experiment_codegen event=completed" in e for e in events)
        assert any("operation=experiment_final_test event=started" in e for e in events)
        assert any("operation=experiment_final_test event=completed" in e for e in events)

        metrics = repo.metrics(project_id=project["project_id"])
        assert metrics["total_runs"] >= 1
        assert metrics["completed_runs"] >= 1
        assert metrics["status_counts"]["completed"] >= 1
        assert metrics["avg_rounds"] > 0

        metrics_resp = await client.get(f"{url}/metrics")
        assert metrics_resp.status_code == 200
        api_metrics = metrics_resp.json()
        assert api_metrics["total_runs"] == metrics["total_runs"]
        assert api_metrics["completed_runs"] == metrics["completed_runs"]
    finally:
        app.dependency_overrides.pop(current_actor, None)


async def test_dedicated_worker_claims_and_completes_only_experiment_jobs(postgres_test_url, monkeypatch):
    from src.config import get_settings
    from src.workers.experiment_worker import ExperimentWorker

    repo, project, actor, spec = setup_run(postgres_test_url)
    queued = repo.enqueue(
        project_id=project["project_id"], actor_id=actor["actor_id"], spec=spec, idempotency_key="worker"
    )
    monkeypatch.setattr(get_settings(), "research_experiments_enabled", True)
    worker = ExperimentWorker(postgres_test_url)
    worker.service.generator, worker.service.runner = Generator(), Runner()
    assert await worker.run_once() == 1
    assert repo.get(project_id=project["project_id"], job_id=queued["job_id"])["status"] == "completed"
    assert await worker.run_once() == 0


async def test_worker_infrastructure_failure_is_bounded_and_durable(postgres_test_url, monkeypatch):
    from src.config import get_settings
    from src.workers.experiment_worker import ExperimentWorker

    repo, project, actor, spec = setup_run(postgres_test_url)
    queued = repo.enqueue(
        project_id=project["project_id"], actor_id=actor["actor_id"], spec=spec, idempotency_key="worker"
    )
    monkeypatch.setattr(get_settings(), "research_experiments_enabled", True)
    worker = ExperimentWorker(postgres_test_url)

    class UnavailableRunner:
        async def resolve_image(self):
            raise SandboxError("Docker is unavailable")

    worker.service.runner = UnavailableRunner()
    assert await worker.run_once() == 1
    assert repo.get(project_id=project["project_id"], job_id=queued["job_id"])["status"] == "queued"
    assert await worker.run_once() == 1
    assert repo.get(project_id=project["project_id"], job_id=queued["job_id"])["status"] == "failed"
    assert await worker.run_once() == 0


def test_project_deletion_removes_experiment_dependencies_and_fences_worker(postgres_test_url):
    repo, project, actor, spec = setup_run(postgres_test_url)
    job = enqueue_and_claim(repo, project, actor, spec)
    WorkspaceRepository(postgres_test_url).delete_project(project["project_id"])
    assert repo.get(project_id=project["project_id"], job_id=job["job_id"]) is None
    with pytest.raises(LeaseLostError):
        repo.checkpoint(job=job, worker_id="worker-1")


def test_docker_command_has_no_host_or_network_access():
    command = DockerRunner().command("test", "sha256:" + "a" * 64, 30)
    for flag in (
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--user=65534:65534",
        "--pids-limit=32",
        "--memory=256m",
        "--pull=never",
    ):
        assert flag in command
    assert "--volume" not in command and "--mount" not in command and "--env" not in command


def test_legacy_experiment_request_replay_hash_compatible(postgres_test_url):
    """A legacy job enqueued before schema additions (source_kind, program_id, plan_identity, novelty_status)
    must successfully replay with new ExperimentRequest using the same idempotency key."""
    from src.services.repositories.research_corpus import canonical_json, new_id, sha256

    repo, project, actor, spec = setup_run(postgres_test_url)
    values = spec.model_dump(mode="json")

    # Calculate legacy input hash (before exploratory schema additions)
    legacy_values = {
        k: v for k, v in values.items() if k not in ("source_kind", "program_id", "plan_identity", "novelty_status")
    }
    legacy_hash = sha256(canonical_json(legacy_values))

    # Insert a job into the DB with this legacy input_hash directly
    job_id = new_id("rjob")
    with session_scope(postgres_test_url) as session:
        session.add(
            ResearchWorkflowJob(
                job_id=job_id,
                project_id=project["project_id"],
                requested_by=actor["actor_id"],
                job_type="experiment",
                dedupe_key=legacy_hash,
                input_hash=legacy_hash,
                input_json={"report_version_id": spec.report_version_id, "gap_id": spec.gap_id},
                status="completed",
                checkpoint_thread_id=f"experiment:{job_id}",
                idempotency_key="legacy-key-1",
                max_attempts=2,
            )
        )

    # Replaying with new ExperimentRequest and the same idempotency key MUST succeed!
    replay = repo.enqueue(
        project_id=project["project_id"],
        actor_id=actor["actor_id"],
        spec=spec,
        idempotency_key="legacy-key-1",
    )
    assert replay["job_id"] == job_id
    assert replay["status"] == "completed"

    # But if someone mutates a core field (like hypothesis), it is rejected as a different request
    mutated = values.copy()
    mutated["hypothesis"] = "A completely different hypothesis for this integration test."
    with pytest.raises(ValueError, match="already used for a different request"):
        repo.enqueue(
            project_id=project["project_id"],
            actor_id=actor["actor_id"],
            spec=ExperimentRequest(**mutated),
            idempotency_key="legacy-key-1",
        )


async def test_duplicate_round_reuses_metrics_and_skips_runner(postgres_test_url):
    repo, project, actor, spec = setup_run(postgres_test_url, changes={"max_rounds": 2})
    job = enqueue_and_claim(repo, project, actor, spec)
    runner = Runner()
    gen = Generator(["majority", "majority"])
    result = await ExperimentService(repo, generator=gen, runner=runner).run_job(job, "worker-1")
    assert len(result["rounds"]) == 2
    assert result["rounds"][0]["status"] == "valid"
    assert result["rounds"][1]["status"] == "valid"
    assert result["rounds"][1].get("duplicate_of") == 1
    assert result["rounds"][1]["executions"] == []
    assert len(result["rounds"][0]["executions"]) == 3
    assert result["rounds"][1]["diagnostics"]["accuracy"] == result["rounds"][0]["diagnostics"]["accuracy"]
    assert result["rounds"][1]["diagnostics"]["macro_f1"] == result["rounds"][0]["diagnostics"]["macro_f1"]
    assert "redundancy" in result["rounds"][1]["diagnostics"]
    val_features = [r.features for r in spec.dataset.validation]
    round_calls = [c for c in runner.calls if c["eval_x"] == val_features]
    # Exactly 3 calls from Round 1 (3 seeds), 0 calls from Round 2 because it was skipped!
    assert len(round_calls) == 3
    # Total calls is 6 (3 for round 1 validation + 3 for best round final test)
    assert len(runner.calls) == 6


async def test_ast_equivalent_round_detected_as_duplicate(postgres_test_url):
    code1 = "def predict(train_x, train_y, eval_x, seed):\n    return [0] * len(eval_x)\n"
    code2 = "# A comment\ndef predict(train_x, train_y, eval_x, seed):\n\n    # Another comment\n    return [0] * len(eval_x)\n"
    repo, project, actor, spec = setup_run(postgres_test_url, changes={"max_rounds": 2, "min_improvement": 0.9})
    job = enqueue_and_claim(repo, project, actor, spec)
    runner = Runner()
    gen = Generator([code1, code2])
    result = await ExperimentService(repo, generator=gen, runner=runner).run_job(job, "worker-1")
    assert len(result["rounds"]) == 2
    assert result["rounds"][1].get("duplicate_of") == 1


docker_only = pytest.mark.skipif(
    os.getenv("AXIOM_TEST_DOCKER") != "1", reason="Set AXIOM_TEST_DOCKER=1 for real Docker execution"
)


@docker_only
async def test_real_docker_full_loop(postgres_test_url):
    repo, project, actor, spec = setup_run(postgres_test_url)
    job = enqueue_and_claim(repo, project, actor, spec)
    result = await ExperimentService(repo, generator=Generator(["broken", GOOD_CODE]), runner=DockerRunner()).run_job(
        job, "worker-1"
    )
    assert result["best_round"] == 2
    assert result["final_test"]["metrics"]["per_seed"] == [1.0, 1.0, 1.0]
    assert result["rounds"][0]["status"] == "invalid"


@docker_only
@pytest.mark.parametrize(
    "code",
    [
        "def predict(**kwargs):\n    while True: pass",
        "def predict(**kwargs):\n    while True: print('x'*10000)",
        "def predict(**kwargs):\n    return {'accuracy': 1.0}",
        "def predict(**kwargs):\n    open('/escape', 'w').write('x')",
        "def predict(**kwargs):\n    import socket\n    socket.create_connection(('1.1.1.1', 443), timeout=1)",
    ],
)
async def test_real_docker_rejects_timeout_flood_fake_metrics_writes_and_network(code):
    runner = DockerRunner()
    image = await runner.resolve_image()
    with pytest.raises((SandboxError, ValidationError)):
        await asyncio.wait_for(
            runner.run(
                code=code, train_x=[[-1], [1]], train_y=[0, 1], eval_x=[[2]], seed=11, image_id=image, timeout_seconds=2
            ),
            25,
        )


@pytest.mark.external
@docker_only
@pytest.mark.skipif(os.getenv("AXIOM_TEST_LIVE_LLM") != "1", reason="Explicit live-model opt-in required")
async def test_live_model_generates_code_and_real_docker_measures_it(postgres_test_url):
    repo, project, actor, spec = setup_run(postgres_test_url, changes={"max_rounds": 1})
    job = enqueue_and_claim(repo, project, actor, spec)
    result = await ExperimentService(repo).run_job(job, "worker-1")
    assert result["quality_status"] == "valid_result", result
    assert len(result["rounds"]) == 1
    assert len(result["final_test"]["executions"]) == 3


def test_schema_version_roundtrip_v1_and_v2():
    v1_spec = ExperimentRequest(**request_values())
    assert v1_spec.schema_version == "classification_single"
    assert v1_spec.runtime_profile == "cpu_stdlib"
    assert v1_spec.candidate_interface == "predict_single"
    assert v1_spec.effective_fit_timeout == 30
    assert v1_spec.effective_predict_timeout == 30
    assert not v1_spec.is_split_runner

    dumped_v1 = v1_spec.model_dump(mode="json")
    reloaded_v1 = ExperimentRequest.model_validate(dumped_v1)
    assert reloaded_v1 == v1_spec

    split_vals = request_values()
    split_vals["schema_version"] = "classification_split"
    split_vals["runtime_profile"] = "cpu_ml"
    split_vals["candidate_interface"] = "fit_predict_split"
    split_vals["fit_timeout_seconds"] = 120
    split_vals["predict_timeout_seconds"] = 45
    split_vals["probe_timeout_seconds"] = 20
    v2_spec = ExperimentRequest(**split_vals)
    assert v2_spec.is_split_runner
    assert v2_spec.effective_fit_timeout == 120
    assert v2_spec.effective_predict_timeout == 45
    assert v2_spec.effective_probe_timeout == 20

    dumped_v2 = v2_spec.model_dump(mode="json")
    reloaded_v2 = ExperimentRequest.model_validate(dumped_v2)
    assert reloaded_v2 == v2_spec

    # Inconsistent combinations raise ValueError / ValidationError
    with pytest.raises(ValidationError):
        bad = split_vals.copy()
        bad["runtime_profile"] = "cpu_stdlib"
        ExperimentRequest(**bad)

    with pytest.raises(ValidationError):
        bad = split_vals.copy()
        bad["candidate_interface"] = "predict_single"
        ExperimentRequest(**bad)

    with pytest.raises(ValidationError):
        bad = request_values()
        bad["schema_version"] = "classification_single"
        bad["runtime_profile"] = "cpu_ml"
        ExperimentRequest(**bad)


def test_docker_runner_v1_v2_command_configuration():
    from src.experiments.runner import WRAPPER_SINGLE, WRAPPER_SPLIT

    runner_v1 = DockerRunner(runtime_profile="cpu_stdlib")
    cmd_v1 = runner_v1.command("v1-test", "sha256:" + "a" * 64, 30)
    assert "--memory=256m" in cmd_v1
    assert WRAPPER_SINGLE in cmd_v1

    runner_v2 = DockerRunner(runtime_profile="cpu_ml")
    cmd_v2 = runner_v2.command("v2-test", "sha256:" + "b" * 64, 60)
    assert "--memory=512m" in cmd_v2
    assert WRAPPER_SPLIT in cmd_v2

    with pytest.raises(ValueError, match="immutable Docker image ID"):
        runner_v2.command("bad-img", "latest", 60)


def test_library_baselines_prediction_and_spec():
    from src.experiments.evaluation import BASELINE_SPECIFICATIONS, baseline_predictions

    spec = ExperimentRequest(**request_values())
    train = spec.dataset.train
    val = spec.dataset.validation

    for b in ("majority_class", "nearest_centroid"):
        assert b in BASELINE_SPECIFICATIONS
        preds = baseline_predictions(train, val, b)
        assert len(preds) == len(val)
        assert all(p in {0, 1} for p in preds)


async def test_experiment_service_v2_routing(postgres_test_url, monkeypatch):
    changes = {
        "schema_version": "classification_split",
        "runtime_profile": "cpu_ml",
        "candidate_interface": "fit_predict_split",
        "fit_timeout_seconds": 90,
        "predict_timeout_seconds": 40,
        "probe_timeout_seconds": 25,
        "max_rounds": 1,
    }
    repo, project, actor, spec = setup_run(postgres_test_url, changes=changes)
    job = enqueue_and_claim(repo, project, actor, spec)
    runner = Runner()
    gen = Generator(
        ["def fit(train_x, train_y, seed):\n    return {}\ndef predict(model, eval_x):\n    return [0]*len(eval_x)\n"]
    )

    class ProfileRunner(Runner):
        def __init__(self, image=None, runtime_profile=None):
            super().__init__()
            self.runtime_profile = runtime_profile
            assert runtime_profile == "cpu_ml"
            assert image is None
            self.calls = runner.calls

    monkeypatch.setattr("src.experiments.service.DockerRunner", ProfileRunner)
    service = ExperimentService(repo, generator=gen)
    result = await service.run_job(job, "worker-1")
    assert result["quality_status"] == "valid_result"
    assert len(result["baseline_evaluation"]["executions"]) == 3
    assert len(result["baseline_test_evaluation"]["executions"]) == 3
    assert len(runner.calls) > 0
    first_call = runner.calls[0]
    assert first_call["fit_timeout"] == 90
    assert first_call["predict_timeout"] == 40
    assert first_call["probe_budget"] == 25.0
    first_exec = result["rounds"][0]["executions"][0]
    assert "fit_seconds" in first_exec
    assert "predict_seconds" in first_exec


@docker_only
async def test_real_docker_v2_fit_predict_and_probes():
    runner = DockerRunner(runtime_profile="cpu_ml")
    image = await runner.resolve_image()

    # 1. Valid fit + predict using scikit-learn
    code_ok = (
        "from sklearn.linear_model import LogisticRegression\n"
        "def fit(train_x, train_y, seed):\n"
        "    m = LogisticRegression(random_state=seed)\n"
        "    m.fit(train_x, train_y)\n"
        "    return m\n"
        "def predict(model, eval_x):\n"
        "    return [int(p) for p in model.predict(eval_x)]\n"
    )
    res = await runner.run(
        code=code_ok,
        train_x=[[0.1, 0.2], [0.3, 0.4], [1.1, 1.2], [1.3, 1.4]],
        train_y=[0, 0, 1, 1],
        eval_x=[[0.2, 0.3], [1.2, 1.3]],
        seed=42,
        image_id=image,
        timeout_seconds=30,
        fit_timeout=10,
        predict_timeout=5,
        probe_budget=5.0,
    )
    assert res["protocol_status"] == "passed"
    assert res["predictions"] == [0, 1]
    assert res["fit_seconds"] is not None and res["predict_seconds"] is not None

    # 2. Protocol violation: batch-dependent predict
    code_transductive = (
        "def fit(train_x, train_y, seed):\n"
        "    return {}\n"
        "def predict(model, eval_x):\n"
        "    return [0] if len(eval_x) == 1 else [1] * len(eval_x)\n"
    )
    res_bad = await runner.run(
        code=code_transductive,
        train_x=[[0.1, 0.2], [0.3, 0.4], [1.1, 1.2], [1.3, 1.4]],
        train_y=[0, 0, 1, 1],
        eval_x=[[0.2, 0.3], [1.2, 1.3], [0.5, 0.5], [0.8, 0.8]],
        seed=42,
        image_id=image,
        timeout_seconds=30,
        fit_timeout=10,
        predict_timeout=5,
        probe_budget=5.0,
    )
    assert res_bad["protocol_status"] == "violated"
    assert "Batch dependency" in res_bad["protocol_reason"]

    # 3. Protocol violation: missing fit or predict
    code_missing = "def only_predict(eval_x):\n    return [0]\n"
    res_missing = await runner.run(
        code=code_missing,
        train_x=[[0.1, 0.2]],
        train_y=[0],
        eval_x=[[0.2, 0.3]],
        seed=42,
        image_id=image,
        timeout_seconds=30,
        fit_timeout=10,
        predict_timeout=5,
        probe_budget=5.0,
    )
    assert res_missing["protocol_status"] == "violated"


@pytest.mark.parametrize("mutation", ["model", "global"])
def test_v2_probe_starts_from_pristine_fitted_state(mutation):
    import subprocess
    import sys

    from src.experiments.runner import WRAPPER_SPLIT

    if mutation == "model":
        code = """def fit(train_x, train_y, seed):
    return {'threshold': None}
def predict(model, eval_x):
    if model['threshold'] is None:
        model['threshold'] = sum(row[0] for row in eval_x) / len(eval_x)
    return [int(row[0] > model['threshold']) for row in eval_x]
"""
    else:
        code = """threshold = None
def fit(train_x, train_y, seed):
    return None
def predict(model, eval_x):
    global threshold
    if threshold is None:
        threshold = sum(row[0] for row in eval_x) / len(eval_x)
    return [int(row[0] > threshold) for row in eval_x]
"""
    payload = dict(code=code, train_x=[[0], [1]], train_y=[0, 1], eval_x=[[0], [1], [100]], seed=11)
    proc = subprocess.run(
        [sys.executable, "-c", WRAPPER_SPLIT], input=json.dumps(payload), text=True, capture_output=True, timeout=5
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["protocol_status"] == "violated"


def test_pre_v2_request_replays_without_reinterpreting_runtime(postgres_test_url):
    from src.services.repositories.research_corpus import canonical_json, sha256

    repo, project, actor, spec = setup_run(postgres_test_url)
    queued = repo.enqueue(
        project_id=project["project_id"], actor_id=actor["actor_id"], spec=spec, idempotency_key="pre-v2"
    )
    values = spec.model_dump(mode="json")
    for field in (
        "runtime_profile",
        "candidate_interface",
        "fit_timeout_seconds",
        "predict_timeout_seconds",
        "probe_timeout_seconds",
    ):
        values.pop(field)
    with session_scope(postgres_test_url) as session:
        job = session.get(ResearchWorkflowJob, queued["job_id"])
        job.input_hash = sha256(canonical_json(values))
    replay = repo.enqueue(
        project_id=project["project_id"],
        actor_id=actor["actor_id"],
        spec=ExperimentRequest(**values),
        idempotency_key="pre-v2",
    )
    assert replay["job_id"] == queued["job_id"]
    values.update(
        schema_version="classification_split", runtime_profile="cpu_ml", candidate_interface="fit_predict_split"
    )
    with pytest.raises(ValueError, match="different request"):
        repo.enqueue(
            project_id=project["project_id"],
            actor_id=actor["actor_id"],
            spec=ExperimentRequest(**values),
            idempotency_key="pre-v2",
        )


@docker_only
@pytest.mark.parametrize("baseline", ["majority_class", "nearest_centroid", "logistic_regression", "rbf_svm"])
async def test_v2_library_baseline_in_sandbox(baseline):
    from src.experiments.baselines import baseline_code

    runner = DockerRunner(runtime_profile="cpu_ml")
    image = await runner.resolve_image()
    result = await runner.run(
        code=baseline_code(baseline),
        train_x=[[-2], [-1], [1], [2]],
        train_y=[0, 0, 1, 1],
        eval_x=[[-3], [3]],
        seed=11,
        image_id=image,
        timeout_seconds=30,
    )
    assert result["protocol_status"] == "passed"
    assert result["predictions"] == ([0, 0] if baseline == "majority_class" else [0, 1])


async def test_confirmation_cannot_upgrade_runtime_protocol(postgres_test_url):
    values = request_values()
    development = copy.deepcopy(values["dataset"])
    development.pop("test")
    repo, project, actor, spec = setup_run(
        postgres_test_url, changes={"mode": "explore", "dataset": development, "max_rounds": 1}
    )
    job = enqueue_and_claim(repo, project, actor, spec)
    await ExperimentService(repo, generator=Generator(), runner=Runner()).run_job(job, "worker-1")
    confirmation = spec.model_dump(mode="json")
    confirmation.update(
        mode="confirm",
        confirmation_of=job["job_id"],
        dataset=values["dataset"],
        schema_version="classification_split",
        runtime_profile="cpu_ml",
        candidate_interface="fit_predict_split",
    )
    with pytest.raises(ValueError, match="preserve the exploration protocol"):
        repo.enqueue(
            project_id=project["project_id"],
            actor_id=actor["actor_id"],
            spec=ExperimentRequest(**confirmation),
            idempotency_key="changed-runtime",
        )


async def test_service_rejects_injected_runner_with_wrong_profile():
    values = request_values() | {
        "schema_version": "classification_split",
        "runtime_profile": "cpu_ml",
        "candidate_interface": "fit_predict_split",
    }
    repo = SimpleNamespace(get=lambda **kwargs: {"spec": values, "state": {}})
    service = ExperimentService(repo, runner=DockerRunner(runtime_profile="cpu_stdlib"))
    with pytest.raises(ValueError, match="runtime profile"):
        await service.run_job({"project_id": "project", "job_id": "job"}, "worker")
