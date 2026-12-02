"""Opt-in live LLM + real Docker benchmark; always preserve evidence before assertions."""

import hashlib
import json
import math
import os
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import pytest

from src.db.models import WorkspaceReportVersion
from src.db.session import session_scope
from src.experiments.repository import ExperimentRepository
from src.experiments.runner import DockerRunner
from src.experiments.schemas import ExperimentRequest
from src.experiments.service import ExperimentService
from src.services.observability import bind_log_context
from src.services.repositories.research_corpus import ResearchContentRepository
from src.services.repositories.workspace import WorkspaceRepository
from tests.experiment_data import SPLIT_SEED, WINE_SHA256, centroid_reference, split_manifest, wine_dataset


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


class AuditedRunner(DockerRunner):
    def __init__(self):
        super().__init__()
        self.calls = []

    async def run(self, **kwargs):
        assert set(kwargs) == {"code", "train_x", "train_y", "eval_x", "seed", "image_id", "timeout_seconds"}
        self.calls.append(
            {
                "eval_hash": digest(kwargs["eval_x"]),
                "code_hash": hashlib.sha256(kwargs["code"].encode()).hexdigest(),
                "seed": kwargs["seed"],
            }
        )
        return await super().run(**kwargs)


@pytest.mark.external
@pytest.mark.skipif(
    os.getenv("AXIOM_TEST_DOCKER") != "1" or os.getenv("AXIOM_TEST_LIVE_LLM") != "1",
    reason="Set AXIOM_TEST_DOCKER=1 and AXIOM_TEST_LIVE_LLM=1 to run real data with the live model",
)
async def test_wine_live_codegen_docker_and_independent_metrics(postgres_test_url):
    dataset = wine_dataset()
    v2 = WorkspaceRepository(postgres_test_url)
    actor = v2.upsert_actor("act_wine_validation", display_name="Real-data engineering validation")
    project = v2.create_project(
        actor["actor_id"], "UCI Wine execution validation", "Real data; fixture gap, no novelty claim"
    )
    version = v2.create_report_version(
        project["project_id"],
        {
            "original_topic": "Engineering validation of numeric classification on UCI Wine",
            "papers": [],
            "claims": [],
            "references": [],
            "potential_gaps": [
                {
                    "gap_id": "wine_engineering_fixture",
                    "aspect": "Classification execution benchmark",
                    "scope_statement": "Injected engineering fixture only; NOT a discovered research gap.",
                    "verification_status": "not_refuted_by_counter_search",
                }
            ],
        },
        actor["actor_id"],
        "engineering_test_fixture",
    )
    spec = ExperimentRequest(
        report_version_id=version["report_version_id"],
        gap_id="wine_engineering_fixture",
        dataset=dataset,
        hypothesis="A classifier fitted on chemical features can outperform the training majority-class baseline.",
        method_description=(
            "Implement a nearest-neighbor classifier for the 13 numeric features. "
            "Fit standardization on training rows only; choose model parameters using training data only. "
            "Use the supplied seed for randomness. Do not hardcode Wine labels or use memorized examples."
        ),
        max_rounds=3,
        min_improvement=0.01,
        timeout_seconds=30,
    )
    repo = ExperimentRepository(postgres_test_url)
    queued = repo.enqueue(
        project_id=project["project_id"], actor_id=actor["actor_id"], spec=spec, idempotency_key="wine-live"
    )
    content = ResearchContentRepository(postgres_test_url)
    job = content.claim_queued_workflows(worker_id="wine-validation", job_types={"experiment"}, limit=1)[0]
    assert job["job_id"] == queued["job_id"]
    runner = AuditedRunner()
    output = Path(__file__).parents[1] / "e2e_results" / f"wine-experiment-{datetime.now(UTC):%Y%m%dT%H%M%S%fZ}"
    output.mkdir(parents=True)
    with session_scope(postgres_test_url) as session:
        report_before = session.get(WorkspaceReportVersion, spec.report_version_id).report_json
    evidence = {
        "source": "https://archive.ics.uci.edu/dataset/109/wine",
        "source_sha256": WINE_SHA256,
        "split_seed": SPLIT_SEED,
        "splits": split_manifest(dataset),
        "scope": "Live code generation and execution on real data; literature discovery is fixture-only",
        "request": spec.model_dump(mode="json"),
        "checks_passed": False,
    }
    try:
        with bind_log_context(job_id=job["job_id"], project_id=job["project_id"]):
            state = await ExperimentService(repo, runner=runner).run_job(job, "wine-validation")
        evidence["state"] = state
        assert state["quality_status"] == "valid_result", state.get("stop_reason")
        assert 1 <= len(state["rounds"]) <= spec.max_rounds
        assert repo.get(project_id=project["project_id"], job_id=job["job_id"])["status"] == "completed"
        valid = [r for r in state["rounds"] if r["status"] == "valid"]
        best = max(valid, key=lambda r: r["metrics"]["mean"])
        assert state["best_round"] == best["round"]
        for trial, rows in [(r, dataset.validation) for r in valid] + [(state["final_test"], dataset.test)]:
            executions = trial["executions"]
            assert [e["seed"] for e in executions] == spec.seeds
            recalculated = []
            for execution in executions:
                predictions = execution["predictions"]
                assert len(predictions) == len(rows)
                score = sum(p == r.label for p, r in zip(predictions, rows, strict=True)) / len(rows)
                assert math.isclose(execution["accuracy"], score, abs_tol=1e-12)
                recalculated.append(score)
            assert trial["metrics"]["per_seed"] == recalculated
            assert math.isclose(trial["metrics"]["mean"], sum(recalculated) / len(recalculated), abs_tol=1e-12)
        test_hash = digest([r.features for r in dataset.test])
        assert all(c["eval_hash"] != test_hash for c in runner.calls[: -len(spec.seeds)])
        assert all(
            c["eval_hash"] == test_hash and c["code_hash"] == best["code_hash"]
            for c in runner.calls[-len(spec.seeds) :]
        )
        counts = Counter(r.label for r in dataset.train)
        majority = min(counts, key=lambda label: (-counts[label], label))
        baseline = sum(r.label == majority for r in dataset.test) / len(dataset.test)
        assert math.isclose(state["final_test"]["baseline_accuracy"], baseline, abs_tol=1e-12)
        with session_scope(postgres_test_url) as session:
            assert session.get(WorkspaceReportVersion, spec.report_version_id).report_json == report_before
        evidence["centroid_reference"] = centroid_reference(dataset)
        evidence["checks_passed"] = True
        evidence["summary"] = {
            "test_accuracy": state["final_test"]["metrics"]["mean"],
            "majority_accuracy": baseline,
            "centroid_reference_accuracy": evidence["centroid_reference"]["test"]["accuracy"],
            "target_met": state["final_test"]["target_met"],
            "rounds": len(state["rounds"]),
        }
        print("\nREAL DATA RESULT:", json.dumps(evidence["summary"]))
    finally:
        evidence["runner_calls"] = runner.calls
        # Preserve partial rounds even if infrastructure errors stop execution.
        evidence["persisted_run"] = repo.get(project_id=project["project_id"], job_id=job["job_id"])
        (output / "result.json").write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n")
        for trial in (evidence["persisted_run"] or {}).get("state", {}).get("rounds", []):
            if trial.get("code"):
                (output / f"round_{trial['round']}.py").write_text(trial["code"])
        print(f"\nEvidence saved: {output / 'result.json'}")
