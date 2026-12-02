"""Verification Pilot: Crucial Acceptance Scenario for Scientific Control.

Workflow:
1. Advisor proposes a 1-step pipeline change (Add StandardScaler to NearestCentroid).
2. Codegen introduces an unannounced parameter / algorithm drift (RandomForestClassifier).
3. Pre-codegen planned design vs post-codegen observed design detects drift via AST.
4. System denies verified ablation label -> control_verification_status = "unverified", verified_control = False.
5. Real execution in Docker sandbox (axiom-ml-sandbox:latest) with probe & protocol validation across seeds.
6. Candidate evaluated against incumbent: candidate score < incumbent score -> incumbent retained.
7. Hypothesis evaluated independently: marked "not_tested" due to method drift.
8. Transparent audit report generated detailing planned vs observed, drift reason, sandbox metrics, and hypothesis status.
"""

import asyncio
import copy
import json
import logging
import sys
from pathlib import Path

# Ensure repository root is on sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.experiments.baselines import baseline_code  # noqa: E402
from src.experiments.control_verifier import compute_split_fingerprint, verify_control  # noqa: E402
from src.experiments.design_analysis import (  # noqa: E402
    extract_design_fingerprint,
    match_planned_vs_observed,
    parse_planned_design,
)
from src.experiments.runner import DockerRunner  # noqa: E402
from src.experiments.schemas import CodeProposal, ExperimentRequest  # noqa: E402
from src.experiments.service import ExperimentService  # noqa: E402
from src.research_programs.service import ResearchProgramService  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("acceptance_pilot")


class MemoryRepository:
    """Lightweight in-memory repository for autonomous test pilot."""

    def __init__(self):
        self.jobs = {}

    def get(self, project_id: str, job_id: str):
        return self.jobs.get(job_id)

    def checkpoint(self, job: dict, worker_id: str, state: dict, completed: bool = False):
        job["state"] = state
        if completed:
            job["status"] = "completed"


class MockCodegenWithUnannouncedDrift:
    """Simulates codegen proposing code with an unannounced hyperparameter/algorithm modification."""

    def __init__(self, code: str):
        self.code = code

    async def propose(self, *args, **kwargs):
        return CodeProposal(
            code=self.code,
            rationale="Added StandardScaler as planned, but also switched classifier to RandomForest with max_depth=10.",
            core_mechanism="RandomForestClassifier(max_depth=10) with StandardScaler",
            auxiliary_techniques=["StandardScaler", "RandomForestClassifier"],
            baseline_differentiation="Substituted linear centroid for decision forest",
        )


async def main():
    print("=" * 75)
    print("🚀 STARTING CRUCIAL ACCEPTANCE SCENARIO (LIVE DOCKER SANDBOX PILOT)")
    print("=" * 75)

    # --------------------------------------------------------------------------
    # Step 1: Registered Research Plan & Baseline
    # Advisor proposes 1-step pipeline change: Add StandardScaler to NearestCentroid
    # --------------------------------------------------------------------------
    print("\n[Step 1] Advisor registers 1-step pipeline change:")
    print("  - Hypothesis: 'Adding StandardScaler will improve NearestCentroid accuracy.'")
    print("  - Manipulated Factor: 'StandardScaler feature scaling'")
    print("  - Intended Method: 'Apply StandardScaler before NearestCentroid classifier'")
    print("  - Control Reference: 'baseline' (StandardScaler + NearestCentroid, classification_split)")

    import numpy as np

    np.random.seed(42)
    train_x = np.random.randn(20, 4).tolist()
    train_y = [i % 2 for i in range(20)]
    val_x = np.random.randn(10, 4).tolist()
    val_y = [i % 2 for i in range(10)]

    runner = DockerRunner(runtime_profile="cpu_ml")
    resolved_image = await runner.resolve_image()
    print(f"  - Resolved Execution Sandbox Image: {resolved_image}")

    spec_dict = {
        "report_version_id": "rep_pilot_001",
        "gap_id": "gap_pilot_001",
        "hypothesis": "Adding StandardScaler will improve NearestCentroid accuracy.",
        "method_description": "Apply StandardScaler before NearestCentroid classifier.",
        "manipulated_factor": "StandardScaler feature scaling",
        "control_reference": "baseline",
        "mode": "explore",
        "baseline": "nearest_centroid",
        "dataset": {
            "name": "pilot_dataset",
            "version": "1.0",
            "provenance": "synthetic_acceptance",
            "train": [{"sample_id": f"tr_{i}", "features": train_x[i], "label": train_y[i]} for i in range(20)],
            "validation": [{"sample_id": f"va_{i}", "features": val_x[i], "label": val_y[i]} for i in range(10)],
        },
        "seeds": [11, 23, 37],
        "max_rounds": 1,
        "runtime_profile": "cpu_ml",
        "candidate_interface": "fit_predict_split",
        "schema_version": "classification_split",
    }
    spec = ExperimentRequest.model_validate(spec_dict)

    # --------------------------------------------------------------------------
    # Step 2: Codegen Modifies Unannounced Factor
    # Codegen generates code that adds StandardScaler BUT ALSO changes estimator
    # to RandomForestClassifier(max_depth=10, random_state=seed)
    # --------------------------------------------------------------------------
    print("\n[Step 2] Codegen generates candidate code with UNANNOUNCED DRIFT:")
    drifted_code = """import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

def fit(train_x, train_y, seed):
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(train_x)
    clf = RandomForestClassifier(n_estimators=50, max_depth=10, random_state=seed)
    clf.fit(x_scaled, train_y)
    return {"scaler": scaler, "clf": clf}

def predict(model, eval_x):
    scaler = model["scaler"]
    clf = model["clf"]
    x_scaled = scaler.transform(eval_x)
    preds = clf.predict(x_scaled)
    return preds.tolist()
"""
    print("  --> Codegen produced code with RandomForestClassifier(max_depth=10)")

    # --------------------------------------------------------------------------
    # Step 3: Pre-Codegen Planned Design vs Post-Codegen Observed Design (AST Analysis)
    # --------------------------------------------------------------------------
    print("\n[Step 3] Pre-Codegen vs Post-Codegen AST Analysis:")
    planned_design = parse_planned_design(spec)
    print(f"  - Planned Design: {planned_design}")

    observed_design = extract_design_fingerprint(drifted_code)
    print(f"  - Observed Design: {observed_design}")

    match_status, drift_reason = match_planned_vs_observed(planned_design, observed_design)
    print(f"  - Comparison Status: {match_status.upper()}")
    print(f"  - Drift Detected: {drift_reason}")

    assert match_status == "diverged", f"Expected diverged, got {match_status}"

    # --------------------------------------------------------------------------
    # Step 4: Control Verification: Deny Ablation Label
    # --------------------------------------------------------------------------
    print("\n[Step 4] Independent Control Verification:")
    control_info = {
        "reference": "baseline",
        "job_id": "base_001",
        "round": 0,
        "code_hash": "base_hash",
        "dataset_name": "pilot_dataset",
        "dataset_version": "1.0",
        "validation_count": len(spec.dataset.validation),
        "train_fingerprint": compute_split_fingerprint(spec.dataset.train),
        "validation_fingerprint": compute_split_fingerprint(spec.dataset.validation),
        "runtime_profile": "cpu_ml",
        "seeds": [11, 23, 37],
        "image_digest": resolved_image,
        "observed_design": extract_design_fingerprint(baseline_code("nearest_centroid")),
        "protocol_status": "passed",
    }
    verification_result = verify_control(
        spec=spec,
        planned_design=planned_design,
        observed_design=observed_design,
        control_info=control_info,
        split_matches=True,
        protocol_passed=True,
        candidate_image_digest=resolved_image,
    )
    print(f"  - Verification Status: {verification_result.status.upper()}")
    print(f"  - Reason: {verification_result.reason}")
    print(f"  - Verified Control Label: {verification_result.status == 'verified'}")

    assert verification_result.status == "unverified", "Ablation label must NOT be granted"

    # --------------------------------------------------------------------------
    # Step 5: Real Execution in Docker Sandbox (axiom-ml-sandbox:latest)
    # --------------------------------------------------------------------------
    print("\n[Step 5] Executing candidate code in real Docker sandbox (axiom-ml-sandbox:latest):")
    print(f"  - Sandbox Image: {resolved_image}")

    repo = MemoryRepository()
    repo.jobs["job_crucial_pilot"] = {
        "job_id": "job_crucial_pilot",
        "project_id": "pilot_project",
        "status": "pending",
        "source": {"gap": None, "source_kind": "gap_backed"},
        "spec": spec.model_dump(),
        "state": {
            "phase": "validation",
            "rounds": [],
            "baseline_validation": None,
            "best_round": None,
            "stop_reason": None,
        },
    }

    generator = MockCodegenWithUnannouncedDrift(drifted_code)
    service = ExperimentService(repository=repo, generator=generator, runner=runner)

    run_result = await service.run_job(repo.jobs["job_crucial_pilot"], "worker_acceptance")
    best_round = run_result["rounds"][0]
    candidate_metric = best_round["metrics"]["mean"]
    print("  - Real Sandbox Execution Completed!")
    print(f"  - Protocol Status: {best_round['executions'][0]['protocol_status']}")
    print(f"  - Candidate Mean Accuracy: {candidate_metric * 100:.2f}%")
    print(f"  - Executions Count: {len(best_round['executions'])} (seeds={spec.seeds})")
    print(f"  - Control Status in Output: {run_result.get('control_verification_status')}")

    assert run_result.get("control_verification_status") == "unverified"
    assert run_result.get("verified_control") is False
    assert run_result.get("quality_status") == "valid_exploration", (
        f"Expected quality_status='valid_exploration', got '{run_result.get('quality_status')}'"
    )

    # --------------------------------------------------------------------------
    # Step 6 & 7: Campaign Decision Pathway via ResearchProgramService.tick()
    # --------------------------------------------------------------------------
    print("\n[Step 6 & 7] Feeding Real Sandbox Output into ResearchProgramService.tick():")
    from unittest.mock import MagicMock

    research_repo = MagicMock()
    research_service = ResearchProgramService(research_repo, literature=MagicMock(), advisor=MagicMock())

    program = {
        "program_id": "prog_crucial_pilot",
        "project_id": "pilot_project",
        "deadline": "2099-01-01T00:00:00+00:00",
        "mission": {
            "min_improvement": 0.02,
            "continue_on_failure": True,
            "campaign_policy": "disabled",
            "max_advisor_calls": 10,
            "max_experiments": 10,
        },
        "state": {
            "phase": "experiment_wait",
            "baseline_result": {"accuracy": 0.50, "validation_metrics": {"accuracy": 0.50}},
            "incumbent_score": 0.75,
            "incumbent_job_id": "job_prior_incumbent",
            "incumbent_model": {
                "job_id": "job_prior_incumbent",
                "score": 0.75,
                "hypothesis": "Prior established model",
            },
            "nominated_job_id": "job_prior_incumbent",
            "usage": {"experiments": 1},
            "cycles": [
                {
                    "number": 1,
                    "experiments": [
                        {
                            "job_id": "job_crucial_pilot",
                            "identity": "id_crucial_pilot",
                            "dataset_id": "pilot_dataset_id",
                            "spec": spec.model_dump(),
                            "result": run_result,
                        }
                    ],
                }
            ],
        },
    }

    experiments_mock = MagicMock()
    experiments_mock.get.return_value = {
        "status": "completed",
        "state": run_result,
    }
    research_service.experiments = experiments_mock

    # Run tick through real research program service
    await research_service.tick(program)

    state = program["state"]
    candidate_exp = state["cycles"][0]["experiments"][0]
    comparison = candidate_exp.get("incumbent_comparison", {})

    print(f"  - Program Phase Post-Tick: {state.get('phase')}")
    print(f"  - Incumbent Job ID: {state.get('incumbent_job_id')}")
    print(f"  - Incumbent Score: {state.get('incumbent_score') * 100:.2f}%")
    print(f"  - Nominated Job ID: {state.get('nominated_job_id')}")
    print(f"  - Beat Incumbent: {comparison.get('beat_incumbent')}")
    print(f"  - Hypothesis Status in Campaign State: {comparison.get('hypothesis_status')}")
    print(f"  - Hypothesis Reason in Campaign State: {comparison.get('hypothesis_reason')}")

    # Assertions on actual campaign state (Path 1: Candidate is lower than incumbent -> Incumbent retained)
    assert state["incumbent_job_id"] == "job_prior_incumbent", "Incumbent must be retained when candidate is lower"
    assert state["incumbent_score"] == 0.75
    assert state["nominated_job_id"] == "job_prior_incumbent"
    assert comparison["beat_incumbent"] is False
    assert comparison["hypothesis_status"] == "not_tested", (
        f"Expected not_tested, got {comparison['hypothesis_status']}"
    )
    assert "Method drift detected" in comparison["hypothesis_reason"]

    # Test Path 2: Candidate beats incumbent -> Incumbent promoted
    print("\n[Step 7b] Testing Second Pathway: Candidate BEATS Incumbent (Synthetic Score Simulation):")
    print(
        "  [NOTE: 0.85 is a synthetic simulation score injected solely to test incumbent promotion state transitions,"
    )
    print(f"   distinct from the live Docker container measurement of {candidate_metric * 100:.2f}%].")
    program_win = copy.deepcopy(program)
    program_win["state"]["phase"] = "experiment_wait"
    program_win["state"]["cycles"][0]["experiments"][0].pop("incumbent_comparison", None)
    winning_result = copy.deepcopy(run_result)
    winning_result["rounds"][0]["metrics"]["mean"] = 0.85
    winning_result["best_round"] = 1
    winning_result["quality_status"] = "valid_exploration"

    program_win["state"]["cycles"][0]["experiments"][0]["result"] = winning_result
    experiments_mock.get.return_value = {
        "status": "completed",
        "state": winning_result,
    }
    await research_service.tick(program_win)
    state_win = program_win["state"]
    comp_win = state_win["cycles"][0]["experiments"][0].get("incumbent_comparison", {})
    print(f"  - Beat Incumbent: {comp_win.get('beat_incumbent')}")
    print(f"  - New Incumbent Job ID: {state_win.get('incumbent_job_id')}")
    print(f"  - New Incumbent Score: {state_win.get('incumbent_score') * 100:.2f}%")
    assert comp_win.get("beat_incumbent") is True
    assert state_win.get("incumbent_job_id") == "job_crucial_pilot"
    assert state_win.get("incumbent_score") == 0.85
    assert state_win.get("nominated_job_id") == "job_crucial_pilot"

    # --------------------------------------------------------------------------
    # Step 8: Final Transparent Audit Summary
    # --------------------------------------------------------------------------
    print("\n" + "=" * 75)
    print("✅ ACCEPTANCE PILOT RESULTS: ALL SCIENTIFIC INTEGRITY CHECKS PASSED")
    print("=" * 75)
    print(f"  - Live Container Measured Accuracy: {candidate_metric * 100:.2f}% (Docker sandbox)")
    print("  - Incumbent Promotion Logic Test:  85.00% (Synthetic score simulation)")
    print("  - Hypothesis Status:               NOT_TESTED (Method drift preserved)")
    print("  - Control Verification Status:     UNVERIFIED (Ablation claim denied)")
    print("=" * 75)
    summary_report = {
        "intended_plan": {
            "hypothesis": spec.hypothesis,
            "manipulated_factor": spec.manipulated_factor,
            "planned_design": planned_design,
        },
        "executed_code": {
            "source": "Static AST analysis of candidate code; execution status from Docker",
            "observed_design": observed_design,
            "drift_detected": drift_reason,
            "control_verification_status": run_result.get("control_verification_status"),
            "verified_control": run_result.get("verified_control"),
            "quality_status": run_result.get("quality_status"),
        },
        "evidence_classification": {
            "docker_measured_evidence": {
                "source": "Axiom Docker Sandbox (axiom-ml-sandbox:latest)",
                "dataset_provenance": spec.dataset.provenance,
                "runtime_profile": spec.runtime_profile,
                "image": resolved_image,
                "protocol_status": best_round["executions"][0]["protocol_status"],
                "measured_candidate_accuracy": candidate_metric,
                "executions_count": len(best_round["executions"]),
                "seeds_evaluated": spec.seeds,
                "decision_pathway": f"Live measured accuracy ({candidate_metric * 100:.2f}%) < Incumbent (75.00%) -> Incumbent retained; hypothesis un-tested due to method drift",
            },
            "synthetic_simulation_evidence": {
                "source": "Injected synthetic score (0.85) to unit-test promotion state transition",
                "simulated_candidate_accuracy": 0.85,
                "prior_incumbent_score": 0.75,
                "incumbent_score_source": "Fixed acceptance fixture; not measured in Docker",
                "decision_pathway": "Simulated candidate accuracy (85.00%) > Incumbent (75.00%) -> Incumbent promoted to candidate job",
                "purpose": "State machine transition validation only; NOT a container measurement",
            },
        },
        "campaign_decision_path1_real": {
            "source": "Campaign evaluation using Docker-measured candidate accuracy against a fixed 0.75 incumbent fixture",
            "incumbent_score": state.get("incumbent_score"),
            "incumbent_job_id": state.get("incumbent_job_id"),
            "beat_incumbent": comparison.get("beat_incumbent"),
            "nominated_job_id": state.get("nominated_job_id"),
            "hypothesis_status": comparison.get("hypothesis_status"),
            "hypothesis_reason": comparison.get("hypothesis_reason"),
        },
        "campaign_decision_path2_simulated_win": {
            "source": "Campaign evaluation using an injected 0.85 candidate score against a fixed 0.75 incumbent fixture",
            "incumbent_score": state_win.get("incumbent_score"),
            "incumbent_job_id": state_win.get("incumbent_job_id"),
            "beat_incumbent": comp_win.get("beat_incumbent"),
            "nominated_job_id": state_win.get("nominated_job_id"),
        },
        "hypothesis_evaluation": {
            "source": "Campaign evaluation using detected method drift",
            "status": comparison.get("hypothesis_status"),
            "reason": comparison.get("hypothesis_reason"),
            "scientific_conclusion": "Hypothesis preserved as un-tested; no false claim made.",
        },
    }
    report_file = ROOT_DIR / "data/research/crucial_acceptance_pilot_report.json"
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(json.dumps(summary_report, indent=2), encoding="utf-8")
    print(f"Audit report saved to: {report_file}")
    print("Crucial Acceptance Scenario successfully verified in live Docker sandbox!")


if __name__ == "__main__":
    asyncio.run(main())
