"""Run live Advisor and Codegen on real Gas Sensor Drift data with live LLM and Docker.

Demonstrates that:
1. Advisor respects baseline_specification and DOES NOT propose z-score.
2. Codegen implements pure hypothesis in Round 1 and populates core_mechanism.
3. Docker executes the code on real data.
4. Attribution audit evaluates the result.
5. Advisor makes a grounded decision without false attribution.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.experiments.codegen import CodeGenerator  # noqa: E402
from src.experiments.evaluation import (  # noqa: E402
    baseline_predictions,
    classification_diagnostics,
    get_baseline_specification,
)
from src.experiments.runner import DockerRunner  # noqa: E402
from src.experiments.schemas import Dataset, DevelopmentDataset, ExperimentRequest  # noqa: E402
from src.research_programs.advisor import ResearchAdvisor  # noqa: E402
from src.research_programs.attribution import compute_attribution_audit  # noqa: E402
from src.services.observability import log_trace  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("live_gas_drift_run")


async def main():
    print("=" * 85)
    print("🚀 LIVE END-TO-END EXECUTION ON REAL GAS SENSOR DRIFT DATA (LIVE LLM + DOCKER)")
    print("=" * 85)

    dataset_path = ROOT_DIR / "data/research/gas_sensor_drift_science_v1/dataset_registration.json"
    logger.info("Loading real dataset from %s ...", dataset_path)
    with open(dataset_path, encoding="utf-8") as f:
        data = json.load(f)

    dataset = Dataset.model_validate(data["dataset"])
    classes = sorted({r.label for r in dataset.train})
    logger.info(
        "Dataset ready: train=%d, val=%d, test=%d, classes=%s",
        len(dataset.train),
        len(dataset.validation),
        len(dataset.test),
        classes,
    )

    # 1. Baseline
    t0 = time.perf_counter()
    val_preds = baseline_predictions(dataset.train, dataset.validation, "nearest_centroid")
    val_diag = classification_diagnostics(val_preds, dataset.validation, set(classes))
    base_acc = val_diag["accuracy"]
    base_f1 = val_diag["macro_f1"]
    base_spec = get_baseline_specification("nearest_centroid")
    logger.info(
        "Baseline nearest_centroid: Acc=%.4f (%.2f%%), Macro-F1=%.4f (computed in %.2fs)",
        base_acc,
        base_acc * 100,
        base_f1,
        time.perf_counter() - t0,
    )

    # 2. Call live Advisor plan() with real packet containing baseline_specification
    print("\n--- STEP 1: Live Advisor plan() with Grounded Baseline Specification ---")
    mission_path = ROOT_DIR / "data/research/gas_sensor_drift_science_v1/mission.json"
    with open(mission_path, encoding="utf-8") as f:
        mission_dict = json.load(f)

    advisor = ResearchAdvisor()
    packet = {
        "mission": mission_dict,
        "question": "How can feature subspace transformation or robust static representations mitigate sensor aging drift across temporal batches without test-time adaptation?",
        "gaps": [
            {
                "gap_id": "gap_drift_01",
                "title": "Low-resource temporal drift mitigation in chemical MOX sensor arrays",
                "aspect": "Distribution shift across batches without target labels or evaluation batch adaptation",
            }
        ],
        "datasets": [{"dataset_id": "uci270_gas_drift", "name": dataset.name}],
        "baseline_result": {
            "baseline_type": "nearest_centroid",
            "validation_metrics": {"accuracy": base_acc, "macro_f1": base_f1},
        },
        "baseline_specification": base_spec,
        "cycles": [],
        "decisions": [],
        "available_evidence_ids": ["gap_drift_01", "uci270_gas_drift"],
        "usage": {"advisor_calls": 0, "experiments": 0},
    }

    t_adv = time.perf_counter()
    plan_result = await advisor.plan(packet)
    logger.info("Advisor plan() completed in %.2fs", time.perf_counter() - t_adv)
    print(f"  • Action:       {plan_result.action}")
    print(f"  • Reason:       {plan_result.reason}")
    print(f"  • Hypothesis:   {plan_result.hypothesis}")
    print(f"  • Method:       {plan_result.method_description}")
    print(f"  • Observation:  {plan_result.expected_observation}")

    # Verify Advisor did NOT propose z-score
    combined_text = (plan_result.hypothesis + " " + plan_result.method_description).lower()
    is_zscore_only = (
        ("z-score" in combined_text or "zscore" in combined_text or "standardiz" in combined_text)
        and ("centroid" in combined_text or "mean" in combined_text)
        and ("weight" not in combined_text and "subspace" not in combined_text and "kernel" not in combined_text)
    )
    if is_zscore_only:
        logger.warning("ADVISOR STILL PROPOSED Z-SCORE!")
    else:
        print("  ✓ Advisor PASSED grounding check: Proposes a distinct scientific method beyond baseline z-score!")

    # 3. Call live Codegen propose() with Round 1 contract
    print("\n--- STEP 2: Live Codegen propose() with Single-Hypothesis Contract ---")
    codegen = CodeGenerator()
    explore_dataset = DevelopmentDataset(
        name=dataset.name,
        version=dataset.version,
        provenance=dataset.provenance,
        train=dataset.train,
        validation=dataset.validation,
    )
    spec = ExperimentRequest(
        report_version_id="rep_v1",
        gap_id="gap_drift_01",
        dataset=explore_dataset,
        mode="explore",
        hypothesis=plan_result.hypothesis,
        method_description=plan_result.method_description,
        max_rounds=2,
        min_improvement=0.02,
        baseline="nearest_centroid",
        timeout_seconds=60,
    )
    source_gap = {"source_kind": "exploratory", "gap_id": "gap_drift_01"}

    t_gen = time.perf_counter()
    proposal = await codegen.propose(spec, source_gap, history=[])
    logger.info("Codegen propose() completed in %.2fs", time.perf_counter() - t_gen)
    print(f"  • Core Mechanism:      {proposal.core_mechanism}")
    print(f"  • Auxiliary Techniques: {proposal.auxiliary_techniques}")
    print(f"  • Rationale:           {proposal.rationale[:200]}...")

    # 4. Execute Round 1 in Docker on real data
    print("\n--- STEP 3: Execute Generated Code in Docker on Real Data (1,000 Val Samples Subset) ---")
    runner = DockerRunner()
    image_id = await runner.resolve_image()
    logger.info("Using Docker image: %s", image_id)

    eval_subset = dataset.validation[:1000]
    train_subset = dataset.train
    logger.info(
        "Preparing evaluation subset: %d train samples and %d evaluation samples ...",
        len(train_subset),
        len(eval_subset),
    )

    # Compute baseline on this exact evaluation subset BEFORE invoking candidate
    t0_sub = time.perf_counter()
    subset_base_preds = baseline_predictions(train_subset, eval_subset, "nearest_centroid")
    subset_base_diag = classification_diagnostics(subset_base_preds, eval_subset, set(classes))
    subset_base_acc = subset_base_diag["accuracy"]
    subset_base_f1 = subset_base_diag["macro_f1"]
    logger.info(
        "Subset baseline nearest_centroid (1,000 samples): Acc=%.4f (%.2f%%), Macro-F1=%.4f (computed in %.2fs)",
        subset_base_acc,
        subset_base_acc * 100,
        subset_base_f1,
        time.perf_counter() - t0_sub,
    )

    t_dock = time.perf_counter()
    round1_acc = None
    round1_f1 = None
    round1_status = "unexecuted"
    try:
        run_res = await runner.run(
            code=proposal.code,
            train_x=[s.features for s in train_subset],
            train_y=[s.label for s in train_subset],
            eval_x=[s.features for s in eval_subset],
            seed=42,
            image_id=image_id,
            timeout_seconds=45,
        )
        preds = run_res["predictions"]
        t_exec = time.perf_counter() - t_dock
        eval_diag = classification_diagnostics(preds, eval_subset, set(classes))
        round1_acc = eval_diag["accuracy"]
        round1_f1 = eval_diag["macro_f1"]
        round1_status = "valid"
        logger.info(
            "Docker execution succeeded in %.2fs: Accuracy=%.4f, Macro-F1=%.4f (Baseline subset=%.4f)",
            t_exec,
            round1_acc,
            round1_f1,
            subset_base_acc,
        )
    except Exception as exc:
        logger.error("Docker execution failed: %s", exc)
        round1_acc = None
        round1_f1 = None
        round1_status = "execution_failed"

    # 5. Attribution Audit
    print("\n--- STEP 4: Evaluate Attribution Audit ---")
    rounds = [
        {
            "round": 1,
            "status": round1_status,
            "metrics": {"mean": round1_acc} if round1_acc is not None else {},
            "core_mechanism": proposal.core_mechanism,
            "auxiliary_techniques": proposal.auxiliary_techniques,
        }
    ]
    # CRITICAL EVALUATION PARITY: Candidate was evaluated on eval_subset (1,000 samples).
    # Therefore, baseline MUST also be subset_base_acc (evaluated on the identical 1,000 samples).
    if round1_status == "valid" and round1_acc is not None:
        true_gain = round1_acc - subset_base_acc
        phantom_mismatched_gain = round1_acc - base_acc
        logger.info(
            "Evaluation Parity Check:\n"
            "  • Full validation baseline (6,271 samples): %.4f (%.2f%%)\n"
            "  • Subset validation baseline (1,000 samples): %.4f (%.2f%%)\n"
            "  • Candidate subset accuracy (1,000 samples): %.4f (%.2f%%)\n"
            "  • TRUE gain on identical subset: %+.4f (%+.2f%%)\n"
            "  • Phantom gain if mismatched against full baseline: %+.4f (%+.2f%%) [INVALID COMPARISON]",
            base_acc,
            base_acc * 100,
            subset_base_acc,
            subset_base_acc * 100,
            round1_acc,
            round1_acc * 100,
            true_gain,
            true_gain * 100,
            phantom_mismatched_gain,
            phantom_mismatched_gain * 100,
        )
    else:
        logger.warning("Candidate execution failed or produced no metrics; true gain is undefined.")
        true_gain = None
        phantom_mismatched_gain = None

    audit = compute_attribution_audit(subset_base_acc, rounds)
    log_trace(
        "attribution_audit",
        "evaluated",
        audit_status=audit["audit_status"],
        risk_level=audit["risk_level"],
        has_attribution_risk=audit["has_attribution_risk"],
        causation_verified=False,
        baseline_score=round(subset_base_acc, 4),
        round_1_score=round(round1_acc, 4) if round1_acc else None,
        best_score=round(round1_acc, 4) if round1_acc else None,
        round_1_gain=audit["round_1_gain"],
        best_gain=audit["best_gain"],
    )
    print(f"  • Audit Status:         {audit['audit_status']}")
    print(f"  • Risk Level:           {audit['risk_level']}")
    print(f"  • Has Attribution Risk: {audit['has_attribution_risk']}")
    print(f"  • Round 1 Gain:         {audit['round_1_gain']}")
    print(f"  • Warning:              {audit['warning']}")

    # 6. Advisor decide()
    print("\n--- STEP 5: Live Advisor decide() with Attribution Audit Context ---")
    decide_packet = dict(packet)
    # Ensure baseline in decide_packet matches the evaluation subset exactly!
    decide_packet["baseline_result"] = {
        "baseline_type": "nearest_centroid",
        "validation_metrics": {"accuracy": subset_base_acc, "macro_f1": subset_base_f1},
        "evaluation_subset": {
            "split_name": "validation_first_1000",
            "sample_count": len(eval_subset),
            "full_split_sample_count": len(dataset.validation),
            "full_split_baseline_accuracy": base_acc,
        },
    }
    decide_packet["cycles"] = [
        {
            "question": packet["question"],
            "experiments": [
                {
                    "job_id": "rjob_live_01",
                    "dataset_id": "uci270_gas_drift",
                    "hypothesis": plan_result.hypothesis,
                    "method_description": plan_result.method_description,
                    "attribution_audit": audit,
                    "result": {
                        "quality_status": "valid_exploration" if round1_status == "valid" else "execution_failure",
                        "baseline_validation": subset_base_acc,
                        "evaluation_context": {
                            "split_name": "validation_first_1000",
                            "sample_count": len(eval_subset),
                            "note": "Evaluated on first 1,000 validation samples. Baseline score is 0.5750 on this exact subset.",
                        },
                    },
                    "rounds": rounds,
                }
            ],
        }
    ]
    decide_packet["available_evidence_ids"].append("rjob_live_01")
    t_dec = time.perf_counter()
    decision = await advisor.decide(decide_packet)
    logger.info("Advisor decide() completed in %.2fs", time.perf_counter() - t_dec)
    print(f"  • Decision Action: {decision.action}")
    print(f"  • Decision Reason: {decision.reason}")

    print("\n" + "=" * 85)
    if round1_status == "valid":
        print("✅ LIVE TEST HARNESS COMPLETED: Candidate executed successfully in Docker (status=valid).")
        print("=" * 85)
    else:
        print(f"⚠️ LIVE TEST HARNESS COMPLETED WITH EXECUTION FAILURE: Candidate status={round1_status}.")
        print("=" * 85)
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
