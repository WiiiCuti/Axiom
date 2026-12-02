"""Unit tests for baseline specification grounding and causal attribution audit."""

import pytest

from src.experiments.evaluation import get_baseline_specification
from src.experiments.schemas import CodeProposal
from src.research_programs.attribution import compute_attribution_audit
from src.research_programs.baseline import run_baseline_development


def test_baseline_specifications():
    """Verify baseline specifications accurately describe the underlying algorithm."""
    nc_spec = get_baseline_specification("nearest_centroid")
    assert nc_spec["baseline_type"] == "nearest_centroid"
    assert "z-score" in nc_spec["preprocessing"]["normalization"]
    assert nc_spec["preprocessing"]["feature_centering"] is True
    assert "squared_euclidean" in nc_spec["algorithm"]["distance_metric"]

    majority_spec = get_baseline_specification("majority_class")
    assert majority_spec["baseline_type"] == "majority_class"
    assert majority_spec["preprocessing"]["normalization"] == "none"

    unknown_spec = get_baseline_specification("custom_model")
    assert unknown_spec["baseline_type"] == "custom_model"


def test_run_baseline_development_includes_spec():
    """Verify run_baseline_development embeds baseline_specification."""
    dataset = {
        "name": "test_dataset",
        "version": "1.0",
        "train": [
            {"sample_id": "t1", "features": [1.0, 2.0], "label": 0},
            {"sample_id": "t2", "features": [3.0, 4.0], "label": 1},
            {"sample_id": "t3", "features": [1.5, 2.2], "label": 0},
            {"sample_id": "t4", "features": [3.5, 4.2], "label": 1},
        ],
        "validation": [
            {"sample_id": "v1", "features": [1.1, 2.1], "label": 0},
            {"sample_id": "v2", "features": [3.2, 4.1], "label": 1},
        ],
    }
    result = run_baseline_development(dataset, baseline_type="nearest_centroid")
    assert "baseline_specification" in result
    assert result["baseline_specification"]["baseline_type"] == "nearest_centroid"
    assert "validation_metrics" in result
    assert result["validation_metrics"]["accuracy"] == 1.0


def test_attribution_audit_clean_hypothesis():
    """When Round 1 isolates hypothesis and produces gain, no_spike_detected is flagged.

    Importantly, causation_verified is False because heuristic audits do not prove causality.
    """
    baseline = 0.50
    rounds = [
        {
            "round": 1,
            "status": "valid",
            "metrics": {"mean": 0.58},
            "auxiliary_techniques": [],
        }
    ]
    audit = compute_attribution_audit(baseline, rounds)
    assert audit["audit_status"] == "evaluated"
    assert audit["risk_level"] == "no_spike_detected"
    assert audit["has_attribution_risk"] is False
    assert audit["causation_verified"] is False
    assert audit["audit_scope"] == "inter_round_auxiliary_spike_only"
    assert audit["round_1_gain"] == 0.08
    assert audit["best_gain"] == 0.08
    assert audit["warning"] is None


def test_attribution_audit_confounded_auxiliary_trick():
    """When Round 1 has no gain (< 0.01) but Round 2 spikes with auxiliary tricks, flag suspected confounding."""
    baseline = 0.50
    rounds = [
        {
            "round": 1,
            "status": "valid",
            "metrics": {"mean": 0.50},
            "core_mechanism": "z-score standardization",
            "auxiliary_techniques": [],
        },
        {
            "round": 2,
            "status": "valid",
            "metrics": {"mean": 0.65},
            "core_mechanism": "z-score standardization",
            "auxiliary_techniques": ["distance_weighting", "outlier_clipping"],
        },
    ]
    audit = compute_attribution_audit(baseline, rounds)
    assert audit["audit_status"] == "evaluated"
    assert audit["risk_level"] == "suspected_confounding"
    assert audit["has_attribution_risk"] is True
    assert audit["causation_verified"] is False
    assert audit["round_1_gain"] == 0.0
    assert audit["best_gain"] == 0.15
    assert audit["best_round"] == 2
    assert "distance_weighting" in audit["auxiliary_techniques"]
    assert "outlier_clipping" in audit["auxiliary_techniques"]
    assert audit["warning"] is not None
    assert "ATTRIBUTION RISK DETECTED" in audit["warning"]
    assert "Suspected confounding" in audit["warning"]
    assert "declared auxiliary techniques" in audit["warning"]
    assert "Without formal ablation" in audit["warning"]


def test_attribution_audit_confounded_without_declared_tricks():
    """When Round 2 spikes without declared tricks, warn about untracked modifications."""
    baseline = 0.50
    rounds = [
        {
            "round": 1,
            "status": "valid",
            "metrics": {"mean": 0.50},
            "core_mechanism": "z-score standardization",
            "auxiliary_techniques": [],
        },
        {
            "round": 2,
            "status": "valid",
            "metrics": {"mean": 0.65},
            "core_mechanism": "z-score standardization",
            "auxiliary_techniques": [],  # Nothing declared!
        },
    ]
    audit = compute_attribution_audit(baseline, rounds)
    assert audit["has_attribution_risk"] is True
    assert audit["risk_level"] == "suspected_confounding"
    assert "without declared auxiliary techniques" in audit["warning"]
    assert "untracked modifications suspected" in audit["warning"]


def test_attribution_audit_negative_result():
    """When all rounds fail to beat baseline, no_spike_detected is flagged."""
    baseline = 0.50
    rounds = [
        {
            "round": 1,
            "status": "valid",
            "metrics": {"mean": 0.48},
            "auxiliary_techniques": [],
        },
        {
            "round": 2,
            "status": "valid",
            "metrics": {"mean": 0.49},
            "auxiliary_techniques": ["laplace_smoothing"],
        },
    ]
    audit = compute_attribution_audit(baseline, rounds)
    assert audit["audit_status"] == "evaluated"
    assert audit["risk_level"] == "no_spike_detected"
    assert audit["has_attribution_risk"] is False
    assert audit["causation_verified"] is False
    assert audit["warning"] is None
    assert audit["warning"] is None


def test_attribution_audit_empty_or_none():
    """Handles missing baseline or empty rounds safely by returning inconclusive status."""
    audit = compute_attribution_audit(None, [])
    assert audit["audit_status"] == "no_rounds"
    assert audit["risk_level"] == "inconclusive"
    assert audit["has_attribution_risk"] is False
    assert audit["causation_verified"] is False
    assert "inconclusive" in audit["warning"].lower()

    audit2 = compute_attribution_audit(0.5, [])
    assert audit2["audit_status"] == "no_rounds"
    assert audit2["risk_level"] == "inconclusive"
    assert audit2["has_attribution_risk"] is False
    assert audit2["causation_verified"] is False
    assert "inconclusive" in audit2["warning"].lower()

    # Missing Round 1
    rounds_no_r1 = [{"round": 2, "status": "valid", "metrics": {"mean": 0.60}, "auxiliary_techniques": []}]
    audit3 = compute_attribution_audit(0.5, rounds_no_r1)
    assert audit3["audit_status"] == "inconclusive"
    assert audit3["risk_level"] == "inconclusive"
    assert "Round 1" in audit3["warning"]


def test_code_proposal_schema_backward_compatibility():
    """CodeProposal schema accepts new fields while keeping backward compatibility."""
    # Old style call without optional fields
    p1 = CodeProposal(code="def predict(): pass", rationale="test")
    assert p1.core_mechanism is None
    assert p1.auxiliary_techniques == []

    # New style call with core mechanism and auxiliary techniques
    p2 = CodeProposal(
        code="def predict(): pass",
        rationale="test",
        core_mechanism="kernel density estimation",
        auxiliary_techniques=["bandwidth_tuning"],
    )
    assert p2.core_mechanism == "kernel density estimation"
    assert p2.auxiliary_techniques == ["bandwidth_tuning"]


@pytest.mark.asyncio
async def test_advisor_plan_grounding_prompt(monkeypatch):
    """Verify advisor plan prompt instructs not to propose baseline mechanisms and respect protocol."""
    from src.research_programs.advisor import ResearchAdvisor

    captured_instruction = []

    async def mock_ask(schema, instruction, packet):
        captured_instruction.append(instruction)
        from src.research_programs.schemas import ResearchPlan

        return ResearchPlan(
            action="experiment",
            reason="Explore cosine distance hypothesis",
            evidence_ids=["gap-1"],
            hypothesis="Evaluate nearest neighbor with cosine distance",
            method_description="Nearest neighbor classification",
            expected_observation="Improves accuracy over baseline",
            dataset_id="test_ds",
        )

    advisor = ResearchAdvisor()
    monkeypatch.setattr(advisor, "_ask", mock_ask)
    packet = {
        "baseline_specification": get_baseline_specification("nearest_centroid"),
    }
    await advisor.plan(packet)
    assert len(captured_instruction) == 1
    prompt_text = captured_instruction[0]
    assert "CRITICAL BASELINE GROUNDING" in prompt_text
    assert "z-score normalization" in prompt_text
    assert "DO NOT propose hypotheses or preprocessing methods that the baseline already performs" in prompt_text
    assert "STRICT PROTOCOL & SCOPE RESPECT" in prompt_text
    assert "source-only learning" in prompt_text


@pytest.mark.asyncio
async def test_advisor_decide_attribution_prompt(monkeypatch):
    """Verify advisor decide prompt instructs not to attribute gains when risk is flagged."""
    from src.research_programs.advisor import ResearchAdvisor

    captured_instruction = []

    async def mock_ask(schema, instruction, packet):
        captured_instruction.append(instruction)
        from src.research_programs.schemas import ResearchDecision

        return ResearchDecision(
            action="pivot_hypothesis",
            reason="Attribution audit flagged risk; gain was due to auxiliary tricks",
            evidence_ids=["exp-1"],
        )

    advisor = ResearchAdvisor()
    monkeypatch.setattr(advisor, "_ask", mock_ask)
    packet = {
        "attribution_audit": {"has_attribution_risk": True, "warning": "Test warning"},
    }
    await advisor.decide(packet)
    assert len(captured_instruction) == 1
    prompt_text = captured_instruction[0]
    assert "CAUSAL ATTRIBUTION & ATTRIBUTION AUDIT" in prompt_text
    assert "you MUST NOT attribute performance gains to the core hypothesis" in prompt_text
    assert "without formal ablation" in prompt_text


def test_codegen_prompt_grounding():
    """Verify codegen prompt contains baseline awareness and single-hypothesis isolation rules."""
    from src.experiments.codegen import PROMPT

    system_message = PROMPT.messages[0].prompt.template
    assert "Scientific rigor and causal attribution rules" in system_message
    assert "Review baseline_specification carefully" in system_message
    assert "In Round 1 (no previous rounds), implement ONLY the core hypothesis mechanism" in system_message
    assert "declare them in auxiliary_techniques" in system_message


def test_resolve_trial_baseline():
    """Verify resolve_trial_baseline strictly uses trial.result.baseline_validation and never falls back."""
    from src.research_programs.service import resolve_trial_baseline

    # Realistic production state
    prod_state = {
        "baseline_dataset_id": "dataset_A",
        "baseline_result": {
            "baseline_type": "nearest_centroid",
            "validation_rows": 6271,
            "validation_metrics": {"accuracy": 0.3932},
        },
    }

    # 1. Explicit baseline_validation = 0.0 is preserved (not overridden or converted to None)
    trial_zero = {"dataset_id": "dataset_A", "result": {"baseline_validation": 0.0}}
    assert resolve_trial_baseline(trial_zero, prod_state) == 0.0

    # 2. Explicit baseline_validation = 0.5750 is used directly
    trial_subset = {"dataset_id": "dataset_A", "result": {"baseline_validation": 0.5750}}
    assert resolve_trial_baseline(trial_subset, prod_state) == 0.5750

    # 3. User reproduction case 1: Different dataset (dataset_B vs dataset_A), missing baseline riêng
    # MUST return None
    trial_diff_ds = {"dataset_id": "dataset_B", "result": {}}
    assert resolve_trial_baseline(trial_diff_ds, prod_state) is None

    # 4. User reproduction case 2: Same dataset (dataset_A), but missing baseline riêng and missing protocol metadata
    # MUST return None (no dangerous fallback to program baseline)
    trial_same_ds_no_base = {"dataset_id": "dataset_A", "result": {}}
    assert resolve_trial_baseline(trial_same_ds_no_base, prod_state) is None

    # 5. Missing result or empty trial
    assert resolve_trial_baseline({}, prod_state) is None
    assert resolve_trial_baseline({"result": {}}, prod_state) is None
    assert resolve_trial_baseline({"result": None}, prod_state) is None

    # 6. Non-numeric or invalid baseline_validation
    assert resolve_trial_baseline({"result": {"baseline_validation": "invalid"}}, prod_state) is None
    assert resolve_trial_baseline({"result": {"baseline_validation": None}}, prod_state) is None

    # 7. Even without state passed (state=None), resolves trial baseline cleanly
    assert resolve_trial_baseline(trial_subset) == 0.5750
    assert resolve_trial_baseline(trial_zero) == 0.0
    assert resolve_trial_baseline(trial_same_ds_no_base) is None
