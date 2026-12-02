"""Tests for literature categorization, controlled ablation, and incumbent tracking."""

import pytest

from src.experiments.schemas import ExperimentRequest
from src.research_programs.literature_outcome import classify_literature_category
from src.research_programs.schemas import ResearchPlan
from src.research_programs.service import get_current_incumbent


def test_classify_literature_category_productive():
    """Unrefuted gap identified by counter-search returns productive category."""
    gaps = [{"gap_id": "gap_1", "verification_status": "not_refuted_by_counter_search"}]
    category, reason = classify_literature_category(gaps=gaps)
    assert category == "productive"
    assert "unrefuted" in reason.lower()


def test_classify_literature_category_lack_of_novelty():
    """Gaps refuted by counter-evidence return lack_of_novelty_or_refuted."""
    gaps = [{"gap_id": "gap_1", "verification_status": "counter_evidence_candidate"}]
    category, reason = classify_literature_category(gaps=gaps, blocked="no_eligible_gap")
    assert category == "lack_of_novelty_or_refuted"
    assert "counter-search" in reason.lower() or "novelty" in reason.lower()


def test_classify_literature_category_quota_or_infrastructure():
    """429 Resource Exhausted or rate limit returns search_source_or_infrastructure."""
    status = {"error": "RESOURCE_EXHAUSTED: 429 Quota exceeded for model gemini-pro"}
    category, reason = classify_literature_category(status=status, blocked="literature_did_not_complete")
    assert category == "search_source_or_infrastructure"
    assert "rate limit" in reason.lower() or "quota" in reason.lower() or "infrastructure" in reason.lower()


def test_classify_literature_category_timeout():
    """Timeout or connection reset returns search_source_or_infrastructure."""
    status = {"error": "TimeoutError: connection timed out to openalex"}
    category, reason = classify_literature_category(status=status, blocked="literature_search_incomplete")
    assert category == "search_source_or_infrastructure"


def test_classify_literature_category_insufficient_evidence_diagnostics():
    """Below embedding threshold returns insufficient_evidence."""
    status = {
        "screening_diagnostics": {
            "reason": "below_embedding_threshold",
            "received": 20,
            "accepted": 0,
        }
    }
    category, reason = classify_literature_category(status=status)
    assert category == "insufficient_evidence"
    assert "below_embedding_threshold" in reason


def test_classify_literature_category_insufficient_coverage():
    """insufficient_direct_coverage returns insufficient_evidence."""
    status = {
        "screening_diagnostics": {
            "reason": "insufficient_direct_coverage",
            "direct": 0,
            "supporting": 0,
        }
    }
    category, reason = classify_literature_category(status=status)
    assert category == "insufficient_evidence"


def test_get_current_incumbent_defaults_to_baseline():
    """When no incumbent model exists, default to baseline validation accuracy."""
    state = {
        "baseline_result": {
            "validation_metrics": {"accuracy": 0.3932},
        }
    }
    inc = get_current_incumbent(state)
    assert inc["job_id"] == "baseline"
    assert inc["score"] == 0.3932


def test_get_current_incumbent_prefers_promoted_model():
    """When an incumbent model is saved in state, return the promoted model."""
    state = {
        "baseline_result": {"validation_metrics": {"accuracy": 0.3932}},
        "incumbent_model": {
            "job_id": "job_best_rf",
            "score": 0.6485,
            "hypothesis": "Random Forest handles sensor drift",
        },
    }
    inc = get_current_incumbent(state)
    assert inc["job_id"] == "job_best_rf"
    assert inc["score"] == 0.6485


def test_research_plan_ablation_fields():
    """ResearchPlan supports all 4 controlled ablation fields."""
    plan = ResearchPlan(
        action="experiment",
        reason="Test feature reduction on Random Forest",
        evidence_ids=["ev_1"],
        dataset_id="ds_1",
        hypothesis="Removing 50% lowest mutual-info features improves drift generalization",
        method_description="Fit mutual info selector and RandomForestClassifier(100 trees)",
        control_reference="job_best_rf",
        manipulated_factor="remove 50% lowest mutual info features",
        controlled_factors=["RandomForestClassifier", "n_estimators=100", "seeds=[11, 23, 37]"],
        falsification_criteria="mean validation accuracy does not exceed control_reference 0.6485",
    )
    assert plan.control_reference == "job_best_rf"
    assert plan.manipulated_factor == "remove 50% lowest mutual info features"
    assert len(plan.controlled_factors) == 3
    assert "0.6485" in plan.falsification_criteria


def test_experiment_request_ablation_fields():
    """ExperimentRequest carries ablation fields down to execution pipeline."""
    from src.experiments.schemas import DevelopmentDataset
    from tests.experiment_data import wine_dataset

    full = wine_dataset()
    ds = DevelopmentDataset(
        name=full.name,
        version=full.version,
        provenance=full.provenance,
        train=full.train,
        validation=full.validation,
    )
    spec = ExperimentRequest(
        schema_version="classification_split",
        runtime_profile="cpu_ml",
        candidate_interface="fit_predict_split",
        source_kind="exploratory",
        program_id="prog_1",
        plan_identity="ident_1",
        dataset=ds,
        mode="explore",
        hypothesis="Removing 50% features improves drift robustness",
        method_description="Fit RandomForestClassifier with SelectPercentile(50)",
        control_reference="job_incumbent",
        manipulated_factor="feature pruning 50%",
        controlled_factors=["RandomForestClassifier", "seed=11,23,37"],
        falsification_criteria="accuracy <= incumbent score",
    )
    assert spec.control_reference == "job_incumbent"
    assert spec.manipulated_factor == "feature pruning 50%"
    assert spec.controlled_factors == ["RandomForestClassifier", "seed=11,23,37"]
    assert spec.falsification_criteria == "accuracy <= incumbent score"


@pytest.mark.asyncio
async def test_incumbent_tracking_promotes_winner_and_falsifies_loser():
    """Trial 1 (64.85%) beats baseline (39.32%) and becomes incumbent.
    Trial 2 (62.05%) beats baseline (39.32%) BUT loses to incumbent (64.85%)
    and is correctly marked as falsified, retaining the incumbent.
    """
    from unittest.mock import MagicMock

    from src.research_programs.service import ResearchProgramService

    repo = MagicMock()
    service = ResearchProgramService(repo, literature=MagicMock(), advisor=MagicMock())

    program = {
        "program_id": "prog_test",
        "project_id": "prj_test",
        "deadline": "2099-01-01T00:00:00+00:00",
        "mission": {"min_improvement": 0.02, "continue_on_failure": True},
        "state": {
            "phase": "experiment_wait",
            "baseline_result": {"accuracy": 0.3932, "validation_metrics": {"accuracy": 0.3932}},
            "incumbent_score": 0.3932,
            "incumbent_job_id": "baseline",
            "usage": {"experiments": 1},
            "cycles": [
                {
                    "number": 1,
                    "experiments": [
                        {
                            "job_id": "job_trial_1",
                            "identity": "id_1",
                            "dataset_id": "ds_1",
                            "spec": {
                                "hypothesis": "Random Forest baseline",
                                "method_description": "RandomForestClassifier",
                            },
                            "result": {
                                "quality_status": "valid_exploration",
                                "metrics": {"mean": 0.6485},
                                "rounds": [
                                    {
                                        "round": 1,
                                        "metrics": {"mean": 0.6485},
                                        "code": "def fit(): ...",
                                        "observed_design": {
                                            "estimators": ["RandomForestClassifier"],
                                            "design_status": "known",
                                        },
                                    }
                                ],
                            },
                        }
                    ],
                }
            ],
        },
    }

    # First experiment finishes: 64.85%
    experiments_mock = MagicMock()
    experiments_mock.get.return_value = {
        "status": "completed",
        "state": program["state"]["cycles"][0]["experiments"][0]["result"],
    }
    service.experiments = experiments_mock

    await service.tick(program)

    state = program["state"]
    assert state["phase"] == "decide"
    assert state["incumbent_score"] == 0.6485
    assert state["incumbent_job_id"] == "job_trial_1"
    assert state["nominated_job_id"] == "job_trial_1"

    trial_1 = state["cycles"][0]["experiments"][0]
    assert trial_1["incumbent_comparison"]["beat_incumbent"] is True
    assert trial_1["incumbent_comparison"]["hypothesis_status"] == "supported"

    # Second experiment finishes: 62.05% (feature pruning ablation)
    state["phase"] = "experiment_wait"
    state["cycles"][0]["experiments"].append(
        {
            "job_id": "job_trial_2_ablation",
            "identity": "id_2",
            "dataset_id": "ds_1",
            "spec": {
                "hypothesis": "Remove 50% lowest mutual-info features",
                "method_description": "RandomForestClassifier with 50% features",
                "control_reference": "job_trial_1",
                "manipulated_factor": "prune 50% features",
            },
            "result": {
                "quality_status": "valid_exploration",
                "metrics": {"mean": 0.6205},
                "rounds": [
                    {
                        "round": 1,
                        "metrics": {"mean": 0.6205},
                        "code": "def fit(): ...",
                        "observed_design": {
                            "estimators": ["RandomForestClassifier"],
                            "design_status": "known",
                        },
                    }
                ],
            },
        }
    )
    experiments_mock.get.return_value = {
        "status": "completed",
        "state": state["cycles"][0]["experiments"][1]["result"],
    }

    await service.tick(program)

    # Candidate 2 (62.05%) beats baseline (39.32%) BUT lost to incumbent (64.85%)
    trial_2 = state["cycles"][0]["experiments"][1]
    comp = trial_2["incumbent_comparison"]
    assert comp["candidate_score"] == 0.6205
    assert comp["incumbent_score"] == 0.6485
    assert comp["delta_vs_baseline"] == pytest.approx(0.6205 - 0.3932, abs=1e-4)
    assert comp["delta_vs_incumbent"] == pytest.approx(0.6205 - 0.6485, abs=1e-4)
    assert comp["beat_baseline"] is True
    assert comp["beat_incumbent"] is False
    assert comp["hypothesis_status"] == "falsified"

    # Incumbent is RETAINED at 64.85% (Trial 1), NOT replaced by Trial 2!
    assert state["incumbent_score"] == 0.6485
    assert state["incumbent_job_id"] == "job_trial_1"
    assert state["nominated_job_id"] == "job_trial_1"


@pytest.mark.asyncio
async def test_codegen_propose_receives_ablation_context():
    """CodeGenerator.propose includes ablation parameters in LLM context."""
    from unittest.mock import MagicMock, patch

    from src.experiments.codegen import CodeGenerator
    from src.experiments.schemas import CodeProposal, DevelopmentDataset
    from tests.experiment_data import wine_dataset

    full = wine_dataset()
    ds = DevelopmentDataset(
        name=full.name,
        version=full.version,
        provenance=full.provenance,
        train=full.train,
        validation=full.validation,
    )

    spec = ExperimentRequest(
        schema_version="classification_split",
        runtime_profile="cpu_ml",
        candidate_interface="fit_predict_split",
        source_kind="exploratory",
        program_id="prog_1",
        plan_identity="ident_1",
        dataset=ds,
        mode="explore",
        hypothesis="Feature reduction ablation",
        method_description="Select 50% features",
        control_reference="job_model_a",
        manipulated_factor="drop 50% features",
        controlled_factors=["RandomForest", "n_estimators=100"],
        falsification_criteria="accuracy <= 0.6485",
    )

    captured_context = None

    async def fake_generate(prompt, schema, inputs, on_event=None):
        nonlocal captured_context
        import json

        captured_context = json.loads(inputs["context"])
        return MagicMock(
            value=CodeProposal(
                code="def fit(train_x, train_y, seed):\n    return {}\ndef predict(m, eval_x):\n    return [0]*len(eval_x)",
                rationale="Test code",
                baseline_differentiation="Differs by feature pruning",
                prior_round_delta="",
                core_mechanism="feature pruning",
                auxiliary_techniques=[],
            )
        )

    generator = CodeGenerator()
    with patch("src.services.llm.generate_structured", side_effect=fake_generate):
        await generator.propose(spec, source={}, history=[])

    assert captured_context is not None
    assert "ablation" in captured_context
    abl = captured_context["ablation"]
    assert abl["control_reference"] == "job_model_a"
    assert abl["manipulated_factor"] == "drop 50% features"
    assert abl["controlled_factors"] == ["RandomForest", "n_estimators=100"]
    assert abl["falsification_criteria"] == "accuracy <= 0.6485"
