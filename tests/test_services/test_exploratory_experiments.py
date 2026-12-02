"""Tests for Exploratory Experiment contracts, repository, and service orchestration."""

import pytest
from pydantic import ValidationError

from src.experiments.schemas import DevelopmentDataset, ExperimentRequest
from src.research_programs.schemas import ResearchPlan
from tests.experiment_data import wine_dataset


def dev_dataset():
    full = wine_dataset()
    return DevelopmentDataset(
        name=full.name,
        version=full.version,
        provenance=full.provenance,
        train=full.train,
        validation=full.validation,
    )


def test_experiment_request_gap_backed_validation():
    ds = dev_dataset()
    # Missing gap_id should fail for gap_backed
    with pytest.raises(ValidationError):
        ExperimentRequest(
            source_kind="gap_backed",
            report_version_id="rep_1",
            gap_id="",
            hypothesis="Valid hypothesis testing baseline difference",
            method_description="Valid method description with nearest centroid",
            dataset=ds,
            mode="explore",
        )

    # Valid gap_backed
    req = ExperimentRequest(
        source_kind="gap_backed",
        report_version_id="rep_1",
        gap_id="gap_1",
        hypothesis="Valid hypothesis testing baseline difference",
        method_description="Valid method description with nearest centroid",
        dataset=ds,
        mode="explore",
    )
    assert req.source_kind == "gap_backed"
    assert req.gap_id == "gap_1"
    assert req.novelty_status == "unverified"


def test_experiment_request_exploratory_validation():
    ds = dev_dataset()
    full = wine_dataset()

    # Exploratory cannot contain final test split
    with pytest.raises(ValidationError):
        ExperimentRequest(
            source_kind="exploratory",
            program_id="prog_1",
            plan_identity="plan_hash_1",
            hypothesis="Valid hypothesis testing baseline difference",
            method_description="Valid method description with nearest centroid",
            dataset=full,  # Has test split!
            mode="explore",
        )

    # Exploratory requires program_id and plan_identity
    with pytest.raises(ValidationError):
        ExperimentRequest(
            source_kind="exploratory",
            hypothesis="Valid hypothesis testing baseline difference",
            method_description="Valid method description with nearest centroid",
            dataset=ds,
            mode="explore",
        )

    # Valid exploratory
    req = ExperimentRequest(
        source_kind="exploratory",
        program_id="prog_1",
        plan_identity="plan_hash_1",
        hypothesis="Valid hypothesis testing baseline difference",
        method_description="Valid method description with nearest centroid",
        dataset=ds,
        mode="explore",
    )
    assert req.source_kind == "exploratory"
    assert req.program_id == "prog_1"
    assert req.plan_identity == "plan_hash_1"
    assert req.report_version_id is None
    assert req.gap_id is None
    assert req.novelty_status == "unverified"


def test_research_plan_supports_exploratory_fields():
    plan = ResearchPlan(
        action="experiment",
        reason="Testing feature standardization without target labels",
        evidence_ids=["dataset:gas_sensor_drift_v1"],
        dataset_id="dataset:gas_sensor_drift_v1",
        hypothesis="Signal standardization reduces drift impact",
        method_description="Min-max scaling per batch on training partition",
        expected_observation="Higher accuracy on batch 2-7 vs majority baseline",
        next_discriminating_test="Compare with differential baseline subtraction",
    )
    assert plan.gap_id is None
    assert plan.expected_observation != ""
    assert plan.next_discriminating_test != ""


def test_exploratory_confirmation_validation():
    ds = dev_dataset()
    full = wine_dataset()

    # Exploratory in confirm mode requires confirmation_of and full test split
    with pytest.raises(ValidationError):
        ExperimentRequest(
            source_kind="exploratory",
            program_id="prog_1",
            plan_identity="plan_hash_1",
            hypothesis="Valid hypothesis testing baseline difference",
            method_description="Valid method description with nearest centroid",
            dataset=full,
            mode="confirm",
            confirmation_of=None,  # Missing confirmation_of
        )

    # Exploratory in confirm mode cannot use dev_dataset (needs test split)
    with pytest.raises(ValidationError):
        ExperimentRequest(
            source_kind="exploratory",
            program_id="prog_1",
            plan_identity="plan_hash_1",
            hypothesis="Valid hypothesis testing baseline difference",
            method_description="Valid method description with nearest centroid",
            dataset=ds,  # Missing test split
            mode="confirm",
            confirmation_of="rjob_prev_123",
        )

    # Exploratory cannot run in standalone mode
    with pytest.raises(ValidationError):
        ExperimentRequest(
            source_kind="exploratory",
            program_id="prog_1",
            plan_identity="plan_hash_1",
            hypothesis="Valid hypothesis testing baseline difference",
            method_description="Valid method description with nearest centroid",
            dataset=full,
            mode="standalone",
        )

    # Valid exploratory confirmation
    conf_req = ExperimentRequest(
        source_kind="exploratory",
        program_id="prog_1",
        plan_identity="plan_hash_1",
        hypothesis="Valid hypothesis testing baseline difference",
        method_description="Valid method description with nearest centroid",
        dataset=full,
        mode="confirm",
        confirmation_of="rjob_prev_123",
    )
    assert conf_req.source_kind == "exploratory"
    assert conf_req.mode == "confirm"
    assert conf_req.confirmation_of == "rjob_prev_123"
    assert conf_req.novelty_status == "unverified"
