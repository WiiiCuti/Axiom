"""Axiom schemas module."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, StrictInt, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Sample(StrictModel):
    sample_id: str = Field(min_length=1, max_length=100)
    features: list[FiniteFloat] = Field(min_length=1, max_length=128)
    label: Annotated[StrictInt, Field(ge=0, le=99)]
    evaluation_group: str | None = Field(default=None, min_length=1, max_length=100)


class DevelopmentDataset(StrictModel):
    name: str = Field(min_length=1, max_length=200)
    version: str = Field(min_length=1, max_length=200)
    provenance: str = Field(min_length=3, max_length=2000)
    train: list[Sample] = Field(min_length=4, max_length=5000)
    validation: list[Sample] = Field(min_length=2, max_length=10000)

    @model_validator(mode="after")
    def consistent_splits(self):
        test = getattr(self, "test", [])
        rows = self.train + self.validation + test
        if any(r.evaluation_group is not None for r in rows) and any(r.evaluation_group is None for r in rows):
            raise ValueError("Evaluation groups must be supplied for every row or none")
        if len({r.sample_id for r in rows}) != len(rows):
            raise ValueError("Sample IDs must be unique across all splits")
        if len({len(r.features) for r in rows}) != 1:
            raise ValueError("Feature dimensions must match")
        classes = {r.label for r in self.train}
        if len(classes) < 2 or any(r.label not in classes for r in rows):
            raise ValueError("Training data must contain all classes and at least two classes")
        # Exact feature duplicates across splits make holdout evaluation misleading.
        seen: set[tuple[float, ...]] = set()
        for split in (self.train, self.validation, test):
            features = {tuple(r.features) for r in split}
            if seen & features:
                raise ValueError("Identical feature rows must not cross split boundaries")
            seen |= features
        return self


class Dataset(DevelopmentDataset):
    test: list[Sample] = Field(min_length=2, max_length=5000)


# Runtime profiles

RuntimeProfile = Literal["cpu_stdlib", "cpu_ml"]
CandidateInterface = Literal["predict_single", "fit_predict_split"]
SchemaVersion = Literal["classification_single", "classification_split"]


# Experiment request


class ExperimentRequest(StrictModel):
    schema_version: SchemaVersion = "classification_single"
    source_kind: Literal["gap_backed", "exploratory"] = "gap_backed"
    idea_provenance: Literal[
        "literature_grounded", "autonomous_exploratory", "operator_guided", "requirement_driven"
    ] = "autonomous_exploratory"
    report_version_id: str | None = None
    gap_id: str | None = None
    program_id: str | None = None
    plan_identity: str | None = None
    novelty_status: Literal["unverified", "candidate", "refuted", "confirmed"] = "unverified"
    hypothesis: str = Field(min_length=10, max_length=3000)
    method_description: str = Field(min_length=10, max_length=3000)
    dataset: Dataset | DevelopmentDataset
    mode: Literal["standalone", "explore", "confirm"] = "standalone"
    confirmation_of: str | None = None
    metric: Literal["accuracy"] = "accuracy"
    baseline: Literal["majority_class", "nearest_centroid", "logistic_regression", "rbf_svm"] = "majority_class"
    seeds: list[Annotated[StrictInt, Field(ge=0, le=2147483647)]] = Field(
        default_factory=lambda: [11, 23, 37], min_length=3, max_length=5
    )
    cv_folds: int | None = Field(
        default=None,
        ge=3,
        le=10,
        description="Optional stratified k-fold CV on the training split (supplementary paired evidence)",
    )
    min_improvement: float = Field(default=0.01, gt=0, le=1, allow_inf_nan=False)
    max_rounds: int | None = Field(default=3, ge=1, le=5)

    timeout_seconds: int = Field(default=30, ge=1, le=120)

    runtime_profile: RuntimeProfile = "cpu_stdlib"
    candidate_interface: CandidateInterface = "predict_single"
    fit_timeout_seconds: int = Field(default=60, ge=1, le=300)
    predict_timeout_seconds: int = Field(default=30, ge=1, le=120)
    probe_timeout_seconds: int = Field(default=15, ge=1, le=60)

    # --- Controlled ablation specifications ---
    control_reference: str | None = Field(
        default=None, max_length=500, description="Reference incumbent or baseline model"
    )
    manipulated_factor: str | None = Field(
        default=None, max_length=1000, description="Single independent variable modified in this test"
    )
    controlled_factors: list[str] = Field(
        default_factory=list, description="Variables held constant (e.g. depth, architecture, seeds)"
    )
    falsification_criteria: str | None = Field(
        default=None, max_length=1000, description="Quantitative criterion that refutes the hypothesis"
    )

    @model_validator(mode="after")
    def validate_version_consistency(self):
        if self.schema_version == "classification_split":
            if self.runtime_profile != "cpu_ml":
                raise ValueError("classification_split requires runtime_profile='cpu_ml'")
            if self.candidate_interface != "fit_predict_split":
                raise ValueError("classification_split requires candidate_interface='fit_predict_split'")
        elif self.schema_version == "classification_single":
            if self.baseline in ("logistic_regression", "rbf_svm"):
                raise ValueError("Library baselines require classification_split")
            if self.runtime_profile != "cpu_stdlib":
                raise ValueError("classification_single requires runtime_profile='cpu_stdlib'")
            if self.candidate_interface != "predict_single":
                raise ValueError("classification_single requires candidate_interface='predict_single'")
        return self

    @model_validator(mode="after")
    def validate_source(self):
        if self.source_kind == "gap_backed":
            if not self.report_version_id or not (1 <= len(self.report_version_id) <= 200):
                raise ValueError("gap_backed experiment requires a valid report_version_id")
            if not self.gap_id or not (1 <= len(self.gap_id) <= 200):
                raise ValueError("gap_backed experiment requires a valid gap_id")
        elif self.source_kind == "exploratory":
            if not self.program_id or not (1 <= len(self.program_id) <= 200):
                raise ValueError("exploratory experiment requires a valid program_id")
            if not self.plan_identity or not (1 <= len(self.plan_identity) <= 200):
                raise ValueError("exploratory experiment requires a valid plan_identity")
            if self.mode not in ("explore", "confirm"):
                raise ValueError("exploratory experiment must run in 'explore' or 'confirm' mode")
            if self.mode == "confirm" and not self.confirmation_of:
                raise ValueError("exploratory confirmation must reference a completed exploration")
        return self

    @model_validator(mode="after")
    def unique_seeds(self):
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("Seeds must be distinct")
        if self.mode == "explore" and isinstance(self.dataset, Dataset):
            raise ValueError("Exploration must not contain a final test split")
        if self.mode != "explore" and not isinstance(self.dataset, Dataset):
            raise ValueError("Standalone/confirmation requires a final test split")
        if (self.mode == "confirm") != bool(self.confirmation_of):
            raise ValueError("Only confirmation must reference a completed exploration")
        return self

    @property
    def is_split_runner(self) -> bool:
        return self.schema_version == "classification_split"

    @property
    def effective_fit_timeout(self) -> int:
        return self.fit_timeout_seconds if self.is_split_runner else self.timeout_seconds

    @property
    def effective_predict_timeout(self) -> int:
        return self.predict_timeout_seconds if self.is_split_runner else self.timeout_seconds

    @property
    def effective_probe_timeout(self) -> int:
        return self.probe_timeout_seconds if self.is_split_runner else min(15, max(5, self.timeout_seconds // 2))


class CodeProposal(StrictModel):
    rationale: str = Field(min_length=1, max_length=3000)
    code: str = Field(min_length=1, max_length=40000)
    core_mechanism: str | None = Field(default=None, max_length=500)
    auxiliary_techniques: list[str] = Field(default_factory=list, max_length=5)
    baseline_differentiation: str = Field(default="", max_length=3000)
    prior_round_delta: str = Field(default="", max_length=3000)
    repair_type: Literal["initial_design", "implementation_repair", "design_revision"] = "initial_design"
    design_revision_index: int = 1
    design_drift_rationale: str = ""
    verified_control: bool | None = Field(
        default=None, description="Deprecated; control verification is managed by control_verifier"
    )


class ExperimentPlanRequest(StrictModel):
    report_version_id: str = Field(min_length=1, max_length=200)
    gap_id: str = Field(min_length=1, max_length=200)
    dataset: Dataset


class HypothesisDraft(StrictModel):
    hypothesis: str = Field(min_length=10, max_length=3000)
    method_description: str = Field(min_length=10, max_length=3000)
    suitable_for_dataset: bool
    rationale: str = Field(min_length=1, max_length=3000)
    limitations: list[str] = Field(default_factory=list, max_length=10)


class PredictionOutput(StrictModel):
    predictions: list[StrictInt] = Field(default_factory=list, max_length=10000)
    duration_seconds: FiniteFloat | None = None
    protocol_status: Literal["passed", "violated", "inconclusive"] = "passed"
    protocol_reason: str | None = None

    @model_validator(mode="after")
    def check_predictions(self):
        if self.protocol_status == "passed" and not self.predictions:
            raise ValueError("Passed execution must contain non-empty predictions")
        return self


class FitPredictOutput(PredictionOutput):
    """FitPredictOutput component."""

    fit_seconds: FiniteFloat | None = None
    predict_seconds: FiniteFloat | None = None
    # Class names of the fitted predictor(s) returned by fit() (pipeline final step / search best estimator).
    fitted_model_classes: list[Annotated[str, Field(max_length=100)]] = Field(default_factory=list, max_length=10)
