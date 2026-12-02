from typing import Annotated, Literal

from pydantic import Field, model_validator

from src.experiments.schemas import Dataset, DevelopmentDataset, StrictModel


class ProgramRequest(StrictModel):
    objective: str = Field(min_length=15, max_length=4000)
    scope: str = Field(min_length=10, max_length=4000)
    literature_domain_terms: list[Annotated[str, Field(min_length=3, max_length=80)]] = Field(
        default_factory=list, max_length=4
    )
    literature_method_terms: list[Annotated[str, Field(min_length=3, max_length=80)]] = Field(
        default_factory=list, max_length=10
    )
    completion_policy: Literal["budget", "advisor"] = "budget"
    experiments_per_question: int = Field(default=3, ge=1, le=20)
    max_stagnant_proposals: int = Field(default=5, ge=1, le=20)
    max_literature_retries: int = Field(default=2, ge=0, le=5)
    max_questions: int | None = Field(default=3, ge=1, le=100)
    max_experiments: int | None = Field(default=6, ge=1, le=500)
    max_advisor_calls: int | None = Field(default=20, ge=1, le=5000)
    max_days: int | None = Field(default=7, ge=1, le=90)
    experiment_rounds: int | None = Field(default=3, ge=1, le=5)
    min_improvement: float = Field(default=0.02, gt=0, le=1, allow_inf_nan=False)
    continue_on_failure: bool = Field(default=False)
    literature_min_embedding_score: float | None = Field(default=None, ge=0.0, le=1.0)
    literature_required_supporting: int | None = Field(default=None, ge=0, le=10)
    literature_screening_mode: Literal["threshold", "top_k", "relative", "strategy_aware"] = "threshold"
    literature_screening_top_k: int | None = Field(default=None, ge=1, le=30, strict=True)
    allow_exploratory: bool = Field(default=False)
    # Exploration without direct evidence needs this many judge-confirmed
    # supporting papers; 0 is not allowed (no exploration on zero evidence).
    min_supporting_for_exploratory: int = Field(default=2, ge=1, le=20)
    exploration_only: bool = Field(default=False)
    baseline_dataset_id: str | None = Field(default=None, min_length=1, max_length=200)
    baseline_dataset_ids: list[Annotated[str, Field(min_length=1, max_length=200)]] = Field(
        default_factory=list, max_length=20
    )
    rigor_min_datasets: int = Field(default=1, ge=1, le=20)
    max_tuning_trials_per_family: int = Field(default=3, ge=1, le=20)
    # Estimator families the program must compare: each needs valid single-family trials on
    # >= rigor_min_datasets datasets before a conclusion (empty: no comparison coverage requirement).
    compare_families: list[Annotated[str, Field(min_length=2, max_length=80)]] = Field(
        default_factory=list, max_length=10
    )
    enable_rotation_probe: bool = False
    experiment_schema_version: Literal["classification_single", "classification_split"] = "classification_single"
    runtime_profile: Literal["cpu_stdlib", "cpu_ml"] | None = None
    candidate_interface: Literal["predict_single", "fit_predict_split"] | None = None
    baseline: Literal["majority_class", "nearest_centroid", "logistic_regression", "rbf_svm"] = "nearest_centroid"
    fit_timeout_seconds: int = Field(default=60, ge=1, le=300)
    predict_timeout_seconds: int = Field(default=30, ge=1, le=120)
    probe_timeout_seconds: int = Field(default=15, ge=1, le=60)
    # Rigor floor before a campaign conclusion is honoured (0 disables an item).
    rigor_min_method_families: int = Field(default=2, ge=0, le=20)
    rigor_min_seeds: int = Field(default=3, ge=0, le=20)
    rigor_min_ablation_trials: int = Field(default=1, ge=0, le=20)
    report_language: Literal["en", "vi"] = "en"

    @model_validator(mode="after")
    def validate_mission_configuration(self):
        from src.agents.literature_policy import screening_policy

        screening_policy(
            {
                "literature_context": {
                    "screening_mode": self.literature_screening_mode,
                    "screening_top_k": self.literature_screening_top_k,
                }
            }
        )
        if self.experiment_schema_version == "classification_split":
            if self.runtime_profile is None:
                self.runtime_profile = "cpu_ml"
            elif self.runtime_profile != "cpu_ml":
                raise ValueError("classification_split requires runtime_profile='cpu_ml'")

            if self.candidate_interface is None:
                self.candidate_interface = "fit_predict_split"
            elif self.candidate_interface != "fit_predict_split":
                raise ValueError("classification_split requires candidate_interface='fit_predict_split'")
        else:
            if self.runtime_profile is None:
                self.runtime_profile = "cpu_stdlib"
            elif self.runtime_profile != "cpu_stdlib":
                raise ValueError("classification_single does not support runtime_profile='cpu_ml'")

            if self.candidate_interface is None:
                self.candidate_interface = "predict_single"
            elif self.candidate_interface != "predict_single":
                raise ValueError("classification_single does not support candidate_interface='fit_predict_split'")

            if self.baseline in {"logistic_regression", "rbf_svm"}:
                raise ValueError(f"classification_single does not support ML baseline '{self.baseline}'")

        if self.max_experiments is not None and self.experiments_per_question > self.max_experiments:
            if "experiments_per_question" in self.model_fields_set:
                raise ValueError(
                    f"experiments_per_question ({self.experiments_per_question}) cannot exceed max_experiments ({self.max_experiments})"
                )
            self.experiments_per_question = self.max_experiments

        if self.probe_timeout_seconds > self.predict_timeout_seconds:
            raise ValueError(
                f"probe_timeout_seconds ({self.probe_timeout_seconds}) cannot exceed predict_timeout_seconds ({self.predict_timeout_seconds})"
            )

        return self


class RegisterDataset(StrictModel):
    dataset: Dataset | DevelopmentDataset


class RegisterOpenML(StrictModel):
    openml_id: int = Field(gt=0, strict=True)
    seed: int = Field(default=42, ge=0, le=2147483647, strict=True)


class ProgramControl(StrictModel):
    action: Literal["pause", "resume", "cancel"]


class TheoreticalResult(StrictModel):
    statement: str = Field(
        min_length=10,
        max_length=1000,
        description="An established result (theorem, impossibility, incompatibility, necessary condition, identifiability limit or bound)",
    )
    implication_for_question: str = Field(min_length=5, max_length=1000)
    incompatible_concepts: list[Annotated[str, Field(min_length=2, max_length=80)]] = Field(
        default_factory=list,
        max_length=4,
        description="Concepts this result says cannot all hold together in the objective's setting (empty if the result is not an incompatibility)",
    )


class PremiseAssessment(StrictModel):
    core_concepts: list[Annotated[str, Field(min_length=2, max_length=80)]] = Field(
        min_length=1, max_length=4, description="Key technical concepts of the objective; no dataset or benchmark names"
    )
    known_theoretical_results: list[TheoreticalResult] = Field(default_factory=list, max_length=6)
    premise_status: Literal["sound", "questionable", "ill_posed"]
    explanation: str = Field(min_length=10, max_length=2000)
    suggested_reframe: str = Field(default="", max_length=1000)
    reframe_link: str = Field(
        default="",
        max_length=1500,
        description="How the reframed question follows from the stated results (cite result numbers)",
    )
    reframe_question_type: Literal["comparative", "mechanism"] | None = Field(
        default=None,
        description=(
            "Type of suggested_reframe: 'comparative' for a head-to-head comparison of methods on the target dataset, "
            "'mechanism' for how/why a method's hyperparameters, components or properties affect its behaviour"
        ),
    )

    @model_validator(mode="after")
    def reframe_required_when_premise_not_sound(self):
        if self.premise_status != "sound":
            if not self.known_theoretical_results:
                raise ValueError("a questionable or ill-posed premise must state the known result(s) behind it")
            if len(self.suggested_reframe.strip()) < 15 or len(self.reframe_link.strip()) < 10:
                raise ValueError("a questionable or ill-posed premise needs suggested_reframe and reframe_link")
        return self


class QuestionProposal(StrictModel):
    question: str = Field(
        min_length=15,
        max_length=1000,
        description="Literature question about a mechanism or evidence gap, not a fully specified experiment.",
    )
    domain_terms: list[Annotated[str, Field(min_length=3, max_length=80)]] = Field(default_factory=list, max_length=4)
    rationale: str = Field(min_length=10, max_length=3000)
    within_mission: bool
    question_type: Literal["comparative", "mechanism"] | None = Field(
        default=None,
        description=(
            "'comparative' for a head-to-head comparison of methods on the target dataset, 'mechanism' for how/why a "
            "method's hyperparameters, components or properties affect its behaviour"
        ),
    )


class ResearchPlan(StrictModel):
    action: Literal["experiment", "pivot_question", "wait_resource", "conclude"]
    reason: str = Field(min_length=10, max_length=3000)
    evidence_ids: list[str] = Field(min_length=1, max_length=30)
    gap_id: str | None = None
    dataset_id: str | None = None
    dataset_ids: list[Annotated[str, Field(min_length=1, max_length=200)]] = Field(default_factory=list, max_length=20)
    hypothesis: str = Field(default="", max_length=3000)
    method_description: str = Field(default="", max_length=3000)
    expected_observation: str = Field(default="", max_length=3000)
    next_discriminating_test: str = Field(default="", max_length=3000)
    baseline_differentiation: str = Field(default="", max_length=3000)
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
    method_family: str | None = Field(
        default=None, max_length=200, description="Model family evaluated (e.g. the estimator class)"
    )
    trial_kind: Literal["main", "ablation", "analysis"] | None = Field(
        default=None,
        description="'ablation' for a single-factor sensitivity trial; 'analysis' for train-only dataset properties",
    )
    cv_folds: int | None = Field(
        default=None,
        ge=3,
        le=10,
        description="Stratified k-fold CV folds on the training split; required when the estimator is deterministic under seeds",
    )


class ResearchDecision(StrictModel):
    action: Literal["refine_design", "pivot_hypothesis", "pivot_question", "confirm", "conclude", "wait_resource"]
    reason: str = Field(min_length=10, max_length=3000)
    evidence_ids: list[str] = Field(min_length=1, max_length=30)


class ManuscriptProse(StrictModel):
    title: str = Field(default="", max_length=300)
    abstract: str = Field(default="", max_length=4000)
    introduction: str = Field(default="", max_length=6000)
    related_work: str = Field(default="", max_length=6000)
    methods: str = Field(default="", max_length=6000)
    results: str = Field(default="", max_length=6000)
    ablation: str = Field(default="", max_length=4000)
    limitations: str = Field(default="", max_length=4000)
    conclusion: str = Field(default="", max_length=4000)
