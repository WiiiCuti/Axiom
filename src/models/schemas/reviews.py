from typing import Any, Literal

from pydantic import BaseModel, Field, HttpUrl, field_validator

Role = Literal["researcher", "reviewer"]
JobStatus = Literal[
    "queued",
    "running",
    "resuming",
    "hitl_waiting",
    "approved",
    "changes_requested",
    "cancelled",
    "error",
]
ClaimType = Literal[
    "method",
    "dataset",
    "contribution",
    "limitation",
    "theme",
    "potential_gap",
]
DecisionAction = Literal[
    "continue",
    "refine_query",
    "skip_potential_gaps",
    "reject_claim",
    "revise_claims",
    "wait_for_human",
    "finish",
    "fail",
]


class AxiomRequest(BaseModel):
    topic: str = Field(..., min_length=3, max_length=1000)
    max_results: int = Field(default=10, ge=10, le=20)
    user_id: str = Field(..., min_length=1, max_length=100)
    role: Role = "researcher"
    execution_mode: Literal["review", "autonomous"] = "review"
    response_language: Literal["Vietnamese", "English"] | None = None

    @field_validator("topic")
    @classmethod
    def normalize_topic(cls, value: str) -> str:
        return " ".join(value.split())


class JobStartResponse(BaseModel):
    job_id: str
    thread_id: str
    status: Literal["queued"]


class DecisionSummaryResponse(BaseModel):
    action: DecisionAction
    reason: str


class NodeTraceResponse(BaseModel):
    trace_id: str
    node: str
    summary: str
    created_at: str
    papers_found: int = 0


class ProgressPaperResponse(BaseModel):
    paper_id: str
    source: str = "unknown"
    title: str
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    url: str = ""
    cited_by_count: int = 0
    relevance_score: float | None = None


class QuickOverviewCitationResponse(BaseModel):
    paper_id: str
    title: str
    doi: str | None = None
    url: str = ""


class QuickOverviewResponse(BaseModel):
    summary: str
    citations: list[QuickOverviewCitationResponse] = Field(default_factory=list)


class JobStatusResponse(BaseModel):
    job_id: str
    status: JobStatus
    current_node: str
    papers_found: int
    valid_claims: int = 0
    search_attempt: int = 0
    grounding_revision_attempt: int = 0
    review_revision_attempt: int = 0
    search_query: str | None = None
    query_history: list[str] = Field(default_factory=list)
    sub_queries: list[str] = Field(default_factory=list)
    selected_paper_ids: list[str] = Field(default_factory=list)
    embedding_backend: Literal["primary", "fallback"] | None = None
    embedding_collection: str | None = None
    hitl_stage: Literal["subqueries", "papers", "review"] | None = None
    execution_mode: Literal["review", "autonomous"] = "review"
    ledger: list[dict[str, Any]] = Field(default_factory=list)
    last_decision: DecisionSummaryResponse | None = None
    warnings: list[str] = Field(default_factory=list)
    node_trace: list[NodeTraceResponse] = Field(default_factory=list)
    papers: list[ProgressPaperResponse] = Field(default_factory=list)
    quick_overview: QuickOverviewResponse | None = None
    error: str | None = None


class WorkflowResumeRequest(BaseModel):
    stage: Literal["subqueries", "papers"]
    sub_queries: list[str] = Field(default_factory=list, max_length=12)
    mode: Literal["manual", "ranked"] = "ranked"
    selected_paper_ids: list[str] = Field(default_factory=list, max_length=50)


class PaperResponse(BaseModel):
    paper_id: str
    title: str
    authors: list[str]
    year: int | None
    doi: str | None
    url: HttpUrl
    abstract: str
    cited_by_count: int
    is_open_access: bool
    pdf_url: HttpUrl | None = None
    relevance_score: float | None = None
    rank: int | None = None
    review_status: Literal["pending", "valid", "invalid"] = "pending"

    @field_validator("pdf_url", mode="before")
    @classmethod
    def blank_pdf_url_means_absent(cls, value: object) -> object:
        """Treat "" as "no PDF", the way every reader of this field already does.

        Providers return an empty string as readily as they omit the key, and
        reports persisted before this was normalised still hold one. Rejecting them
        would fail the whole report over a field that carries no information.
        """
        return value or None


class SelectedPapersRequest(BaseModel):
    papers: list[PaperResponse] = Field(default_factory=list)
    replace_existing: bool = True


class SelectedPapersIndexResponse(BaseModel):
    job_id: str
    indexed_papers: int
    replace_existing: bool
    collection: str


class SelectedPapersQueryRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=1000)
    limit: int = Field(default=10, ge=1, le=50)


class SelectedPapersQueryResponse(BaseModel):
    job_id: str
    query: str
    limit: int
    results: list[PaperResponse]


class EvidenceQuoteResponse(BaseModel):
    paper_id: str
    quote: str
    section: str
    source_level: Literal["full_text", "abstract", "snippet"] = "abstract"
    document_id: str | None = None
    start_char: int | None = None
    end_char: int | None = None
    retrieval_score: float | None = None


class ClaimResponse(BaseModel):
    claim_id: str
    claim_type: ClaimType
    text: str
    supporting_paper_ids: list[str]
    evidence: list[EvidenceQuoteResponse]
    validation_status: Literal["valid", "rejected"]
    validation_errors: list[str]
    evidence_confidence: Literal["high", "low"] = "low"
    requires_human_review: bool = True
    evidence_verdict: Literal["supported", "partial", "unsupported", "uncertain"] = "uncertain"


class EvidenceRowResponse(BaseModel):
    paper_id: str
    citation_label: str
    title: str
    year: int | None
    url: HttpUrl
    method_claim_id: str | None
    dataset_claim_id: str | None
    contribution_claim_id: str | None
    limitation_claim_id: str | None


class LiteratureReviewSectionResponse(BaseModel):
    title: str
    paragraphs: list[str]
    supporting_paper_ids: list[str]


class LiteratureReviewResponse(BaseModel):
    title: str
    abstract: str
    introduction: str
    sections: list[LiteratureReviewSectionResponse]
    conclusion: str
    limitations: str


class ThemeResponse(BaseModel):
    theme_id: str
    title: str
    summary_claim_id: str
    supporting_paper_ids: list[str]


class GapCoverageResponse(BaseModel):
    paper_id: str
    mentioned: bool
    evidence_quote: str | None


class PotentialGapResponse(BaseModel):
    gap_id: str
    claim_id: str
    aspect: str
    papers_checked: int
    coverage: list[GapCoverageResponse]
    scope_statement: str
    gap_type: Literal["topical", "method", "contradiction", "evaluation"] | None = None
    confidence: Literal["low", "medium", "high"] | None = None
    counter_search_query: str | None = None
    reviewer_rationale: str | None = None
    verification_status: (
        Literal[
            "grounded",
            "needs_counter_search",
            "reviewed",
            "not_refuted_by_counter_search",
            "counter_evidence_candidate",
            "counter_evidence_confirmed_by_abstract",
            "counter_search_incomplete",
            "internal_consistency_conflict",
            # Read compatibility for historical job results. New writes use
            # the protocol-bound Phase A statuses above.
            "verified_by_counter_search",
            "refuted_by_counter_search",
            "counter_search_failed",
            # G3.2: corpus was built from too few distinct queries to support
            # any absence claim; the gap never reaches the dossier.
            "under_sampled",
            # G2.2: fresh (<6 months) work exists in the area — not an open gap.
            "contested",
        ]
        | None
    ) = None
    counter_search_attempts: list[dict[str, Any]] | None = None
    counter_evidence_candidates: list[dict[str, Any]] | None = None
    counter_evidence_adjudications: list[dict[str, Any]] | None = None
    counter_evidence_adjudication_error: str | None = None
    internal_consistency_conflicts: list[dict[str, Any]] | None = None
    # Historical result compatibility.
    counter_evidence_papers: list[dict[str, Any]] | None = None
    counter_searched_at: str | None = None
    verification_history: list[dict[str, Any]] = Field(default_factory=list)
    nearest_papers: list[dict[str, Any]] | None = None
    recent_activity_papers: list[dict[str, Any]] | None = None
    activity_status: Literal["active", "not_observed"] | None = None
    positioning_statement: str | None = None
    # G2.4: actionable card built from published graph snapshots.
    gap_card: dict[str, Any] | None = None
    # G5.1: hostile peer-review verdict over the card (advisory only).
    card_critique: dict[str, Any] | None = None


class ReferenceResponse(BaseModel):
    paper_id: str
    title: str
    authors: list[str]
    year: int | None
    doi: str | None
    url: HttpUrl
    source: Literal["openalex", "semantic_scholar", "arxiv"]
    metadata_valid: bool
    review_status: Literal["pending", "valid", "invalid"] = "pending"


class AgentDecisionResponse(BaseModel):
    decision_id: str
    node: str
    action: DecisionAction
    reason: str
    created_at: str

    @field_validator("action", mode="before")
    @classmethod
    def _heal_legacy_remedy_actions(cls, value: str) -> str:
        """Normalize compound "remedy:<node>" actions written by early P1 builds.

        Stored reports are immutable; the read model heals them instead of
        failing the whole result payload with a 500.
        """
        if isinstance(value, str) and value.startswith("remedy:"):
            node = value.removeprefix("remedy:")
            return node if node in ("refine_query", "revise_claims") else "continue"
        return value


class ReviewSummaryResponse(BaseModel):
    total_claims: int
    reviewed_claims: int
    supported_claims: int
    unsupported_claims: int


class RevisionRecordResponse(BaseModel):
    revision_id: str
    claim_id: str
    source: Literal["grounding", "reviewer", "critic"]
    action: Literal["revise", "narrow", "discard"]
    reason: str
    review_round: int
    revised_text: str
    previous_text: str


class ReviewDecisionResponse(BaseModel):
    claim_id: str
    verdict: Literal["supported", "unsupported"]
    note: str


class ReferenceCheckResponse(BaseModel):
    paper_id: str
    verdict: Literal["valid", "invalid"]
    note: str


class ReviewAuditResponse(BaseModel):
    reviewer_id: str
    report_decision: Literal["approve", "request_changes"]
    report_note: str
    reviewed_at: str
    decisions: list[ReviewDecisionResponse]
    reference_checks: list[ReferenceCheckResponse]


class AxiomResultResponse(BaseModel):
    job_id: str
    status: JobStatus
    topic: str
    original_topic: str
    # The finalize step seals a corpus and queues its graph build; without these
    # the client has no way to reach the scientific-graph endpoints for a review.
    project_id: str | None = None
    corpus_version_id: str | None = None
    corpus_build_job_id: str | None = None
    intent: Literal["axiom", "out_of_scope", "unsafe"] = "axiom"
    assistant_response: str = ""
    response_language: Literal["Vietnamese", "English"] | None = None
    search_query: str
    query_history: list[str]
    papers_count: int
    papers: list[PaperResponse]
    claims: list[ClaimResponse]
    evidence_rows: list[EvidenceRowResponse]
    themes: list[ThemeResponse]
    potential_gaps: list[PotentialGapResponse]
    references: list[ReferenceResponse]
    scope_disclaimer: str
    literature_review: LiteratureReviewResponse | None = None
    decision_trace: list[AgentDecisionResponse]
    revision_log: list[RevisionRecordResponse] = Field(default_factory=list)
    source_warnings: list[str] = Field(default_factory=list)
    validation_warnings: list[str] = Field(default_factory=list)
    # Per-stage received/emitted/dropped accounting for this run.
    ledger: list[dict[str, Any]] = Field(default_factory=list)
    quality_status: Literal["passed", "needs_remedy", "not_evaluated"] = "not_evaluated"
    critic_verdict: dict[str, Any] | None = None
    budget_status: dict[str, Any] | None = None
    stop_reason: str | None = None
    active_research_question: str | None = None
    research_progress: list[dict[str, Any]] = Field(default_factory=list)
    angle_shift_history: list[dict[str, Any]] = Field(default_factory=list)
    search_attempt: int = 0
    grounding_revision_attempt: int = 0
    review_revision_attempt: int = 0
    review_summary: ReviewSummaryResponse
    review: ReviewAuditResponse | None = None


class ProviderRouteResponse(BaseModel):
    provider: str
    model: str


class AgentStatusResponse(BaseModel):
    status: Literal["configured", "misconfigured"]
    agent: str
    providers: list[ProviderRouteResponse]
    failover_enabled: bool
    runtime_verified: Literal[False] = False
    detail: str


class ReviewDecisionRequest(BaseModel):
    claim_id: str
    verdict: Literal["supported", "unsupported"]
    note: str = Field(default="", max_length=2000)


class ReferenceCheckRequest(BaseModel):
    paper_id: str
    # "pending" must stay accepted so submit_review_decision can answer with the
    # actionable pending_paper_ids error instead of a generic schema rejection.
    verdict: Literal["pending", "valid", "invalid"]
    note: str = Field(default="", max_length=2000)


class ReviewRequest(BaseModel):
    reviewer_id: str = Field(..., min_length=1, max_length=100)
    role: Role
    decisions: list[ReviewDecisionRequest]
    reference_checks: list[ReferenceCheckRequest]
    report_decision: Literal["approve", "request_changes"]
    report_note: str = Field(default="", max_length=2000)


class ReviewResponse(BaseModel):
    job_id: str
    status: Literal["approved", "changes_requested", "resuming"]
    reviewed_claims: int
    supported_claims: int
    unsupported_claims: int
    claim_support_accuracy: float | None
    checked_references: int
    valid_references: int
    invalid_references: int
    reference_validity: float | None


class EvaluationRequest(BaseModel):
    evaluator_id: str
    manual_minutes: float = Field(..., gt=0.0)
    assisted_minutes: float = Field(..., gt=0.0)
    usefulness_score: float = Field(..., ge=1.0, le=5.0)
    notes: str = ""


class EvaluationResponse(EvaluationRequest):
    job_id: str
    evaluated_at: str


class ReviewMetricsResponse(BaseModel):
    reports_evaluated: int
    claims_reviewed: int
    supported_claims: int
    claim_support_accuracy: float
    claim_review_coverage: float
    references_checked: int
    valid_references: int
    reference_validity: float
    reference_review_coverage: float
    median_time_reduction: float
    quality_gate_passed: bool


class JobListItem(BaseModel):
    job_id: str
    topic: str
    user_id: str
    status: JobStatus
    papers_found: int
    created_at: str


class AcceptedPaperEmbeddingResponse(BaseModel):
    """Result of resolving and indexing an accepted paper's full text."""

    job_id: str
    paper_id: str
    indexed_chunks: int
    embedding_model: str
    embedding_dimensions: int
    collection: str
    full_text_source: str
