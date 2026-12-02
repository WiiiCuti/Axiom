from __future__ import annotations

from typing import Any, Literal, NotRequired, TypedDict

Role = Literal["researcher", "reviewer"]

JobStatus = Literal[
    "queued",
    "running",
    "resuming",
    "hitl_waiting",
    "approved",
    "changes_requested",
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

EvidenceVerdict = Literal["supported", "partial", "unsupported", "uncertain"]


class AgentDecision(TypedDict):
    decision_id: str
    node: str
    action: Literal[
        "continue",
        "refine_query",
        "skip_potential_gaps",
        "reject_claim",
        "revise_claims",
        "wait_for_human",
        "finish",
        "fail",
    ]
    reason: str
    created_at: str


class Paper(TypedDict):
    paper_id: str
    title: str
    authors: list[str]
    year: int | None
    doi: str | None
    url: str
    abstract: str
    cited_by_count: int
    is_open_access: bool
    license: NotRequired[str | None]
    pdf_url: NotRequired[str | None]
    # G2.2 freshness needs month precision; a bare year cannot tell January
    # from December in a six-month recency window.
    publication_date: NotRequired[str | None]
    source: NotRequired[Literal["openalex", "semantic_scholar", "arxiv", "crossref_web_metadata"]]
    relevance_score: NotRequired[float]
    rank: NotRequired[int]
    relevance_label: NotRequired[Literal["direct", "supporting", "background", "irrelevant"]]
    relevance_reason: NotRequired[str]
    # G3.1: provenance marker ("snowball:<direction>") for papers that joined
    # the corpus through citation-graph expansion rather than keyword search.
    snowball_source: NotRequired[str]
    # Metadata-first retrieval: what the paper's evidence can rest on. An
    # abstract_only paper is never fetched and is cited from its abstract only.
    evidence_basis: NotRequired[Literal["full_text", "abstract_only"]]
    evidence_quote: NotRequired[str | None]
    direct_validation: NotRequired[dict]
    # Provider ids of duplicate records merged into this one (same DOI/title).
    merged_paper_ids: NotRequired[list[str]]
    merged_dois: NotRequired[list[str]]


class EvidenceQuote(TypedDict):
    paper_id: str
    quote: str
    section: str
    source_level: NotRequired[Literal["full_text", "abstract", "snippet"]]
    document_id: NotRequired[str]
    start_char: NotRequired[int]
    end_char: NotRequired[int]
    retrieval_score: NotRequired[float]


class ClaimCandidate(TypedDict):
    claim_id: NotRequired[str]
    claim_type: ClaimType
    text: str
    supporting_paper_ids: list[str]
    evidence: list[EvidenceQuote]


class Claim(ClaimCandidate):
    claim_id: str
    validation_status: Literal["valid", "rejected"]
    validation_errors: list[str]
    evidence_confidence: NotRequired[Literal["high", "low"]]
    requires_human_review: NotRequired[bool]
    evidence_verdict: NotRequired[EvidenceVerdict]


class EvidenceRow(TypedDict):
    paper_id: str
    citation_label: str
    title: str
    year: int | None
    url: str
    method_claim_id: str | None
    dataset_claim_id: str | None
    contribution_claim_id: str | None
    limitation_claim_id: str | None


class LiteratureReviewSection(TypedDict):
    title: str
    paragraphs: list[str]
    supporting_paper_ids: list[str]


class LiteratureReview(TypedDict):
    title: str
    abstract: str
    introduction: str
    sections: list[LiteratureReviewSection]
    conclusion: str
    limitations: str


class Theme(TypedDict):
    theme_id: str
    title: str
    summary_claim_id: str
    supporting_paper_ids: list[str]


class GapCoverage(TypedDict):
    paper_id: str
    mentioned: bool
    evidence_quote: str | None
    source_level: NotRequired[Literal["full_text", "abstract", "snippet"]]


class PotentialGap(TypedDict):
    gap_id: str
    claim_id: str
    aspect: str
    papers_checked: int
    coverage: list[GapCoverage]
    scope_statement: str
    checked_paper_fingerprints: NotRequired[dict[str, str]]
    verification_history: NotRequired[list[dict[str, Any]]]
    gap_type: NotRequired[Literal["topical", "method", "contradiction", "evaluation"]]
    confidence: NotRequired[Literal["low", "medium", "high"]]
    counter_search_query: NotRequired[str]
    reviewer_rationale: NotRequired[str]
    verification_status: NotRequired[
        Literal[
            "grounded",
            "needs_counter_search",
            "reviewed",
            "not_refuted_by_counter_search",
            "counter_evidence_candidate",
            "counter_evidence_confirmed_by_abstract",
            "counter_search_incomplete",
            "internal_consistency_conflict",
            # Read compatibility for results written before Phase A. New code
            # must not emit these labels because they overstate retrieval.
            "verified_by_counter_search",
            "refuted_by_counter_search",
            "counter_search_failed",
            # G3.2: corpus built from too few distinct queries — absence
            # claims stay unsampled, never presented as gaps.
            "under_sampled",
            # Historical freshness-only verdict; reverified on pipeline resume.
            "contested",
        ]
    ]
    # Counter-search evidence (gap_countersearch, G2.1); present after verify_gaps.
    counter_search_attempts: NotRequired[list[dict[str, Any]]]
    counter_evidence_candidates: NotRequired[list[dict[str, Any]]]
    counter_evidence_adjudications: NotRequired[list[dict[str, Any]]]
    counter_evidence_adjudication_error: NotRequired[str]
    internal_consistency_conflicts: NotRequired[list[dict[str, Any]]]
    # Read compatibility for historical job state.
    counter_evidence_papers: NotRequired[list[dict[str, Any]]]
    counter_searched_at: NotRequired[str]
    # Activity and nearest work are context, independent from verification.
    nearest_papers: NotRequired[list[dict[str, Any]]]
    recent_activity_papers: NotRequired[list[dict[str, Any]]]
    activity_status: NotRequired[Literal["active", "not_observed"]]
    positioning_statement: NotRequired[str]
    # G2.4 gap card: METHOD×DATASET pairs with textual evidence + metric/
    # baseline context + stakes/feasibility proxies (gap_card service).
    gap_card: NotRequired[dict[str, Any]]
    # G5.1: hostile peer-review verdict over the card ("sound"|"questionable"
    # plus concrete holes). Advisory only — never changes verification.
    card_critique: NotRequired[dict[str, Any]]


class Reference(TypedDict):
    paper_id: str
    title: str
    authors: list[str]
    year: int | None
    doi: str | None
    url: str
    source: Literal["openalex", "semantic_scholar", "arxiv"]
    metadata_valid: bool


class QuickOverviewCitation(TypedDict):
    paper_id: str
    title: str
    doi: str | None
    url: str


class QuickOverview(TypedDict):
    summary: str
    citations: list[QuickOverviewCitation]


class ReferenceCheck(TypedDict):
    paper_id: str
    verdict: Literal["valid", "invalid"]
    note: str


class ReviewDecision(TypedDict):
    claim_id: str
    verdict: Literal["supported", "unsupported"]
    note: str


class EvaluationRecord(TypedDict):
    job_id: str
    evaluator_id: str
    manual_minutes: float
    assisted_minutes: float
    usefulness_score: int
    notes: str


RevisionSource = Literal["grounding", "reviewer", "critic"]


class RevisionRecord(TypedDict):
    """RevisionRecord component."""

    revision_id: str
    claim_id: str
    source: RevisionSource
    action: Literal["revise", "narrow", "discard"]
    reason: str
    review_round: int
    revised_text: str
    previous_text: str


class AgentState(TypedDict, total=False):
    execution_mode: Literal["review", "autonomous"]
    # A fast, abstract-only preview surfaced to the user while the slow
    # full-text extract/synthesize/compose stretch is still running in the
    # background. Every citation is looked up from the corpus record, never
    # trusted verbatim from the model, so it can never point to a fabricated DOI.
    quick_overview: QuickOverview
    embedding_backend: Literal["primary", "fallback"]
    embedding_collection: str
    response_language: NotRequired[Literal["Vietnamese", "English"] | None]
    synthesis_completed: bool
    job_id: str
    thread_id: str
    session_id: str
    conversation_id: str | None
    original_topic: str
    intent: Literal["axiom", "general_knowledge", "chat_corpus", "unsafe", "out_of_scope"]
    intent_reason: str
    assistant_response: str
    # Project-scoped research artifacts produced after a completed axiom.
    project_id: str | None
    corpus_version_id: str | None
    corpus_build_job_id: str | None
    _markdown_cache: dict[str, str]
    # Per-stage received/emitted/dropped accounting; see services.pipeline_ledger.
    _ledger: list[dict[str, Any]]
    search_query: str
    normalized_question: str
    max_results: int
    user_id: str
    conversation_history: list[dict[str, str]]

    search_attempt: int
    max_search_attempts: int
    grounding_revision_attempt: int
    review_revision_attempt: int
    max_claim_revision_attempts: int
    # Critic outcome for the current pass: the serialized Verdict from
    # src.agents.critic. The router reads `next_remedy` from it instead of
    # comparing raw counts, so the quality bar lives in one place.
    critic_verdict: dict[str, Any] | None
    # How many critic-driven repair loops this run has already spent. Distinct
    # from search_attempt / grounding_revision_attempt, which count one
    # specific remedy each; this counts the outer loop.
    remedy_rounds: int
    research_progress: list[dict[str, Any]]
    consecutive_no_progress: int
    active_research_question: str
    angle_shift_count: int
    angle_shift_history: list[dict[str, Any]]
    best_research_snapshot: dict[str, Any] | None
    stop_reason: str | None
    # ISO timestamp the run started, for the wall-clock ceiling. Set once at
    # plan_search and carried through resume so a paused run is not charged
    # for the time it spent waiting on a human.
    run_started_at: str
    # Serialized BudgetStatus from the last check, surfaced in the report so a
    # run stopped by a ceiling says so instead of looking merely mediocre.
    budget_status: dict[str, Any] | None
    revision_source: RevisionSource | None
    query_history: list[str]
    sub_queries: list[str]
    # Purpose per sub-query when not the main corpus ("premise": premise-search
    # queries of a research program, searched unanchored and judged separately).
    sub_query_purposes: dict[str, str]
    # Mechanism questions: planner-derived method / property terms that drive the primary
    # (dataset-free) sub-queries, the lexical candidate scope and the embedding ranking query.
    question_focus: dict[str, list[str]]
    # Last search attempt: per sub-query purpose and anchors, co-occurrence pairs (diagnostics).
    retrieval_plan: dict[str, Any]
    # Premise-search outcome: queries, judged papers (validated abstract quotes).
    premise_evidence: dict[str, Any]
    required_terms: list[str]
    excluded_terms: list[str]
    selected_paper_ids: list[str]
    hitl_stage: Literal["subqueries", "papers", "review"] | None
    decisions: list[AgentDecision]

    papers: list[Paper]
    source_warnings: list[str]
    search_health: list[dict]
    literature_context: dict
    screening_diagnostics: dict
    screening_repair_count: int
    # G5.3: valid-claim pairs from this corpus taking opposite stances on a
    # shared subject — surfaced into the report instead of silently averaged.
    contradictions: list[dict[str, Any]]
    # G3.1b: seed→snowballed citation pairs for deterministic CITES edges.
    snowball_pairs: list[dict[str, str]]

    claim_candidates: list[ClaimCandidate]
    claims: list[Claim]
    evidence_rows: list[EvidenceRow]
    themes: list[Theme]
    potential_gaps: list[PotentialGap]
    references: list[Reference]
    scope_disclaimer: str
    gap_analysis_completed: bool
    gap_verification_completed: bool
    literature_review: LiteratureReview | None

    rejected_claims: list[Claim]
    validation_warnings: list[str]
    revision_log: list[RevisionRecord]

    status: JobStatus
    current_node: str
    hitl_payload: dict | None
    hitl_decision: Literal["approve", "request_changes", "remedy"] | None
    review_decisions: list[ReviewDecision]
    reference_checks: list[ReferenceCheck]
    review_feedback: str
    error: str | None
