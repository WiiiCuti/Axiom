from __future__ import annotations

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Float,
    ForeignKey,
    Index,
    Integer,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy import text as sa_text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class AIModel(Base):
    __tablename__ = "models"

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    name: Mapped[str] = mapped_column(Text, nullable=False)
    provider: Mapped[str] = mapped_column(Text, nullable=False)
    type: Mapped[str] = mapped_column(Text, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=sa_text("true"))
    priority: Mapped[int] = mapped_column(Integer, nullable=False, server_default=sa_text("100"))
    created_at: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at: Mapped[str] = mapped_column(Text, nullable=False)

    __table_args__ = (
        CheckConstraint("type IN ('llm', 'embedding')", name="ck_models_type"),
        CheckConstraint("priority >= 0", name="ck_models_priority"),
        UniqueConstraint("provider", "name", "type", name="uq_models_provider_name_type"),
        Index("ix_models_type_active_priority", "type", "is_active", "priority"),
    )


class ModelAPIKey(Base):
    __tablename__ = "api_keys"

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    model_id: Mapped[str] = mapped_column(Text, ForeignKey("models.id", ondelete="CASCADE"), nullable=False)
    key_value: Mapped[str] = mapped_column(Text, nullable=False)
    key_fingerprint: Mapped[str | None] = mapped_column(Text)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=sa_text("true"))
    last_used_at: Mapped[str | None] = mapped_column(Text)
    error_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default=sa_text("0"))
    cooldown_until: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at: Mapped[str] = mapped_column(Text, nullable=False)

    __table_args__ = (
        CheckConstraint("error_count >= 0", name="ck_api_keys_error_count"),
        UniqueConstraint("model_id", "key_value", name="uq_api_keys_model_key"),
        UniqueConstraint("model_id", "key_fingerprint", name="uq_api_keys_model_fingerprint"),
        Index("ix_api_keys_model_active_created", "model_id", "is_active", "created_at"),
        Index("ix_api_keys_model_active_cooldown", "model_id", "is_active", "cooldown_until"),
    )


class Users(Base):
    __tablename__ = "users"

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    role: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[str] = mapped_column(Text, nullable=False)

    __table_args__ = (CheckConstraint("role IN ('researcher', 'reviewer')", name="ck_users_role"),)


class ReviewJob(Base):
    __tablename__ = "review_jobs"

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    user_id: Mapped[str] = mapped_column(Text, ForeignKey("users.id"), nullable=False)
    topic: Mapped[str] = mapped_column(Text, nullable=False)
    max_results: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False)
    current_node: Mapped[str] = mapped_column(Text, nullable=False)
    papers_found: Mapped[int] = mapped_column(Integer, nullable=False, server_default=sa_text("0"))
    error: Mapped[str | None] = mapped_column(Text)
    progress_json: Mapped[str] = mapped_column(Text, nullable=False, server_default=sa_text("'{}'"))
    created_at: Mapped[str] = mapped_column(Text, nullable=False)
    completed_at: Mapped[str | None] = mapped_column(Text)
    resume_claimed_at: Mapped[str | None] = mapped_column(Text)
    worker_id: Mapped[str | None] = mapped_column(Text)
    worker_heartbeat_at: Mapped[str | None] = mapped_column(Text)
    lease_expires_at: Mapped[str | None] = mapped_column(Text)
    execution_fence: Mapped[int] = mapped_column(Integer, nullable=False, server_default=sa_text("0"))


class ReviewReport(Base):
    __tablename__ = "review_reports"

    job_id: Mapped[str] = mapped_column(Text, ForeignKey("review_jobs.id"), primary_key=True)
    result_json: Mapped[str] = mapped_column(Text, nullable=False)
    hitl_approved: Mapped[int] = mapped_column(Integer, nullable=False, server_default=sa_text("0"))
    reviewer_notes: Mapped[str] = mapped_column(Text, nullable=False, server_default=sa_text("''"))
    reviewed_by: Mapped[str | None] = mapped_column(Text, ForeignKey("users.id"))
    created_at: Mapped[str] = mapped_column(Text, nullable=False)
    reviewed_at: Mapped[str | None] = mapped_column(Text)


class ReviewDecision(Base):
    __tablename__ = "review_decisions"

    job_id: Mapped[str] = mapped_column(Text, ForeignKey("review_jobs.id"), primary_key=True)
    reviewer_id: Mapped[str] = mapped_column(Text, primary_key=True)
    claim_id: Mapped[str] = mapped_column(Text, primary_key=True)
    verdict: Mapped[str] = mapped_column(Text, nullable=False)
    note: Mapped[str] = mapped_column(Text, nullable=False, server_default=sa_text("''"))
    reviewed_at: Mapped[str] = mapped_column(Text, nullable=False)

    __table_args__ = (CheckConstraint("verdict IN ('supported', 'unsupported')", name="ck_review_decisions_verdict"),)


class ReferenceCheck(Base):
    __tablename__ = "reference_checks"

    job_id: Mapped[str] = mapped_column(Text, ForeignKey("review_jobs.id"), primary_key=True)
    reviewer_id: Mapped[str] = mapped_column(Text, primary_key=True)
    paper_id: Mapped[str] = mapped_column(Text, primary_key=True)
    verdict: Mapped[str] = mapped_column(Text, nullable=False)
    note: Mapped[str] = mapped_column(Text, nullable=False, server_default=sa_text("''"))
    checked_at: Mapped[str] = mapped_column(Text, nullable=False)

    __table_args__ = (
        CheckConstraint("verdict IN ('pending', 'valid', 'invalid')", name="ck_reference_checks_verdict"),
    )


class ReportReview(Base):
    __tablename__ = "report_reviews"

    job_id: Mapped[str] = mapped_column(Text, ForeignKey("review_jobs.id"), primary_key=True)
    reviewer_id: Mapped[str] = mapped_column(Text, nullable=False)
    decision: Mapped[str] = mapped_column(Text, nullable=False)
    note: Mapped[str] = mapped_column(Text, nullable=False, server_default=sa_text("''"))
    reviewed_at: Mapped[str] = mapped_column(Text, nullable=False)

    __table_args__ = (CheckConstraint("decision IN ('approve', 'request_changes')", name="ck_report_reviews_decision"),)


class EvaluationRecord(Base):
    __tablename__ = "evaluation_records"

    job_id: Mapped[str] = mapped_column(Text, ForeignKey("review_jobs.id"), primary_key=True)
    evaluator_id: Mapped[str] = mapped_column(Text, nullable=False)
    manual_minutes: Mapped[float] = mapped_column(Float, nullable=False)
    assisted_minutes: Mapped[float] = mapped_column(Float, nullable=False)
    usefulness_score: Mapped[float] = mapped_column(Float, nullable=False)
    notes: Mapped[str | None] = mapped_column(Text)
    evaluated_at: Mapped[str] = mapped_column(Text, nullable=False)


class WorkspaceActor(Base):
    __tablename__ = "ws_actors"

    actor_id: Mapped[str] = mapped_column(Text, primary_key=True)
    display_name: Mapped[str] = mapped_column(Text, nullable=False, server_default=sa_text("''"))
    actor_type: Mapped[str] = mapped_column(Text, nullable=False, server_default=sa_text("'researcher'"))
    email: Mapped[str | None] = mapped_column(Text)
    image_url: Mapped[str | None] = mapped_column(Text)
    deleted_at: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at: Mapped[str] = mapped_column(Text, nullable=False)

    __table_args__ = (CheckConstraint("actor_type IN ('researcher', 'reviewer', 'admin')", name="ck_ws_actors_type"),)


class WorkspaceSession(Base):
    __tablename__ = "ws_sessions"

    session_hash: Mapped[str] = mapped_column(Text, primary_key=True)
    actor_id: Mapped[str] = mapped_column(Text, ForeignKey("ws_actors.actor_id"), nullable=False)
    expires_at: Mapped[str] = mapped_column(Text, nullable=False)
    revoked_at: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[str] = mapped_column(Text, nullable=False)


class WorkspaceProject(Base):
    __tablename__ = "ws_projects"

    project_id: Mapped[str] = mapped_column(Text, primary_key=True)
    name: Mapped[str] = mapped_column(Text, nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False, server_default=sa_text("''"))
    owner_id: Mapped[str] = mapped_column(Text, ForeignKey("ws_actors.actor_id"), nullable=False)
    active_report_version_id: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at: Mapped[str] = mapped_column(Text, nullable=False)


class WorkspaceMembership(Base):
    __tablename__ = "ws_project_memberships"

    project_id: Mapped[str] = mapped_column(Text, ForeignKey("ws_projects.project_id"), primary_key=True)
    actor_id: Mapped[str] = mapped_column(Text, ForeignKey("ws_actors.actor_id"), primary_key=True)
    project_role: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[str] = mapped_column(Text, nullable=False)

    __table_args__ = (
        CheckConstraint("project_role IN ('owner', 'researcher', 'reviewer')", name="ck_ws_memberships_role"),
    )


class WorkspaceReviewJob(Base):
    __tablename__ = "ws_project_review_jobs"

    job_id: Mapped[str] = mapped_column(Text, primary_key=True)
    project_id: Mapped[str] = mapped_column(Text, ForeignKey("ws_projects.project_id"), nullable=False)
    conversation_id: Mapped[str | None] = mapped_column(
        Text, ForeignKey("ws_conversations.conversation_id"), nullable=True
    )
    requested_by: Mapped[str] = mapped_column(Text, ForeignKey("ws_actors.actor_id"), nullable=False)
    parent_report_version_id: Mapped[str | None] = mapped_column(Text)
    purpose: Mapped[str] = mapped_column(Text, nullable=False)
    topic: Mapped[str] = mapped_column(Text, nullable=False, server_default=sa_text("''"))
    max_results: Mapped[int] = mapped_column(Integer, nullable=False, server_default=sa_text("10"))
    status: Mapped[str] = mapped_column(Text, nullable=False, server_default=sa_text("'queued'"))
    created_at: Mapped[str] = mapped_column(Text, nullable=False)


class WorkspaceResearchPlan(Base):
    __tablename__ = "ws_research_plans"

    plan_id: Mapped[str] = mapped_column(Text, primary_key=True)
    project_id: Mapped[str] = mapped_column(Text, ForeignKey("ws_projects.project_id"), nullable=False)
    conversation_id: Mapped[str | None] = mapped_column(Text, ForeignKey("ws_conversations.conversation_id"))
    prompt: Mapped[str] = mapped_column(Text, nullable=False)
    normalized_question: Mapped[str] = mapped_column(Text, nullable=False)
    sub_queries_json: Mapped[str] = mapped_column(Text, nullable=False)
    sources_json: Mapped[str] = mapped_column(Text, nullable=False)
    selection_criteria_json: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False)
    created_by: Mapped[str] = mapped_column(Text, ForeignKey("ws_actors.actor_id"), nullable=False)
    approved_by: Mapped[str | None] = mapped_column(Text, ForeignKey("ws_actors.actor_id"))
    approved_at: Mapped[str | None] = mapped_column(Text)
    job_id: Mapped[str | None] = mapped_column(Text, ForeignKey("ws_project_review_jobs.job_id"))
    created_at: Mapped[str] = mapped_column(Text, nullable=False)

    __table_args__ = (
        CheckConstraint("status IN ('proposed', 'approved', 'cancelled')", name="ck_ws_research_plans_status"),
    )


class WorkspaceReportVersion(Base):
    __tablename__ = "ws_report_versions"

    report_version_id: Mapped[str] = mapped_column(Text, primary_key=True)
    project_id: Mapped[str] = mapped_column(Text, ForeignKey("ws_projects.project_id"), nullable=False)
    job_id: Mapped[str | None] = mapped_column(Text)
    parent_report_version_id: Mapped[str | None] = mapped_column(Text)
    version_number: Mapped[int] = mapped_column(Integer, nullable=False)
    corpus_hash: Mapped[str] = mapped_column(Text, nullable=False)
    report_json: Mapped[str] = mapped_column(Text, nullable=False)
    change_reason: Mapped[str] = mapped_column(Text, nullable=False)
    created_by: Mapped[str] = mapped_column(Text, ForeignKey("ws_actors.actor_id"), nullable=False)
    created_at: Mapped[str] = mapped_column(Text, nullable=False)

    __table_args__ = (UniqueConstraint("project_id", "version_number", name="uq_ws_report_versions_project_version"),)


class WorkspaceInvitation(Base):
    __tablename__ = "ws_project_invitations"

    invitation_id: Mapped[str] = mapped_column(Text, primary_key=True)
    project_id: Mapped[str] = mapped_column(Text, ForeignKey("ws_projects.project_id"), nullable=False)
    job_id: Mapped[str] = mapped_column(Text, nullable=False)
    email: Mapped[str] = mapped_column(Text, nullable=False)
    token_hash: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    status: Mapped[str] = mapped_column(Text, nullable=False)
    invited_by: Mapped[str] = mapped_column(Text, ForeignKey("ws_actors.actor_id"), nullable=False)
    accepted_by: Mapped[str | None] = mapped_column(Text, ForeignKey("ws_actors.actor_id"))
    expires_at: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[str] = mapped_column(Text, nullable=False)
    responded_at: Mapped[str | None] = mapped_column(Text)
    email_delivery_status: Mapped[str] = mapped_column(Text, nullable=False, server_default=sa_text("'not_configured'"))
    email_attempts: Mapped[int] = mapped_column(Integer, nullable=False, server_default=sa_text("0"))
    last_email_attempt_at: Mapped[str | None] = mapped_column(Text)
    email_sent_at: Mapped[str | None] = mapped_column(Text)
    email_error: Mapped[str | None] = mapped_column(Text)
    resend_email_id: Mapped[str | None] = mapped_column(Text)

    __table_args__ = (UniqueConstraint("project_id", "job_id", "email", name="uq_ws_project_invitation_email"),)


class WorkspaceReviewAssignment(Base):
    __tablename__ = "ws_review_assignments"

    assignment_id: Mapped[str] = mapped_column(Text, primary_key=True)
    project_id: Mapped[str] = mapped_column(Text, ForeignKey("ws_projects.project_id"), nullable=False)
    job_id: Mapped[str] = mapped_column(Text, nullable=False)
    reviewer_id: Mapped[str] = mapped_column(Text, ForeignKey("ws_actors.actor_id"), nullable=False)
    invitation_id: Mapped[str | None] = mapped_column(Text, ForeignKey("ws_project_invitations.invitation_id"))
    status: Mapped[str] = mapped_column(Text, nullable=False)
    assigned_at: Mapped[str] = mapped_column(Text, nullable=False)
    submitted_at: Mapped[str | None] = mapped_column(Text)

    __table_args__ = (
        CheckConstraint("status IN ('assigned', 'submitted', 'revoked')", name="ck_ws_review_assignments_status"),
        UniqueConstraint("job_id", "reviewer_id", name="uq_ws_review_assignments_job_reviewer"),
    )


class WorkspaceReviewSubmission(Base):
    __tablename__ = "ws_review_submissions"

    submission_id: Mapped[str] = mapped_column(Text, primary_key=True)
    project_id: Mapped[str] = mapped_column(Text, ForeignKey("ws_projects.project_id"), nullable=False)
    job_id: Mapped[str] = mapped_column(Text, nullable=False)
    report_version_id: Mapped[str] = mapped_column(
        Text, ForeignKey("ws_report_versions.report_version_id"), nullable=False
    )
    reviewer_id: Mapped[str] = mapped_column(Text, ForeignKey("ws_actors.actor_id"), nullable=False)
    review_type: Mapped[str] = mapped_column(Text, nullable=False)
    decision: Mapped[str] = mapped_column(Text, nullable=False)
    note: Mapped[str] = mapped_column(Text, nullable=False, server_default=sa_text("''"))
    decisions_json: Mapped[str] = mapped_column(Text, nullable=False, server_default=sa_text("'[]'"))
    reference_checks_json: Mapped[str] = mapped_column(Text, nullable=False, server_default=sa_text("'[]'"))
    submitted_at: Mapped[str] = mapped_column(Text, nullable=False)

    __table_args__ = (
        CheckConstraint("review_type IN ('self_review', 'external_review')", name="ck_ws_review_submissions_type"),
        CheckConstraint("decision IN ('approve', 'request_changes')", name="ck_ws_review_submissions_decision"),
        UniqueConstraint(
            "job_id", "reviewer_id", "report_version_id", name="uq_ws_review_submissions_job_reviewer_report"
        ),
    )


class WorkspaceConversation(Base):
    __tablename__ = "ws_conversations"

    conversation_id: Mapped[str] = mapped_column(Text, primary_key=True)
    project_id: Mapped[str] = mapped_column(Text, ForeignKey("ws_projects.project_id"), nullable=False)
    created_by: Mapped[str] = mapped_column(Text, ForeignKey("ws_actors.actor_id"), nullable=False)
    active_report_version_id: Mapped[str | None] = mapped_column(Text)
    title: Mapped[str] = mapped_column(Text, nullable=False, server_default=sa_text("'New conversation'"))
    created_at: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at: Mapped[str] = mapped_column(Text, nullable=False)


class WorkspaceMessage(Base):
    __tablename__ = "ws_messages"

    message_id: Mapped[str] = mapped_column(Text, primary_key=True)
    conversation_id: Mapped[str] = mapped_column(Text, ForeignKey("ws_conversations.conversation_id"), nullable=False)
    client_message_id: Mapped[str | None] = mapped_column(Text)
    role: Mapped[str] = mapped_column(Text, nullable=False)
    message_type: Mapped[str] = mapped_column(Text, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    report_version_id: Mapped[str | None] = mapped_column(Text)
    content_scope: Mapped[str | None] = mapped_column(Text)
    limitations_json: Mapped[str] = mapped_column(Text, nullable=False, server_default=sa_text("'[]'"))
    context_artifact_ids_json: Mapped[str] = mapped_column(Text, nullable=False, server_default=sa_text("'[]'"))
    memory_ids_used_json: Mapped[str] = mapped_column(Text, nullable=False, server_default=sa_text("'[]'"))
    # Event-log spine fields (revision 0018): the message table is a projection
    # of ws_events "message/*" events — seq is monotonic per conversation,
    # surface separates "recorded" from "shown to the LLM", shadowed_by points
    # at the compaction summary covering this row, meta_json is the extension
    # bag so future event payloads never need another ALTER TABLE.
    seq: Mapped[int] = mapped_column(BigInteger, nullable=False)
    surface: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=sa_text("true"))
    shadowed_by: Mapped[str | None] = mapped_column(Text)
    meta_json: Mapped[str] = mapped_column(Text, nullable=False, server_default=sa_text("'{}'"))
    created_at: Mapped[str] = mapped_column(Text, nullable=False)

    __table_args__ = (
        CheckConstraint("role IN ('user', 'assistant')", name="ck_ws_messages_role"),
        UniqueConstraint("conversation_id", "client_message_id", name="uq_ws_messages_client_message"),
    )


class WorkspaceMessageCitation(Base):
    __tablename__ = "ws_message_citations"

    citation_id: Mapped[str] = mapped_column(Text, primary_key=True)
    message_id: Mapped[str] = mapped_column(Text, ForeignKey("ws_messages.message_id"), nullable=False)
    project_id: Mapped[str] = mapped_column(Text, ForeignKey("ws_projects.project_id"), nullable=False)
    report_version_id: Mapped[str] = mapped_column(Text, nullable=False)
    paper_id: Mapped[str] = mapped_column(Text, nullable=False)
    evidence_id: Mapped[str | None] = mapped_column(Text)
    quote: Mapped[str] = mapped_column(Text, nullable=False)
    source_url: Mapped[str] = mapped_column(Text, nullable=False)
    valid: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[str] = mapped_column(Text, nullable=False)


class WorkspaceMemory(Base):
    __tablename__ = "ws_memories"

    memory_id: Mapped[str] = mapped_column(Text, primary_key=True)
    scope: Mapped[str] = mapped_column(Text, nullable=False)
    project_id: Mapped[str] = mapped_column(Text, ForeignKey("ws_projects.project_id"), nullable=False)
    conversation_id: Mapped[str | None] = mapped_column(Text)
    memory_type: Mapped[str] = mapped_column(Text, nullable=False)
    content_json: Mapped[str] = mapped_column(Text, nullable=False)
    evidence_ids_json: Mapped[str] = mapped_column(Text, nullable=False, server_default=sa_text("'[]'"))
    report_version_id: Mapped[str | None] = mapped_column(Text)
    dependency_hash: Mapped[str | None] = mapped_column(Text)
    status: Mapped[str] = mapped_column(Text, nullable=False)
    created_by: Mapped[str] = mapped_column(Text, nullable=False)
    confirmed_by: Mapped[str | None] = mapped_column(Text)
    supersedes_memory_id: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[str] = mapped_column(Text, nullable=False)
    expires_at: Mapped[str | None] = mapped_column(Text)
    deleted_at: Mapped[str | None] = mapped_column(Text)

    __table_args__ = (CheckConstraint("scope IN ('session', 'project')", name="ck_ws_memories_scope"),)


class WorkspaceActionProposal(Base):
    __tablename__ = "ws_action_proposals"

    action_id: Mapped[str] = mapped_column(Text, primary_key=True)
    project_id: Mapped[str] = mapped_column(Text, ForeignKey("ws_projects.project_id"), nullable=False)
    conversation_id: Mapped[str | None] = mapped_column(Text)
    base_report_version_id: Mapped[str | None] = mapped_column(Text)
    action_type: Mapped[str] = mapped_column(Text, nullable=False)
    parameters_json: Mapped[str] = mapped_column(Text, nullable=False)
    reason: Mapped[str] = mapped_column(Text, nullable=False)
    source_feedback_id: Mapped[str | None] = mapped_column(Text)
    acceptance_criteria_json: Mapped[str] = mapped_column(Text, nullable=False)
    estimated_impact_json: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False)
    proposed_by: Mapped[str] = mapped_column(Text, nullable=False)
    approved_by: Mapped[str | None] = mapped_column(Text)
    approved_at: Mapped[str | None] = mapped_column(Text)
    idempotency_key: Mapped[str | None] = mapped_column(Text)
    approval_payload_hash: Mapped[str | None] = mapped_column(Text)
    executed_job_id: Mapped[str | None] = mapped_column(Text)
    result_report_version_id: Mapped[str | None] = mapped_column(Text)
    result_artifact_ids_json: Mapped[str] = mapped_column(Text, nullable=False, server_default=sa_text("'[]'"))
    failure_code: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[str] = mapped_column(Text, nullable=False)
    completed_at: Mapped[str | None] = mapped_column(Text)


class WorkspaceGap(Base):
    __tablename__ = "ws_gaps"

    gap_id: Mapped[str] = mapped_column(Text, primary_key=True)
    project_id: Mapped[str] = mapped_column(Text, ForeignKey("ws_projects.project_id"), nullable=False)
    report_version_id: Mapped[str] = mapped_column(Text, nullable=False)
    gap_type: Mapped[str] = mapped_column(Text, nullable=False)
    scoped_statement: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False)
    corpus_size: Mapped[int] = mapped_column(Integer, nullable=False)
    present_count: Mapped[int] = mapped_column(Integer, nullable=False)
    not_reported_count: Mapped[int] = mapped_column(Integer, nullable=False)
    unknown_count: Mapped[int] = mapped_column(Integer, nullable=False)
    source_scope: Mapped[str] = mapped_column(Text, nullable=False)
    content_scope: Mapped[str] = mapped_column(Text, nullable=False)
    coverage_json: Mapped[str] = mapped_column(Text, nullable=False)
    counterevidence_paper_ids_json: Mapped[str] = mapped_column(Text, nullable=False, server_default=sa_text("'[]'"))
    created_at: Mapped[str] = mapped_column(Text, nullable=False)

    __table_args__ = (
        UniqueConstraint("project_id", "report_version_id", "gap_id", name="uq_ws_gaps_project_report_gap"),
    )


class WorkspaceGapDecision(Base):
    __tablename__ = "ws_gap_decisions"

    decision_id: Mapped[str] = mapped_column(Text, primary_key=True)
    gap_id: Mapped[str] = mapped_column(Text, ForeignKey("ws_gaps.gap_id"), nullable=False)
    project_id: Mapped[str] = mapped_column(Text, nullable=False)
    report_version_id: Mapped[str] = mapped_column(Text, nullable=False)
    reviewer_id: Mapped[str] = mapped_column(Text, nullable=False)
    verdict: Mapped[str] = mapped_column(Text, nullable=False)
    revised_statement: Mapped[str | None] = mapped_column(Text)
    note: Mapped[str] = mapped_column(Text, nullable=False)
    reviewed_at: Mapped[str] = mapped_column(Text, nullable=False)


class WorkspaceReviewerFeedback(Base):
    __tablename__ = "ws_reviewer_feedback"

    feedback_id: Mapped[str] = mapped_column(Text, primary_key=True)
    project_id: Mapped[str] = mapped_column(Text, nullable=False)
    report_version_id: Mapped[str] = mapped_column(Text, nullable=False)
    source_decision_id: Mapped[str] = mapped_column(Text, nullable=False)
    target_type: Mapped[str] = mapped_column(Text, nullable=False)
    target_id: Mapped[str] = mapped_column(Text, nullable=False)
    verdict: Mapped[str] = mapped_column(Text, nullable=False)
    note: Mapped[str] = mapped_column(Text, nullable=False)
    revised_text: Mapped[str | None] = mapped_column(Text)
    requested_action: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False)
    action_id: Mapped[str | None] = mapped_column(Text)
    memory_id: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[str] = mapped_column(Text, nullable=False)
    acknowledged_at: Mapped[str | None] = mapped_column(Text)


class WorkspaceAuditEvent(Base):
    __tablename__ = "ws_audit_events"

    audit_id: Mapped[str] = mapped_column(Text, primary_key=True)
    project_id: Mapped[str] = mapped_column(Text, nullable=False)
    actor_id: Mapped[str] = mapped_column(Text, nullable=False)
    event_type: Mapped[str] = mapped_column(Text, nullable=False)
    entity_type: Mapped[str] = mapped_column(Text, nullable=False)
    entity_id: Mapped[str] = mapped_column(Text, nullable=False)
    base_version_id: Mapped[str | None] = mapped_column(Text)
    result_version_id: Mapped[str | None] = mapped_column(Text)
    correlation_id: Mapped[str] = mapped_column(Text, nullable=False)
    metadata_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[str] = mapped_column(Text, nullable=False)


class WorkspaceEvent(Base):
    __tablename__ = "ws_events"

    event_id: Mapped[str] = mapped_column(Text, primary_key=True)
    sequence: Mapped[int] = mapped_column(Integer, nullable=False)
    project_id: Mapped[str] = mapped_column(Text, nullable=False)
    conversation_id: Mapped[str | None] = mapped_column(Text)
    event_type: Mapped[str] = mapped_column(Text, nullable=False)
    entity_id: Mapped[str | None] = mapped_column(Text)
    data_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[str] = mapped_column(Text, nullable=False)

    __table_args__ = (UniqueConstraint("project_id", "sequence", name="uq_ws_events_project_sequence"),)


class WorkspaceCompaction(Base):
    """Bracket record for one compaction of a conversation (revision 0018).

    Written "started" BEFORE any shadowing happens and "committed" LAST, so a
    crash in between leaves a detectable orphan row instead of a lie.
    ``shadowed_seqs_json`` — not the from/to pair — is the authoritative list
    of covered message seq values, because a summary may replace a
    non-contiguous seq range.
    """

    __tablename__ = "ws_conversation_compactions"

    compaction_id: Mapped[str] = mapped_column(Text, primary_key=True)
    conversation_id: Mapped[str] = mapped_column(Text, ForeignKey("ws_conversations.conversation_id"), nullable=False)
    summary_memory_id: Mapped[str | None] = mapped_column(Text)
    shadowed_from_seq: Mapped[int | None] = mapped_column(BigInteger)
    shadowed_to_seq: Mapped[int | None] = mapped_column(BigInteger)
    shadowed_seqs_json: Mapped[str] = mapped_column(Text, nullable=False, server_default=sa_text("'[]'"))
    token_before: Mapped[int | None] = mapped_column(Integer)
    token_after: Mapped[int | None] = mapped_column(Integer)
    strategy: Mapped[str] = mapped_column(Text, nullable=False)
    strategy_version: Mapped[int] = mapped_column(Integer, nullable=False, server_default=sa_text("1"))
    status: Mapped[str] = mapped_column(Text, nullable=False)
    started_at: Mapped[str] = mapped_column(Text, nullable=False)
    ended_at: Mapped[str | None] = mapped_column(Text)


Index(
    "idx_ws_actors_email",
    func.lower(WorkspaceActor.email),
    unique=True,
    postgresql_where=WorkspaceActor.email.is_not(None) & WorkspaceActor.deleted_at.is_(None),
)
Index("idx_ws_memberships_actor", WorkspaceMembership.actor_id)
Index("idx_ws_reviews_project", WorkspaceReviewJob.project_id, WorkspaceReviewJob.created_at.desc())
Index("idx_ws_assignments_reviewer", WorkspaceReviewAssignment.reviewer_id, WorkspaceReviewAssignment.status)
Index("idx_ws_messages_conversation", WorkspaceMessage.conversation_id, WorkspaceMessage.created_at)
Index("ux_ws_messages_seq", WorkspaceMessage.conversation_id, WorkspaceMessage.seq, unique=True)
Index(
    "idx_ws_action_idempotency",
    WorkspaceActionProposal.project_id,
    WorkspaceActionProposal.idempotency_key,
    unique=True,
    postgresql_where=WorkspaceActionProposal.idempotency_key.is_not(None),
)


class AIInteractionLog(Base):
    """Per-call LLM accounting.

    The table shipped in migration ``202608070001`` but had no mapped class, so
    nothing could read or write it.  Budget enforcement needs exactly these
    columns, and ``_StructuredLLMInvoker`` already carries ``job_id`` and
    ``node_name`` for them.
    """

    __tablename__ = "ai_interaction_logs"

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    job_id: Mapped[str] = mapped_column(Text, nullable=False)
    trace_id: Mapped[str] = mapped_column(Text, nullable=False)
    node_name: Mapped[str] = mapped_column(Text, nullable=False)
    provider: Mapped[str] = mapped_column(Text, nullable=False)
    model: Mapped[str] = mapped_column(Text, nullable=False)
    event_type: Mapped[str] = mapped_column(Text, nullable=False)
    attempt: Mapped[int] = mapped_column(Integer, nullable=False, server_default=sa_text("1"))
    status: Mapped[str] = mapped_column(Text, nullable=False)
    prompt_preview: Mapped[str] = mapped_column(Text, nullable=False, server_default=sa_text("''"))
    response_preview: Mapped[str] = mapped_column(Text, nullable=False, server_default=sa_text("''"))
    prompt_payload: Mapped[str] = mapped_column(Text, nullable=False, server_default=sa_text("''"))
    response_payload: Mapped[str] = mapped_column(Text, nullable=False, server_default=sa_text("''"))
    tokens_prompt: Mapped[int | None] = mapped_column(Integer)
    tokens_completion: Mapped[int | None] = mapped_column(Integer)
    latency_ms: Mapped[int | None] = mapped_column(Integer)
    error_type: Mapped[str | None] = mapped_column(Text)
    error_message: Mapped[str | None] = mapped_column(Text)
    # nullable: legacy rows and text-only calls carry no tier information.
    structured_output_mode: Mapped[str | None] = mapped_column(Text)
    parse_success: Mapped[bool | None] = mapped_column(Boolean)
    validation_success: Mapped[bool | None] = mapped_column(Boolean)
    retry_count: Mapped[int | None] = mapped_column(Integer)
    created_at: Mapped[str] = mapped_column(Text, nullable=False)


# The daily-spend query filters on created_at alone, across every job.
Index("idx_ai_interaction_created", AIInteractionLog.created_at)
Index("idx_ai_interaction_job", AIInteractionLog.job_id, AIInteractionLog.created_at)


# Import after Base and the legacy models are defined.  This registers the
# additive research tables with the same metadata used by Alembic and tests,
# without mixing a new bounded context into the legacy model file.
from src.db import discovery_models as _discovery_models  # noqa: E402, F401
from src.db import graph_models as _graph_models  # noqa: E402, F401
from src.db import research_models as _research_models  # noqa: E402, F401
from src.db import shared_models as _shared_models  # noqa: E402, F401
from src.experiments import models as _experiment_models  # noqa: E402, F401
from src.research_programs import models as _program_models  # noqa: E402, F401
