from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Query, status

from src.config import get_settings
from src.models.schemas.reviews import (
    AcceptedPaperEmbeddingResponse,
    AgentStatusResponse,
    AxiomRequest,
    AxiomResultResponse,
    EvaluationRequest,
    EvaluationResponse,
    JobListItem,
    JobStartResponse,
    JobStatus,
    JobStatusResponse,
    PaperResponse,
    ReviewMetricsResponse,
    ReviewRequest,
    ReviewResponse,
    SelectedPapersIndexResponse,
    SelectedPapersQueryRequest,
    SelectedPapersQueryResponse,
    SelectedPapersRequest,
    WorkflowResumeRequest,
)
from src.services.full_text import FullTextResolver, FullTextUnavailableError
from src.services.jobs import AxiomJobService
from src.services.llm import get_llm_route_status
from src.services.redis_jobs import get_job_notifier
from src.services.repositories.reviews import JobRepository
from src.services.vector_store import QdrantVectorStore, VectorStoreError

router = APIRouter()
repository = JobRepository()
job_service = AxiomJobService(repository)
STRUCTURED_RESULT_FIELDS = {
    "papers",
    "claims",
    "evidence_rows",
    "themes",
    "potential_gaps",
    "references",
    "decision_trace",
}


@router.get("/health")
async def api_health() -> dict[str, str]:
    return {"status": "ok", "service": "axiom-agent"}


@router.get("/status", response_model=AgentStatusResponse)
async def agent_status() -> AgentStatusResponse:
    try:
        providers = get_llm_route_status()
        return AgentStatusResponse(
            status="configured",
            agent="Axiom LangGraph",
            providers=providers,
            failover_enabled=get_settings().llm_failover_enabled,
            runtime_verified=False,
            detail=(
                "Provider configuration is complete. Runtime quota and connectivity "
                "are verified only when a review invokes the provider."
            ),
        )
    except ValueError as exc:
        return AgentStatusResponse(
            status="misconfigured",
            agent="Axiom LangGraph",
            providers=[],
            failover_enabled=get_settings().llm_failover_enabled,
            runtime_verified=False,
            detail=str(exc),
        )


@router.post(
    "/reviews",
    response_model=JobStartResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def start_review_job(
    request: AxiomRequest,
) -> JobStartResponse:
    if request.role != "researcher":
        raise HTTPException(status_code=403, detail="Only researchers can create review jobs")
    job_id = f"job_{uuid4().hex}"
    repository.create_job(
        job_id,
        request.user_id,
        request.role,
        request.topic,
        request.max_results,
        request.execution_mode,
        response_language=request.response_language,
    )
    await get_job_notifier().notify(job_id, "run")
    return JobStartResponse(job_id=job_id, thread_id=job_id, status="queued")


@router.get("/reviews", response_model=list[JobListItem])
async def list_review_jobs(
    role: str = Query(...),
    limit: int = Query(default=50, ge=1, le=100),
    job_status: JobStatus | None = Query(default=None, alias="status"),
) -> list[JobListItem]:
    if role != "reviewer":
        raise HTTPException(status_code=403, detail="Reviewer role required")
    return [JobListItem.model_validate(item) for item in repository.list_jobs(limit, status_filter=job_status)]


@router.get("/reviews/{job_id}/status", response_model=JobStatusResponse)
async def get_review_job_status(job_id: str) -> JobStatusResponse:
    current = repository.get_status(job_id)
    if current is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return JobStatusResponse.model_validate(current)


@router.post("/reviews/{job_id}/resume", status_code=status.HTTP_202_ACCEPTED)
async def resume_workflow(job_id: str, request: WorkflowResumeRequest) -> dict[str, str]:
    current = repository.get_status(job_id)
    if current is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if current["status"] != "hitl_waiting":
        raise HTTPException(status_code=409, detail="Workflow is not waiting for your decision")
    if current.get("hitl_stage") != request.stage:
        raise HTTPException(status_code=409, detail="This decision does not match the current workflow stage")
    if request.stage == "subqueries" and not request.sub_queries:
        raise HTTPException(status_code=422, detail="Cần ít nhất một sub-query")
    if request.stage == "papers" and request.mode == "manual" and not request.selected_paper_ids:
        raise HTTPException(status_code=422, detail="Hãy chọn ít nhất một bài báo")
    if not repository.resume_workflow(job_id, request.model_dump()):
        raise HTTPException(status_code=409, detail="Workflow could not be resumed")
    await get_job_notifier().notify(job_id, "resume")
    return {"job_id": job_id, "status": "resuming"}


@router.get("/reviews/{job_id}", response_model=AxiomResultResponse)
async def get_review_job_result(job_id: str) -> AxiomResultResponse:
    current = repository.get_status(job_id)
    if current is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if current["status"] in {"queued", "running", "resuming"}:
        raise HTTPException(status_code=409, detail="Job is still running")
    if current["status"] == "error":
        raise HTTPException(status_code=422, detail=current["error"])
    result = repository.get_result(job_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Result not found")
    if not STRUCTURED_RESULT_FIELDS.issubset(result):
        raise HTTPException(
            status_code=409,
            detail="Legacy Markdown report is no longer supported; rerun this review",
        )
    return AxiomResultResponse.model_validate(result)


@router.post(
    "/reviews/{job_id}/selected-papers/index",
    response_model=SelectedPapersIndexResponse,
)
async def index_selected_papers(
    job_id: str,
    request: SelectedPapersRequest,
) -> SelectedPapersIndexResponse:
    status_snapshot = repository.get_status(job_id)
    if status_snapshot is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if not request.papers:
        raise HTTPException(status_code=422, detail="At least one paper is required")

    try:
        store = QdrantVectorStore(backend=status_snapshot.get("embedding_backend") or "primary")
        indexed = await store.index_selected_papers(
            [paper.model_dump(mode="json") for paper in request.papers],
            job_id,
            replace_existing=request.replace_existing,
        )
    except VectorStoreError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    for candidate in request.papers:
        repository.record_embedding_metadata(
            job_id,
            "candidate",
            candidate.paper_id,
            {
                "tier": "candidate",
                "content_scope": "title_abstract",
                "review_status": "pending",
                "embedding_model": store.embedding_model,
                "embedding_dimensions": store.embedding_dimensions,
                "chunk_count": 1,
            },
        )

    return SelectedPapersIndexResponse(
        job_id=job_id,
        indexed_papers=indexed,
        replace_existing=request.replace_existing,
        collection=get_settings().qdrant_collection,
    )


@router.post(
    "/reviews/{job_id}/papers/{paper_id}/accept",
    response_model=AcceptedPaperEmbeddingResponse,
)
async def accept_paper_for_fulltext_embedding(
    job_id: str,
    paper_id: str,
) -> AcceptedPaperEmbeddingResponse:
    """Accept a report paper and automatically index its full-text chunks.

    Candidate vectors are deliberately retained. They are small, title/abstract
    records; the accepted tier adds chunk-level evidence without overwriting them.
    The client only identifies the accepted paper. Full text is resolved from
    stored paper content or an OpenAlex open-access PDF on the backend.
    """

    result = repository.get_result(job_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Completed report not found")
    paper = next((item for item in result.get("papers", []) if item.get("paper_id") == paper_id), None)
    if paper is None:
        raise HTTPException(status_code=404, detail="Paper is not part of this review")

    try:
        resolver = FullTextResolver()
        try:
            resolved = await resolver.resolve(paper)
        finally:
            await resolver.close()
        store = QdrantVectorStore()
        indexed_chunks = await store.index_accepted_paper(paper, resolved.text, job_id)
    except FullTextUnavailableError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except VectorStoreError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    repository.update_paper_review_status(job_id, paper_id, "valid")
    repository.record_embedding_metadata(
        job_id,
        "accepted_fulltext",
        paper_id,
        {
            "tier": "accepted_fulltext",
            "content_scope": "full_text",
            "review_status": "valid",
            "embedding_model": store.embedding_model,
            "embedding_dimensions": store.embedding_dimensions,
            "chunk_count": indexed_chunks,
            "full_text_sha256": hashlib.sha256(resolved.text.encode("utf-8")).hexdigest(),
            "full_text_source": resolved.source,
            "accepted_by": "user",
            "indexed_at": datetime.now(UTC).isoformat(),
        },
    )
    return AcceptedPaperEmbeddingResponse(
        job_id=job_id,
        paper_id=paper_id,
        indexed_chunks=indexed_chunks,
        embedding_model=store.embedding_model,
        embedding_dimensions=store.embedding_dimensions,
        collection=store.collection,
        full_text_source=resolved.source,
    )


@router.post("/reviews/{job_id}/papers/{paper_id}/reject")
async def reject_paper_from_review(job_id: str, paper_id: str) -> dict[str, str]:
    """Record an explicit user removal without creating full-text embeddings."""
    result = repository.get_result(job_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Completed report not found")
    if not any(item.get("paper_id") == paper_id for item in result.get("papers", [])):
        raise HTTPException(status_code=404, detail="Paper is not part of this review")
    repository.update_paper_review_status(job_id, paper_id, "invalid")
    return {"job_id": job_id, "paper_id": paper_id, "review_status": "invalid"}


@router.post(
    "/reviews/{job_id}/selected-papers/query",
    response_model=SelectedPapersQueryResponse,
)
async def query_selected_papers(
    job_id: str,
    request: SelectedPapersQueryRequest,
) -> SelectedPapersQueryResponse:
    status_snapshot = repository.get_status(job_id)
    if status_snapshot is None:
        raise HTTPException(status_code=404, detail="Job not found")

    try:
        results = await QdrantVectorStore(
            backend=status_snapshot.get("embedding_backend") or "primary"
        ).query_selected_papers(request.query, job_id, request.limit)
    except VectorStoreError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return SelectedPapersQueryResponse(
        job_id=job_id,
        query=request.query,
        limit=request.limit,
        results=[PaperResponse.model_validate(paper) for paper in results],
    )


@router.post("/reviews/{job_id}/review", response_model=ReviewResponse, status_code=202)
async def submit_review_decision(
    job_id: str,
    request: ReviewRequest,
) -> ReviewResponse:
    if request.role != "reviewer":
        raise HTTPException(status_code=403, detail="Reviewer role required")

    current = repository.get_status(job_id)
    if current is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if current["status"] != "hitl_waiting":
        raise HTTPException(status_code=409, detail="Report is not waiting for review")

    result = repository.get_result(job_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Completed report not found")
    if not STRUCTURED_RESULT_FIELDS.issubset(result):
        raise HTTPException(
            status_code=409,
            detail="Legacy Markdown report is no longer supported; rerun this review",
        )

    claim_ids = {claim["claim_id"] for claim in result["claims"]}
    reviewed_claim_ids = {decision.claim_id for decision in request.decisions}
    if len(reviewed_claim_ids) != len(request.decisions):
        raise HTTPException(status_code=422, detail="Each claim may only be reviewed once")
    unknown_claim_ids = reviewed_claim_ids - claim_ids
    if unknown_claim_ids:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown claim IDs: {sorted(unknown_claim_ids)}",
        )

    paper_ids = {reference["paper_id"] for reference in result["references"]}
    checked_paper_ids = {check.paper_id for check in request.reference_checks}
    if len(checked_paper_ids) != len(request.reference_checks):
        raise HTTPException(status_code=422, detail="Each reference may only be checked once")
    unknown_paper_ids = checked_paper_ids - paper_ids
    if unknown_paper_ids:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown paper IDs: {sorted(unknown_paper_ids)}",
        )

    if request.report_decision == "approve":
        missing_claim_ids = claim_ids - reviewed_claim_ids
        missing_paper_ids = paper_ids - checked_paper_ids
        pending_paper_ids = sorted(check.paper_id for check in request.reference_checks if check.verdict == "pending")
        unverified_claim_ids = sorted(
            decision.claim_id for decision in request.decisions if decision.verdict == "unsupported"
        )
        if missing_claim_ids or missing_paper_ids or pending_paper_ids or unverified_claim_ids:
            raise HTTPException(
                status_code=422,
                detail={
                    "message": "Approve requires every claim to be verified and every reference to be validated or rejected",
                    "missing_claim_ids": sorted(missing_claim_ids),
                    "missing_paper_ids": sorted(missing_paper_ids),
                    "pending_paper_ids": pending_paper_ids,
                    "unverified_claim_ids": unverified_claim_ids,
                },
            )

    if request.report_decision == "request_changes":
        unsupported = [d for d in request.decisions if d.verdict == "unsupported"]
        if not unsupported:
            raise HTTPException(
                status_code=422,
                detail=(
                    "request_changes requires at least one claim marked as 'unsupported'. "
                    "If you want to request report-level changes without revising specific claims, "
                    "please annotate the relevant claim(s) as unsupported first."
                ),
            )

    saved = repository.save_review(
        job_id=job_id,
        reviewer_id=request.reviewer_id,
        decisions=[decision.model_dump() for decision in request.decisions],
        reference_checks=[check.model_dump() for check in request.reference_checks],
        report_decision=request.report_decision,
        report_note=request.report_note,
    )
    if saved is None:
        raise HTTPException(status_code=404, detail="Completed report not found")

    # The worker will claim this durable ``resuming`` row, rebuild the resume
    # payload from the saved decision, and restore the LangGraph checkpoint;
    # do not attach execution to the HTTP process.
    await get_job_notifier().notify(job_id, "resume")
    return ReviewResponse.model_validate(saved)


@router.post("/reviews/{job_id}/evaluation", response_model=EvaluationResponse)
async def submit_evaluation(
    job_id: str,
    request: EvaluationRequest,
) -> EvaluationResponse:
    current = repository.get_status(job_id)
    if current is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if current["status"] != "approved":
        raise HTTPException(
            status_code=409,
            detail="Evaluations can only be submitted for approved jobs",
        )
    saved = repository.save_evaluation(
        job_id=job_id,
        evaluator_id=request.evaluator_id,
        manual_minutes=request.manual_minutes,
        assisted_minutes=request.assisted_minutes,
        usefulness_score=request.usefulness_score,
        notes=request.notes,
    )
    if saved is None:
        raise HTTPException(status_code=422, detail="Job is not approved or has no completed review")
    return EvaluationResponse.model_validate(saved)


@router.get("/reviews/{job_id}/evaluation", response_model=EvaluationResponse)
async def get_evaluation(job_id: str) -> EvaluationResponse:
    current = repository.get_status(job_id)
    if current is None:
        raise HTTPException(status_code=404, detail="Job not found")
    evaluation = repository.get_evaluation(job_id)
    if evaluation is None:
        raise HTTPException(status_code=404, detail="Evaluation not found")
    return EvaluationResponse.model_validate(evaluation)


@router.get("/metrics/reviews", response_model=ReviewMetricsResponse, operation_id="read_review_metrics")
async def read_review_metrics() -> ReviewMetricsResponse:
    metrics = repository.get_review_metrics()
    return ReviewMetricsResponse.model_validate(metrics)
