from __future__ import annotations

import asyncio
import logging
import threading
import time
from typing import Annotated, Any
from uuid import uuid4

from fastapi import (
    APIRouter,
    Cookie,
    Depends,
    Header,
    HTTPException,
    Query,
    Request,
    Response,
    status,
)
from svix import Webhook, WebhookVerificationError

from src.api.routers.reviews import job_service
from src.api.routers.reviews import repository as review_repository
from src.config import get_settings
from src.models.schemas.reviews import ReviewRequest
from src.models.schemas.scientific_graph import GraphQueryRequest
from src.models.schemas.workspace import (
    AcceptInvitationRequest,
    AddProjectMemberRequest,
    ApproveActionRequest,
    ApproveResearchPlanRequest,
    CancelActionRequest,
    ClassifyWorkspaceIntentRequest,
    CreateActionProposalRequest,
    CreateConversationRequest,
    CreateMessageRequest,
    CreateProjectRequest,
    CreateProjectReviewRequest,
    CreateReportArtifactRequest,
    CreateResearchPlanRequest,
    CreateReviewInvitationRequest,
    CreateSessionRequest,
    GapCountersearchRequest,
    GapReviewRequest,
    MemoryCreateRequest,
    RejectActionRequest,
    SupersedeMemoryRequest,
    UpdateConversationRequest,
    WorkspaceMetricsResponse,
    WorkspaceReviewRequest,
)
from src.retrieval.graph_rag import GraphRAGService
from src.services.clerk_auth import ClerkAuthenticationError, actor_profile_from_claims, verify_clerk_token
from src.services.full_text import FullTextResolver, FullTextUnavailableError
from src.services.invitation_email import InvitationEmailService
from src.services.memory import index_confirmed_memory, known, requires_evidence
from src.services.observability import bind_log_context, log_trace
from src.services.redis_jobs import get_job_notifier
from src.services.report_artifacts import ReportArtifactService
from src.services.repositories.research_corpus import ResearchContentRepository
from src.services.repositories.workspace import ProjectResearchBusyError, WorkspaceRepository
from src.services.research_planning import ResearchPlanningService
from src.services.research_review_submission import submit_project_review
from src.services.research_vector_store import ResearchVectorStore
from src.services.vector_store import QdrantVectorStore, VectorStoreError
from src.services.workspace import ABSOLUTE_GAP_PATTERNS, WorkspaceService, is_research_scope_request

router = APIRouter(tags=["Workspace"])
ws_repository = WorkspaceRepository()
research_content_repository = ResearchContentRepository()
ws_service = WorkspaceService(ws_repository, review_repository, job_service)
research_planning_service = ResearchPlanningService()
report_artifact_service = ReportArtifactService(get_settings().product_database_url or get_settings().database_url)
invitation_email_service = InvitationEmailService()
SESSION_COOKIE = "axiom_session"
logger = logging.getLogger(__name__)
ACTOR_CACHE_TTL_SECONDS = 60
_actor_cache: dict[str, tuple[dict[str, Any], float]] = {}
_actor_cache_lock = threading.Lock()


def _forget_cached_actor(actor_id: str) -> None:
    with _actor_cache_lock:
        _actor_cache.pop(actor_id, None)


def _track_task(task: asyncio.Task[None], label: str) -> None:
    def _done(finished: asyncio.Task[None]) -> None:
        try:
            finished.result()
        except Exception as exc:  # pragma: no cover - defensive logging
            logger.error("[background] %s failed: %s: %s", label, type(exc).__name__, exc)

    task.add_done_callback(_done)


async def deliver_invitation_email(project_id: str, invitation_id: str, invitation_url: str) -> dict[str, Any]:
    invitation = ws_repository.invitation_context(project_id, invitation_id)
    if not invitation:
        raise HTTPException(status_code=404, detail={"code": "ENTITY_NOT_FOUND"})
    result = await invitation_email_service.send_review_invitation(invitation, invitation_url)
    return (
        ws_repository.mark_invitation_email_delivery(
            project_id,
            invitation_id,
            result.status,
            resend_email_id=result.provider_id,
            error=result.error,
        )
        or invitation
    )


def current_actor(
    authorization: Annotated[str | None, Header()] = None,
    session_token: Annotated[str | None, Cookie(alias=SESSION_COOKIE)] = None,
) -> dict[str, Any]:
    if authorization and authorization.lower().startswith("bearer "):
        try:
            claims = verify_clerk_token(authorization.split(" ", 1)[1].strip())
        except ClerkAuthenticationError as exc:
            message = str(exc)
            if "unauthorized party" in message.lower():
                logger.warning("Auth failed: unauthorized party in Clerk token")
            elif "session setup is incomplete" in message.lower():
                logger.warning("Auth failed: Clerk session setup is incomplete")
            elif "not configured" in message.lower():
                logger.warning("Auth failed: Clerk config is missing on backend (%s)", message)
            else:
                jwt_error = type(exc.__cause__).__name__ if exc.__cause__ else "unknown"
                logger.warning("Auth failed: invalid Clerk token (%s; jwt_error=%s)", message, jwt_error)
            raise HTTPException(status_code=401, detail={"code": "AUTH_REQUIRED", "message": str(exc)}) from exc
        profile = actor_profile_from_claims(claims)
        actor_id = profile["actor_id"]
        now = time.monotonic()
        with _actor_cache_lock:
            cached = _actor_cache.get(actor_id)
            if cached and now - cached[1] < ACTOR_CACHE_TTL_SECONDS:
                return cached[0]
            if len(_actor_cache) >= 1024:
                for cached_actor_id, (_, cached_at) in list(_actor_cache.items()):
                    if now - cached_at >= ACTOR_CACHE_TTL_SECONDS:
                        _actor_cache.pop(cached_actor_id, None)
        actor = ws_repository.upsert_actor(**profile)
        with _actor_cache_lock:
            _actor_cache[actor_id] = (actor, now)
        return actor
    if get_settings().app_env == "production":
        logger.warning("Auth failed: missing Bearer token in production")
        raise HTTPException(status_code=401, detail={"code": "AUTH_REQUIRED"})
    if not session_token:
        logger.warning("Auth failed: missing Bearer token and missing dev session cookie")
    actor = ws_repository.resolve_session(session_token)
    if not actor:
        logger.warning("Auth failed: invalid or expired dev session cookie")
        raise HTTPException(status_code=401, detail={"code": "AUTH_REQUIRED"})
    return actor


Actor = Annotated[dict[str, Any], Depends(current_actor)]


def project_for_conversation(conversation_id: str, actor: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    context = ws_repository.conversation_access(conversation_id, actor["actor_id"])
    if not context or not context.get("project_role"):
        raise HTTPException(status_code=404, detail={"code": "ENTITY_NOT_FOUND"})
    if context["project_role"] not in {"owner", "researcher"}:
        raise HTTPException(status_code=403, detail={"code": "PROJECT_FORBIDDEN"})
    project = {
        "project_id": context["project_id"],
        "active_report_version_id": context.pop("project_active_report_version_id", None),
    }
    context.pop("project_role", None)
    return context, project


async def _graph_rag_assistant_message(
    *,
    project_id: str,
    report_version_id: str,
    question: str,
    request: Any,
) -> dict[str, Any]:
    """Adapt a pinned GraphRAG answer to the existing immutable chat turn shape."""
    settings = get_settings()
    if not settings.research_graphrag_enabled:
        raise HTTPException(status_code=404, detail={"code": "FEATURE_DISABLED"})
    query = GraphQueryRequest(question=question, **request.model_dump())
    service = GraphRAGService(settings.product_database_url or settings.database_url)
    try:
        result = await service.query(project_id=project_id, request=query)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail={"code": "GRAPH_QUERY_INVALID", "message": str(exc)}) from exc
    citations = [
        {
            "project_id": project_id,
            # still pinned to it, while the graph/corpus pins are retained in
            # context_artifact_ids below for graph-specific reproducibility.
            "report_version_id": report_version_id,
            "paper_id": item["paper_id"],
            "evidence_id": item["chunk_id"],
            "quote": item["quote"],
            "source_url": item["source_url"],
            "valid": True,
        }
        for item in result["citations"]
    ]
    artifact_ids = [
        result["graph_version_id"],
        result["corpus_version_id"],
        *([result["shared_graph_version_id"]] if result.get("shared_graph_version_id") else []),
        *(item["context_id"] for item in result["citations"]),
    ]
    grounded = result["answer_status"] == "grounded_answer"
    return {
        "message_type": "grounded_answer" if grounded else "insufficient_evidence",
        "text": result["answer"] if grounded else result["reason"],
        "report_version_id": report_version_id,
        "content_scope": result.get("content_scope", "project"),
        "limitations": result.get("limitations", [result.get("suggested_action", "Expand the corpus and retry.")]),
        "citations": citations,
        "context_artifact_ids": artifact_ids,
        "memory_ids_used": [],
    }


@router.post("/auth/session", status_code=201)
async def create_session(request: CreateSessionRequest, response: Response) -> dict[str, Any]:
    settings = get_settings()
    if settings.app_env == "production":
        raise HTTPException(
            status_code=404,
            detail={"code": "ENTITY_NOT_FOUND", "message": "Development session bootstrap is disabled"},
        )
    actor_claim = request.bootstrap_token
    try:
        raw_token, actor, expires_at = ws_repository.create_session(actor_claim)
    except ValueError as exc:
        raise HTTPException(status_code=401, detail={"code": "AUTH_REQUIRED", "message": str(exc)}) from exc
    response.set_cookie(
        SESSION_COOKIE,
        raw_token,
        httponly=True,
        secure=settings.app_env == "production",
        samesite="lax",
        max_age=12 * 60 * 60,
    )
    return {"actor": actor, "expires_at": expires_at}


@router.delete("/auth/session", status_code=204)
async def delete_session(
    response: Response,
    session_token: Annotated[str | None, Cookie(alias=SESSION_COOKIE)] = None,
) -> None:
    if session_token:
        ws_repository.revoke_session(session_token)
    response.delete_cookie(SESSION_COOKIE)


@router.get("/me")
async def me(actor: Actor) -> dict[str, Any]:
    return {"actor": actor, "memberships": ws_repository.list_memberships(actor["actor_id"])}


@router.post("/webhooks/clerk", status_code=204)
async def clerk_webhook(request: Request) -> None:
    secret = get_settings().clerk_webhook_signing_secret
    if not secret:
        raise HTTPException(status_code=503, detail={"code": "WEBHOOK_NOT_CONFIGURED"})
    payload = await request.body()
    try:
        event = Webhook(secret).verify(payload, dict(request.headers))
    except WebhookVerificationError as exc:
        raise HTTPException(status_code=400, detail={"code": "INVALID_WEBHOOK"}) from exc
    event_type, data = event.get("type"), event.get("data", {})
    actor_id = data.get("id")
    if not actor_id:
        return
    if event_type == "user.deleted":
        ws_repository.soft_delete_actor(actor_id)
        _forget_cached_actor(actor_id)
        return
    if event_type not in {"user.created", "user.updated"}:
        return
    primary_email_id = data.get("primary_email_address_id")
    emails = data.get("email_addresses") or []
    email = next(
        (item.get("email_address") for item in emails if item.get("id") == primary_email_id),
        emails[0].get("email_address") if emails else None,
    )
    display_name = (
        " ".join(part for part in (data.get("first_name"), data.get("last_name")) if part).strip()
        or data.get("username")
        or actor_id
    )
    ws_repository.upsert_actor(actor_id, display_name, email, data.get("image_url"))
    _forget_cached_actor(actor_id)


@router.post("/projects", status_code=201)
async def create_project(request: CreateProjectRequest, actor: Actor) -> dict[str, Any]:
    project = ws_repository.create_project(actor["actor_id"], request.name, request.description)
    ws_repository.audit(project["project_id"], actor["actor_id"], "project.created", "project", project["project_id"])
    return {"project": project}


@router.get("/projects")
async def list_projects(actor: Actor) -> dict[str, Any]:
    return {"items": ws_repository.list_projects(actor["actor_id"])}


@router.get("/projects/{project_id}")
async def get_project(project_id: str, actor: Actor) -> dict[str, Any]:
    membership = ws_service.require_membership(project_id, actor)
    project = ws_repository.get_project(project_id)
    if not project:
        raise HTTPException(status_code=404, detail={"code": "ENTITY_NOT_FOUND"})
    ws_service.sync_project_versions(project_id, actor["actor_id"])
    project = ws_repository.get_project(project_id) or project
    return {"project": project, "membership": membership}


@router.delete("/projects/{project_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_project(project_id: str, actor: Actor) -> None:
    ws_service.require_membership(project_id, actor, {"owner"})
    review_links = ws_repository.list_review_links(project_id)
    active_jobs = []
    for link in review_links:
        snapshot = review_repository.get_status(link["job_id"])
        if snapshot and snapshot["status"] in {"queued", "running", "resuming"}:
            active_jobs.append(link["job_id"])
    if active_jobs:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "PROJECT_HAS_ACTIVE_REVIEWS",
                "message": "Cannot delete a project while its agents are running",
                "job_ids": active_jobs,
            },
        )

    try:
        vector_store = QdrantVectorStore()
        for link in review_links:
            await vector_store.delete_job_vectors(link["job_id"])
    except VectorStoreError as exc:
        raise HTTPException(status_code=503, detail={"code": "PROJECT_CLEANUP_FAILED", "message": str(exc)}) from exc
    for link in review_links:
        review_repository.delete_checkpoint_data(link["job_id"])

    for link in review_links:
        review_repository.delete_job(link["job_id"])
    if not ws_repository.delete_project(project_id):
        raise HTTPException(status_code=404, detail={"code": "ENTITY_NOT_FOUND"})


@router.get("/projects/{project_id}/members")
async def get_project_members(project_id: str, actor: Actor) -> dict[str, Any]:
    ws_service.require_membership(project_id, actor)
    return {"items": ws_repository.list_project_members(project_id)}


@router.post("/projects/{project_id}/members", status_code=201)
async def add_project_member(project_id: str, request: AddProjectMemberRequest, actor: Actor) -> dict[str, Any]:
    ws_service.require_membership(project_id, actor, {"owner"})
    if request.project_role == "owner":
        raise HTTPException(
            status_code=422, detail={"code": "INVALID_REQUEST", "message": "Ownership transfer is not supported"}
        )
    member = ws_repository.add_member(project_id, request.actor_id, request.project_role)
    ws_repository.audit(project_id, actor["actor_id"], "membership.changed", "membership", request.actor_id)
    return {"membership": member}


@router.get("/projects/{project_id}/capabilities")
async def get_capabilities(project_id: str, actor: Actor) -> dict[str, Any]:
    return ws_service.capability_snapshot(project_id, actor)


@router.post("/projects/{project_id}/research-plans", status_code=status.HTTP_201_CREATED)
async def create_research_plan(project_id: str, request: CreateResearchPlanRequest, actor: Actor) -> dict[str, Any]:
    ws_service.require_membership(project_id, actor, {"owner", "researcher"})
    if request.conversation_id:
        conversation, _ = project_for_conversation(request.conversation_id, actor)
        if conversation["project_id"] != project_id:
            raise HTTPException(status_code=422, detail={"code": "CONVERSATION_PROJECT_MISMATCH"})
    plan, routing = await research_planning_service.plan(request.prompt)
    if plan.intent == "chat":
        return {"kind": "chat", "routing": routing}
    stored = ws_repository.create_research_plan(
        {
            "project_id": project_id,
            "conversation_id": request.conversation_id,
            "prompt": request.prompt,
            "normalized_question": plan.normalized_question,
            "sub_queries": plan.sub_queries,
            "sources": plan.sources,
            "selection_criteria": plan.selection_criteria,
            "created_by": actor["actor_id"],
        }
    )
    return {"kind": "research", "routing": routing, "plan": stored}


@router.post("/projects/{project_id}/research-plans/{plan_id}/approve", status_code=status.HTTP_202_ACCEPTED)
async def approve_research_plan(
    project_id: str, plan_id: str, request: ApproveResearchPlanRequest, actor: Actor
) -> dict[str, Any]:
    ws_service.require_membership(project_id, actor, {"owner", "researcher"})
    sub_queries = list(dict.fromkeys(query.strip() for query in request.sub_queries if query.strip()))
    if not sub_queries:
        raise HTTPException(status_code=422, detail={"code": "RESEARCH_PLAN_REQUIRES_QUERY"})
    plan = ws_repository.approve_research_plan(project_id, plan_id, actor["actor_id"], sub_queries, request.sources)
    if not plan:
        raise HTTPException(status_code=409, detail={"code": "RESEARCH_PLAN_NOT_PROPOSED"})
    response = await create_project_review(
        project_id,
        CreateProjectReviewRequest(
            topic=plan["normalized_question"],
            max_results=request.max_results,
            conversation_id=plan.get("conversation_id"),
            execution_mode=request.execution_mode,
        ),
        actor,
        approved_sub_queries=sub_queries,
    )
    ws_repository.attach_research_plan_job(project_id, plan_id, response["job_id"])
    return {"plan": ws_repository.get_research_plan(project_id, plan_id), **response}


@router.post("/projects/{project_id}/reviews", status_code=status.HTTP_202_ACCEPTED)
async def create_project_review(
    project_id: str,
    request: CreateProjectReviewRequest,
    actor: Actor,
    approved_sub_queries: Annotated[list[str] | None, Query()] = None,
) -> dict[str, Any]:
    ws_service.require_membership(project_id, actor, {"owner", "researcher"})
    if request.conversation_id:
        conversation, _ = project_for_conversation(request.conversation_id, actor)
        if conversation["project_id"] != project_id:
            raise HTTPException(status_code=422, detail={"code": "CONVERSATION_PROJECT_MISMATCH"})
    if not is_research_scope_request(request.topic):
        raise HTTPException(
            status_code=422,
            detail={
                "code": "OUT_OF_RESEARCH_SCOPE",
                "message": "Chỉ có thể chạy flow cho chủ đề nghiên cứu, bài báo hoặc kiến thức học thuật.",
            },
        )
    for link in ws_repository.list_review_links(project_id):
        snapshot = review_repository.get_status(link["job_id"])
        current_status = snapshot["status"] if snapshot else link["status"]
        if current_status != link["status"]:
            ws_repository.update_review_status(link["job_id"], current_status)

    job_id = f"job_{uuid4().hex}"
    try:
        submit_project_review(
            projects=ws_repository,
            jobs=review_repository,
            project_id=project_id,
            job_id=job_id,
            actor_id=actor["actor_id"],
            topic=request.topic,
            max_results=request.max_results,
            conversation_id=request.conversation_id,
            execution_mode=request.execution_mode,
        )
    except ProjectResearchBusyError as exc:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "PROJECT_RESEARCH_BUSY",
                "message": "Một luồng khác trong dự án vừa bắt đầu chạy. Hãy chờ agent hoàn tất trước.",
                "job_id": str(exc),
            },
        ) from exc

    except Exception:
        ws_repository.delete_review(project_id, job_id)
        raise
    if request.conversation_id:
        conversation = ws_repository.get_conversation(request.conversation_id)
        if conversation:
            ws_repository.save_user_message(
                request.conversation_id,
                f"review:{job_id}",
                request.topic,
                conversation.get("active_report_version_id"),
            )
    await get_job_notifier().notify(job_id, "run")
    ws_repository.audit(project_id, actor["actor_id"], "review.started", "review_job", job_id)
    return {"job_id": job_id, "thread_id": job_id, "status": "queued", "project_id": project_id}


@router.post("/projects/{project_id}/reviews/{job_id}/papers/{paper_id}/accept")
async def accept_project_paper_for_research(
    project_id: str,
    job_id: str,
    paper_id: str,
    actor: Actor,
) -> dict[str, Any]:
    """Execute accept project paper for research."""
    ws_service.require_membership(project_id, actor, {"owner", "researcher"})
    link = ws_repository.project_for_job(job_id)
    if not link or link["project_id"] != project_id:
        raise HTTPException(status_code=404, detail={"code": "ENTITY_NOT_FOUND"})
    result = review_repository.get_result(job_id)
    if result is None:
        raise HTTPException(status_code=404, detail={"code": "REPORT_NOT_FOUND"})
    paper = next((item for item in result.get("papers", []) if item.get("paper_id") == paper_id), None)
    if paper is None:
        raise HTTPException(status_code=404, detail={"code": "PAPER_NOT_FOUND"})

    try:
        resolver = FullTextResolver()
        try:
            resolved = await resolver.resolve(paper)
        finally:
            await resolver.close()
        source_type = (
            "stored"
            if resolved.source == "stored_full_text"
            else "oa_pdf"
            if ".pdf" in resolved.source.lower()
            else "oa_html"
        )
        durable = research_content_repository.persist_public_content(
            project_id=project_id,
            actor_id=actor["actor_id"],
            paper=paper,
            text=resolved.text,
            source_url=resolved.source,
            source_type=source_type,
            section_spans=list(resolved.section_spans),
            first_seen_in_job=None,
        )
        research_indexed_chunks = 0
        research_collection = None
        if get_settings().research_vector_enabled:
            research_store = ResearchVectorStore()
            research_indexed_chunks = await research_store.index_content(
                project_id=project_id,
                chunks=research_content_repository.active_project_content_chunks(
                    project_id=project_id,
                    content_id=durable["content_id"],
                ),
            )
            research_collection = research_store.collection
        # Keep the existing job-scoped index as a compatibility bridge.  The
        # new research collection is introduced separately and can always be
        # rebuilt from the content/chunks committed above.
        store = QdrantVectorStore()
        indexed_chunks = await store.index_accepted_paper(paper, resolved.text, job_id)
    except FullTextUnavailableError as exc:
        raise HTTPException(status_code=422, detail={"code": "FULL_TEXT_UNAVAILABLE", "message": str(exc)}) from exc
    except (ValueError, VectorStoreError) as exc:
        raise HTTPException(
            status_code=503, detail={"code": "RESEARCH_INDEX_UNAVAILABLE", "message": str(exc)}
        ) from exc

    review_repository.update_paper_review_status(job_id, paper_id, "valid")
    review_repository.record_embedding_metadata(
        job_id,
        "accepted_fulltext",
        paper_id,
        {
            "tier": "accepted_fulltext",
            "content_scope": "full_text",
            "review_status": "valid",
            "content_id": durable["content_id"],
            "content_policy_id": durable["content_policy_id"],
            "content_hash": durable["content_hash"],
            "chunk_count": indexed_chunks,
            "full_text_source": resolved.source,
        },
    )
    ws_repository.audit(project_id, actor["actor_id"], "research_content.accepted", "content", durable["content_id"])
    return {
        **durable,
        "indexed_chunks": indexed_chunks,
        "collection": store.collection,
        "research_indexed_chunks": research_indexed_chunks,
        "research_collection": research_collection,
        "full_text_source": resolved.source,
    }


@router.get("/projects/{project_id}/reviews")
async def list_project_reviews(project_id: str, actor: Actor) -> dict[str, Any]:
    membership = ws_service.require_membership(project_id, actor)
    items = ws_repository.list_review_links(project_id)
    if membership["project_role"] == "reviewer":
        items = [
            item
            for item in items
            if ws_repository.assignment(item["job_id"], actor["actor_id"]) or item["requested_by"] == actor["actor_id"]
        ]
    for item in items:
        snapshot = review_repository.get_status(item["job_id"])
        if snapshot:
            if snapshot["status"] != item.get("status"):
                ws_repository.update_review_status(item["job_id"], snapshot["status"])
            item["status"] = snapshot["status"]
        item["review_type"] = "self_review" if item["requested_by"] == actor["actor_id"] else "external_review"
    return {"items": items}


@router.delete("/projects/{project_id}/reviews/{job_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_project_review(project_id: str, job_id: str, actor: Actor) -> None:
    membership = ws_service.require_membership(project_id, actor, {"owner", "researcher"})
    link = ws_repository.project_for_job(job_id)
    if not link or link["project_id"] != project_id:
        raise HTTPException(status_code=404, detail={"code": "ENTITY_NOT_FOUND"})
    if membership["project_role"] != "owner" and link["requested_by"] != actor["actor_id"]:
        raise HTTPException(status_code=403, detail={"code": "PROJECT_ROLE_FORBIDDEN"})

    snapshot = review_repository.get_status(job_id)
    current_status = snapshot["status"] if snapshot else link["status"]
    if current_status in {"queued", "running", "resuming"}:
        raise HTTPException(
            status_code=409,
            detail={"code": "REVIEW_ACTIVE", "message": "Cannot delete a review while its agent is running"},
        )

    try:
        await QdrantVectorStore().delete_job_vectors(job_id)
    except VectorStoreError as exc:
        raise HTTPException(status_code=503, detail={"code": "REVIEW_CLEANUP_FAILED", "message": str(exc)}) from exc
    review_repository.delete_checkpoint_data(job_id)
    review_repository.delete_job(job_id)
    deleted = ws_repository.delete_review(project_id, job_id)
    if not deleted:
        raise HTTPException(status_code=404, detail={"code": "ENTITY_NOT_FOUND"})
    ws_repository.audit(
        project_id,
        actor["actor_id"],
        "review.deleted",
        "review_job",
        job_id,
        metadata={"report_version_id": deleted["report_version_id"]},
    )


@router.post("/projects/{project_id}/reviews/{job_id}/invitations", status_code=201)
async def invite_reviewers(
    project_id: str,
    job_id: str,
    request: CreateReviewInvitationRequest,
    actor: Actor,
) -> dict[str, Any]:
    ws_service.require_membership(project_id, actor, {"owner", "researcher"})
    link = ws_repository.project_for_job(job_id)
    if not link or link["project_id"] != project_id:
        raise HTTPException(status_code=404, detail={"code": "ENTITY_NOT_FOUND"})
    invitation, token = ws_repository.create_invitation(
        project_id, job_id, request.email, actor["actor_id"], request.expires_in_days
    )
    invitation_url = f"{get_settings().invitation_base_url}?invitation={token}"
    invitation = await deliver_invitation_email(project_id, invitation["invitation_id"], invitation_url)
    ws_repository.audit(project_id, actor["actor_id"], "review.invited", "review_job", job_id)
    return {"invitation": invitation, "invitation_url": invitation_url}


@router.get("/projects/{project_id}/reviews/{job_id}/invitations")
async def list_review_invitations(project_id: str, job_id: str, actor: Actor) -> dict[str, Any]:
    ws_service.require_membership(project_id, actor, {"owner", "researcher"})
    link = ws_repository.project_for_job(job_id)
    if not link or link["project_id"] != project_id:
        raise HTTPException(status_code=404, detail={"code": "ENTITY_NOT_FOUND"})
    return {"items": ws_repository.list_invitations(project_id, job_id)}


@router.post("/projects/{project_id}/invitations/{invitation_id}/resend")
async def resend_review_invitation(project_id: str, invitation_id: str, actor: Actor) -> dict[str, Any]:
    ws_service.require_membership(project_id, actor, {"owner", "researcher"})
    settings = get_settings()
    if not settings.resend_api_key or not settings.resend_from_email:
        raise HTTPException(status_code=503, detail={"code": "EMAIL_NOT_CONFIGURED"})
    try:
        invitation, token = ws_repository.rotate_invitation_token(
            project_id, invitation_id, settings.resend_min_interval_seconds
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=429, detail={"code": "EMAIL_RATE_LIMITED", "message": str(exc)}) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail={"code": "INVITATION_INVALID", "message": str(exc)}) from exc
    invitation_url = f"{settings.invitation_base_url}?invitation={token}"
    invitation = await deliver_invitation_email(project_id, invitation["invitation_id"], invitation_url)
    ws_repository.audit(
        project_id,
        actor["actor_id"],
        "review.invitation_resent",
        "review_job",
        invitation["job_id"],
        metadata={"invitation_id": invitation_id, "email_delivery_status": invitation["email_delivery_status"]},
    )
    return {"invitation": invitation, "invitation_url": invitation_url}


@router.delete("/projects/{project_id}/invitations/{invitation_id}", status_code=204)
async def revoke_review_invitation(project_id: str, invitation_id: str, actor: Actor) -> None:
    ws_service.require_membership(project_id, actor, {"owner", "researcher"})
    if not ws_repository.revoke_invitation(project_id, invitation_id):
        raise HTTPException(status_code=409, detail={"code": "INVITATION_INVALID"})


@router.get("/invitations/{token}")
async def invitation_detail(token: str, actor: Actor) -> dict[str, Any]:
    invitation = ws_repository.get_invitation(token)
    if not invitation:
        raise HTTPException(status_code=404, detail={"code": "ENTITY_NOT_FOUND"})
    return {"invitation": invitation}


@router.post("/invitations/accept", status_code=201)
async def accept_invitation(request: AcceptInvitationRequest, actor: Actor) -> dict[str, Any]:
    try:
        assignment = ws_repository.accept_invitation(request.token, actor["actor_id"])
    except ValueError as exc:
        raise HTTPException(status_code=409, detail={"code": "INVITATION_INVALID", "message": str(exc)}) from exc
    ws_repository.audit(
        assignment["project_id"], actor["actor_id"], "review.invitation_accepted", "review_job", assignment["job_id"]
    )
    return {"assignment": assignment}


@router.post("/invitations/decline")
async def decline_invitation(request: AcceptInvitationRequest, actor: Actor) -> dict[str, Any]:
    try:
        invitation = ws_repository.decline_invitation(request.token, actor["actor_id"])
    except ValueError as exc:
        raise HTTPException(status_code=409, detail={"code": "INVITATION_INVALID", "message": str(exc)}) from exc
    return {"invitation": invitation}


@router.get("/review-assignments")
async def list_review_assignments(actor: Actor) -> dict[str, Any]:
    items = ws_repository.list_assignments(actor["actor_id"])
    for item in items:
        snapshot = review_repository.get_status(item["job_id"])
        item["review_status"] = snapshot["status"] if snapshot else "unknown"
        item["topic"] = item.get("topic", "")
    return {"items": items}


@router.get("/projects/{project_id}/report-versions")
async def list_report_versions(project_id: str, actor: Actor) -> dict[str, Any]:
    membership = ws_service.require_membership(project_id, actor)
    items = ws_service.sync_project_versions(project_id, actor["actor_id"])
    if membership["project_role"] == "reviewer":
        items = [
            item for item in items if item.get("job_id") and ws_repository.assignment(item["job_id"], actor["actor_id"])
        ]
    return {"items": items}


@router.post("/projects/{project_id}/report-versions/{report_version_id}/corpus/import", status_code=201)
@router.post("/projects/{project_id}/report-versions/{report_version_id}/import-corpus", status_code=201)
async def import_exploratory_corpus(project_id: str, report_version_id: str, actor: Actor) -> dict[str, Any]:
    """Execute import exploratory corpus."""
    ws_service.require_membership(project_id, actor, {"owner", "researcher"})
    version = ws_repository.get_report_version(project_id, report_version_id)
    if not version:
        raise HTTPException(status_code=404, detail={"code": "ENTITY_NOT_FOUND"})
    try:
        corpus = research_content_repository.import_exploratory_report(
            project_id=project_id,
            actor_id=actor["actor_id"],
            report_version_id=report_version_id,
            report=version["report"],
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail={"code": "CORPUS_IMPORT_INVALID", "message": str(exc)}) from exc
    ws_repository.audit(
        project_id, actor["actor_id"], "corpus.exploratory_imported", "corpus_version", corpus["corpus_version_id"]
    )
    return {"origin": "exploratory_import", **corpus}


@router.post("/projects/{project_id}/reviews/{job_id}/review", status_code=202)
async def review_project_report(
    project_id: str,
    job_id: str,
    request: WorkspaceReviewRequest,
    actor: Actor,
) -> dict[str, Any]:
    access = ws_service.require_review_access(project_id, job_id, actor, decision=True)
    snapshot_before = review_repository.get_status(job_id)
    previous_status = snapshot_before["status"] if snapshot_before else access.get("status", "hitl_waiting")
    versions = ws_service.sync_project_versions(project_id, actor["actor_id"])
    version = next((item for item in versions if item.get("job_id") == job_id), None)
    if not version:
        raise HTTPException(status_code=409, detail={"code": "INVALID_TRANSITION", "message": "Report not ready"})
    agent_slot_reserved = False
    if request.report_decision == "request_changes":
        try:
            ws_repository.update_review_status(job_id, "resuming")
            agent_slot_reserved = True
        except ProjectResearchBusyError as exc:
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "PROJECT_RESEARCH_BUSY",
                    "message": "Một research thread khác đang chạy. Hãy chờ agent hoàn tất rồi yêu cầu chỉnh sửa.",
                    "job_id": str(exc),
                },
            ) from exc
    from src.api.routers.reviews import submit_review_decision

    try:
        result = await submit_review_decision(
            job_id,
            ReviewRequest(
                reviewer_id=actor["actor_id"],
                role="reviewer",
                decisions=[item.model_dump() for item in request.decisions],
                reference_checks=[item.model_dump() for item in request.reference_checks],
                report_decision=request.report_decision,
                report_note=request.report_note,
            ),
        )
    except Exception:
        if agent_slot_reserved:
            ws_repository.update_review_status(job_id, previous_status)
        raise
    if request.report_decision == "approve":
        ws_repository.update_review_status(job_id, "approved")
    submission = ws_repository.record_review_submission(
        project_id,
        job_id,
        version["report_version_id"],
        actor["actor_id"],
        access["review_type"],
        request.report_decision,
        request.report_note,
        [item.model_dump() for item in request.decisions],
        [item.model_dump() for item in request.reference_checks],
    )
    feedback_items = []
    for decision in request.decisions:
        if decision.verdict != "unsupported":
            continue
        feedback_items.append(
            ws_repository.create_reviewer_feedback(
                project_id,
                version["report_version_id"],
                actor["actor_id"],
                "claim",
                decision.claim_id,
                "unsupported",
                decision.note,
                "rerun_grounding",
            )
        )
    for check in request.reference_checks:
        if check.verdict != "invalid":
            continue
        feedback_items.append(
            ws_repository.create_reviewer_feedback(
                project_id,
                version["report_version_id"],
                actor["actor_id"],
                "reference",
                check.paper_id,
                "unsupported",
                check.note,
                "exclude_paper",
            )
        )
    if request.report_decision == "request_changes" and not feedback_items:
        feedback_items.append(
            ws_repository.create_reviewer_feedback(
                project_id,
                version["report_version_id"],
                actor["actor_id"],
                "report",
                job_id,
                "request_scope_change",
                request.report_note,
                "refine_scope",
            )
        )
    for feedback in feedback_items:
        ws_repository.event(project_id, "review.feedback_created", feedback["feedback_id"], feedback)

    ws_repository.audit(
        project_id,
        actor["actor_id"],
        "review.decision_created",
        "review_job",
        job_id,
        version["report_version_id"],
        metadata={"feedback_ids": [item["feedback_id"] for item in feedback_items]},
    )
    return {"review": result.model_dump(), "submission": submission, "feedback": feedback_items}


@router.get("/projects/{project_id}/report-versions/{report_version_id}")
async def get_report_version(project_id: str, report_version_id: str, actor: Actor) -> dict[str, Any]:
    membership = ws_service.require_membership(project_id, actor)
    version = ws_repository.get_report_version(project_id, report_version_id)
    if not version:
        raise HTTPException(status_code=404, detail={"code": "ENTITY_NOT_FOUND"})
    if membership["project_role"] == "reviewer":
        job_id = version.get("job_id")
        if not job_id or not ws_repository.assignment(job_id, actor["actor_id"]):
            raise HTTPException(status_code=404, detail={"code": "ENTITY_NOT_FOUND"})
    return {"report_version": version}


@router.post("/projects/{project_id}/report-versions/{report_version_id}/artifacts", status_code=202)
async def create_report_artifact(
    project_id: str,
    report_version_id: str,
    request: CreateReportArtifactRequest,
    actor: Actor,
) -> dict[str, Any]:
    """Queue a reader artifact without mutating the pinned evidence report."""
    ws_service.require_membership(project_id, actor, {"owner", "researcher"})
    version = ws_repository.get_report_version(project_id, report_version_id)
    if not version:
        raise HTTPException(status_code=404, detail={"code": "ENTITY_NOT_FOUND"})
    try:
        artifact = report_artifact_service.enqueue(
            project_id=project_id,
            report_version_id=report_version_id,
            requested_by=actor["actor_id"],
            artifact_type=request.artifact_type,
            target_id=request.target_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail={"code": "ARTIFACT_REQUEST_INVALID", "message": str(exc)}) from exc
    with bind_log_context(project_id=project_id, report_version_id=report_version_id):
        log_trace(
            "report_artifact_api",
            "accepted",
            artifact_id=artifact["artifact_id"],
            artifact_type=artifact["artifact_type"],
            target_id=artifact["target_id"],
            artifact_status=artifact["status"],
        )
    ws_repository.audit(
        project_id,
        actor["actor_id"],
        "report.artifact_requested",
        "report_artifact",
        artifact["artifact_id"],
        report_version_id,
        metadata={"artifact_type": request.artifact_type, "target_id": request.target_id},
    )
    return {"artifact": artifact}


@router.get("/projects/{project_id}/report-versions/{report_version_id}/artifacts")
async def list_report_artifacts(project_id: str, report_version_id: str, actor: Actor) -> dict[str, Any]:
    membership = ws_service.require_membership(project_id, actor)
    version = ws_repository.get_report_version(project_id, report_version_id)
    if not version:
        raise HTTPException(status_code=404, detail={"code": "ENTITY_NOT_FOUND"})
    if membership["project_role"] == "reviewer":
        job_id = version.get("job_id")
        if not job_id or not ws_repository.assignment(job_id, actor["actor_id"]):
            raise HTTPException(status_code=404, detail={"code": "ENTITY_NOT_FOUND"})
    return {
        "items": report_artifact_service.list_for_version(project_id=project_id, report_version_id=report_version_id)
    }


@router.post("/projects/{project_id}/conversations", status_code=201)
def create_conversation(project_id: str, request: CreateConversationRequest, actor: Actor) -> dict[str, Any]:
    requested_version_id = request.initial_report_version_id
    context = ws_repository.conversation_context(project_id, actor["actor_id"], requested_version_id)
    if not context or not context.get("project_role"):
        raise HTTPException(status_code=404, detail={"code": "ENTITY_NOT_FOUND"})
    if context["project_role"] not in {"owner", "researcher"}:
        raise HTTPException(status_code=403, detail={"code": "PROJECT_FORBIDDEN"})
    if requested_version_id and not context.get("report_exists"):
        raise HTTPException(status_code=404, detail={"code": "ENTITY_NOT_FOUND"})
    version_id = requested_version_id or context.get("active_report_version_id")
    conversation, reused = ws_repository.get_or_create_conversation(
        project_id, actor["actor_id"], version_id, force_new=request.force_new
    )
    return {"conversation": conversation, "reused": reused}


@router.get("/projects/{project_id}/conversations")
def list_conversations(project_id: str, actor: Actor) -> dict[str, Any]:
    ws_service.require_membership(project_id, actor, {"owner", "researcher"})
    return {"items": ws_repository.list_conversations(project_id, actor["actor_id"])}


@router.get("/conversations/{conversation_id}")
def get_conversation(conversation_id: str, actor: Actor) -> dict[str, Any]:
    conversation, _ = project_for_conversation(conversation_id, actor)
    return {"conversation": conversation}


@router.patch("/conversations/{conversation_id}")
def update_conversation(conversation_id: str, request: UpdateConversationRequest, actor: Actor) -> dict[str, Any]:
    project_for_conversation(conversation_id, actor)
    conversation = ws_repository.update_conversation_title(conversation_id, actor["actor_id"], request.title)
    if not conversation:
        raise HTTPException(status_code=404, detail={"code": "ENTITY_NOT_FOUND"})
    return {"conversation": conversation}


@router.delete("/conversations/{conversation_id}", status_code=204)
def delete_conversation(conversation_id: str, actor: Actor) -> None:
    project_for_conversation(conversation_id, actor)
    if not ws_repository.delete_conversation(conversation_id, actor["actor_id"]):
        raise HTTPException(status_code=404, detail={"code": "ENTITY_NOT_FOUND"})


@router.get("/conversations/{conversation_id}/messages")
def get_messages(conversation_id: str, actor: Actor) -> dict[str, Any]:
    project_for_conversation(conversation_id, actor)
    return {"items": ws_repository.list_messages(conversation_id), "next_cursor": None}


def _propose_memories_from_turn(
    *,
    project: dict[str, Any],
    conversation_id: str,
    user_message_id: str,
    user_text: str,
    assistant_text: str,
    actor_id: str,
) -> None:
    """P5 (G5.2): deterministic memory proposals from a finished turn.

    Fail-open by design — a broken extractor must never break chat. Proposals
    are born status='proposed' and only reach active via human confirmation
    in the review UI.
    """
    try:
        from dataclasses import replace

        from src.services.memory import (
            ConversationTurn,
            RepositoryMemoryStore,
            RuleBasedMemoryExtractor,
        )

        proposals = RuleBasedMemoryExtractor().extract(
            [
                ConversationTurn(seq=0, role="user", text=user_text),
                ConversationTurn(seq=1, role="assistant", text=assistant_text),
            ]
        )
        store = RepositoryMemoryStore(ws_repository)
        for proposal in proposals:
            store.put(
                replace(proposal, source_message_id=user_message_id),
                project_id=project["project_id"],
                created_by=actor_id,
                conversation_id=conversation_id,
            )
        if proposals:
            logger.info(
                "memory_proposals project=%s count=%s types=%s",
                project["project_id"],
                len(proposals),
                [p.memory_type for p in proposals],
            )
    except Exception as exc:
        logger.warning("memory_proposal_failed project=%s error=%s", project.get("project_id"), exc)


@router.post("/conversations/{conversation_id}/messages", status_code=202)
async def create_message(conversation_id: str, request: CreateMessageRequest, actor: Actor) -> dict[str, Any]:
    conversation, project = project_for_conversation(conversation_id, actor)
    active = conversation.get("active_report_version_id")
    if request.expected_report_version_id != active:
        if request.expected_report_version_id is not None or active is not None:
            raise HTTPException(
                status_code=409,
                detail={"code": "CONVERSATION_CONTEXT_STALE", "active_report_version_id": active},
            )
    if request.graph_rag:
        if not active:
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "CONVERSATION_CONTEXT_STALE",
                    "message": "GraphRAG chat requires a pinned report version",
                },
            )
        assistant = await _graph_rag_assistant_message(
            project_id=conversation["project_id"],
            report_version_id=active,
            question=request.text,
            request=request.graph_rag,
        )
    else:
        assistant = await ws_service.answer_message(
            {**conversation, "active_report_version_id": active},
            actor,
            request.text,
            mode=request.mode or "grounded",
        )
    message, duplicate = ws_repository.save_turn(conversation_id, request.client_message_id, request.text, assistant)
    ws_repository.event(
        conversation["project_id"],
        "message.completed",
        message["message_id"],
        {"message_type": message["message_type"], "duplicate": duplicate},
        conversation_id,
    )
    if not duplicate:
        _propose_memories_from_turn(
            project=project,
            conversation_id=conversation_id,
            user_message_id=request.client_message_id,
            user_text=request.text,
            assistant_text=str(assistant.get("text") or ""),
            actor_id=actor["actor_id"],
        )
    return {
        "turn_id": f"turn_{message['message_id']}",
        "conversation_id": conversation_id,
        "user_message_id": request.client_message_id,
        "assistant_message": message,
        "status": "completed",
        "event_stream_url": f"/api/v1/conversations/{conversation_id}/events",
        "duplicate": duplicate,
    }


@router.post("/conversations/{conversation_id}/classify-intent")
async def classify_workspace_intent(
    conversation_id: str,
    request: ClassifyWorkspaceIntentRequest,
    actor: Actor,
) -> dict[str, Any]:
    """Classify the user's intent before starting a review job; never persists a chat turn."""
    project_for_conversation(conversation_id, actor)
    decision, classifier = await research_planning_service.classify_workspace_intent(request.text)
    return {
        "intent": decision.intent,
        "lookup_query": decision.lookup_query,
        "reason": decision.reason,
        "classifier": classifier,
    }


@router.get("/conversations/{conversation_id}/events")
def get_events(
    conversation_id: str,
    actor: Actor,
    after_sequence: int = Query(default=0, ge=0),
    last_event_id: Annotated[str | None, Header(alias="Last-Event-ID")] = None,
) -> dict[str, Any]:
    project_for_conversation(conversation_id, actor)
    return {"items": ws_repository.list_events(conversation_id, after_sequence), "last_event_id": last_event_id}


@router.get("/projects/{project_id}/memories")
async def list_memories(project_id: str, actor: Actor) -> dict[str, Any]:
    ws_service.require_membership(project_id, actor, {"owner", "researcher"})
    return {"items": ws_repository.list_memories(project_id)}


@router.post("/projects/{project_id}/memories", status_code=201)
async def create_memory(project_id: str, request: MemoryCreateRequest, actor: Actor) -> dict[str, Any]:
    ws_service.require_membership(project_id, actor, {"owner", "researcher"})
    if not known(request.memory_type):
        raise HTTPException(
            status_code=422,
            detail={"code": "INVALID_REQUEST", "message": f"Unknown memory_type {request.memory_type!r}"},
        )
    if request.conversation_id:
        conversation, _ = project_for_conversation(request.conversation_id, actor)
        if conversation["project_id"] != project_id:
            raise HTTPException(status_code=404, detail={"code": "ENTITY_NOT_FOUND"})
        if request.ttl_seconds is None:
            raise HTTPException(
                status_code=422, detail={"code": "INVALID_REQUEST", "message": "Session memory requires ttl_seconds"}
            )
    if requires_evidence(request.memory_type) and (not request.report_version_id or not request.evidence_ids):
        raise HTTPException(
            status_code=422,
            detail={"code": "INVALID_REQUEST", "message": "Evidence-backed memory requires evidence/version"},
        )
    memory = ws_repository.create_memory(
        {**request.model_dump(), "project_id": project_id, "created_by": actor["actor_id"]}
    )
    return {"memory": memory}


@router.post("/projects/{project_id}/memories/{memory_id}/confirm")
async def confirm_memory(project_id: str, memory_id: str, actor: Actor) -> dict[str, Any]:
    ws_service.require_membership(project_id, actor, {"owner", "researcher"})
    memory = ws_repository.confirm_memory(project_id, memory_id, actor["actor_id"])
    if not memory:
        raise HTTPException(status_code=404, detail={"code": "ENTITY_NOT_FOUND"})
    await index_confirmed_memory(ws_repository, memory)
    ws_repository.audit(project_id, actor["actor_id"], "memory.confirmed", "memory", memory_id)
    return {"memory": memory}


@router.post("/projects/{project_id}/memories/{memory_id}/supersede", status_code=201)
async def supersede_memory(
    project_id: str, memory_id: str, request: SupersedeMemoryRequest, actor: Actor
) -> dict[str, Any]:
    ws_service.require_membership(project_id, actor, {"owner", "researcher"})
    old = ws_repository.get_memory(project_id, memory_id)
    if not old or old["status"] in {"deleted", "expired"}:
        raise HTTPException(status_code=404, detail={"code": "ENTITY_NOT_FOUND"})
    memory = ws_repository.supersede_memory(old, actor["actor_id"], request.content, request.evidence_ids)
    ws_repository.audit(project_id, actor["actor_id"], "memory.superseded", "memory", memory["memory_id"])
    return {"memory": memory}


@router.delete("/projects/{project_id}/memories/{memory_id}", status_code=204)
async def delete_memory(project_id: str, memory_id: str, actor: Actor) -> None:
    ws_service.require_membership(project_id, actor, {"owner", "researcher"})
    if not ws_repository.delete_memory(project_id, memory_id):
        raise HTTPException(status_code=404, detail={"code": "ENTITY_NOT_FOUND"})
    ws_repository.audit(project_id, actor["actor_id"], "memory.deleted", "memory", memory_id)


@router.post("/projects/{project_id}/action-proposals", status_code=201)
async def create_action_proposal(project_id: str, request: CreateActionProposalRequest, actor: Actor) -> dict[str, Any]:
    return {"action": ws_service.create_action(project_id, actor, request.model_dump())}


@router.get("/action-proposals/{action_id}")
async def get_action(action_id: str, actor: Actor) -> dict[str, Any]:
    action = ws_repository.get_action(action_id)
    if not action:
        raise HTTPException(status_code=404, detail={"code": "ENTITY_NOT_FOUND"})
    ws_service.require_membership(action["project_id"], actor)
    return {"action": action}


@router.post("/action-proposals/{action_id}/approve", status_code=202)
async def approve_action(
    action_id: str,
    request: ApproveActionRequest,
    actor: Actor,
    idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
) -> dict[str, Any]:
    if not idempotency_key:
        raise HTTPException(status_code=400, detail={"code": "INVALID_REQUEST", "message": "Idempotency-Key required"})
    action = ws_repository.get_action(action_id)
    if not action:
        raise HTTPException(status_code=404, detail={"code": "ENTITY_NOT_FOUND"})
    ws_service.require_membership(action["project_id"], actor, {"owner", "researcher"})
    if action["status"] == "stale":
        raise HTTPException(status_code=409, detail={"code": "ACTION_STALE"})
    if request.expected_base_report_version_id != action.get("base_report_version_id"):
        raise HTTPException(status_code=409, detail={"code": "ACTION_STALE"})
    decided, error = ws_repository.decide_action(
        action_id, actor["actor_id"], "approved", idempotency_key, request.model_dump()
    )
    if error == "stale":
        raise HTTPException(status_code=409, detail={"code": "ACTION_STALE"})
    if error == "duplicate_key":
        raise HTTPException(status_code=409, detail={"code": "DUPLICATE_IDEMPOTENCY_KEY"})
    if error == "invalid_transition":
        raise HTTPException(status_code=409, detail={"code": "INVALID_TRANSITION"})
    await ws_service.execute_action(action_id)
    ws_repository.audit(
        action["project_id"],
        actor["actor_id"],
        "action.approved",
        "action",
        action_id,
        action.get("base_report_version_id"),
    )
    return {"action": decided}


@router.post("/action-proposals/{action_id}/reject")
async def reject_action(action_id: str, request: RejectActionRequest, actor: Actor) -> dict[str, Any]:
    action = ws_repository.get_action(action_id)
    if not action:
        raise HTTPException(status_code=404, detail={"code": "ENTITY_NOT_FOUND"})
    ws_service.require_membership(action["project_id"], actor, {"owner", "researcher"})
    decided, error = ws_repository.decide_action(action_id, actor["actor_id"], "rejected", None, request.model_dump())
    if error:
        raise HTTPException(status_code=409, detail={"code": "INVALID_TRANSITION"})
    ws_repository.audit(action["project_id"], actor["actor_id"], "action.rejected", "action", action_id)
    return {"action": decided}


@router.post("/action-proposals/{action_id}/cancel")
async def cancel_action(action_id: str, request: CancelActionRequest, actor: Actor) -> dict[str, Any]:
    action = ws_repository.get_action(action_id)
    if not action:
        raise HTTPException(status_code=404, detail={"code": "ENTITY_NOT_FOUND"})
    ws_service.require_membership(action["project_id"], actor, {"owner", "researcher"})
    if action["status"] not in {"proposed", "approved", "queued"}:
        raise HTTPException(status_code=409, detail={"code": "INVALID_TRANSITION"})
    cancelled = ws_repository.update_action_result(action_id, "cancelled", failure=request.reason)
    ws_repository.audit(action["project_id"], actor["actor_id"], "action.cancelled", "action", action_id)
    return {"action": cancelled}


def version_for_review(job_id: str, actor: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    link = ws_repository.project_for_job(job_id)
    if not link:
        raise HTTPException(status_code=404, detail={"code": "ENTITY_NOT_FOUND"})
    ws_service.require_review_access(link["project_id"], job_id, actor)
    versions = ws_service.sync_project_versions(link["project_id"], actor["actor_id"])
    version = next((item for item in versions if item.get("job_id") == job_id), None)
    if not version:
        raise HTTPException(status_code=409, detail={"code": "INVALID_TRANSITION", "message": "Report not ready"})
    return link, version


def require_gap_access(gap: dict[str, Any], actor: dict[str, Any], *, decision: bool = False) -> None:
    version = ws_repository.get_report_version(gap["project_id"], gap["report_version_id"])
    job_id = version.get("job_id") if version else None
    if not job_id:
        raise HTTPException(status_code=404, detail={"code": "ENTITY_NOT_FOUND"})
    ws_service.require_review_access(gap["project_id"], job_id, actor, decision=decision)


@router.get("/reviews/{job_id}/comparison-matrix")
async def comparison_matrix(job_id: str, actor: Actor) -> dict[str, Any]:
    _, version = version_for_review(job_id, actor)
    return ws_service.comparison_matrix(version)


@router.get("/reviews/{job_id}/gaps")
async def list_review_gaps(job_id: str, actor: Actor) -> dict[str, Any]:
    link, version = version_for_review(job_id, actor)
    return {"items": ws_repository.list_gaps(link["project_id"], version["report_version_id"])}


@router.get("/gaps/{gap_id}")
async def get_gap(gap_id: str, actor: Actor) -> dict[str, Any]:
    gap = ws_repository.get_gap(gap_id)
    if not gap:
        raise HTTPException(status_code=404, detail={"code": "ENTITY_NOT_FOUND"})
    require_gap_access(gap, actor)
    return {"gap": gap}


@router.post("/gaps/{gap_id}/countersearch", status_code=201)
async def create_gap_countersearch(gap_id: str, request: GapCountersearchRequest, actor: Actor) -> dict[str, Any]:
    gap = ws_repository.get_gap(gap_id)
    if not gap:
        raise HTTPException(status_code=404, detail={"code": "ENTITY_NOT_FOUND"})
    if gap["report_version_id"] != request.report_version_id:
        raise HTTPException(status_code=409, detail={"code": "REVIEW_VERSION_STALE"})
    project = ws_repository.get_project(gap["project_id"]) or {}
    if project.get("active_report_version_id") != request.report_version_id:
        raise HTTPException(status_code=409, detail={"code": "REVIEW_VERSION_STALE"})
    action = ws_service.create_action(
        gap["project_id"],
        actor,
        {
            "conversation_id": None,
            "base_report_version_id": request.report_version_id,
            "action_type": "countersearch",
            "parameters": {"gap_id": gap_id, "query": request.query, "limit": request.limit},
            "reason": "Bounded counterevidence search requested for a candidate gap.",
            "acceptance_criteria": [
                "Countersearch is bounded",
                "Results pass citation grounding",
                "Gap coverage is re-evaluated",
            ],
            "estimated_impact": {
                "summary": "Search for evidence that may contradict or narrow this gap.",
                "affected_paper_ids": [],
                "affected_claim_ids": [],
                "affected_gap_ids": [gap_id],
                "may_change_corpus": True,
                "requires_revalidation": True,
                "expected_new_papers_min": 0,
                "expected_new_papers_max": request.limit,
                "cost_class": "medium",
            },
        },
    )
    return {"action": action}


@router.post("/gaps/{gap_id}/review", status_code=201)
async def review_gap(gap_id: str, request: GapReviewRequest, actor: Actor) -> dict[str, Any]:
    gap = ws_repository.get_gap(gap_id)
    if not gap:
        raise HTTPException(status_code=404, detail={"code": "ENTITY_NOT_FOUND"})
    require_gap_access(gap, actor, decision=True)
    if gap["report_version_id"] != request.report_version_id:
        raise HTTPException(status_code=409, detail={"code": "REVIEW_VERSION_STALE"})
    project = ws_repository.get_project(gap["project_id"]) or {}
    if project.get("active_report_version_id") != request.report_version_id:
        raise HTTPException(status_code=409, detail={"code": "REVIEW_VERSION_STALE"})
    if request.verdict in {"approve", "narrow"} and gap["status"] not in {
        "supported_in_searched_corpus",
        "partially_supported",
        "contradicted",
    }:
        raise HTTPException(
            status_code=409, detail={"code": "INVALID_TRANSITION", "message": "Countersearch required before approval"}
        )
    statement = request.revised_statement or gap["scoped_statement"]
    if request.verdict in {"approve", "narrow"} and any(
        pattern in statement.lower() for pattern in ABSOLUTE_GAP_PATTERNS
    ):
        raise HTTPException(
            status_code=422, detail={"code": "INVALID_REQUEST", "message": "Absolute gap wording is forbidden"}
        )
    result = ws_repository.save_gap_review(gap, actor["actor_id"], request.model_dump())
    ws_repository.audit(gap["project_id"], actor["actor_id"], "gap.reviewed", "gap", gap_id, gap["report_version_id"])
    ws_repository.event(gap["project_id"], "review.feedback_created", result["feedback_id"], {"gap_id": gap_id})
    return result


@router.get("/gaps/{gap_id}/research-question")
async def gap_research_question(gap_id: str, actor: Actor) -> dict[str, Any]:
    gap = ws_repository.get_gap(gap_id)
    if not gap:
        raise HTTPException(status_code=404, detail={"code": "ENTITY_NOT_FOUND"})
    require_gap_access(gap, actor)
    if gap["status"] not in {"reviewer_approved", "reviewer_narrowed"}:
        raise HTTPException(status_code=409, detail={"code": "INVALID_TRANSITION"})
    return {
        "gap_id": gap_id,
        "report_version_id": gap["report_version_id"],
        "research_question": f"How can future research address the scoped observation: {gap['scoped_statement']}",
    }


@router.get("/projects/{project_id}/review-feedback")
async def list_review_feedback(project_id: str, actor: Actor) -> dict[str, Any]:
    ws_service.require_membership(project_id, actor, {"owner", "researcher"})
    return {"items": ws_repository.list_feedback(project_id)}


@router.get("/metrics/workspace", response_model=WorkspaceMetricsResponse, operation_id="read_workspace_metrics")
async def read_workspace_metrics(actor: Actor) -> WorkspaceMetricsResponse:
    return WorkspaceMetricsResponse.model_validate(ws_repository.metrics())
