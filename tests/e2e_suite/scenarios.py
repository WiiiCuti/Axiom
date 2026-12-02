"""Kịch bản E2E phủ toàn bộ bề mặt sản phẩm, chạy qua HTTP như người dùng thật.

Mỗi kịch bản:
  * chỉ khai báo kỳ vọng qua ``ctx.recorder.check`` / ``ctx.recorder.bug``
  * tự bỏ qua (``skip``) khi thiếu tiền đề thay vì làm vỡ cả lượt chạy
  * chia sẻ trạng thái (project, job, corpus, graph…) qua ``Ctx``

Thứ tự chạy có ý nghĩa: S01 dựng project → S03 tạo review → S04 dựng graph →
S05..S08 tiêu thụ những gì các bước trước tạo ra.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from typing import Any

from tests.e2e_suite.harness import ApiClient, ApiError, FeatureDisabledError, Recorder, poll_until
from tests.e2e_suite.tracker import Tracker

log = logging.getLogger("e2e")


@dataclass
class Ctx:
    client: ApiClient
    recorder: Recorder
    tracker: Tracker
    topic: str
    max_results: int
    execution_mode: str
    poll_timeout: float
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])

    owner_id: str = ""
    reviewer_id: str = ""
    project_id: str = ""
    conversation_id: str = ""
    job_id: str = ""
    report_version_id: str = ""
    corpus_version_id: str = ""
    graph_version_id: str = ""
    shared_graph_version_id: str = ""
    edge_assertion_id: str = ""
    entity_id: str = ""
    gap_id: str = ""
    result: dict[str, Any] = field(default_factory=dict)
    artifacts: dict[str, Any] = field(default_factory=dict)

    async def login(self, bootstrap_token: str) -> dict[str, Any]:
        """Đổi cookie phiên sang một actor khác (dev bootstrap)."""
        payload = await self.client.post("/auth/session", json={"bootstrap_token": bootstrap_token})
        return (payload or {}).get("actor", {})


# ══════════════════════════════════════════════════════════════════════════════
#  S01 — Hạ tầng, xác thực, project
# ══════════════════════════════════════════════════════════════════════════════


async def s01_auth_and_project(ctx: Ctx) -> None:
    health = await ctx.client.get("/health")
    ctx.recorder.check("GET /health trả ok", bool(health), str(health)[:120])

    agent_status = await ctx.client.get("/status")
    ctx.recorder.check(
        "GET /status có route LLM",
        bool((agent_status or {}).get("llm_routes") or (agent_status or {}).get("status")),
        str(agent_status)[:160],
        severity="minor",
    )

    ctx.owner_id = f"e2e_owner_{ctx.run_id}"
    ctx.reviewer_id = f"e2e_reviewer_{ctx.run_id}"
    actor = await ctx.login(f"researcher:{ctx.owner_id}")
    ctx.recorder.check("Bootstrap session cho researcher", actor.get("actor_id") == ctx.owner_id, str(actor)[:120])

    me = await ctx.client.get("/me")
    ctx.recorder.check(
        "GET /me khớp actor vừa đăng nhập", (me or {}).get("actor", {}).get("actor_id") == ctx.owner_id, str(me)[:120]
    )

    created = await ctx.client.post(
        "/projects",
        json={
            "name": f"[E2E {ctx.run_id}] {ctx.topic[:60]}",
            "description": "Project do e2e suite tạo",
        },
    )
    ctx.project_id = str((created or {}).get("project", {}).get("project_id") or "")
    ctx.recorder.check("Tạo project", bool(ctx.project_id), ctx.project_id)
    if not ctx.project_id:
        raise RuntimeError("Không tạo được project — dừng toàn bộ E2E")

    listed = await ctx.client.get("/projects")
    ctx.recorder.check(
        "Project mới có trong danh sách",
        any(item.get("project_id") == ctx.project_id for item in (listed or {}).get("items", [])),
        f"{len((listed or {}).get('items', []))} projects",
    )

    detail = await ctx.client.get(f"/projects/{ctx.project_id}")
    ctx.recorder.check("GET project chi tiết", bool(detail), str(detail)[:100])

    capabilities = await ctx.client.get(f"/projects/{ctx.project_id}/capabilities")
    ctx.recorder.check("GET capabilities", bool(capabilities), str(capabilities)[:140], severity="minor")

    await ctx.login(f"reviewer:{ctx.reviewer_id}")
    forbidden = await ctx.client.status_of("GET", f"/projects/{ctx.project_id}")
    ctx.recorder.check(
        "Người ngoài project bị chặn",
        forbidden in {403, 404},
        f"status={forbidden} (mong đợi 403/404)",
        severity="blocker",
    )
    await ctx.login(f"researcher:{ctx.owner_id}")

    member = await ctx.client.post(
        f"/projects/{ctx.project_id}/members",
        json={
            "actor_id": ctx.reviewer_id,
            "project_role": "reviewer",
        },
    )
    ctx.recorder.check("Thêm reviewer vào project", bool(member), str(member)[:120])

    members = await ctx.client.get(f"/projects/{ctx.project_id}/members")
    ctx.recorder.check(
        "Reviewer xuất hiện trong members",
        any(item.get("actor_id") == ctx.reviewer_id for item in (members or {}).get("items", [])),
        str(members)[:160],
    )


# ══════════════════════════════════════════════════════════════════════════════
#  S02 — Hội thoại copilot + phân loại intent
# ══════════════════════════════════════════════════════════════════════════════


async def s02_conversation(ctx: Ctx) -> None:
    conversation = await ctx.client.post(f"/projects/{ctx.project_id}/conversations", json={"force_new": True})
    ctx.conversation_id = str((conversation or {}).get("conversation", {}).get("conversation_id") or "")
    ctx.recorder.check("Tạo conversation", bool(ctx.conversation_id), ctx.conversation_id)
    if not ctx.conversation_id:
        return

    listed = await ctx.client.get(f"/projects/{ctx.project_id}/conversations")
    ctx.recorder.check(
        "Conversation có trong danh sách",
        any(item.get("conversation_id") == ctx.conversation_id for item in (listed or {}).get("items", [])),
        f"{len((listed or {}).get('items', []))} conversations",
    )

    # Workspace routing uses its own vocabulary (paper_lookup | literature_review |
    # clarify); the five-value guardrail lives inside the LangGraph run.
    for text, expected in (
        (ctx.topic, {"literature_review", "paper_lookup"}),
        ("Hôm nay Hà Nội thời tiết thế nào?", {"clarify"}),
    ):
        classified = await ctx.client.post(
            f"/conversations/{ctx.conversation_id}/classify-intent",
            json={"text": text},
        )
        intent = str((classified or {}).get("intent"))
        ctx.recorder.check(
            f"classify-intent: {text[:34]!r}",
            intent in expected,
            f"intent={intent} (mong đợi {sorted(expected)})",
            severity="minor",
        )

    # Chủ đề ngoài phạm vi nghiên cứu phải bị chặn ngay khi tạo review.
    off_topic = await ctx.client.status_of(
        "POST",
        f"/projects/{ctx.project_id}/reviews",
        json={"topic": "Hôm nay Hà Nội thời tiết thế nào?", "max_results": 10},
    )
    ctx.recorder.check(
        "Chủ đề ngoài phạm vi bị từ chối", off_topic == 422, f"status={off_topic} (mong đợi 422 OUT_OF_RESEARCH_SCOPE)"
    )

    answer = await ctx.client.post(
        f"/conversations/{ctx.conversation_id}/messages",
        json={
            "client_message_id": f"e2e-{ctx.run_id}-1",
            "text": f"Tóm tắt ngắn gọn vì sao {ctx.topic} là chủ đề đáng nghiên cứu.",
        },
    )
    ctx.artifacts["first_answer"] = answer
    ctx.recorder.check("Copilot trả lời được message đầu tiên", bool(answer), str(answer)[:160])

    messages = await ctx.client.get(f"/conversations/{ctx.conversation_id}/messages")
    items = (messages or {}).get("items", [])
    ctx.recorder.check("Lịch sử hội thoại được lưu", len(items) >= 2, f"{len(items)} messages")

    renamed = await ctx.client.patch(f"/conversations/{ctx.conversation_id}", json={"title": "E2E thread"})
    ctx.recorder.check(
        "Đổi tiêu đề conversation",
        (renamed or {}).get("conversation", {}).get("title") == "E2E thread",
        str(renamed)[:160],
    )


# ══════════════════════════════════════════════════════════════════════════════
#  S03 — Literature review đầy đủ (bao gồm mọi chốt HITL)
# ══════════════════════════════════════════════════════════════════════════════


async def s03_literature_review(ctx: Ctx) -> None:
    created = await ctx.client.post(
        f"/projects/{ctx.project_id}/reviews",
        json={
            "topic": ctx.topic,
            "max_results": max(10, ctx.max_results),
            "conversation_id": ctx.conversation_id or None,
            "execution_mode": ctx.execution_mode,
        },
    )
    ctx.job_id = str((created or {}).get("job_id") or (created or {}).get("review", {}).get("job_id") or "")
    ctx.recorder.check("Tạo axiom job", bool(ctx.job_id), f"job={ctx.job_id} mode={ctx.execution_mode}")
    if not ctx.job_id:
        raise RuntimeError("Không tạo được axiom job")

    terminal = {"hitl_waiting", "approved", "completed", "changes_requested", "error"}
    status = await poll_until(
        ctx.client,
        f"/reviews/{ctx.job_id}/status",
        terminal=terminal,
        tracker=ctx.tracker,
        label="wait:search+screen",
        timeout=ctx.poll_timeout,
    )
    ctx.recorder.check(
        "Job không chết ở giai đoạn tìm kiếm",
        status.get("status") != "error",
        str(status.get("error"))[:200],
        severity="blocker",
    )

    # Đi hết các chốt HITL cho tới khi job dừng hẳn.
    for _ in range(4):
        if status.get("status") != "hitl_waiting":
            break
        stage = status.get("hitl_stage")
        if stage == "subqueries":
            sub_queries = [q for q in status.get("sub_queries", []) if q] or [ctx.topic]
            await ctx.client.post(
                f"/reviews/{ctx.job_id}/resume",
                json={
                    "stage": "subqueries",
                    "sub_queries": sub_queries[:6],
                },
            )
            ctx.recorder.check("Duyệt sub-queries", True, f"{len(sub_queries[:6])} truy vấn: {sub_queries[:3]}")
            status = await poll_until(
                ctx.client,
                f"/reviews/{ctx.job_id}/status",
                terminal=terminal,
                tracker=ctx.tracker,
                label="wait:after_subqueries",
                timeout=ctx.poll_timeout,
            )
        elif stage == "papers":
            papers = status.get("papers", [])
            ctx.recorder.check("Có papers để chọn", len(papers) > 0, f"{len(papers)} papers xếp hạng")
            await ctx.client.post(f"/reviews/{ctx.job_id}/resume", json={"stage": "papers", "mode": "ranked"})
            status = await poll_until(
                ctx.client,
                f"/reviews/{ctx.job_id}/status",
                terminal=terminal,
                tracker=ctx.tracker,
                label="wait:extract+synthesize",
                timeout=ctx.poll_timeout,
            )
        elif stage == "review":
            break
        else:
            ctx.recorder.bug(
                "hitl_waiting nhưng hitl_stage rỗng",
                severity="major",
                where="GET /reviews/{id}/status",
                evidence=str(status)[:400],
                hint="Frontend không biết mở form nào; kiểm tra _progress_payload trong src/services/jobs.py.",
            )
            break

    ctx.recorder.check(
        "Job tới được chốt review hoặc hoàn tất",
        status.get("status") in {"hitl_waiting", "approved", "completed"},
        f"status={status.get('status')} node={status.get('current_node')} error={str(status.get('error'))[:120]}",
        severity="blocker",
    )

    try:
        result = await ctx.client.get(f"/reviews/{ctx.job_id}")
    except ApiError as exc:
        ctx.recorder.bug(
            "Không đọc được kết quả review", severity="blocker", where=f"GET /reviews/{ctx.job_id}", evidence=str(exc)
        )
        return
    ctx.result = result or {}
    _assert_review_quality(ctx)

    if status.get("status") == "hitl_waiting":
        await _submit_review_decision(ctx)


def _assert_review_quality(ctx: Ctx) -> None:
    result = ctx.result
    papers = result.get("papers") or []
    claims = result.get("claims") or []
    references = result.get("references") or []
    gaps = result.get("potential_gaps") or []
    review = result.get("literature_review") or {}

    ctx.recorder.check("Kết quả có papers", len(papers) > 0, f"{len(papers)}")
    ctx.recorder.check("Kết quả có claims", len(claims) > 0, f"{len(claims)}")
    ctx.recorder.check("Kết quả có references", len(references) > 0, f"{len(references)}")
    ctx.recorder.check(
        "Kết quả có literature_review", bool(review), str(review.get("title", ""))[:80] if review else "None"
    )
    ctx.recorder.check("Có research gap", len(gaps) > 0, f"{len(gaps)}", severity="minor")
    ctx.corpus_version_id = str(result.get("corpus_version_id") or "")
    ctx.artifacts["corpus_build_job_id"] = result.get("corpus_build_job_id")

    # The ledger reports what each stage received, emitted and dropped. Its red
    # flags are the shapes that previously degraded a run without any error.
    from tests.e2e_suite.audit import red_flags

    ledger = result.get("ledger") or []
    ctx.artifacts["ledger"] = ledger
    ctx.recorder.check("Pipeline có ghi sổ hao hụt", bool(ledger), f"{len(ledger)} chặng", severity="major")
    for flag in red_flags(ledger):
        ctx.recorder.bug(
            "Sổ cái phát hiện mất dữ liệu",
            severity="major",
            where="GET /reviews/{id} → ledger",
            evidence=flag,
            hint="Một chặng đang bỏ dữ liệu mà không có lỗi nào được ném ra.",
        )

    paper_ids = {str(paper.get("paper_id")) for paper in papers}
    reference_ids = {str(reference.get("paper_id")) for reference in references}

    orphan_references = reference_ids - paper_ids
    if orphan_references:
        ctx.recorder.bug(
            "Reference trỏ tới paper không có trong corpus",
            severity="major",
            where="GET /reviews/{id} → references",
            evidence=f"{len(orphan_references)} paper_id lạ: {sorted(orphan_references)[:5]}",
            hint="Reference phải là tập con của papers đã chọn, nếu không thì citation không truy vết được.",
        )

    claims_without_evidence = [
        claim
        for claim in claims
        if claim.get("validation_status") == "valid"
        # A potential_gap claim with zero supporting papers is asserting an
        # absence — the corpus itself is the evidence, so it has no quote to
        # cite by design. Only claims that actually name supporting papers
        # must carry a quote.
        and claim.get("claim_type") != "potential_gap"
        and not any(str(item.get("quote") or "").strip() for item in claim.get("evidence") or [])
    ]
    if claims_without_evidence:
        ctx.recorder.bug(
            "Claim hợp lệ nhưng không có evidence_quote",
            severity="blocker",
            where="GET /reviews/{id} → claims",
            evidence=f"{len(claims_without_evidence)}/{len(claims)} claim, ví dụ "
            f"{str(claims_without_evidence[0].get('claim_id'))}",
            hint="validate_grounding_node phải loại claim không có quote trước khi đánh dấu valid.",
        )

    claims_pointing_nowhere = [
        claim for claim in claims if claim.get("paper_id") and str(claim["paper_id"]) not in paper_ids
    ]
    if claims_pointing_nowhere:
        ctx.recorder.bug(
            "Claim gắn với paper ngoài corpus",
            severity="major",
            where="GET /reviews/{id} → claims[].paper_id",
            evidence=f"{len(claims_pointing_nowhere)} claim, ví dụ {claims_pointing_nowhere[0].get('claim_id')}",
        )

    invalid_status = {
        str(claim.get("validation_status"))
        for claim in claims
        if claim.get("validation_status") not in {"valid", "invalid", "revised", None}
    }
    if invalid_status:
        ctx.recorder.bug(
            "validation_status có giá trị lạ",
            severity="minor",
            where="GET /reviews/{id} → claims[].validation_status",
            evidence=str(invalid_status),
        )

    if review:
        body = " ".join(
            [str(review.get("abstract") or ""), str(review.get("introduction") or "")]
            + [paragraph for section in review.get("sections") or [] for paragraph in section.get("paragraphs") or []]
        )
        ctx.recorder.check("Bài review đủ dài", len(body) > 800, f"{len(body)} ký tự")
        cited = {
            supporting
            for section in review.get("sections") or []
            for supporting in section.get("supporting_paper_ids") or []
        }
        unknown_cited = {str(value) for value in cited} - paper_ids
        if unknown_cited:
            ctx.recorder.bug(
                "Section trích dẫn paper không tồn tại",
                severity="major",
                where="literature_review.sections[].supporting_paper_ids",
                evidence=f"{sorted(unknown_cited)[:5]}",
                hint="Đây đúng là hallucination trích dẫn — phải chặn ở compose_literature_review_node.",
            )


async def _submit_review_decision(ctx: Ctx) -> None:
    claims = ctx.result.get("claims") or []
    references = ctx.result.get("references") or []
    payload = {
        "decisions": [
            {
                "claim_id": str(claim["claim_id"]),
                "verdict": "supported" if claim.get("validation_status") == "valid" else "unsupported",
                "note": "E2E",
            }
            for claim in claims
            if claim.get("claim_id")
        ],
        "reference_checks": [
            {"paper_id": str(reference["paper_id"]), "verdict": "valid", "note": ""}
            for reference in references
            if reference.get("paper_id")
        ],
        "report_decision": "approve",
        "report_note": "E2E auto-approve",
    }
    try:
        submitted = await ctx.client.post(
            f"/projects/{ctx.project_id}/reviews/{ctx.job_id}/review",
            json=payload,
        )
    except ApiError as exc:
        ctx.recorder.bug(
            "Submit review thất bại",
            severity="blocker",
            where="POST /projects/{id}/reviews/{job}/review",
            evidence=str(exc),
        )
        return
    ctx.recorder.check("Submit quyết định review", bool(submitted), str(submitted)[:160])

    final = await poll_until(
        ctx.client,
        f"/reviews/{ctx.job_id}/status",
        terminal={"approved", "completed", "changes_requested", "error"},
        tracker=ctx.tracker,
        label="wait:finalize",
        timeout=ctx.poll_timeout,
    )
    ctx.recorder.check(
        "Job kết thúc ở trạng thái approved",
        final.get("status") in {"approved", "completed"},
        f"status={final.get('status')} error={str(final.get('error'))[:120]}",
        severity="blocker",
    )

    # finalize seals the corpus and queues its graph build, so these ids only
    # appear once the reviewer gate has been passed.
    ctx.result = await ctx.client.get(f"/reviews/{ctx.job_id}") or ctx.result
    ctx.corpus_version_id = str(ctx.result.get("corpus_version_id") or ctx.corpus_version_id)
    ctx.artifacts["corpus_build_job_id"] = ctx.result.get("corpus_build_job_id") or ctx.artifacts.get(
        "corpus_build_job_id"
    )

    versions = await ctx.client.get(f"/projects/{ctx.project_id}/report-versions")
    items = (versions or {}).get("items", [])
    if items:
        ctx.report_version_id = str(items[0].get("report_version_id") or "")
    ctx.recorder.check(
        "Có report version sau khi duyệt",
        bool(ctx.report_version_id),
        f"{len(items)} versions → {ctx.report_version_id}",
    )


# ══════════════════════════════════════════════════════════════════════════════
#  S04 — Corpus + GraphRAG
# ══════════════════════════════════════════════════════════════════════════════


async def s04_corpus_and_graph(ctx: Ctx) -> None:
    # The corpus list lives behind the curation feature flag, but the axiom
    # bridge seals a corpus regardless — fall back to the id the review reported.
    try:
        corpora = await ctx.client.get(f"/projects/{ctx.project_id}/corpus-versions")
        items = (corpora or {}).get("items", [])
        ready = [item for item in items if item.get("status") in {"ready", "sealed"}]
        if ready:
            ctx.corpus_version_id = str(ready[-1].get("corpus_version_id") or ctx.corpus_version_id)
        detail = await ctx.client.get(f"/projects/{ctx.project_id}/corpus-versions/{ctx.corpus_version_id}")
        ctx.recorder.check("Đọc được chi tiết corpus", bool(detail), str(detail)[:160], severity="minor")
        flow = await ctx.client.get(f"/projects/{ctx.project_id}/corpus-versions/{ctx.corpus_version_id}/flow")
        ctx.recorder.check("Corpus flow counts có dữ liệu", bool(flow), str(flow)[:200], severity="minor")
    except FeatureDisabledError:
        ctx.recorder.skip("đọc corpus qua API", "RESEARCH_CORPUS_CURATION_ENABLED đang tắt")

    ctx.recorder.check(
        "Corpus được seal sau axiom",
        bool(ctx.corpus_version_id),
        f"corpus={ctx.corpus_version_id}",
        severity="blocker",
    )
    if not ctx.corpus_version_id:
        ctx.recorder.skip("graph build", "không có corpus")
        return

    # Bridge đã enqueue một graph build; worker sẽ chạy nó. Chờ, nếu không có thì tự tạo.
    # The axiom bridge already queued a build. Creating another one needs the
    # experiment-assertions flag, so only fall back to it when nothing was queued.
    graph_job_id = str(ctx.artifacts.get("corpus_build_job_id") or "")
    if not graph_job_id:
        try:
            created = await ctx.client.post(
                f"/projects/{ctx.project_id}/graph-builds",
                json={
                    "corpus_version_id": ctx.corpus_version_id,
                    "require_review": False,
                    "extraction_schema_version": "scientific_core",
                },
            )
        except FeatureDisabledError:
            ctx.recorder.skip("graph build", "RESEARCH_EXPERIMENT_ASSERTIONS_ENABLED đang tắt")
            return
        graph_job_id = str((created or {}).get("job_id") or (created or {}).get("job", {}).get("job_id") or "")
        ctx.recorder.check("Tự enqueue graph build", bool(graph_job_id), graph_job_id)
    else:
        ctx.recorder.check("Bridge đã enqueue graph build", True, graph_job_id)
    if not graph_job_id:
        ctx.recorder.skip("graph build", "không lấy được job id")
        return

    try:
        built = await poll_until(
            ctx.client,
            f"/projects/{ctx.project_id}/graph-builds/{graph_job_id}/status",
            terminal={"published", "completed", "failed", "error", "hitl_waiting"},
            tracker=ctx.tracker,
            label="wait:graph_build",
            timeout=ctx.poll_timeout,
        )
    except TimeoutError as exc:
        ctx.recorder.bug(
            "Graph build không kết thúc",
            severity="blocker",
            where="worker graph_build",
            evidence=str(exc),
            hint="Kiểm tra research worker có đang claim job graph_build không.",
        )
        return

    # hitl_waiting nghĩa là graph đã dựng xong, chỉ còn chờ người duyệt publish —
    # trạng thái snapshot (entities/edges) chỉ được ghi lúc publish, nên phải tự
    # duyệt ở đây để scenario chạm được tới dữ liệu graph thật (và tới /projects/{id}/graph).
    if str(built.get("status")) == "hitl_waiting":
        try:
            reviewed = await ctx.client.post(
                f"/projects/{ctx.project_id}/graph-builds/{graph_job_id}/review",
                json={"approve": True},
            )
            ctx.recorder.check(
                "Tự duyệt graph build (hitl_waiting → published)",
                bool(reviewed) and str(reviewed.get("status")) == "published",
                str(reviewed)[:200],
                severity="blocker",
            )
            built = {**built, "status": (reviewed or {}).get("status", built.get("status"))}
        except Exception as exc:  # noqa: BLE001 - record and continue like the rest of the suite
            ctx.recorder.bug(
                "Tự duyệt graph build thất bại",
                severity="blocker",
                where="POST /graph-builds/{id}/review",
                evidence=str(exc)[:300],
            )

    ctx.recorder.check(
        "Graph build hoàn tất",
        str(built.get("status")) in {"published", "completed"},
        f"status={built.get('status')} error={str(built.get('error_detail'))[:160]}",
        severity="blocker",
    )

    versions = await ctx.client.get(f"/projects/{ctx.project_id}/graph-versions")
    published = [item for item in (versions or {}).get("items", []) if item.get("status") == "published"]
    if not published:
        ctx.recorder.skip("graph inspection", "chưa có graph version published")
        return
    ctx.graph_version_id = str(published[-1].get("graph_version_id") or "")

    entities = await ctx.client.get(f"/projects/{ctx.project_id}/graph-versions/{ctx.graph_version_id}/entities")
    edges = await ctx.client.get(f"/projects/{ctx.project_id}/graph-versions/{ctx.graph_version_id}/edges")
    entity_items = (entities or {}).get("items", [])
    edge_items = (edges or {}).get("items", [])
    ctx.recorder.check("Graph có entity", len(entity_items) > 0, f"{len(entity_items)} entities", severity="blocker")
    ctx.recorder.check("Graph có edge", len(edge_items) > 0, f"{len(edge_items)} edges")
    if entity_items:
        ctx.entity_id = str(entity_items[0].get("entity_id") or "")
    if edge_items:
        ctx.edge_assertion_id = str(edge_items[0].get("edge_assertion_id") or "")

    # Bất biến: mọi edge phải có evidence trỏ về chunk có thật.
    if ctx.edge_assertion_id:
        evidence = await ctx.client.get(f"/projects/{ctx.project_id}/graph/edges/{ctx.edge_assertion_id}/evidence")
        rows = (evidence or {}).get("items", [])
        ctx.recorder.check("Edge có evidence gắn kèm", len(rows) > 0, f"{len(rows)} evidence rows", severity="blocker")
        for row in rows:
            quote = str(row.get("quote") or "")
            start, end = row.get("quote_char_start"), row.get("quote_char_end")
            if quote and isinstance(start, int) and isinstance(end, int) and end - start != len(quote):
                ctx.recorder.bug(
                    "Offset trích dẫn không khớp độ dài quote",
                    severity="major",
                    where="scientific_edge_evidence",
                    evidence=f"edge={ctx.edge_assertion_id} start={start} end={end} len={len(quote)}",
                    hint="Offset lệch làm highlight trên UI trỏ sai chỗ và phá exact-match validation.",
                )
                break

    groups = await ctx.client.get(f"/projects/{ctx.project_id}/graph-versions/{ctx.graph_version_id}/experiment-groups")
    ctx.recorder.check(
        "Đọc được experiment groups",
        groups is not None,
        f"{len((groups or {}).get('items', []))} groups",
        severity="minor",
    )

    if ctx.entity_id:
        neighbors = await ctx.client.get(
            f"/projects/{ctx.project_id}/graph-versions/{ctx.graph_version_id}/neighbors/{ctx.entity_id}"
        )
        ctx.recorder.check("Truy vấn neighbors", neighbors is not None, str(neighbors)[:140], severity="minor")

    answer = await ctx.client.post(
        f"/projects/{ctx.project_id}/graph-query",
        json={
            "question": f"What methods are evaluated for {ctx.topic}?",
            "graph_version_id": ctx.graph_version_id,
            "retrieval_scope": "project_only",
            "mode": "hybrid",
        },
    )
    ctx.recorder.check("GraphRAG query trả lời", bool(answer), str(answer)[:200])
    if answer and not (answer.get("citations") or answer.get("evidence") or answer.get("contexts")):
        ctx.recorder.bug(
            "graph-query trả lời nhưng không kèm citation",
            severity="major",
            where="POST /projects/{id}/graph-query",
            evidence=str(answer)[:400],
            hint="Cam kết cốt lõi của sản phẩm là mọi câu trả lời đều truy vết được.",
        )


# ══════════════════════════════════════════════════════════════════════════════
#  S05 — Gap workflow trên report đã duyệt
# ══════════════════════════════════════════════════════════════════════════════


async def s05_gaps(ctx: Ctx) -> None:
    if not ctx.job_id:
        ctx.recorder.skip("gaps", "chưa có job")
        return
    gaps = await ctx.client.get(f"/reviews/{ctx.job_id}/gaps")
    items = (gaps or {}).get("items", [])
    ctx.recorder.check("Liệt kê gap của review", items is not None, f"{len(items)} gaps", severity="minor")
    if not items:
        ctx.recorder.skip("gap review", "review không sinh gap nào")
        return
    ctx.gap_id = str(items[0].get("gap_id") or "")

    gap = await ctx.client.get(f"/gaps/{ctx.gap_id}")
    ctx.recorder.check("Đọc chi tiết gap", bool(gap), str(gap)[:160], severity="minor")

    statement = str((gap or {}).get("gap", {}).get("scoped_statement") or "")
    absolutes = [word for word in ("no research", "never", "chưa từng", "không ai") if word in statement.lower()]
    if absolutes:
        ctx.recorder.bug(
            "Gap statement dùng từ tuyệt đối",
            severity="major",
            where="gap.scoped_statement",
            evidence=f"{absolutes} trong: {statement[:200]}",
            hint="Gap chỉ scope trong corpus đã tìm; câu tuyệt đối là kết luận vượt bằng chứng.",
        )

    if not ctx.report_version_id:
        ctx.recorder.skip("countersearch", "chưa có report_version_id")
        return

    status = await ctx.client.status_of(
        "POST",
        f"/gaps/{ctx.gap_id}/countersearch",
        json={"report_version_id": ctx.report_version_id, "query": f"{ctx.topic} counter evidence", "limit": 5},
    )
    ctx.recorder.check(
        "Tạo countersearch action",
        status in {201, 409},
        f"status={status} (201 tạo mới / 409 version cũ)",
        severity="minor",
    )

    question = await ctx.client.get(f"/gaps/{ctx.gap_id}/research-question")
    ctx.recorder.check("Sinh research question từ gap", bool(question), str(question)[:180], severity="minor")

    matrix = await ctx.client.get(f"/reviews/{ctx.job_id}/comparison-matrix")
    ctx.recorder.check("Comparison matrix", matrix is not None, str(matrix)[:180], severity="minor")
    rows = (matrix or {}).get("rows") or (matrix or {}).get("items") or []
    hardcoded = [
        row
        for row in rows
        if isinstance(row, dict) and row.get("status") == "supported" and not row.get("evidence_quote")
    ]
    if hardcoded:
        ctx.recorder.bug(
            "Comparison matrix gắn 'supported' mà không có quote",
            severity="major",
            where="GET /reviews/{id}/comparison-matrix",
            evidence=f"{len(hardcoded)}/{len(rows)} dòng",
            hint="Trạng thái phải lấy từ validation_status thật, không mặc định supported.",
        )


# ══════════════════════════════════════════════════════════════════════════════
#  S06 — Curation có protocol (systematic review)
# ══════════════════════════════════════════════════════════════════════════════


async def s06_curation(ctx: Ctx) -> None:
    protocol = await ctx.client.post(
        f"/projects/{ctx.project_id}/protocols",
        json={
            "research_question": f"Which methods address {ctx.topic}?",
            "search_queries": [ctx.topic],
            "inclusion_criteria": [{"criterion_id": "IN1", "description": "Peer-reviewed empirical study"}],
            "exclusion_criteria": [{"criterion_id": "EX1", "description": "Not in English"}],
            "year_from": 2018,
            "languages": ["en"],
            "source_names": ["openalex"],
            "review_mode": "systematic_assisted",
        },
    )
    protocol_version_id = str(
        (protocol or {}).get("protocol", {}).get("protocol_version_id")
        or (protocol or {}).get("protocol_version_id")
        or ""
    )
    ctx.recorder.check("Tạo protocol", bool(protocol_version_id), protocol_version_id)
    if not protocol_version_id:
        return

    locked = await ctx.client.post(f"/projects/{ctx.project_id}/protocols/{protocol_version_id}/lock", json={})
    ctx.recorder.check("Khoá protocol trước khi chạy", bool(locked), str(locked)[:140])

    run = await ctx.client.post(
        f"/projects/{ctx.project_id}/curation-runs",
        json={
            "protocol_version_id": protocol_version_id,
            "max_results_per_query": 10,
        },
    )
    job_id = str((run or {}).get("job_id") or (run or {}).get("job", {}).get("job_id") or "")
    ctx.recorder.check("Tạo curation run", bool(job_id), job_id)
    if not job_id:
        return

    try:
        finished = await poll_until(
            ctx.client,
            f"/projects/{ctx.project_id}/curation-runs/{job_id}/status",
            terminal={"completed", "failed", "error", "hitl_waiting", "screening"},
            tracker=ctx.tracker,
            label="wait:curation_run",
            timeout=ctx.poll_timeout,
        )
    except TimeoutError as exc:
        ctx.recorder.bug(
            "Curation run không kết thúc", severity="major", where="worker corpus_curation", evidence=str(exc)
        )
        return
    ctx.recorder.check(
        "Curation run chạy xong",
        str(finished.get("status")) not in {"failed", "error"},
        f"status={finished.get('status')} {str(finished.get('error_detail'))[:140]}",
    )

    queue = await ctx.client.get(f"/projects/{ctx.project_id}/curation-runs/{job_id}/screening-queue")
    queued = (queue or {}).get("items", [])
    ctx.recorder.check("Hàng đợi screening có bài", len(queued) > 0, f"{len(queued)} bài", severity="minor")
    if not queued:
        return

    decision = await ctx.client.post(
        f"/projects/{ctx.project_id}/curation-runs/{job_id}/screening-decisions",
        json={
            "paper_id": str(queued[0].get("paper_id")),
            "stage": "title",
            "decision": "include",
            "reason_codes": ["IN1"],
        },
    )
    ctx.recorder.check("Ghi quyết định screening", bool(decision), str(decision)[:140])


# ══════════════════════════════════════════════════════════════════════════════
#  S07 — Discovery (đề xuất thí nghiệm còn thiếu)
# ══════════════════════════════════════════════════════════════════════════════


async def s07_discovery(ctx: Ctx) -> None:
    if not ctx.graph_version_id:
        ctx.recorder.skip("discovery", "chưa có graph version published")
        return
    run = await ctx.client.post(
        f"/projects/{ctx.project_id}/discovery-runs",
        json={
            "graph_version_id": ctx.graph_version_id,
            "discovery_scope": "project_only",
            "strategy": "MODEL_DATASET_TASK",
        },
    )
    run_id = str((run or {}).get("discovery_run_id") or (run or {}).get("run", {}).get("discovery_run_id") or "")
    ctx.recorder.check("Tạo discovery run", bool(run_id), run_id)
    if not run_id:
        return

    try:
        finished = await poll_until(
            ctx.client,
            f"/projects/{ctx.project_id}/discovery-runs/{run_id}/status",
            terminal={"completed", "failed", "error"},
            tracker=ctx.tracker,
            label="wait:discovery",
            timeout=ctx.poll_timeout,
        )
        ctx.recorder.check(
            "Discovery chạy xong", str(finished.get("status")) == "completed", f"status={finished.get('status')}"
        )
    except TimeoutError as exc:
        ctx.recorder.bug("Discovery run không kết thúc", severity="major", where="worker discovery", evidence=str(exc))
        return

    candidates = await ctx.client.get(f"/projects/{ctx.project_id}/candidates")
    items = (candidates or {}).get("items", [])
    ctx.recorder.check("Discovery sinh candidate", items is not None, f"{len(items)} candidates", severity="minor")
    if not items:
        return
    candidate_id = str(items[0].get("candidate_id") or "")

    detail = await ctx.client.get(f"/projects/{ctx.project_id}/candidates/{candidate_id}")
    ctx.recorder.check("Đọc chi tiết candidate", bool(detail), str(detail)[:140], severity="minor")

    validated = await ctx.client.post(f"/projects/{ctx.project_id}/candidates/{candidate_id}/validate", json={})
    ctx.recorder.check("Validate candidate", validated is not None, str(validated)[:140], severity="minor")

    reviewed = await ctx.client.status_of(
        "POST",
        f"/projects/{ctx.project_id}/candidates/{candidate_id}/review",
        json={"decision": "approve", "reason": "E2E approve"},
    )
    ctx.recorder.check("Duyệt candidate", reviewed in {200, 201, 409}, f"status={reviewed}", severity="minor")


# ══════════════════════════════════════════════════════════════════════════════
#  S08 — Shared knowledge / promotion
# ══════════════════════════════════════════════════════════════════════════════


async def s08_shared_knowledge(ctx: Ctx) -> None:
    if not (ctx.graph_version_id and ctx.edge_assertion_id):
        ctx.recorder.skip("promotion", "chưa có edge để đề xuất")
        return

    proposed = await ctx.client.status_of(
        "POST",
        f"/projects/{ctx.project_id}/graph-versions/{ctx.graph_version_id}"
        f"/edges/{ctx.edge_assertion_id}/propose-promotion",
        json={"review_notes": "E2E promotion"},
    )
    # The endpoint is declared 202 Accepted (async proposal); 409 covers a
    # duplicate proposal of the same edge.
    ctx.recorder.check("Đề xuất promote edge", proposed in {200, 201, 202, 409}, f"status={proposed}")

    proposals = await ctx.client.get(f"/projects/{ctx.project_id}/promotion-proposals")
    items = (proposals or {}).get("items", [])
    ctx.recorder.check("Liệt kê promotion proposals", items is not None, f"{len(items)}", severity="minor")
    if items:
        promotion_id = str(items[0].get("promotion_id") or "")
        approved = await ctx.client.status_of(
            "POST",
            f"/projects/{ctx.project_id}/promotion-proposals/{promotion_id}/review",
            json={"decision": "approve", "reason": "E2E"},
        )
        ctx.recorder.check("Duyệt promotion", approved in {200, 201, 403, 409}, f"status={approved}", severity="minor")

    shared = await ctx.client.get(f"/projects/{ctx.project_id}/shared-graph-versions")
    shared_items = (shared or {}).get("items", [])
    ctx.recorder.check(
        "Liệt kê shared graph versions", shared_items is not None, f"{len(shared_items)}", severity="minor"
    )
    if shared_items:
        ctx.shared_graph_version_id = str(shared_items[-1].get("shared_graph_version_id") or "")

    search = await ctx.client.get(f"/projects/{ctx.project_id}/shared-library/search", params={"query": ctx.topic})
    ctx.recorder.check("Tìm trong shared library", search is not None, str(search)[:140], severity="minor")

    latest = await ctx.client.get("/shared-knowledge/latest-version")
    ctx.recorder.check("Shared knowledge latest-version", latest is not None, str(latest)[:140], severity="minor")
    shared_gaps = await ctx.client.get("/shared-knowledge/gaps", params={"topic": ctx.topic})
    ctx.recorder.check("Shared knowledge gaps", shared_gaps is not None, str(shared_gaps)[:140], severity="minor")


# ══════════════════════════════════════════════════════════════════════════════
#  S09 — Mời reviewer + phân công
# ══════════════════════════════════════════════════════════════════════════════


async def s09_invitations(ctx: Ctx) -> None:
    if not ctx.job_id:
        ctx.recorder.skip("invitations", "chưa có job")
        return
    try:
        invitation = await ctx.client.post(
            f"/projects/{ctx.project_id}/reviews/{ctx.job_id}/invitations",
            json={"email": f"reviewer+{ctx.run_id}@example.com", "expires_in_days": 7},
        )
    except ApiError as exc:
        ctx.recorder.check(
            "Tạo lời mời reviewer",
            exc.status in {503},
            f"status={exc.status} (503 khi chưa cấu hình email là chấp nhận được)",
            severity="minor",
        )
        return
    token = str((invitation or {}).get("invitation_url") or "").rpartition("=")[2]
    ctx.recorder.check("Tạo lời mời reviewer", bool(invitation), str(invitation)[:140])

    listed = await ctx.client.get(f"/projects/{ctx.project_id}/reviews/{ctx.job_id}/invitations")
    ctx.recorder.check(
        "Liệt kê lời mời", listed is not None, f"{len((listed or {}).get('items', []))}", severity="minor"
    )

    if not token:
        return
    preview = await ctx.client.status_of("GET", f"/invitations/{token}")
    ctx.recorder.check("Xem trước lời mời bằng token", preview in {200, 404}, f"status={preview}", severity="minor")

    await ctx.login(f"reviewer:{ctx.reviewer_id}")
    accepted = await ctx.client.status_of("POST", "/invitations/accept", json={"token": token})
    ctx.recorder.check("Reviewer nhận lời mời", accepted in {200, 201, 409}, f"status={accepted}", severity="minor")
    assignments = await ctx.client.get("/review-assignments")
    ctx.recorder.check(
        "Reviewer thấy phân công",
        assignments is not None,
        f"{len((assignments or {}).get('items', []))}",
        severity="minor",
    )
    await ctx.login(f"researcher:{ctx.owner_id}")


# ══════════════════════════════════════════════════════════════════════════════
#  S10 — Memory + action proposal
# ══════════════════════════════════════════════════════════════════════════════


async def s10_memory_and_actions(ctx: Ctx) -> None:
    # "preference" is deliberately absent from the memory REGISTRY (user
    # preference memory is deferred to a later milestone); use a registered
    # project-scope type so the exercise follows the public contract.
    memory = await ctx.client.post(
        f"/projects/{ctx.project_id}/memories",
        json={
            "memory_type": "research_scope",
            "content": {"text": "Ưu tiên bài từ 2020 trở lại đây"},
        },
    )
    memory_id = str((memory or {}).get("memory", {}).get("memory_id") or (memory or {}).get("memory_id") or "")
    ctx.recorder.check("Tạo memory", bool(memory_id), memory_id, severity="minor")

    memories = await ctx.client.get(f"/projects/{ctx.project_id}/memories")
    ctx.recorder.check(
        "Liệt kê memories", memories is not None, f"{len((memories or {}).get('items', []))}", severity="minor"
    )

    if memory_id:
        confirmed = await ctx.client.status_of(
            "POST", f"/projects/{ctx.project_id}/memories/{memory_id}/confirm", json={}
        )
        ctx.recorder.check("Xác nhận memory", confirmed in {200, 201, 409}, f"status={confirmed}", severity="minor")

    if not ctx.report_version_id:
        ctx.recorder.skip("action proposal", "chưa có report version")
        return

    proposal = await ctx.client.status_of(
        "POST",
        f"/projects/{ctx.project_id}/action-proposals",
        json={
            "conversation_id": ctx.conversation_id or None,
            "base_report_version_id": ctx.report_version_id,
            "action_type": "countersearch",
            "parameters": {"query": ctx.topic, "limit": 5},
            "reason": "E2E kiểm tra luồng action proposal",
            "acceptance_criteria": ["Bounded search"],
            "estimated_impact": {
                "summary": "Tìm thêm bằng chứng đối chứng",
                "affected_paper_ids": [],
                "affected_claim_ids": [],
                "affected_gap_ids": [],
                "may_change_corpus": True,
                "requires_revalidation": True,
                "expected_new_papers_min": 0,
                "expected_new_papers_max": 5,
                "cost_class": "low",
            },
        },
    )
    ctx.recorder.check("Tạo action proposal", proposal in {200, 201, 409, 422}, f"status={proposal}", severity="minor")


# ══════════════════════════════════════════════════════════════════════════════
#  S11 — Admin + metrics
# ══════════════════════════════════════════════════════════════════════════════


async def s11_admin_and_metrics(ctx: Ctx) -> None:
    # Sign in as a normal researcher first: the point is the *authorization*
    # boundary, which a 401 from an anonymous call would not prove.
    await ctx.login(f"researcher:{ctx.owner_id or f'e2e_owner_{ctx.run_id}'}")
    forbidden = await ctx.client.status_of("GET", "/admin/models")
    ctx.recorder.check(
        "Non-admin bị chặn khỏi /admin", forbidden == 403, f"status={forbidden} (mong đợi 403)", severity="blocker"
    )

    admin_id = f"e2e_admin_{ctx.run_id}"
    await ctx.login(f"admin:{admin_id}")
    models = await ctx.client.get("/admin/models")
    ctx.recorder.check(
        "Admin đọc được danh sách model", models is not None, f"{len((models or {}).get('items', []))} models"
    )

    created = await ctx.client.post(
        "/admin/models",
        json={
            "name": f"e2e-model-{ctx.run_id}",
            "provider": "openai",
            "type": "llm",
            "is_active": False,
            "priority": 999,
        },
    )
    # Admin models expose the primary key as "id" while other resources use "<entity>_id".
    model = (created or {}).get("model", {})
    model_id = str(model.get("id") or model.get("model_id") or "")
    ctx.recorder.check("Admin tạo model config", bool(model_id), str(model)[:160], severity="minor")
    if model_id:
        deleted = await ctx.client.status_of("DELETE", f"/admin/models/{model_id}")
        ctx.recorder.check("Admin xoá model config", deleted == 204, f"status={deleted}", severity="minor")

    await ctx.login(f"researcher:{ctx.owner_id}")
    mvp = await ctx.client.get("/metrics/reviews")
    ctx.recorder.check("Metrics Reviews", mvp is not None, str(mvp)[:160], severity="minor")
    mvp2 = await ctx.client.get("/metrics/workspace")
    ctx.recorder.check("Metrics Workspace", mvp2 is not None, str(mvp2)[:200], severity="minor")

    if isinstance(mvp2, dict) and mvp2.get("invalid_citations", 0) > 0:
        ctx.recorder.bug(
            "Hệ thống ghi nhận citation không hợp lệ",
            severity="major",
            where="GET /metrics/mvp2 → invalid_citations",
            evidence=str(mvp2),
            hint="Mỗi citation hỏng là một câu trả lời không truy vết được tới nguồn.",
        )


SCENARIOS: list[tuple[str, Any]] = [
    ("S01 auth & project", s01_auth_and_project),
    ("S02 conversation & intent", s02_conversation),
    ("S03 literature review", s03_literature_review),
    ("S04 corpus & graphrag", s04_corpus_and_graph),
    ("S05 gaps", s05_gaps),
    ("S06 curation", s06_curation),
    ("S07 discovery", s07_discovery),
    ("S08 shared knowledge", s08_shared_knowledge),
    ("S09 invitations", s09_invitations),
    ("S10 memory & actions", s10_memory_and_actions),
    ("S11 admin & metrics", s11_admin_and_metrics),
]
