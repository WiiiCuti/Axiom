from __future__ import annotations

import logging
import re
import time
from typing import Any

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from src.agents.graph import uncompiled_graph
from src.agents.language import response_language
from src.config import get_settings
from src.services.langfuse_observability import langfuse_graph_config
from src.services.observability import bind_log_context, redact_secrets
from src.services.repositories.reviews import JobRepository
from src.services.repositories.workspace import WorkspaceRepository

logger = logging.getLogger(__name__)

_PAPER_MARKER = re.compile(r"\[\[([A-Za-z0-9_.:-]+)\]\]")


def _citation_token(
    paper_id: str, reference_numbers: dict[str, int], references_by_id: dict[str, dict[str, Any]]
) -> str:
    """Execute citation token."""
    number = reference_numbers.get(paper_id)
    url = references_by_id.get(paper_id, {}).get("url")
    if number and isinstance(url, str) and url.startswith("https://"):
        return f"[[cite:{number}:{url}]]"
    return f"[{number}]" if number else ""


def _render_numbered_citations(
    text: str, reference_numbers: dict[str, int], references_by_id: dict[str, dict[str, Any]]
) -> str:
    return _PAPER_MARKER.sub(
        lambda match: _citation_token(match.group(1), reference_numbers, references_by_id) or match.group(0),
        text,
    )


def _progress_payload(values: dict[str, Any]) -> dict[str, Any]:
    """Execute progress payload."""

    progress: dict[str, Any] = {}
    if "claims" in values:
        progress["valid_claims"] = len(
            [claim for claim in values.get("claims", []) if claim.get("validation_status") == "valid"]
        )
    for key in (
        "search_attempt",
        "grounding_revision_attempt",
        "review_revision_attempt",
        "search_query",
        "query_history",
        "sub_queries",
        "selected_paper_ids",
        "hitl_stage",
        "_ledger",
        "embedding_backend",
        "embedding_collection",
        "quick_overview",
        "search_health",
        "screening_diagnostics",
        "screening_repair_count",
        # Premise-search evidence must survive a failed or blocked review.
        "premise_evidence",
    ):
        if key in values:
            progress[key] = values[key]

    if "_ledger" in progress:
        progress["ledger"] = progress.pop("_ledger")
    if "papers" in values:
        progress["papers"] = [
            {
                "paper_id": paper.get("paper_id", ""),
                "title": paper.get("title", "Untitled paper"),
                "authors": paper.get("authors", []),
                "year": paper.get("year"),
                "url": paper.get("url", ""),
                "cited_by_count": paper.get("cited_by_count", 0),
                "relevance_score": paper.get("relevance_score"),
                "source": paper.get("source", "unknown"),
            }
            for paper in (values.get("papers") or [])[:12]
            if isinstance(paper, dict)
        ]

    if "potential_gaps" in values:
        gaps = [gap for gap in (values.get("potential_gaps") or []) if isinstance(gap, dict)]
        progress["gap_summary"] = {
            "total": len(gaps),
            "not_refuted": sum(1 for gap in gaps if gap.get("verification_status") == "not_refuted_by_counter_search"),
            "counter_evidence_candidates": sum(
                1 for gap in gaps if gap.get("verification_status") == "counter_evidence_candidate"
            ),
            "counter_evidence_confirmed_by_abstract": sum(
                1 for gap in gaps if gap.get("verification_status") == "counter_evidence_confirmed_by_abstract"
            ),
            "internal_consistency_conflicts": sum(
                1 for gap in gaps if gap.get("verification_status") == "internal_consistency_conflict"
            ),
            "contested": sum(1 for gap in gaps if gap.get("verification_status") == "contested"),
            "failed": sum(1 for gap in gaps if gap.get("verification_status") == "counter_search_failed"),
            "incomplete": sum(1 for gap in gaps if gap.get("verification_status") == "counter_search_incomplete"),
            "under_sampled": sum(1 for gap in gaps if gap.get("verification_status") == "under_sampled"),
            "with_card": sum(1 for gap in gaps if gap.get("gap_card")),
            "with_critique": sum(1 for gap in gaps if gap.get("card_critique")),
        }
    if "contradictions" in values:
        progress["contradictions_count"] = len(values.get("contradictions") or [])

    validation_warnings = values.get("validation_warnings")
    source_warnings = values.get("source_warnings")
    if validation_warnings is not None or source_warnings is not None:
        progress["warnings"] = [*(source_warnings or []), *(validation_warnings or [])]
    decisions = values.get("decisions")
    if decisions:
        progress["last_decision"] = {
            "action": decisions[-1]["action"],
            "reason": decisions[-1]["reason"],
        }
    return progress


def _log_node_update(
    job_id: str,
    node_name: str,
    values: dict[str, Any],
    *,
    delta_ms: float,
    elapsed_ms: float,
    operation: str,
) -> None:
    """One structured line per completed graph node update.

    ``astream(stream_mode="updates")`` yields after a node finishes, so the
    event is a completion; ``delta_ms`` approximates the node's own duration
    (time since the previous update) and is exact whenever nodes run back to
    back.
    """

    claims = values.get("claims") or []
    papers = values.get("papers") or []
    logger.info(
        "node_complete job_id=%s operation=%s node=%s status=%s papers=%s valid_claims=%s "
        "keys=%s delta_ms=%.0f elapsed_ms=%.0f",
        job_id,
        operation,
        node_name,
        values.get("status") or values.get("current_node") or "unknown",
        len(papers),
        sum(1 for claim in claims if isinstance(claim, dict) and claim.get("validation_status") == "valid"),
        ",".join(sorted(values.keys())),
        delta_ms,
        elapsed_ms,
    )


def _job_usage_summary(database_url: str, job_id: str) -> dict[str, Any]:
    """Aggregate this job's ``ai_interaction_logs`` rows (fail-soft)."""

    summary: dict[str, Any] = {
        "llm_calls": 0,
        "llm_errors": 0,
        "tokens_prompt": 0,
        "tokens_completion": 0,
        "models": {},
    }
    try:
        from sqlalchemy import func, select

        from src.db.models import AIInteractionLog
        from src.db.session import session_scope

        with session_scope(database_url) as session:
            rows = session.execute(
                select(
                    AIInteractionLog.provider,
                    AIInteractionLog.model,
                    AIInteractionLog.status,
                    func.count(),
                    func.coalesce(func.sum(AIInteractionLog.tokens_prompt), 0),
                    func.coalesce(func.sum(AIInteractionLog.tokens_completion), 0),
                )
                .where(AIInteractionLog.job_id == job_id)
                .group_by(AIInteractionLog.provider, AIInteractionLog.model, AIInteractionLog.status)
            ).all()
        for provider, model, status, calls, tokens_prompt, tokens_completion in rows:
            summary["llm_calls"] += calls
            if status != "success":
                summary["llm_errors"] += calls
            summary["tokens_prompt"] += int(tokens_prompt or 0)
            summary["tokens_completion"] += int(tokens_completion or 0)
            key = f"{provider}/{model}"
            entry = summary["models"].setdefault(key, {"calls": 0, "errors": 0})
            entry["calls"] += calls
            if status != "success":
                entry["errors"] += calls
    except Exception as exc:  # noqa: BLE001 - observability must never fail a job
        logger.warning("job_usage_summary_unavailable job_id=%s error=%s", job_id, exc)
    return summary


def _emit_job_summary(
    *,
    job_id: str,
    database_url: str,
    final_status: str,
    started_at: float,
    node_count: int,
    last_node: str | None,
    state: dict[str, Any] | None = None,
    reason: str | None = None,
) -> None:
    """Emit one summary event at every job terminal point.

    Gives post-mortem triage a single line: total runtime, LLM usage and errors
    per provider/model, corpus/claim counts, and the last node reached.
    """

    state = state or {}
    claims = state.get("claims") or []
    usage = _job_usage_summary(database_url, job_id)
    warnings = [*(state.get("source_warnings") or []), *(state.get("validation_warnings") or [])]
    logger.log(
        logging.ERROR if final_status == "error" else logging.INFO,
        "job_summary job_id=%s final_status=%s reason=%s runtime_ms=%.0f node_count=%s last_node=%s "
        "llm_calls=%s llm_errors=%s tokens_prompt=%s tokens_completion=%s models=%s "
        "papers=%s valid_claims=%s warnings=%s",
        job_id,
        final_status,
        reason,
        (time.monotonic() - started_at) * 1000,
        node_count,
        last_node,
        usage["llm_calls"],
        usage["llm_errors"],
        usage["tokens_prompt"],
        usage["tokens_completion"],
        usage["models"],
        len(state.get("papers") or []),
        sum(1 for claim in claims if isinstance(claim, dict) and claim.get("validation_status") == "valid"),
        len(warnings),
    )


def _result_from_state(state: dict[str, Any], paused_nodes: list[str] | None = None) -> dict[str, Any]:
    """Execute result from state."""

    paused_nodes = paused_nodes or []
    hitl_stage = state.get("hitl_stage")
    if "human_review" in paused_nodes:
        hitl_stage = "review"
    return {
        "execution_mode": state.get("execution_mode", "review"),
        "response_language": state.get("response_language"),
        "session_id": state.get("session_id") or state.get("job_id", ""),
        "conversation_id": state.get("conversation_id"),
        "project_id": state.get("project_id"),
        "corpus_version_id": state.get("corpus_version_id"),
        "corpus_build_job_id": state.get("corpus_build_job_id"),
        "original_topic": state.get("original_topic", ""),
        "intent": state.get("intent", "axiom"),
        "intent_reason": state.get("intent_reason", ""),
        "assistant_response": state.get("assistant_response", ""),
        "search_query": state.get("search_query", ""),
        "query_history": state.get("query_history", []),
        "sub_queries": state.get("sub_queries", []),
        "sub_query_purposes": state.get("sub_query_purposes", {}),
        "question_focus": state.get("question_focus", {}),
        "retrieval_plan": state.get("retrieval_plan", {}),
        "premise_evidence": state.get("premise_evidence"),
        "selected_paper_ids": state.get("selected_paper_ids", []),
        "embedding_backend": state.get("embedding_backend"),
        "embedding_collection": state.get("embedding_collection"),
        "hitl_stage": hitl_stage,
        "papers": state.get("papers", []),
        "claims": state.get("claims", []),
        "evidence_rows": state.get("evidence_rows", []),
        "themes": state.get("themes", []),
        "contradictions": state.get("contradictions", []),
        # G3.2: gaps marked under_sampled (corpus searched from too few
        # distinct queries) never enter the persisted report dossier.
        "potential_gaps": [
            gap for gap in state.get("potential_gaps", []) if gap.get("verification_status") != "under_sampled"
        ],
        # Campaign-5 debt: the verification gate's completion flag belongs in
        # the durable report, not only in the LangGraph checkpoint.
        "gap_verification_completed": state.get("gap_verification_completed"),
        # Workflow completion and scientific quality are separate outcomes.
        "quality_status": (
            "passed"
            if (state.get("critic_verdict") or {}).get("passed") is True
            else "needs_remedy"
            if state.get("critic_verdict")
            else "not_evaluated"
        ),
        "critic_verdict": state.get("critic_verdict"),
        "budget_status": state.get("budget_status"),
        "stop_reason": state.get("stop_reason"),
        "active_research_question": state.get("active_research_question"),
        "research_progress": state.get("research_progress", []),
        "angle_shift_history": state.get("angle_shift_history", []),
        "references": state.get("references", []),
        "scope_disclaimer": state.get("scope_disclaimer", ""),
        "literature_review": state.get("literature_review"),
        "decision_trace": state.get("decisions", []),
        "source_warnings": state.get("source_warnings", []),
        "search_health": state.get("search_health", []),
        "screening_diagnostics": state.get("screening_diagnostics", {}),
        "ledger": state.get("_ledger", []),
        "validation_warnings": state.get("validation_warnings", []),
        "papers_count": len(state.get("papers", [])),
        "search_attempt": state.get("search_attempt", 0),
        "grounding_revision_attempt": state.get("grounding_revision_attempt", 0),
        "review_revision_attempt": state.get("review_revision_attempt", 0),
        "revision_log": state.get("revision_log", []),
    }


def _render_report_message(result: dict[str, Any]) -> str:
    """Execute render report message."""
    valid_claims = [claim for claim in result.get("claims", []) if claim.get("validation_status") == "valid"]
    themes = result.get("themes") or []
    references = result.get("references") or []
    references_by_id = {reference.get("paper_id"): reference for reference in references}
    reference_numbers = {reference.get("paper_id"): index for index, reference in enumerate(references, start=1)}
    topic = result.get("original_topic") or result.get("topic", "")
    vietnamese = (
        result.get("response_language") == "Vietnamese"
        if result.get("response_language")
        else response_language(topic) == "Vietnamese"
    )
    review = result.get("literature_review") or {}
    lines: list[str] = []
    article_in_english = isinstance(review, dict) and bool(review.get("introduction") and review.get("sections"))
    article_labels = (
        {
            "introduction": "Giới thiệu",
            "conclusion": "Kết luận",
            "limitations": "Phạm vi và hạn chế",
            "references": "Tài liệu tham khảo",
        }
        if vietnamese
        else {
            "introduction": "Introduction",
            "conclusion": "Conclusion",
            "limitations": "Limitations",
            "references": "References",
        }
    )

    def article_text(value: Any) -> str:
        return _render_numbered_citations(str(value or "").strip(), reference_numbers, references_by_id)

    if article_in_english:
        lines.extend([f"## {article_labels['introduction']}", article_text(review["introduction"]), ""])
        for section in review["sections"]:
            title = str(section.get("title") or ("Chủ đề" if vietnamese else "Theme"))
            paragraphs = [
                article_text(paragraph) for paragraph in section.get("paragraphs", []) if str(paragraph).strip()
            ]
            if paragraphs:
                lines.extend([f"## {title}", *paragraphs, ""])
        if review.get("conclusion"):
            lines.extend([f"## {article_labels['conclusion']}", article_text(review["conclusion"]), ""])
        if review.get("limitations"):
            lines.extend([f"## {article_labels['limitations']}", article_text(review["limitations"]), ""])
    else:
        claims_by_id = {claim.get("claim_id"): claim for claim in valid_claims}
        for theme in themes:
            claim = claims_by_id.get(theme.get("summary_claim_id"), {})
            paper_ids = claim.get("supporting_paper_ids", [])
            citations = " ".join(
                _citation_token(paper_id, reference_numbers, references_by_id)
                for paper_id in paper_ids
                if _citation_token(paper_id, reference_numbers, references_by_id)
            )
            if claim.get("text"):
                lines.extend(
                    [
                        f"## {theme.get('title', 'Chủ đề')}",
                        f"{claim['text']}{(' ' + citations) if citations else ''}",
                        "",
                    ]
                )
        if not lines:
            lines.extend(
                [
                    "## Tổng hợp" if vietnamese else "## Synthesis",
                    *(claim.get("text", "") for claim in valid_claims[:5]),
                    "",
                ]
            )

    if references:
        lines.append(
            f"## {article_labels['references']}"
            if article_in_english
            else ("## Tài liệu tham khảo" if vietnamese else "## References")
        )
        for reference in references:
            paper_id = reference.get("paper_id", "")
            authors = ", ".join(reference.get("authors", [])[:3]) or "Unknown author"
            year = reference.get("year") or "n.d."
            marker = _citation_token(paper_id, reference_numbers, references_by_id)
            lines.append(f"- {marker} {authors} ({year}). {reference.get('title', 'Untitled paper')}")
        lines.append("")
    return "\n".join(lines)


#: Provider failures that a fresh run usually survives. Semantic failures
#: ("no relevant papers", out-of-scope…) must stay terminal — retrying those
#: is waste, not resilience. The two Vietnamese guards below are
#: infrastructure failures wearing a guard-message costume: they fire when
#: the relevance judge or the embedding screener could not RUN (provider or
#: Qdrant unavailable), which is distinct from the terminal "no relevant
#: papers found" verdict those same nodes emit when the tools did run.
_TRANSIENT_ERROR_PATTERNS = (
    "INVALID_LLM_OUTPUT",
    "RESOURCE_EXHAUSTED",
    "could not be validated by any configured",
    "Timeout",
    "timed out",
    "APITimeoutError",
    "ReadTimeout",
    "Connection reset",
    "temporarily unavailable",
    "Không thể xác minh mức độ liên quan",
    "Không thể chấm điểm tương đồng ngữ nghĩa",
    # The guardrail fails closed when its LLM classifier is unreachable —
    # a provider outage, not a semantic verdict. Bounded requeue (max 2)
    # gives the job the same recovery path an identical outage would get
    # at any later node; genuinely unsafe content still never proceeds
    # because the guardrail verdict itself is unchanged.
    "safety classifier unavailable",
)


def _is_transient_provider_error(message: str) -> bool:
    lowered = str(message).lower()
    return any(pattern.lower() in lowered for pattern in _TRANSIENT_ERROR_PATTERNS)


def _persist_report_message(result: dict[str, Any], job_id: str) -> None:
    """Execute persist report message."""
    link = WorkspaceRepository().project_for_job(job_id)
    conversation_id = result.get("conversation_id") or (link.get("conversation_id") if link else None)
    if not conversation_id:
        return
    if result.get("intent") == "out_of_scope":
        WorkspaceRepository().create_assistant_message(
            conversation_id,
            result.get("assistant_response") or "I can only help with academic literature reviews.",
            message_type="assistant",
            client_message_id=f"intent_guardrail:{job_id}",
        )
        return
    WorkspaceRepository().create_assistant_message(
        conversation_id,
        _render_report_message(result),
        message_type="research_report",
        client_message_id=f"research_report:{job_id}",
    )


def _graph_config(job_id: str, operation: str) -> dict[str, Any]:
    """Execute graph config."""
    config: dict[str, Any] = {
        "configurable": {"thread_id": job_id},
        # Allow the configured remedy budget to traverse the full graph. The
        # budget guard still enforces time, spend and remedy-round ceilings.
        "recursion_limit": 32 * (get_settings().budget_max_remedy_rounds + 1),
    }
    if observability_config := langfuse_graph_config(job_id=job_id, operation=operation):
        config.update(observability_config)
    return config


class AxiomJobService:
    def __init__(self, repository: JobRepository | None = None) -> None:
        self.repository = repository or JobRepository()

    def _assert_fence(self, job_id: str, worker_id: str | None, execution_fence: int | None) -> None:
        if worker_id is not None and execution_fence is not None:
            self.repository.assert_execution_fence(job_id, worker_id, execution_fence)

    async def run(
        self,
        job_id: str,
        initial_state: dict[str, Any],
        *,
        worker_id: str | None = None,
        execution_fence: int | None = None,
    ) -> None:
        started_at = time.monotonic()
        logger.info("job_started job_id=%s", job_id)
        with bind_log_context(job_id=job_id):
            await self._run_graph(
                job_id, initial_state, started_at, worker_id=worker_id, execution_fence=execution_fence
            )

    async def _run_graph(
        self,
        job_id: str,
        initial_state: dict[str, Any],
        started_at: float,
        *,
        worker_id: str | None = None,
        execution_fence: int | None = None,
    ) -> None:
        node_count = 0
        last_node: str | None = None
        last_update_at = started_at
        async with AsyncPostgresSaver.from_conn_string(self.repository.database_url) as checkpointer:
            await checkpointer.setup()
            agent = uncompiled_graph.compile(checkpointer=checkpointer)
            config = _graph_config(job_id, "run")
            try:
                async for update in agent.astream(initial_state, config=config, stream_mode="updates"):
                    for node_name, values in update.items():
                        if not isinstance(values, dict):
                            continue
                        self._assert_fence(job_id, worker_id, execution_fence)
                        now = time.monotonic()
                        papers_found = len(values.get("papers", []) or [])
                        _log_node_update(
                            job_id,
                            node_name,
                            values,
                            delta_ms=(now - last_update_at) * 1000,
                            elapsed_ms=(now - started_at) * 1000,
                            operation="run",
                        )
                        last_update_at = now
                        node_count += 1
                        last_node = node_name
                        self.repository.update_progress(
                            job_id,
                            node_name,
                            papers_found,
                            _progress_payload(values),
                        )

                snapshot = await agent.aget_state(config)
                state = snapshot.values if snapshot else {}
                self._assert_fence(job_id, worker_id, execution_fence)

                if state.get("error"):
                    logger.error(
                        "job_failed job_id=%s node=%s error_type=graph_error error=%s",
                        job_id,
                        last_node,
                        redact_secrets(str(state["error"])),
                    )
                    outcome = self.repository.mark_error_or_requeue(
                        job_id, str(state["error"]), transient=_is_transient_provider_error(str(state["error"]))
                    )
                    _emit_job_summary(
                        job_id=job_id,
                        database_url=self.repository.database_url,
                        final_status="requeued" if outcome == "requeued" else "error",
                        started_at=started_at,
                        node_count=node_count,
                        last_node=last_node,
                        state=state,
                        reason=str(state["error"])[:200],
                    )
                    if outcome == "requeued":
                        logger.warning(
                            "state_transition job_id=%s from=running to=requeued reason=transient_provider_error",
                            job_id,
                        )
                    return
                result = _result_from_state(state, list(snapshot.next) if snapshot else [])
                if snapshot and snapshot.next:
                    logger.info(
                        "state_transition job_id=%s from=running to=hitl_paused reason=awaiting_review nodes=%s",
                        job_id,
                        list(snapshot.next),
                    )
                    self.repository.complete_job(job_id, result)
                    _emit_job_summary(
                        job_id=job_id,
                        database_url=self.repository.database_url,
                        final_status="hitl_paused",
                        started_at=started_at,
                        node_count=node_count,
                        last_node=last_node,
                        state=state,
                        reason=f"paused at {list(snapshot.next)}",
                    )
                else:
                    final_status = state.get("status", "approved")
                    logger.info(
                        "state_transition job_id=%s from=running to=%s reason=graph_completed",
                        job_id,
                        final_status,
                    )
                    self.repository.complete_job(job_id, _result_from_state(state))
                    self.repository.finalize_job(job_id, state)
                    _persist_report_message(_result_from_state(state), job_id)
                    _emit_job_summary(
                        job_id=job_id,
                        database_url=self.repository.database_url,
                        final_status=str(final_status),
                        started_at=started_at,
                        node_count=node_count,
                        last_node=last_node,
                        state=state,
                    )
            except Exception as exc:
                if str(exc).startswith("WORKER_FENCE_LOST"):
                    logger.warning("job %s run stopped because its worker fence was lost", job_id)
                    return
                logger.exception("job_failed job_id=%s node=%s error_type=%s", job_id, last_node, type(exc).__name__)
                try:
                    self._assert_fence(job_id, worker_id, execution_fence)
                except RuntimeError:
                    logger.warning("job %s failure ignored because its worker fence was lost", job_id)
                    return
                message = f"{type(exc).__name__}: {exc}"
                outcome = self.repository.mark_error_or_requeue(
                    job_id, message, transient=_is_transient_provider_error(message)
                )
                _emit_job_summary(
                    job_id=job_id,
                    database_url=self.repository.database_url,
                    final_status="requeued" if outcome == "requeued" else "error",
                    started_at=started_at,
                    node_count=node_count,
                    last_node=last_node,
                    reason=redact_secrets(message),
                )
                if outcome == "requeued":
                    logger.warning(
                        "state_transition job_id=%s from=running to=requeued reason=transient_provider_error",
                        job_id,
                    )

    async def resume(
        self, job_id: str, payload: dict, *, worker_id: str | None = None, execution_fence: int | None = None
    ) -> None:
        from langgraph.types import Command

        started_at = time.monotonic()
        logger.info("job_resumed job_id=%s", job_id)
        node_count = 0
        last_node: str | None = None
        last_update_at = started_at
        with bind_log_context(job_id=job_id):
            async with AsyncPostgresSaver.from_conn_string(self.repository.database_url) as checkpointer:
                agent = uncompiled_graph.compile(checkpointer=checkpointer)
                config = _graph_config(job_id, "resume")

                try:
                    async for update in agent.astream(Command(resume=payload), config=config, stream_mode="updates"):
                        for node_name, values in update.items():
                            if not isinstance(values, dict):
                                continue
                            self._assert_fence(job_id, worker_id, execution_fence)
                            now = time.monotonic()
                            papers_found = len(values.get("papers", []) or [])
                            _log_node_update(
                                job_id,
                                node_name,
                                values,
                                delta_ms=(now - last_update_at) * 1000,
                                elapsed_ms=(now - started_at) * 1000,
                                operation="resume",
                            )
                            last_update_at = now
                            node_count += 1
                            last_node = node_name
                            self.repository.update_progress(
                                job_id,
                                node_name,
                                papers_found,
                                _progress_payload(values),
                            )

                    snapshot = await agent.aget_state(config)
                    state = snapshot.values if snapshot else {}
                    self._assert_fence(job_id, worker_id, execution_fence)

                    if state.get("error"):
                        logger.error(
                            "job_failed job_id=%s node=%s error_type=graph_error error=%s",
                            job_id,
                            last_node,
                            redact_secrets(str(state["error"])),
                        )
                        self.repository.fail_job(job_id, str(state["error"]))
                        _emit_job_summary(
                            job_id=job_id,
                            database_url=self.repository.database_url,
                            final_status="error",
                            started_at=started_at,
                            node_count=node_count,
                            last_node=last_node,
                            state=state,
                            reason=str(state["error"])[:200],
                        )
                        return

                    if snapshot and snapshot.next:
                        logger.info(
                            "state_transition job_id=%s from=resuming to=hitl_paused reason=awaiting_review nodes=%s",
                            job_id,
                            list(snapshot.next),
                        )
                        # The paused nodes are what tells _result_from_state that the
                        # reviewer gate is the active stage: no node ever writes
                        # hitl_stage="review" into the state itself. Dropping them here
                        # left every reviewer pause reported as hitl_stage=None, and the
                        # reviewer gate is only ever reached through resume().
                        result = _result_from_state(state, list(snapshot.next))
                        self.repository.complete_job(job_id, result)
                        _emit_job_summary(
                            job_id=job_id,
                            database_url=self.repository.database_url,
                            final_status="hitl_paused",
                            started_at=started_at,
                            node_count=node_count,
                            last_node=last_node,
                            state=state,
                            reason=f"paused at {list(snapshot.next)}",
                        )
                    else:
                        final_status = state.get("status", "approved")
                        logger.info(
                            "state_transition job_id=%s from=resuming to=%s reason=graph_completed",
                            job_id,
                            final_status,
                        )
                        self.repository.finalize_job(job_id, state)
                        _persist_report_message(_result_from_state(state), job_id)
                        _emit_job_summary(
                            job_id=job_id,
                            database_url=self.repository.database_url,
                            final_status=str(final_status),
                            started_at=started_at,
                            node_count=node_count,
                            last_node=last_node,
                            state=state,
                        )

                except Exception as exc:
                    if str(exc).startswith("WORKER_FENCE_LOST"):
                        logger.warning("job %s resume stopped because its worker fence was lost", job_id)
                        return
                    logger.exception(
                        "job_failed job_id=%s node=%s error_type=%s", job_id, last_node, type(exc).__name__
                    )
                    try:
                        self._assert_fence(job_id, worker_id, execution_fence)
                    except RuntimeError:
                        logger.warning("job %s resume failure ignored because its worker fence was lost", job_id)
                        return
                    message = f"{type(exc).__name__}: {exc}"
                    outcome = self.repository.mark_error_or_requeue(
                        job_id, message, transient=_is_transient_provider_error(message)
                    )
                    _emit_job_summary(
                        job_id=job_id,
                        database_url=self.repository.database_url,
                        final_status="requeued" if outcome == "requeued" else "error",
                        started_at=started_at,
                        node_count=node_count,
                        last_node=last_node,
                        reason=redact_secrets(message),
                    )
                    if outcome == "requeued":
                        logger.warning(
                            "state_transition job_id=%s from=resuming to=requeued reason=transient_provider_error",
                            job_id,
                        )
