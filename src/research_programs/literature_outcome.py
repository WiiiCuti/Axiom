"""Conservative failure classification: absence requires successful search evidence."""

import re


def classify_failure(status: dict) -> str:
    if status.get("status") == "cancelled":
        return "permanent_failure"
    health = status.get("search_health") or []
    latest = max((h.get("attempt", 0) for h in health), default=0)
    health = [h for h in health if h.get("attempt", 0) == latest]
    error = str(status.get("error") or "").lower()
    warnings = [w for h in health for w in h.get("warnings", [])] if health else status.get("warnings", [])
    detail = error + " " + " ".join(str(w).lower() for w in warnings)
    if re.search(r"\b(401|403|404)\b", detail) or any(
        s in detail
        for s in (
            "invalid api key",
            "api_key_invalid",
            "unauthorized",
            "permission denied",
            "not configured",
            "chưa được cấu hình",
            "invalid model",
        )
    ):
        return "permanent_failure"
    if re.search(r"\b(429|500|502|503|504)\b", detail) or any(
        s in detail
        for s in (
            "timeout",
            "timed out",
            "resource_exhausted",
            "temporarily unavailable",
            "connection reset",
            "connection refused",
            "connection attempts failed",
            "safety classifier unavailable",
            "không thể xác minh mức độ liên quan",
            "không thể chấm điểm tương đồng ngữ nghĩa",
        )
    ):
        return "retryable_failure"
    if any(h.get("failed_sources") for h in health):
        return "retryable_failure"
    if (status.get("screening_diagnostics") or {}).get("reason") == "query_repair_unavailable":
        return "retryable_failure"
    known_absence = any(
        s in error
        for s in ("no papers found", "no relevant papers", "zero valid papers", "không có bài báo nào phù hợp")
    )
    if known_absence and health and all(h.get("successful_sources") and not h.get("failed_sources") for h in health):
        return "unproductive"
    # Unknown failures, missing artifacts, and old snapshots without source
    # health are not evidence that the question is scientifically unproductive.
    return "permanent_failure"


def classify_literature_category(
    status: dict | None = None,
    gaps: list[dict] | None = None,
    blocked: str | None = None,
) -> tuple[str, str]:
    """Classify literature review results into four distinct scientific/operational categories:
    1. 'productive': Unrefuted empirical research gap found.
    2. 'search_source_or_infrastructure': Rate limit (429), timeout, network, or service error.
    3. 'insufficient_evidence': Search succeeded but papers lacked abstracts or relevance.
    4. 'lack_of_novelty_or_refuted': Candidate gaps were refuted or lacked novelty.

    Returns:
        tuple[category, human_readable_reason]
    """
    gaps = gaps or []
    status = status or {}
    diagnostics = status.get("screening_diagnostics") or {}
    diag_reason = diagnostics.get("reason")
    error = str(status.get("error") or "").lower()
    health = status.get("search_health") or []

    # 1. Productive: At least one gap verified as unrefuted
    if any(g.get("verification_status") == "not_refuted_by_counter_search" for g in gaps):
        return (
            "productive",
            "Literature review successfully identified an unrefuted empirical research gap.",
        )

    # 2. Lack of novelty or refuted: Gaps existed but were refuted or unverified
    if blocked == "no_eligible_gap" or (
        gaps and not any(g.get("verification_status") == "not_refuted_by_counter_search" for g in gaps)
    ):
        if gaps:
            confirmed = any(g.get("verification_status") == "counter_evidence_confirmed_by_abstract" for g in gaps)
            if confirmed:
                return (
                    "lack_of_novelty_or_refuted",
                    "Literature review found candidate gaps, but counter-search found refuting evidence confirmed by a quoted abstract (lacks novelty or contradicted by prior literature).",
                )
            has_counter = any(g.get("verification_status") == "counter_evidence_candidate" for g in gaps)
            if has_counter:
                # Unadjudicated or non-decisive candidates are not refuting evidence; the
                # category is unchanged (a different angle is still advised), the text is exact.
                return (
                    "lack_of_novelty_or_refuted",
                    "Literature review found candidate gaps; counter-search retrieved candidate papers that were not confirmed as refuting evidence, so the gaps are neither verified nor refuted.",
                )
            return (
                "lack_of_novelty_or_refuted",
                "Literature review extracted candidate gaps, but none met unrefuted criteria under counter-search verification.",
            )
        return (
            "insufficient_evidence",
            "Literature review completed but yielded no eligible empirical research gaps.",
        )

    # 3. Source or infrastructure failure (Rate limits, timeouts, service downtime)
    if blocked in {"literature_search_incomplete", "literature_countersearch_incomplete"}:
        return (
            "search_source_or_infrastructure",
            f"Literature search or counter-search incomplete due to upstream source interruption ({blocked}).",
        )

    warnings = [w for h in health for w in h.get("warnings", [])] if health else status.get("warnings", [])
    detail = error + " " + " ".join(str(w).lower() for w in warnings)
    if (
        re.search(r"\b(401|403|404|429|500|502|503|504)\b", detail)
        or any(
            s in detail
            for s in (
                "timeout",
                "timed out",
                "resource_exhausted",
                "rate limit",
                "quota",
                "connection reset",
                "connection refused",
                "temporarily unavailable",
                "không thể xác minh mức độ liên quan",
                "không thể chấm điểm tương đồng ngữ nghĩa",
                "chưa được cấu hình",
                "permission denied",
            )
        )
        or any(h.get("failed_sources") for h in health)
    ):
        return (
            "search_source_or_infrastructure",
            f"Search source or infrastructure error (rate limit/quota/timeout): {error or 'upstream service failure'}",
        )

    if diag_reason in {"embedding_unavailable", "relevance_judge_unavailable", "query_repair_unavailable"}:
        return (
            "search_source_or_infrastructure",
            f"Screening infrastructure error: {diag_reason}",
        )

    # 4. Insufficient evidence / relevance
    if diag_reason in {
        "below_embedding_threshold",
        "insufficient_direct_coverage",
        "no_usable_abstracts",
        "no_lexical_candidates",
    }:
        return (
            "insufficient_evidence",
            f"Retrieved papers did not meet relevance or abstract quality thresholds: {diag_reason}",
        )

    if any(
        s in detail
        for s in ("no papers found", "no relevant papers", "zero valid papers", "không có bài báo nào phù hợp")
    ):
        return (
            "insufficient_evidence",
            "Academic search returned no papers matching query terms.",
        )

    # Default classification
    failure_type = classify_failure(status)
    if failure_type == "unproductive":
        return (
            "insufficient_evidence",
            "Search succeeded across all sources but yielded no relevant empirical literature.",
        )
    return (
        "search_source_or_infrastructure",
        f"Literature review failed to complete ({blocked or failure_type}).",
    )


EXPLORATORY_LABEL = "Nghiên cứu thăm dò — chưa có bài đối chiếu trực tiếp"
EXPLORATORY_DISCLAIMER = (
    "Exploratory study: no paper reports both sides of the comparison on the target dataset; "
    "conclusions are not benchmarked against prior direct evidence."
)
# Owner decision 2026-10-02: direct evidence exists but the coverage gate was unmet.
EXPLORATORY_LABEL_DIRECT_PRESENT = (
    "Nghiên cứu thăm dò — bằng chứng tài liệu chưa đủ ngưỡng (có bài đối chiếu trực tiếp nhưng thiếu bài nền tảng)"
)
EXPLORATORY_DISCLAIMER_DIRECT_PRESENT = (
    "Exploratory study: some papers report the comparison directly, but the literature did not meet "
    "the coverage threshold; conclusions are only partially benchmarked against prior direct evidence."
)


def exploratory_label_for(direct_count: int) -> tuple[str, str]:
    """Return (label, disclaimer) for an exploratory cycle given its direct-paper count."""
    if direct_count > 0:
        return EXPLORATORY_LABEL_DIRECT_PRESENT, EXPLORATORY_DISCLAIMER_DIRECT_PRESENT
    return EXPLORATORY_LABEL, EXPLORATORY_DISCLAIMER


def screening_evidence(diagnostics: dict | None) -> dict:
    """Summarise what the relevance judge actually assessed.

    ``assessed`` is true only when screening reached valid judge decisions
    (the direct/supporting counts are written after the decision-set check);
    search, embedding or judge outages leave it false.

    Chunked judging: if some chunks failed but at least one succeeded, the
    pass is still ``assessed`` (counts cover the judged subset only). Failed
    papers are never counted, so a met gate stays sound; an unmet gate may be
    an undercount, which ``judge_partial`` / ``judge_failed_count`` expose.
    """
    diagnostics = diagnostics or {}
    assessed = (
        bool(diagnostics.get("judge_decisions"))
        and "direct" in diagnostics
        and "supporting" in diagnostics
        and diagnostics.get("reason") != "invalid_judge_output"
    )
    direct_count = int(diagnostics.get("direct") or 0)
    supporting_count = int(diagnostics.get("supporting") or 0)
    required = diagnostics.get("required_supporting")
    # Mirrors literature_policy.check_direct_coverage; None when the gate's
    # supporting threshold was not recorded and 2 direct papers are absent.
    if not assessed:
        gate_met = None
    elif direct_count >= 2:
        gate_met = True
    elif isinstance(required, int):
        gate_met = direct_count >= 1 and supporting_count >= required
    else:
        gate_met = None
    return {
        "assessed": assessed,
        "direct_count": direct_count,
        "supporting_count": supporting_count,
        "direct_paper_ids": list(diagnostics.get("direct_paper_ids") or []),
        "supporting_paper_ids": list(diagnostics.get("supporting_paper_ids") or []),
        "coverage_gate_met": gate_met,
        "judge_partial": bool(diagnostics.get("judge_failed_ids")) and assessed,
        "judge_failed_count": len(diagnostics.get("judge_failed_ids") or []),
    }
