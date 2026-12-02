"""Counter-search verification for research gaps (improvement plan G2.1).

A gap raised from corpus coverage ("0/10 papers mention X") is only a
hypothesis. Before anything may act on it, the gap must survive an attempt to
disprove it: run its own counter-queries against the live sources and look for
work that already covers the aspect. The campaign-4 audit showed the cost of
skipping this — the best "gap" of the whole campaign (ViT on 3D volumetric
imaging) was a corpus blind spot that its own expansion child refuted with 10
papers in minutes.

Verdicts:
- ``counter_evidence_candidate`` — lexical retrieval found a paper worth
  adjudicating. It is not proof that the paper closes the gap.
- ``counter_evidence_confirmed_by_abstract`` — Phase B found a direct
  relation with a quote verified against that retained abstract. It is still
  paper-level evidence, not a universal absence/refutation claim.
- ``not_refuted_by_counter_search`` — enough provider-complete metadata
  searches found no candidate; this is a protocol-bound absence result, not
  proof that a universal gap exists.
- ``counter_search_incomplete`` / ``counter_search_failed`` — provider health
  was insufficient for an absence conclusion.
- ``internal_consistency_conflict`` — a corpus paper marked as not mentioning
  an aspect was retrieved as a candidate, so extraction/coverage must be
  reviewed before interpreting the gap.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from time import monotonic
from typing import Any

from src.services.academic_search import AcademicSearchService, rank_papers
from src.services.observability import identifier_fingerprint, log_trace

logger = logging.getLogger(__name__)

#: A protocol-bound absence result needs this many provider-complete attempts.
MIN_CLEAN_ATTEMPTS = 2

#: Lexical relevance floor (rank_papers scale: title 0.4 + abstract 0.35 +
#: small bonuses). Matches observed on true positives run ~0.5+; generic
#: drift sits well below this.
RELEVANCE_MIN_SCORE = 0.35

#: Below the refute floor but still topical — near misses feed the freshness
#: signal (G2.2) and the nearest-neighbour context for positioning (G2.3).
NEAR_MISS_MIN_SCORE = 0.2

#: Search breadth per counter-query. The point is disproving the gap, not
#: building a corpus — a handful of ranked hits is enough evidence.
RESULTS_PER_QUERY = 20

MAX_RELEVANT_PAPERS = 5
MAX_NEAREST_PAPERS = 5
MAX_RECENT_PAPERS = 5

#: G2.2 freshness window: topical work published inside the last six months
#: means the area is actively being worked on right now.
FRESHNESS_WINDOW_DAYS = 183

_STOPWORDISH = {
    "evaluation",
    "study",
    "analysis",
    "research",
    "towards",
    "toward",
    "using",
    "based",
    "novel",
    "comprehensive",
    "systematic",
}


def _subject_terms(text: str) -> list[str]:
    """Subject-bearing tokens of an aspect/query, generic academic words out."""
    tokens = [token for token in str(text).replace('"', " ").split() if len(token) > 2]
    return [token for token in tokens if token.lower().strip(",.;:") not in _STOPWORDISH] or tokens


def counter_query_variants(gap: dict[str, Any], topic: str) -> list[str]:
    """>=3 distinct counter-queries for one gap, deterministic, no LLM.

    Variant 1 is the LLM-authored counter query (when present). Variant 2
    re-combines the aspect with the topic's subject terms so the search stays
    anchored to the review's domain. Variant 3 uses the aspect's own subject
    terms only — the corpus query may have biased the corpus (campaign 4:
    "…classification" hid everything 3D), so one variant must not carry that
    bias.
    """
    aspect = str(gap.get("aspect") or "").strip()
    variants: list[str] = []
    authored = str(gap.get("counter_search_query") or "").strip()
    if authored:
        variants.append(authored)
    if aspect:
        topic_terms = " ".join(_subject_terms(topic)[:3])
        variants.append(f"{aspect} {topic_terms}".strip())
        variants.append(" ".join(_subject_terms(aspect)[:8]))
    # Preserve order, drop empties and duplicates.
    seen: set[str] = set()
    unique = [v for v in variants if v and not (v in seen or seen.add(v))]
    return unique


def _evidence_entry(paper: dict[str, Any], query: str, score: float) -> dict[str, Any]:
    """Retain all metadata needed for later adjudication; do not ingest it."""
    return {
        "paper_id": paper["paper_id"],
        "title": paper.get("title"),
        "authors": list(paper.get("authors") or []),
        "year": paper.get("year"),
        "doi": paper.get("doi"),
        # G2.2 freshness needs month precision; keep it on every evidence row.
        "publication_date": paper.get("publication_date"),
        "url": paper.get("url"),
        "abstract": paper.get("abstract"),
        "source": paper.get("source"),
        "license": paper.get("license"),
        "pdf_url": paper.get("pdf_url"),
        "found_by_query": query,
        "relevance_score": round(float(score), 3),
    }


def _ranked_buckets(
    papers: list[dict[str, Any]],
    query: str,
    aspect: str,
    corpus_paper_ids: set[str],
    coverage_by_paper_id: dict[str, bool],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Return lexical candidates, near misses, and corpus consistency conflicts.

    Retrieval is intentionally lexical only. A high score creates a candidate
    for Phase B adjudication; it must never by itself refute a gap.
    """
    ranked = rank_papers(papers, [query, aspect], RESULTS_PER_QUERY)
    candidates: list[dict[str, Any]] = []
    near: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []
    for paper in ranked:
        score = float(paper.get("relevance_score", 0.0))
        entry = _evidence_entry(paper, query, score)
        if paper["paper_id"] in corpus_paper_ids:
            if score >= RELEVANCE_MIN_SCORE and coverage_by_paper_id.get(paper["paper_id"]) is False:
                conflicts.append(entry)
            continue
        if score >= RELEVANCE_MIN_SCORE:
            candidates.append(entry)
        elif score >= NEAR_MISS_MIN_SCORE:
            near.append(entry)
    return candidates, near, conflicts


def _coverage_by_paper(gap: dict[str, Any]) -> dict[str, bool]:
    """Map explicit corpus coverage to its stated mention result."""
    return {
        str(item.get("paper_id")): bool(item.get("mentioned"))
        for item in gap.get("coverage") or []
        if isinstance(item, dict) and item.get("paper_id")
    }


async def run_counter_search(
    gap: dict[str, Any],
    topic: str,
    corpus_paper_ids: set[str] | None = None,
    service: AcademicSearchService | None = None,
) -> dict[str, Any]:
    """Try to disprove one gap; return a verdict with the search evidence.

    Never raises for provider/source failures — those are recorded per
    attempt and reflected in the verdict.
    """
    service = service or AcademicSearchService()
    corpus_ids = set(corpus_paper_ids or [])
    aspect = str(gap.get("aspect") or "")
    started_at = monotonic()
    gap_id = str(gap.get("gap_id") or "unknown")
    log_trace(
        "counter_search",
        "started",
        gap_id=gap_id,
        topic_sha256=identifier_fingerprint(topic),
        aspect_sha256=identifier_fingerprint(aspect),
        corpus_paper_count=len(corpus_ids),
    )
    attempts: list[dict[str, Any]] = []
    candidates_by_id: dict[str, dict[str, Any]] = {}
    near_by_id: dict[str, dict[str, Any]] = {}
    conflicts_by_id: dict[str, dict[str, Any]] = {}
    complete_attempts = 0
    successful_attempts = 0
    had_source_failures = False
    coverage_by_paper_id = _coverage_by_paper(gap)

    queries = list(counter_query_variants(gap, topic))
    for i, query in enumerate(queries, 1):
        attempt_started_at = monotonic()
        attempt: dict[str, Any] = {
            "query": query,
            "requested_query": query,
            "executed_query": None,
            "successful_sources": [],
            "failed_sources": [],
            "warnings": [],
            "result_count": 0,
            # Transitional aliases for existing observability consumers.
            "results": 0,
            "relevant": 0,
            "candidate_count": 0,
            "internal_conflict_count": 0,
            "error": None,
        }
        logger.info("gap_countersearch_attempt gap_id=%s attempt=%s/%s", gap_id, i, len(queries))
        try:
            papers, warnings, health = await service.search_metadata_all_sources(query, RESULTS_PER_QUERY)
            attempt.update(
                {
                    "executed_query": health.get("executed_query") or query,
                    "successful_sources": list(health.get("successful_sources") or []),
                    "failed_sources": list(health.get("failed_sources") or []),
                    "warnings": list(health.get("warnings") or warnings),
                    "result_count": int(health.get("result_count", len(papers))),
                }
            )
            attempt["results"] = attempt["result_count"]
            candidates, near, conflicts = _ranked_buckets(
                papers,
                query,
                aspect,
                corpus_ids,
                coverage_by_paper_id,
            )
            attempt["relevant"] = len(candidates)
            attempt["candidate_count"] = len(candidates)
            attempt["internal_conflict_count"] = len(conflicts)
            if attempt["successful_sources"]:
                successful_attempts += 1
            if attempt["failed_sources"]:
                had_source_failures = True
            else:
                complete_attempts += 1
            for entry in candidates:
                candidates_by_id.setdefault(entry["paper_id"], entry)
            for entry in near:
                near_by_id.setdefault(entry["paper_id"], entry)
            for entry in conflicts:
                conflicts_by_id.setdefault(entry["paper_id"], entry)
        except Exception as exc:  # noqa: BLE001 - provider failures are data, not crashes
            attempt["error"] = f"{type(exc).__name__}: {exc}"
            attempt["failed_sources"] = ["metadata_search"]
            attempt["warnings"] = [attempt["error"]]
            had_source_failures = True
            logger.warning("gap_countersearch query_failed gap=%s error_type=%s", gap_id, type(exc).__name__)
        attempts.append(attempt)
        attempt_status = "error" if attempt["error"] else ("incomplete" if attempt["failed_sources"] else "ok")
        log_trace(
            "counter_search_attempt",
            "completed",
            status=attempt_status,
            latency_ms=(monotonic() - attempt_started_at) * 1000,
            gap_id=gap_id,
            attempt=i,
            query_sha256=identifier_fingerprint(query),
            result_count=attempt["result_count"],
            candidate_count=attempt["candidate_count"],
            successful_source_count=len(attempt["successful_sources"]),
            failed_source_count=len(attempt["failed_sources"]),
        )

    candidates = sorted(candidates_by_id.values(), key=lambda p: -(p.get("relevance_score") or 0))
    conflicts = sorted(conflicts_by_id.values(), key=lambda p: -(p.get("relevance_score") or 0))
    if conflicts:
        status = "internal_consistency_conflict"
    elif candidates:
        status = "counter_evidence_candidate"
    elif successful_attempts == 0:
        status = "counter_search_failed"
    elif had_source_failures or complete_attempts < MIN_CLEAN_ATTEMPTS:
        status = "counter_search_incomplete"
    else:
        status = "not_refuted_by_counter_search"

    # Context is useful for cautious positioning, but never proves absence.
    nearest = sorted({**candidates_by_id, **near_by_id}.values(), key=lambda p: -(p.get("relevance_score") or 0))
    # Recent topical work is activity context, including non-decisive near
    # misses. It must not decide whether the research question is answered.
    # publication_date carries month precision; a bare year is the honest
    # fallback for providers that omit it.
    now = datetime.now(UTC)
    cutoff = now.timestamp() - FRESHNESS_WINDOW_DAYS * 86400

    def _is_recent(paper: dict[str, Any]) -> bool:
        published = str(paper.get("publication_date") or "")
        if len(published) >= 10:
            try:
                return datetime.fromisoformat(published[:10] + "T00:00:00+00:00").timestamp() >= cutoff
            except ValueError:
                pass
        year = paper.get("year")
        return isinstance(year, int) and year >= now.year

    recent = [p for p in nearest if _is_recent(p)]
    logger.info(
        "gap_countersearch gap_id=%s verdict=%s complete_attempts=%s candidates=%s conflicts=%s nearest=%s recent=%s",
        gap_id,
        status,
        complete_attempts,
        len(candidates),
        len(conflicts),
        len(nearest),
        len(recent),
    )
    log_trace(
        "counter_search",
        "completed",
        status=status,
        latency_ms=(monotonic() - started_at) * 1000,
        gap_id=gap_id,
        attempt_count=len(attempts),
        candidate_count=len(candidates),
        conflict_count=len(conflicts),
        nearest_count=len(nearest),
    )
    return {
        "verification_status": status,
        "counter_search_attempts": attempts,
        "counter_evidence_candidates": candidates[:MAX_RELEVANT_PAPERS],
        "internal_consistency_conflicts": conflicts[:MAX_RELEVANT_PAPERS],
        "nearest_papers": nearest[:MAX_NEAREST_PAPERS],
        "recent_activity_papers": recent[:MAX_RECENT_PAPERS],
        "activity_status": "active" if recent else "not_observed",
        "counter_searched_at": datetime.now(UTC).isoformat(),
    }
