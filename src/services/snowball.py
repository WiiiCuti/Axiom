"""Citation-graph corpus expansion (improvement plan G3.1).

Campaign 4/5 both died the same way: the keyword search built a corpus blind
to an entire sub-literature (3D volumetric imaging), the gap engine then
"discovered" that blindness as a research gap, and expansion children trying
to fix it died at screening-zero because they re-ran the same kind of query.
Snowballing attacks the root cause: papers are also found through the
citation graph of what already passed screening, which no query bias can hide.

Behaviour (deterministic, no LLM):
- seeds are the top-ranked screened papers; backward = OpenAlex
  referenced_works, forward = Semantic Scholar citations;
- candidates are deduplicated against the corpus and each other, ranked by
  the same lexical ranker used everywhere else, and only those above the
  relevance floor survive;
- each surviving paper keeps its seed provenance so the ledger can show
  exactly which seed pulled it in (``snowball:<seed_id>``).
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from src.agents.state import Paper
from src.config import get_settings
from src.services.academic_search import AcademicSearchService, rank_papers

logger = logging.getLogger(__name__)

#: How many top-ranked screened papers act as snowball seeds per run.
SEED_CAP = 5

#: Metadata records fetched per seed direction (references / citations).
PER_SEED_FETCH_LIMIT = 25

#: How many snowballed papers may join the corpus per run.
# Configurable via SNOWBALL_MAX_EXPANSION_PAPERS; default kept for backward compat.
MAX_EXPANSION_PAPERS = get_settings().snowball_max_expansion_papers

#: Lexical relevance floor for joining the corpus — same scale and value as
#: the counter-search refute floor (rank_papers output).
RELEVANCE_MIN_SCORE = 0.35


def _native_seed_id(paper: dict[str, Any]) -> str:
    """Provider-native id behind a Paper record (OpenAlex W-id / S2 raw id)."""
    paper_id = str(paper.get("paper_id") or "")
    if paper_id.startswith("s2:"):
        return paper_id[3:]
    return paper_id


async def _backward_candidates(
    service: AcademicSearchService,
    openalex_seed_ids: list[str],
) -> tuple[list[Paper], int]:
    """Papers cited BY the seeds (OpenAlex referenced_works). Fail-open."""
    if not openalex_seed_ids:
        return [], 0
    referenced: list[str] = []
    seen_refs: set[str] = set()
    for seed_id in openalex_seed_ids:
        try:
            refs = await service.openalex_referenced_works(seed_id)
        except Exception as exc:  # noqa: BLE001 - source failure is data, not a crash
            logger.warning("snowball backward_fetch_failed seed=%s error=%s", seed_id, exc)
            continue
        for work_id in refs:
            if work_id not in seen_refs:
                seen_refs.add(work_id)
                referenced.append(work_id)
    fetch_cap = PER_SEED_FETCH_LIMIT * len(openalex_seed_ids)
    if not referenced:
        return [], 0
    try:
        return await service.openalex_works_by_ids(referenced[:fetch_cap], fetch_cap), len(referenced)
    except Exception as exc:  # noqa: BLE001
        logger.warning("snowball backward_metadata_failed error=%s", exc)
        return [], len(referenced)


async def _forward_candidates(
    service: AcademicSearchService,
    s2_seed_ids: list[str],
) -> list[Paper]:
    """Papers CITING the seeds (Semantic Scholar citations). Fail-open."""
    papers: list[Paper] = []
    for seed_id in s2_seed_ids:
        try:
            papers.extend(await service.semantic_scholar_citations(seed_id, PER_SEED_FETCH_LIMIT))
        except Exception as exc:  # noqa: BLE001
            logger.warning("snowball forward_fetch_failed seed=%s error=%s", seed_id, exc)
    return papers


def dedupe_and_rank(
    candidates: list[tuple[Paper, str]],
    queries: list[str],
    exclude_paper_ids: set[str],
    *,
    required_terms: list[str] | None = None,
    excluded_terms: list[str] | None = None,
) -> list[tuple[Paper, float, str]]:
    """Dedupe against corpus + self, rank with the shared lexical ranker.

    Returns ``(paper, relevance_score, provenance)`` triples above the
    relevance floor, best first — the caller applies its own cap.
    """
    known = set(exclude_paper_ids)
    fresh: list[Paper] = []
    marker_by_id: dict[str, str] = {}
    seen_keys: set[str] = set()
    for paper, marker in candidates:
        paper_id = paper["paper_id"]
        title_key = " ".join(str(paper.get("title") or "").lower().split())
        identity = f"id:{paper_id}|{title_key}"
        if paper_id in known or identity in seen_keys:
            continue
        seen_keys.add(identity)
        fresh.append(paper)
        marker_by_id[paper_id] = marker
    ranked = rank_papers(
        fresh,
        [query for query in queries if query.strip()] or [" "],
        MAX_EXPANSION_PAPERS * 4,
        required_terms=required_terms,
        excluded_terms=excluded_terms,
    )
    return [
        (paper, float(paper["relevance_score"]), marker_by_id[paper["paper_id"]])
        for paper in ranked
        if float(paper["relevance_score"]) >= RELEVANCE_MIN_SCORE
    ]


async def expand_corpus(
    screened_papers: list[dict[str, Any]],
    ranking_queries: list[str],
    service: AcademicSearchService,
    *,
    required_terms: list[str] | None = None,
    excluded_terms: list[str] | None = None,
) -> dict[str, Any]:
    """Run one bounded snowball pass around the screened corpus.

    Never raises for provider failures — a dead citation source must not kill
    an otherwise complete review. Returns accepted papers (each annotated with
    ``snowball_source``) plus counters for the ledger.
    """
    seeds = [dict(paper) for paper in sorted(screened_papers, key=lambda p: p.get("rank") or 0)[:SEED_CAP]]
    if not seeds:
        return {"papers": [], "provenance": {}, "stats": {"seeds": 0}}

    openalex_seeds = [
        _native_seed_id(p)
        for p in seeds
        if str(p.get("source")) == "openalex" or str(p.get("paper_id", "")).startswith("W")
    ]
    s2_seeds = [_native_seed_id(p) for p in seeds if str(p.get("source")) == "semantic_scholar"]
    (backward, ref_count), forward = await asyncio.gather(
        _backward_candidates(service, openalex_seeds),
        _forward_candidates(service, s2_seeds),
    )
    logger.info(
        "snowball_summary seeds=%s backward=%s forward=%s total=%s",
        len(seeds),
        len(backward),
        len(forward),
        len(backward) + len(forward),
    )

    tagged: list[tuple[Paper, str]] = [(paper, "snowball:openalex-references") for paper in backward]
    tagged.extend((paper, "snowball:s2-citations") for paper in forward)

    exclude_ids = {str(paper["paper_id"]) for paper in screened_papers}
    survivors = dedupe_and_rank(
        tagged,
        ranking_queries,
        exclude_ids,
        required_terms=required_terms,
        excluded_terms=excluded_terms,
    )

    # Confirm the pdf_url actually serves a PDF before the paper can carry
    # full-text evidence — same gate every search-sourced paper passes.
    downloadable_ids = {
        paper["paper_id"] for paper in await service._verify_downloadable([paper for paper, _score, _m in survivors])
    }

    downloadable_count = len(downloadable_ids)
    accepted: list[Paper] = []
    provenance: dict[str, list[str]] = {}
    citation_pairs: list[dict[str, str]] = []
    for paper, score, marker in survivors:
        if paper["paper_id"] not in downloadable_ids or len(accepted) >= MAX_EXPANSION_PAPERS:
            continue
        record: Paper = {**paper, "relevance_score": round(score, 4), "snowball_source": marker}
        accepted.append(record)
        provenance.setdefault(marker, []).append(record["paper_id"])
    # G3.1b: deterministic citation edges (seed -> accepted) for the graph.
    for seed in seeds:
        seed_id = str(seed.get("paper_id") or "")
        if not seed_id:
            continue
        for record in accepted:
            citation_pairs.append({"source_paper_id": seed_id, "target_paper_id": str(record["paper_id"])})

    stats = {
        "seeds": len(seeds),
        "referenced_works": ref_count,
        "backward": len(backward),
        "forward": len(forward),
        "above_floor": len(survivors),
        "not_downloadable": max(0, len(survivors) - downloadable_count),
        "over_cap": max(0, downloadable_count - MAX_EXPANSION_PAPERS),
        "accepted": len(accepted),
    }
    return {"papers": accepted, "provenance": provenance, "citation_pairs": citation_pairs, "stats": stats}
