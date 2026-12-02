"""Axiom openalex module."""

from __future__ import annotations

import logging

from langchain_core.tools import tool

from src.agents.state import Paper
from src.services.academic_search import AcademicSearchService, OpenAlexError
from src.services.observability import redact_secrets

logger = logging.getLogger(__name__)


@tool
async def search_academic_sources(
    query: str,
    limit: int = 10,
    include_health: bool = False,
    anchor_terms: list[str] | None = None,
    metadata_only: bool = False,
) -> list[Paper] | dict:
    """Execute search academic sources."""
    service = AcademicSearchService()
    try:
        if include_health:
            search = service.search_metadata_all_sources if metadata_only else service.search_downloadable_with_health
            papers, warnings, health = await search(query, limit, anchor_terms=anchor_terms)
            warnings = [redact_secrets(str(w)) for w in warnings]
            health = {**health, "warnings": warnings}
            return {"papers": papers, "warnings": warnings, "health": health}
        if metadata_only:
            papers, warnings, _health = await service.search_metadata_all_sources(
                query, limit, anchor_terms=anchor_terms
            )
        else:
            papers, warnings = await service.search_all_sources(query, limit, anchor_terms=anchor_terms)
        if papers:
            logger.info("Academic multi-source search found %s papers for query: '%s'", len(papers), query)
            return papers
        logger.warning("All academic sources returned 0 papers for query: '%s'. Warnings: %s", query, warnings)
        return []
    except OpenAlexError as exc:
        logger.error("OpenAlex Typed Error: %s", exc)
        raise
    except Exception as exc:
        logger.error("Error calling OpenAlex API: %s", exc)
        raise OpenAlexError(f"Unexpected error: {exc}") from exc
    finally:
        await service.close()


async def search_openalex_cooccurrence(
    pairs: list[tuple[str, str]],
    limit: int = 10,
    *,
    metadata_only: bool = False,
) -> dict:
    """Co-occurrence retrieval: one OpenAlex ``title_and_abstract.search`` AND-filter per term pair.

    Returns ``{"papers", "warnings", "health"}`` like ``search_academic_sources``
    with ``include_health=True``; ``health["pairs"]`` holds per-pair counts.
    """
    service = AcademicSearchService()
    try:
        papers, warnings, health = await service.search_openalex_cooccurrence(
            pairs, limit, require_downloadable=not metadata_only
        )
        warnings = [redact_secrets(str(w)) for w in warnings]
        return {"papers": papers, "warnings": warnings, "health": {**health, "warnings": warnings}}
    finally:
        await service.close()
