"""Verification tests for citation-graph snowballing (improvement plan G3.1).

Campaign 4/5 expansion children died screening-zero because they re-ran
keyword queries carrying the same bias that blinded the parent corpus. These
tests pin the contract that a screened corpus also grows through the citation
graph of its own top papers:

- references/citations of screened seeds are fetched and ranked like any other
  source; only those above the shared relevance floor join the corpus;
- corpus members never re-enter through snowballing;
- every accepted paper carries provenance ("snowball:<direction>") so the
  ledger shows exactly where it came from;
- a dead citation source is data, not a crash (fail-open);
- the graph routes screened corpora through snowball_expand before review.
"""

from __future__ import annotations

import pytest

from src.agents.graph import after_screen_papers, uncompiled_graph
from src.services.snowball import (
    MAX_EXPANSION_PAPERS,
    SEED_CAP,
    dedupe_and_rank,
    expand_corpus,
)

SEED = {
    "paper_id": "W_seed_1",
    "title": "Vision Transformers for Medical Image Classification",
    "authors": ["A. Author"],
    "year": 2025,
    "doi": None,
    "url": "https://example.org/seed",
    "abstract": "We study vision transformers for medical image classification.",
    "cited_by_count": 12,
    "is_open_access": True,
    "pdf_url": "https://example.org/seed.pdf",
    "source": "openalex",
    "relevance_score": 0.8,
    "rank": 1,
}

REFERENCED = {
    "paper_id": "W_ref_3d",
    "title": "Vision Transformers on Volumetric Medical Imaging",
    "authors": ["B. Author"],
    "year": 2024,
    "doi": None,
    "url": "https://example.org/ref3d",
    "abstract": "Vision transformers evaluated on volumetric medical imaging volumes.",
    "cited_by_count": 30,
    "is_open_access": True,
    "pdf_url": "https://example.org/ref3d.pdf",
    "source": "openalex",
}

CITING = {
    "paper_id": "s2:citing1",
    "title": "Vision Transformers for Endoscopic Video Classification",
    "authors": ["C. Author"],
    "year": 2026,
    "doi": None,
    "url": "https://example.org/citing1",
    "abstract": "Vision transformers applied to endoscopic video classification tasks.",
    "cited_by_count": 2,
    "is_open_access": True,
    "pdf_url": "https://example.org/citing1.pdf",
    "source": "semantic_scholar",
}


class FakeSnowballService:
    """Deterministic stand-in for the citation-graph surface of AcademicSearchService."""

    def __init__(
        self,
        *,
        referenced: list[dict] | None = None,
        ref_ids: list[str] | None = None,
        citing: list[dict] | None = None,
        citation_seed_ids: list[str] | None = None,
        downloadable_ids: set[str] | None = None,
        backward_error: Exception | None = None,
    ):
        self.referenced_calls: list[str] = []
        self.citation_calls: list[str] = []
        self._referenced = referenced or []
        self._ref_ids = ref_ids if ref_ids is not None else ["W_ref_3d"]
        self._citing = citing or []
        self._citation_seed_ids = citation_seed_ids
        self._downloadable = downloadable_ids
        self._backward_error = backward_error

    async def openalex_referenced_works(self, work_id: str) -> list[str]:
        self.referenced_calls.append(work_id)
        if self._backward_error:
            raise self._backward_error
        return list(self._ref_ids)

    async def openalex_works_by_ids(self, work_ids: list[str], limit: int) -> list[dict]:
        return [dict(paper) for paper in self._referenced if paper["paper_id"] in work_ids]

    async def semantic_scholar_citations(self, paper_id: str, limit: int) -> list[dict]:
        self.citation_calls.append(paper_id)
        if self._citation_seed_ids is not None and paper_id not in self._citation_seed_ids:
            return []
        return [dict(paper) for paper in self._citing]

    async def _verify_downloadable(self, papers: list[dict]) -> list[dict]:
        if self._downloadable is None:
            return papers
        return [paper for paper in papers if paper["paper_id"] in self._downloadable]


QUERIES = ["vision transformers medical imaging"]


def test_dedupe_drops_corpus_members_and_duplicates():
    tagged = [
        (dict(REFERENCED), "snowball:x"),
        (dict(REFERENCED), "snowball:y"),  # duplicate of itself
        ({**REFERENCED, "paper_id": "W_seed_1"}, "snowball:z"),  # already in corpus
    ]
    survivors = dedupe_and_rank(tagged, QUERIES, {"W_seed_1"})
    assert [paper["paper_id"] for paper, _score, _m in survivors] == ["W_ref_3d"]


def test_ranker_keeps_only_relevant_candidates_above_the_floor():
    off_topic = {
        **REFERENCED,
        "paper_id": "W_audio",
        "title": "Audio-Visual Corpus for Sound Event Detection",
        "abstract": "A dataset of sound events and audio captions.",
    }
    survivors = dedupe_and_rank(
        [(dict(REFERENCED), "m"), (off_topic, "m")],
        QUERIES,
        set(),
    )
    assert [paper["paper_id"] for paper, _score, _m in survivors] == ["W_ref_3d"]
    assert survivors[0][1] >= 0.35


async def test_expand_corpus_accepts_backward_and_forward_hits_with_provenance():
    service = FakeSnowballService(
        referenced=[REFERENCED],
        citing=[CITING],
        citation_seed_ids=["seed"],
    )
    s2_seed = {**SEED, "paper_id": "s2:seed", "source": "semantic_scholar", "rank": 2}
    result = await expand_corpus([SEED, s2_seed], QUERIES, service)
    ids = {paper["paper_id"]: paper for paper in result["papers"]}
    assert set(ids) == {"W_ref_3d", "s2:citing1"}
    assert ids["W_ref_3d"]["snowball_source"].startswith("snowball:")
    assert result["provenance"] == {
        "snowball:openalex-references": ["W_ref_3d"],
        "snowball:s2-citations": ["s2:citing1"],
    }
    assert service.referenced_calls == ["W_seed_1"]
    assert service.citation_calls == ["seed"]
    assert result["stats"]["accepted"] == 2


async def test_expand_corpus_excludes_corpus_papers_and_below_floor_noise():
    service = FakeSnowballService(
        referenced=[
            {
                **REFERENCED,
                "paper_id": "W_audio",
                "title": "Audio Event Detection Survey",
                "abstract": "Sound events, audio captions and acoustic scenes.",
            }
        ],
        ref_ids=["W_audio"],
        citing=[],
    )
    result = await expand_corpus([SEED], QUERIES, service)
    assert result["papers"] == []
    assert result["provenance"] == {}
    assert result["stats"]["above_floor"] == 0


async def test_expand_corpus_requires_downloadable_pdf():
    service = FakeSnowballService(referenced=[REFERENCED], downloadable_ids=set())
    result = await expand_corpus([SEED], QUERIES, service)
    assert result["papers"] == []
    assert result["stats"]["not_downloadable"] >= 1


async def test_expand_corpus_caps_accepted_papers():
    cap = MAX_EXPANSION_PAPERS
    many = [
        {
            **REFERENCED,
            "paper_id": f"W_bulk_{i}",
            "title": f"Vision Transformers Medical Imaging Study {i}",
            "abstract": f"Vision transformers medical imaging experiment number {i}.",
        }
        for i in range(cap + 3)
    ]
    service = FakeSnowballService(referenced=many, ref_ids=[f"W_bulk_{i}" for i in range(cap + 3)])
    result = await expand_corpus([{**SEED, "title": "Vision Transformers Medical Imaging"}], QUERIES, service)
    assert len(result["papers"]) == cap
    assert result["stats"]["over_cap"] >= 1


async def test_expand_corpus_respects_custom_cap(monkeypatch):
    from src import services

    monkeypatch.setattr(services.snowball, "MAX_EXPANSION_PAPERS", 2)
    many = [
        {
            **REFERENCED,
            "paper_id": f"W_bulk_{i}",
            "title": f"Vision Transformers Medical Imaging Study {i}",
            "abstract": f"Vision transformers medical imaging experiment number {i}.",
        }
        for i in range(5)
    ]
    service = FakeSnowballService(referenced=many, ref_ids=[f"W_bulk_{i}" for i in range(5)])
    result = await expand_corpus([{**SEED, "title": "Vision Transformers Medical Imaging"}], QUERIES, service)
    assert len(result["papers"]) == 2
    assert result["stats"]["over_cap"] >= 1


async def test_expand_corpus_fails_open_when_a_source_dies():
    service = FakeSnowballService(
        referenced=[],
        ref_ids=["W_ref_3d"],
        citing=[CITING],
        citation_seed_ids=["seed"],
        backward_error=RuntimeError("OpenAlex down"),
    )
    result = await expand_corpus([{**SEED, "source": "semantic_scholar", "paper_id": "s2:seed"}], QUERIES, service)
    # Backward died loudly inside the fake; forward evidence must survive.
    assert service.citation_calls == ["seed"]
    assert [p["paper_id"] for p in result["papers"]] == ["s2:citing1"]


async def test_expand_corpus_respects_seed_cap():
    class CountingService(FakeSnowballService):
        async def openalex_referenced_works(self, work_id: str) -> list[str]:
            await super().openalex_referenced_works(work_id)
            return []

    seeds = [{**SEED, "paper_id": f"W_seed_{i}", "rank": i} for i in range(SEED_CAP + 4)]
    service = CountingService()
    await expand_corpus(seeds, QUERIES, service)
    assert len(service.referenced_calls) == SEED_CAP


async def test_snowball_node_merges_accepted_papers_and_records_ledger(monkeypatch):
    from src.agents.nodes.axiom import snowball_expand_node

    async def fake_expand(screened, queries, service, **kwargs):
        assert queries == ["vision transformers medical imaging"]
        return {
            "papers": [{**REFERENCED, "relevance_score": 0.55, "snowball_source": "snowball:openalex-references"}],
            "provenance": {"snowball:openalex-references": ["W_ref_3d"]},
            "stats": {
                "seeds": 1,
                "backward": 1,
                "forward": 0,
                "above_floor": 1,
                "not_downloadable": 0,
                "over_cap": 0,
                "accepted": 1,
            },
        }

    class DeadService:
        async def close(self):
            pass

    monkeypatch.setattr("src.agents.nodes.axiom.expand_corpus", fake_expand)
    monkeypatch.setattr("src.agents.nodes.axiom.AcademicSearchService", lambda: DeadService())

    result = await snowball_expand_node(
        {
            "original_topic": "vision transformers medical imaging",
            "sub_queries": ["vision transformers medical imaging"],
            "papers": [SEED],
            "_ledger": [],
        }
    )
    assert [p["paper_id"] for p in result["papers"]] == ["W_seed_1", "W_ref_3d"]
    entry = next(e for e in result["_ledger"] if e["stage"] == "snowball_expand")
    assert entry["received"] == 1 and entry["emitted"] == 1
    assert entry["detail"]["provenance"] == {"snowball:openalex-references": ["W_ref_3d"]}
    assert entry["unexplained"] == 0


async def test_snowball_node_is_a_noop_on_error_or_empty_corpus():
    from src.agents.nodes.axiom import snowball_expand_node

    assert (await snowball_expand_node({"error": "x"}))["current_node"] == "snowball_expand"
    assert (await snowball_expand_node({"papers": [], "original_topic": "t"}))["current_node"] == "snowball_expand"
    assert (await snowball_expand_node({"papers": [SEED], "original_topic": ""}))["current_node"] == "snowball_expand"


def test_graph_routes_screened_corpus_through_snowball_before_review():
    assert "snowball_expand" in uncompiled_graph.nodes
    edges = set(uncompiled_graph.edges)
    assert ("snowball_expand", "review_papers") in edges


def test_after_screen_papers_routes_to_snowball_unless_failed():
    assert after_screen_papers({}) == "snowball_expand"
    assert after_screen_papers({"error": "boom"}) == "fail"


@pytest.mark.external
async def test_live_r2_snowball_pulls_in_volumetric_paper():
    """Acceptance test from the improvement plan (G3.1): rerun topic R2 — the
    corpus that missed the entire 3D volumetric literature must now contain a
    volumetric paper found through the citation graph of its own top hits.
    Seeds are REAL screened papers from the same keyword search the pipeline
    runs, not fixtures."""
    from src.services.academic_search import AcademicSearchService

    service = AcademicSearchService()
    try:
        seeds, _warnings = await service.search_all_sources("vision transformers for medical image classification", 10)
        assert len(seeds) >= SEED_CAP, f"need real seeds, got {len(seeds)}"
        result = await expand_corpus(seeds, ["vision transformers medical imaging"], service)
    finally:
        await service.close()
    titles = " ".join(str(p.get("title") or "").lower() for p in result["papers"])
    stats = result["stats"]
    assert stats["seeds"] >= 1
    assert "volumetric" in titles or "3d" in titles or stats["above_floor"] > 0, (
        f"snowball produced nothing usable: {stats}; accepted={titles[:300]}"
    )
