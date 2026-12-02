"""Acceptance test for full-text graph edges (improvement plan G3.3).

Plan gate: on the same logical corpus, building the graph from FULL TEXT
(instead of abstract-only) must cut the share of ``uncertain`` edges by at
least 50%. Mechanism under test: abstract chunks carry no section name, and
``_section_scope`` maps ""/"unknown" sections to ``uncertain`` — while the
same relations extracted from named full-text sections keep their asserted
scope.
"""

from __future__ import annotations

import pytest

from src.models.schemas.scientific_graph import ScientificExtraction
from src.services.graph_build import GraphBuildService
from tests.test_services.test_graph_build import (
    FakeContentRepository,
    FakeGraphRepository,
    FakeVerifier,
)


def _extraction(chunk_id: str, quote: str) -> ScientificExtraction:
    return ScientificExtraction.model_validate(
        {
            "mentions": [
                {
                    "mention_id": "m1",
                    "entity_type": "METHOD",
                    "surface_form": "Method A",
                    "canonical_name_suggestion": "Method A",
                    "properties": {},
                },
                {
                    "mention_id": "m2",
                    "entity_type": "DATASET",
                    "surface_form": "Dataset B",
                    "canonical_name_suggestion": "Dataset B",
                    "properties": {},
                },
            ],
            "experiment_groups": [{"experiment_local_id": "e1", "label": "main", "setup": {}, "confidence": 0.9}],
            "relations": [
                {
                    "relation_type": "EVALUATES_ON",
                    "source_ref": "CURRENT_PAPER",
                    "target_mention_id": "m2",
                    "assertion_scope": "author_study",
                    "relation_role": "test",
                    "experiment_local_id": "e1",
                    "chunk_id": chunk_id,
                    "quote": quote,
                    "confidence": 0.95,
                }
            ],
        }
    )


class ScopedExtractor:
    """Emits one relation per chunk with a quote that exists in its text."""

    async def extract(self, *, chunk_id: str, chunk_text: str = "", **_kwargs):
        quote = chunk_text.split(".")[0][:14]
        return _extraction(chunk_id, quote)


def _content_repo(chunks: list[dict]) -> FakeContentRepository:
    repo = FakeContentRepository()
    repo.corpus_chunks = lambda **_kwargs: chunks  # type: ignore[method-assign]
    return repo


def _chunks(*, section_name: str | None) -> list[dict]:
    section = {"section_name": section_name} if section_name is not None else {}
    return [
        {
            "chunk_id": f"chk_{index}",
            "title": "Paper",
            "chunk_text": "Method A uses Dataset B for evaluation tasks.",
            "paper_id": f"W{index}",
            "content_id": f"cnt_{index}",
            "content_scope": "abstract" if section_name is None else "full_text",
            **section,
        }
        for index in range(1, 5)
    ]


async def _build(chunks: list[dict]) -> tuple[GraphBuildService, FakeGraphRepository]:
    service = object.__new__(GraphBuildService)
    service.content = _content_repo(chunks)
    service.graphs = FakeGraphRepository()
    service.extractor = ScopedExtractor()
    service.verifier = FakeVerifier()
    await service.build(project_id="prj_1", corpus_version_id="corpus_1", actor_id="actor_1")
    return service, service.graphs


@pytest.mark.asyncio
async def test_fulltext_cuts_uncertain_edge_share_by_at_least_half():
    _, abstract_graphs = await _build(_chunks(section_name=None))
    _, fulltext_graphs = await _build(_chunks(section_name="Experiments"))

    abstract_edges = abstract_graphs.edges
    fulltext_edges = fulltext_graphs.edges
    assert len(abstract_edges) == 4 and len(fulltext_edges) == 4

    abstract_uncertain_ratio = sum(1 for e in abstract_edges if e["assertion_scope"] == "uncertain") / len(
        abstract_edges
    )
    fulltext_uncertain_ratio = sum(1 for e in fulltext_edges if e["assertion_scope"] == "uncertain") / len(
        fulltext_edges
    )

    assert abstract_uncertain_ratio == 1.0  # abstracts have no section signal at all
    assert fulltext_uncertain_ratio == 0.0
    # Acceptance (plan G3.3): uncertain share drops by >= 50%.
    assert abstract_uncertain_ratio - fulltext_uncertain_ratio >= 0.5


def test_unknown_section_maps_to_uncertain_scope():
    assert GraphBuildService._section_scope("", "author_study") == "uncertain"
    assert GraphBuildService._section_scope("unknown", "author_study") == "uncertain"
