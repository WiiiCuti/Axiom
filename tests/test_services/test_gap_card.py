"""Verification tests for gap cards (improvement plan G2.4).

A verified gap still does not say what to do next. The card must be built
from published graph snapshots deterministically, and the plan's hard rule
holds: a METHOD×DATASET pair enters the card only when ONE paper provides
textual evidence for both sides — Cartesian pairs are forbidden.
"""

from __future__ import annotations

import logging

from src.services.gap_card import build_gap_card

GAP = {
    "gap_id": "gap_1",
    "aspect": "Robustness of UNETR on abdominal CT volumes",
    "scope_statement": "0/10 papers mention robustness checks.",
    "verification_status": "not_refuted_by_counter_search",
}

E = [
    {"entity_id": "m1", "snapshot_entity_type": "MODEL", "snapshot_canonical_name": "UNETR"},
    {"entity_id": "m2", "snapshot_entity_type": "METHOD", "snapshot_canonical_name": "Swin UNETR encoder"},
    {"entity_id": "d1", "snapshot_entity_type": "DATASET", "snapshot_canonical_name": "Abdominal CT dataset"},
    {"entity_id": "d2", "snapshot_entity_type": "DATASET", "snapshot_canonical_name": "AMOS chest MRI"},
    {"entity_id": "metric1", "snapshot_entity_type": "METRIC", "snapshot_canonical_name": "Dice score"},
    {"entity_id": "base1", "snapshot_entity_type": "MODEL", "snapshot_canonical_name": "V-Net baseline"},
]


def _edge(source, relation, target, paper):
    return {
        "snapshot_source_entity_id": source,
        "snapshot_relation_type": relation,
        "snapshot_target_entity_id": target,
        "snapshot_asserted_by_paper_id": paper,
    }


EDGES = [
    _edge("p_a", "USES", "m1", "arxiv:1"),  # placeholder paper node
    _edge("d1", "EVALUATES_ON", "p_a", "arxiv:1"),
    # arxiv:1 is the only paper touching BOTH m1 and d1 -> textual evidence.
    _edge("m1", "MEASURED_BY", "metric1", "arxiv:1"),
    _edge("m1", "COMPARES_WITH", "base1", "arxiv:2"),
    # m2 and d2 share no asserting paper -> Cartesian pair must not appear.
]

# Note: edges above use entity ids directly as endpoints; asserted_by carries
# the paper identity used for co-occurrence.


def test_pair_requires_single_paper_co_occurrence():
    # m1 and d1 are each mentioned by SOME paper, but never by the SAME paper:
    # the pair must not appear, and with nothing else grounded there is no card.
    edges = [
        _edge("m1", "REPORTS_FINDING", "f1", "paper:one"),
        _edge("d1", "EVALUATES_ON", "f9", "paper:two"),
    ]
    card = build_gap_card(GAP, E, edges)
    assert card is None


def test_pair_with_shared_evidence_paper_is_included():
    edges = [
        _edge("m1", "USES", "chunk1", "paper:one"),
        _edge("d1", "EVALUATES_ON", "chunk2", "paper:one"),
    ]
    card = build_gap_card(GAP, E, edges)
    assert card is not None
    pair = next(p for p in card["pairs"] if p["method"] == "UNETR")
    assert pair["dataset"] == "Abdominal CT dataset"
    assert pair["evidence_paper_ids"] == ["paper:one"]
    assert card["stakes_proxy"] >= 1


def test_non_uses_method_edge_cannot_create_a_pair():
    edges = [
        _edge("m1", "MEASURED_BY", "metric1", "paper:one"),
        _edge("d1", "EVALUATES_ON", "chunk2", "paper:one"),
    ]
    card = build_gap_card(GAP, E, edges)
    assert card is not None  # the grounded metric still makes a useful card
    assert card["pairs"] == []


def test_cartesian_pair_without_any_edge_is_excluded(caplog):
    caplog.set_level(logging.DEBUG, logger="src.services.gap_card")
    edges = []  # nothing asserts anything about these entities
    card = build_gap_card(GAP, E, edges)
    assert card is None
    assert "gap_card gap_id=gap_1 returned_none" in caplog.text


def test_metrics_and_baselines_collected_from_matched_entities():
    edges = [
        _edge("m1", "USES", "c1", "paper:one"),
        _edge("d1", "EVALUATES_ON", "c2", "paper:one"),
        _edge("m1", "MEASURED_BY", "metric1", "paper:one"),
        _edge("m1", "COMPARES_WITH", "base1", "paper:two"),
    ]
    card = build_gap_card(GAP, E, edges)
    assert card["metrics"] == ["Dice score"]
    assert "V-Net baseline" in card["baselines"]


def test_feasibility_reflects_open_access_share_or_unknown():
    edges = [
        _edge("m1", "USES", "c1", "paper:one"),
        _edge("d1", "EVALUATES_ON", "c2", "paper:one"),
        _edge("m1", "USES", "c3", "paper:two"),
        _edge("d1", "EVALUATES_ON", "c4", "paper:two"),
    ]
    without_oa = build_gap_card(GAP, E, edges)
    assert without_oa["feasibility_proxy"] is None  # unknown stays unknown
    with_oa = build_gap_card(GAP, E, edges, open_access_paper_ids={"paper:one"})
    assert with_oa["feasibility_proxy"] == 0.5


def test_generic_words_alone_never_match_entities():
    # Aspect made purely of generic tokens must match nothing (no accidental
    # cards from words like "evaluation" appearing in every entity name).
    generic_gap = {**GAP, "aspect": "evaluation of methods"}
    assert build_gap_card(generic_gap, E, []) is None


def test_read_model_accepts_gap_card():
    from src.models.schemas.reviews import PotentialGapResponse

    response = PotentialGapResponse(
        gap_id="g",
        claim_id="c",
        aspect="a",
        papers_checked=1,
        coverage=[],
        scope_statement="s",
        gap_card={"pairs": [], "metrics": [], "baselines": [], "stakes_proxy": 0},
    )
    assert response.gap_card is not None
