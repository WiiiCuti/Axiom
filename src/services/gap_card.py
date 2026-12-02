"""Gap card construction (improvement plan G2.4).

A bare "verified" gap still does not tell a researcher what to do next. The
card turns one verified aspect into an actionable, auditable object:

- METHOD/MODEL × DATASET candidate pairs — every pair must have TEXTUAL
  EVIDENCE: at least one paper in the graph asserts relations touching both
  sides. No Cartesian product: a pair nobody ever studied together is exactly
  what the plan forbids presenting;
- METRICs (MEASURED_BY) and baselines (COMPARES_WITH / IMPROVES_OVER) already
  extracted around the matched methods;
- stakes proxy — how many distinct papers touch the matched entities (a hot
  area means a crowded one);
- feasibility proxy — the open-access share of the evidence papers (an empty
  area nobody can measure is not feasible either).

Deterministic over published graph snapshots; no LLM anywhere.
"""

from __future__ import annotations

import logging
import re
from typing import Any

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9\-]{2,}")
_GENERIC = frozenset(
    {
        "evaluation",
        "study",
        "analysis",
        "research",
        "approach",
        "method",
        "model",
        "based",
        "using",
        "novel",
        "benchmark",
        "dataset",
        "medical",
        "imaging",
        "clinical",
        "vision",
        "transformer",
        "transformers",
        "learning",
        "deep",
        "neural",
        "network",
        "networks",
        "task",
        "tasks",
    }
)


def _tokens(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall(str(text).casefold())}


def _subject_tokens(text: str) -> set[str]:
    """Subject-bearing tokens of an aspect; generic ML words never match alone."""
    return _tokens(text) - _GENERIC


def _name_tokens(name: str) -> set[str]:
    return _tokens(name)


def _incident_papers(
    edges: list[dict], *, entity_id: str | None = None, relation: str | None = None
) -> dict[str, set[str]]:
    """entity/paper incidence: entity_id -> {asserting paper names}."""
    out: dict[str, set[str]] = {}
    for edge in edges:
        if relation is not None and edge.get("snapshot_relation_type") != relation:
            continue
        paper = str(edge.get("snapshot_asserted_by_paper_id") or "").strip()
        if not paper:
            continue
        for endpoint in (edge.get("snapshot_source_entity_id"), edge.get("snapshot_target_entity_id")):
            if entity_id is None or endpoint == entity_id:
                key = str(endpoint)
                out.setdefault(key, set()).add(paper)
    return out


def build_gap_card(
    gap: dict[str, Any],
    entities: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    *,
    open_access_paper_ids: set[str] | None = None,
) -> dict[str, Any] | None:
    """Build the card for one verified gap; None when the graph offers nothing.

    A None card is honest — it says the corpus cannot ground this gap's next
    step yet — and callers must treat it as absent, never as an empty card.
    """
    aspect_terms = _subject_tokens(gap.get("aspect") or "")
    scope_terms = _subject_tokens(gap.get("scope_statement") or "")
    match_terms = aspect_terms or scope_terms

    def _matches(entity: dict[str, Any]) -> bool:
        name_tokens = _name_tokens(str(entity.get("snapshot_canonical_name") or ""))
        return bool(match_terms & name_tokens)

    methods = [e for e in entities if e.get("snapshot_entity_type") in {"METHOD", "MODEL"} and _matches(e)]
    datasets = [e for e in entities if e.get("snapshot_entity_type") == "DATASET" and _matches(e)]

    by_id = {str(e["entity_id"]): e for e in entities}
    # Papers asserting anything about each entity — the co-occurrence pool.
    any_incidence = _incident_papers(edges)
    evaluates_incidence = _incident_papers(edges, relation="EVALUATES_ON")
    uses_incidence = _incident_papers(edges, relation="USES")

    # None means "OA flags unavailable"; an explicit empty set means
    # "available and nothing is OA" — unknown must stay distinct from zero.
    oa: set[str] | None = None if open_access_paper_ids is None else set(open_access_paper_ids)

    pairs: list[dict[str, Any]] = []
    touched_papers: set[str] = set()
    for method in methods:
        method_id = str(method["entity_id"])
        method_papers = uses_incidence.get(method_id, set())
        for dataset in datasets:
            dataset_id = str(dataset["entity_id"])
            dataset_papers = evaluates_incidence.get(dataset_id, set()) or any_incidence.get(dataset_id, set())
            evidence_papers = sorted(method_papers & dataset_papers)
            if not evidence_papers:
                continue  # no single paper connects them: not a citable pair
            touched_papers |= set(evidence_papers)
            pairs.append(
                {
                    "method": method.get("snapshot_canonical_name"),
                    "dataset": dataset.get("snapshot_canonical_name"),
                    "evidence_paper_ids": evidence_papers,
                }
            )
    pairs.sort(key=lambda p: -len(p["evidence_paper_ids"]))

    matched_ids = {str(m["entity_id"]) for m in methods} | {str(d["entity_id"]) for d in datasets}
    metric_names: list[str] = []
    baseline_names: list[str] = []
    for edge in edges:
        source = str(edge.get("snapshot_source_entity_id"))
        target = str(edge.get("snapshot_target_entity_id"))
        if source not in matched_ids and target not in matched_ids:
            continue
        other = by_id.get(target if source in matched_ids else source)
        name = str(other.get("snapshot_canonical_name")) if other else None
        if not name:
            continue
        relation = edge.get("snapshot_relation_type")
        if relation == "MEASURED_BY":
            metric_names.append(name)
        elif relation in {"COMPARES_WITH", "IMPROVES_OVER"}:
            baseline_names.append(name)

    if not pairs and not metric_names and not baseline_names:
        logger.debug(
            "gap_card gap_id=%s returned_none methods=%s datasets=%s pairs=%s metrics=%s baselines=%s",
            gap.get("gap_id"),
            len(methods),
            len(datasets),
            len(pairs),
            len(metric_names),
            len(baseline_names),
        )
        return None

    oa_count = sum(1 for paper in touched_papers if oa is not None and paper in oa)
    return {
        "aspect": gap.get("aspect"),
        # Ranked METHOD×DATASET pairs with textual co-occurrence evidence.
        "pairs": pairs[:5],
        "metrics": sorted(set(metric_names))[:5],
        "baselines": sorted(set(baseline_names))[:5],
        # Stakes: distinct papers already active around the matched entities.
        "stakes_proxy": len(touched_papers),
        # Feasibility: how much of that activity is openly accessible (None
        # when OA flags are unavailable — unknown stays unknown).
        "feasibility_proxy": (
            round(oa_count / len(touched_papers), 3) if (touched_papers and oa is not None) else None
        ),
        "built_from_graph": True,
    }
