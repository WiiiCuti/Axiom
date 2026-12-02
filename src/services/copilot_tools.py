"""Executable chat toolbox for the research copilot (improvement plan G4).

The pre-G4 copilot was an if-chain of keyword matches over one fixed RAG
path. The improvement plan requires a model-driven tool loop whose toolbox is
exactly the capability set built in G2/G3:

Read-only (the model may call these directly):
- ``claims_lookup``     — grounded claim/evidence retrieval (report corpus);
- ``counter_search``    — try to DISPROVE an aspect against live sources (G2.1);
- ``nearest_work``      — closest existing work + freshness signal (G2.2/G2.3);
- ``gap_card``          — actionable METHOD×DATASET card from the graph (G2.4);
- ``graph_query``       — entity neighbourhood in the published graph;
- ``find_contradictions`` — opposing valid claims (G5.3);
- ``list_memories``     — confirmed project memories (P5).

Mutating (never executed in-chat; they produce HITL action proposals):
- ``propose_search_more`` — bounded refinement, executed after approval.

Deterministic fallbacks live in the caller: the loop advises, gates decide.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from src.services.claim_contradictions import find_contradictions
from src.services.gap_countersearch import run_counter_search

logger = logging.getLogger(__name__)

#: Hard ceiling on LLM tool-selection rounds per chat turn.
MAX_TOOL_ROUNDS = 3


TOOL_SPECS: list[dict[str, str]] = [
    {
        "name": "claims_lookup",
        "description": (
            "Retrieve grounded claims + evidence quotes from the pinned report "
            "corpus. Use for any question about what the reviewed papers found."
        ),
        "parameters": '{"query": string}',
    },
    {
        "name": "counter_search",
        "description": (
            "Run falsification queries for an aspect against OpenAlex/S2/arxiv "
            "and return protocol-bound search health plus any candidate evidence."
        ),
        "parameters": '{"aspect": string}',
    },
    {
        "name": "nearest_work",
        "description": "Closest existing work to an aspect plus fresh (<6 months) activity.",
        "parameters": '{"aspect": string}',
    },
    {
        "name": "gap_card",
        "description": (
            "Actionable card for an aspect: METHOD×DATASET pairs with textual "
            "evidence, metrics, baselines, stakes/feasibility proxies."
        ),
        "parameters": '{"aspect": string}',
    },
    {
        "name": "graph_query",
        "description": "Neighbours of an entity (methods/models/datasets/papers) in the published graph.",
        "parameters": '{"entity_name": string}',
    },
    {
        "name": "find_contradictions",
        "description": "Pairs of valid corpus claims taking opposite stances on a shared subject.",
        "parameters": "{}",
    },
    {
        "name": "list_memories",
        "description": "Confirmed long-term memories for this project.",
        "parameters": "{}",
    },
    {
        "name": "propose_search_more",
        "description": (
            "Propose a bounded extra literature search. NEVER executes by itself: "
            "it creates an action proposal the researcher must approve."
        ),
        "parameters": '{"query": string, "purpose": string}',
    },
]

MUTATING_TOOL_NAMES = {"propose_search_more"}


@dataclass
class ToolObservation:
    tool: str
    ok: bool
    payload: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


def render_tool_catalog() -> str:
    lines = []
    for spec in TOOL_SPECS:
        lines.append(f"- {spec['name']}({spec['parameters']}): {spec['description']}")
    return "\n".join(lines)


def _tokenize(text: str) -> set[str]:
    import re

    return {t for t in re.findall(r"[a-z0-9][a-z0-9\-]{2,}", str(text).casefold())}


class CopilotToolbox:
    """Executes one tool call against project-scoped state. Never mutates."""

    def __init__(
        self,
        *,
        repository: Any,
        project_id: str,
        report: dict[str, Any] | None,
        settings: Any = None,
    ) -> None:
        self._repository = repository
        self._project_id = project_id
        self._report = report or {}
        self._settings = settings
        self._counter_search_cache: dict[str, ToolObservation] = {}

    async def execute(self, name: str, arguments: dict[str, Any]) -> ToolObservation:
        handlers = {
            "claims_lookup": self._claims_lookup,
            "counter_search": self._counter_search,
            "nearest_work": self._nearest_work,
            "gap_card": self._gap_card,
            "graph_query": self._graph_query,
            "find_contradictions": self._find_contradictions,
            "list_memories": self._list_memories,
        }
        handler = handlers.get(name)
        if handler is None:
            return ToolObservation(tool=name, ok=False, error=f"unknown tool {name!r}")
        try:
            return await handler(arguments)
        except Exception as exc:  # noqa: BLE001 - a dead tool is an observation
            logger.warning("copilot_tool_failed tool=%s error=%s", name, exc)
            return ToolObservation(tool=name, ok=False, error=f"{type(exc).__name__}: {exc}")

    async def _claims_lookup(self, args: dict[str, Any]) -> ToolObservation:
        query_tokens = _tokenize(str(args.get("query") or ""))
        scored: list[tuple[float, dict[str, Any]]] = []
        for claim in self._report.get("claims", []):
            if claim.get("validation_status") != "valid":
                continue
            tokens = _tokenize(str(claim.get("text") or ""))
            if not tokens:
                continue
            overlap = len(query_tokens & tokens) / max(1, len(query_tokens))
            if overlap > 0:
                scored.append((overlap, claim))
        scored.sort(key=lambda item: -item[0])
        references = {r["paper_id"]: r for r in self._report.get("references", [])}
        results = []
        for score_value, claim in scored[:5]:
            evidence = (claim.get("evidence") or [{}])[0]
            reference = references.get(evidence.get("paper_id"), {})
            results.append(
                {
                    "claim_id": claim["claim_id"],
                    "text": claim["text"],
                    "quote": evidence.get("quote"),
                    "paper_title": reference.get("title"),
                    "paper_year": reference.get("year"),
                    "citation_marker": f"[claim:{claim['claim_id']}]",
                }
            )
        return ToolObservation(
            tool="claims_lookup",
            ok=True,
            payload={"matches": results, "corpus_size": len(self._report.get("papers", []))},
        )

    async def _counter_search(self, args: dict[str, Any]) -> ToolObservation:
        from src.services.academic_search import AcademicSearchService

        aspect = str(args.get("aspect") or "").strip()
        if not aspect:
            return ToolObservation(tool="counter_search", ok=False, error="aspect required")
        cache_key = " ".join(aspect.casefold().split())
        cached = self._counter_search_cache.get(cache_key)
        if cached is not None:
            return cached
        corpus_ids = {p["paper_id"] for p in self._report.get("papers", [])}
        service = AcademicSearchService()
        try:
            verdict = await run_counter_search({"aspect": aspect}, aspect, corpus_ids, service)
        finally:
            await service.close()
        observation = ToolObservation(
            tool="counter_search",
            ok=True,
            payload={
                "verdict": verdict["verification_status"],
                "attempts": verdict["counter_search_attempts"],
                "candidate_titles": [p.get("title") for p in verdict["counter_evidence_candidates"]],
                "internal_consistency_conflicts": [p.get("title") for p in verdict["internal_consistency_conflicts"]],
                "nearest_titles": [p.get("title") for p in verdict["nearest_papers"]],
                "recent_activity": [p.get("title") for p in verdict["recent_activity_papers"]],
            },
        )
        self._counter_search_cache[cache_key] = observation
        return observation

    async def _nearest_work(self, args: dict[str, Any]) -> ToolObservation:
        observation = await self._counter_search(args)
        if not observation.ok:
            return ToolObservation(tool="nearest_work", ok=False, error=observation.error)
        return ToolObservation(
            tool="nearest_work",
            ok=True,
            payload={
                "verdict": observation.payload.get("verdict"),
                "nearest_titles": observation.payload.get("nearest_titles") or [],
                "fresh_activity": observation.payload.get("recent_activity"),
            },
        )

    async def _gap_card(self, args: dict[str, Any]) -> ToolObservation:
        from src.config import get_settings
        from src.scientific_graph.repository import ScientificGraphRepository
        from src.services.gap_card import build_gap_card

        settings = self._settings or get_settings()
        db_url = settings.product_database_url or settings.database_url
        repository = ScientificGraphRepository(db_url)
        version = repository.latest_published_for_project(project_id=self._project_id)
        if not version:
            return ToolObservation(tool="gap_card", ok=False, error="no published graph")
        entities = repository.entity_snapshots(
            project_id=self._project_id, graph_version_id=version["graph_version_id"]
        )
        edges = repository.edge_snapshots(project_id=self._project_id, graph_version_id=version["graph_version_id"])
        card = build_gap_card(
            {"aspect": str(args.get("aspect") or "")},
            entities,
            edges,
        )
        return ToolObservation(tool="gap_card", ok=True, payload={"card": card})

    async def _graph_query(self, args: dict[str, Any]) -> ToolObservation:
        from src.config import get_settings
        from src.scientific_graph.repository import ScientificGraphRepository

        settings = self._settings or get_settings()
        db_url = settings.product_database_url or settings.database_url
        repository = ScientificGraphRepository(db_url)
        version = repository.latest_published_for_project(project_id=self._project_id)
        if not version:
            return ToolObservation(tool="graph_query", ok=False, error="no published graph")
        entities = repository.entity_snapshots(
            project_id=self._project_id, graph_version_id=version["graph_version_id"]
        )
        edges = repository.edge_snapshots(project_id=self._project_id, graph_version_id=version["graph_version_id"])
        query_tokens = _tokenize(str(args.get("entity_name") or ""))
        by_id = {str(e["entity_id"]): e for e in entities}
        matched = [e for e in entities if query_tokens & _tokenize(str(e.get("snapshot_canonical_name") or ""))]
        neighbourhood: dict[str, list[str]] = {}
        for entity in matched[:3]:
            entity_id = str(entity["entity_id"])
            relations = []
            for edge in edges:
                source = str(edge.get("snapshot_source_entity_id"))
                target = str(edge.get("snapshot_target_entity_id"))
                if entity_id not in (source, target):
                    continue
                other = by_id.get(target if source == entity_id else source)
                if other:
                    relations.append(
                        f"--{edge.get('snapshot_relation_type')}--> {other.get('snapshot_canonical_name')}"
                        if source == entity_id
                        else f"<--{edge.get('snapshot_relation_type')}-- {other.get('snapshot_canonical_name')}"
                    )
            neighbourhood[str(entity.get("snapshot_canonical_name"))] = relations[:12]
        return ToolObservation(tool="graph_query", ok=True, payload={"neighbourhood": neighbourhood})

    async def _find_contradictions(self, _args: dict[str, Any]) -> ToolObservation:
        contradictions = find_contradictions(self._report.get("claims", []))
        return ToolObservation(tool="find_contradictions", ok=True, payload={"contradictions": contradictions})

    async def _list_memories(self, _args: dict[str, Any]) -> ToolObservation:
        items = (
            self._repository.list_memories(self._project_id, status="active")
            if hasattr(self._repository, "list_memories")
            else []
        )
        return ToolObservation(
            tool="list_memories",
            ok=True,
            payload={
                "memories": [{"memory_type": m.get("memory_type"), "content": m.get("content")} for m in items[:8]]
            },
        )
