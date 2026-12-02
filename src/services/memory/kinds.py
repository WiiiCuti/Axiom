"""Declarative behaviour registry for memory types.

Adding a memory type is adding ONE line here — validators, recall ranking and
invalidation all read this table, so nothing else needs a migration or a code
change (upgrade test T3 in docs/design/MEMORY_ARCHITECTURE.md §1).

The API router's hand-written constraints (session memories need a TTL,
decision/reviewer_feedback need evidence) are derived from this registry
instead of being duplicated in the HTTP layer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Scope = Literal["session", "project"]


@dataclass(frozen=True)
class MemoryKind:
    name: str
    scope: Scope
    requires_evidence: bool
    requires_confirmation: bool
    default_ttl: int | None
    recall_weight: float
    invalidate_on: tuple[str, ...]


REGISTRY: dict[str, MemoryKind] = {
    "research_scope": MemoryKind("research_scope", "project", False, True, None, 1.0, ("report_version",)),
    "hypothesis": MemoryKind("hypothesis", "project", False, True, None, 0.9, ("report_version",)),
    "decision": MemoryKind("decision", "project", True, True, None, 0.9, ("report_version",)),
    "reviewer_feedback": MemoryKind("reviewer_feedback", "project", True, False, None, 0.8, ("report_version",)),
    "open_question": MemoryKind("open_question", "project", False, False, None, 0.6, ()),
    "task": MemoryKind("task", "project", False, False, None, 0.5, ()),
    "conversation_summary": MemoryKind("conversation_summary", "session", False, False, None, 0.7, ()),
}


def requires_ttl(memory_type: str) -> bool:
    """Session-scope memories always carry an expiry — derived, not hard-coded."""

    kind = REGISTRY.get(memory_type)
    return kind is not None and kind.scope == "session"


def requires_evidence(memory_type: str) -> bool:
    kind = REGISTRY.get(memory_type)
    return kind is not None and kind.requires_evidence


def known(memory_type: str) -> bool:
    return memory_type in REGISTRY
