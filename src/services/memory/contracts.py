"""Memory layer seams — docs/design/MEMORY_ARCHITECTURE.md §4.

Five Protocols and one convergence point (``build_context`` in context.py).
The invariants these seams protect:

1. ``ws_events`` is the only source of truth; messages are a projection.
2. Only ``build_context()`` may assemble what an LLM sees.
3. Recording an event ≠ showing it to the model (``surface`` separates them).
4. Compaction replaces views, never deletes rows — every error is reversible.
5. Long-term memory always carries provenance and a lifecycle.

Every seam is a Protocol so implementations (naive → vector → graph recall,
prune → summary compaction, repository → MCP store) swap without touching the
core or the call sites.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

MemoryStatus = Literal["proposed", "active", "stale", "superseded", "expired", "deleted"]


@dataclass(frozen=True)
class ContextBlock:
    """One prompt fragment plus where it came from.

    ``memory_ids`` / ``artifact_ids`` are the provenance of this exact block;
    build_context aggregates them into BuiltContext.provenance so audit and
    prompt can never disagree.
    """

    kind: Literal["system", "history", "memory", "facts", "query", "compaction"]
    text: str
    memory_ids: tuple[str, ...] = ()
    artifact_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class BuiltContext:
    """What the LLM sees plus the provenance audit needs — born together."""

    blocks: tuple[ContextBlock, ...]
    provenance: dict[str, list[str]]
    token_estimate: int


class TokenEstimator(Protocol):
    """TokenEstimator component."""

    def estimate(self, blocks: Sequence[ContextBlock]) -> int: ...


@dataclass(frozen=True)
class ConversationTurn:
    """A surface-eligible projection row, already reduced to what prompts need."""

    seq: int
    role: str
    text: str
    surface: bool = True


@dataclass(frozen=True)
class CompactionResult:
    """What one compaction pass produced. ``shadowed_seqs`` is authoritative."""

    summary_text: str
    shadowed_seqs: tuple[int, ...]
    token_before: int
    token_after: int


class Compactor(Protocol):
    """Shrink the surface. Returns None when there is nothing worth doing."""

    def compact(self, turns: Sequence[ConversationTurn], budget: int) -> CompactionResult | None: ...


@dataclass(frozen=True)
class RecalledMemory:
    memory_id: str
    memory_type: str
    content: dict[str, Any]
    score: float


class MemoryRecall(Protocol):
    """MemoryRecall component."""

    def recall(self, project_id: str, query: str, k: int) -> list[RecalledMemory]: ...


@dataclass(frozen=True)
class MemoryProposal:
    """Extractor output — always status='proposed', never auto-activated."""

    memory_type: str
    scope: Literal["session", "project"]
    content: dict[str, Any]
    evidence_ids: list[str] = field(default_factory=list)
    report_version_id: str | None = None
    source_message_id: str | None = None
    ttl_seconds: int | None = None


class MemoryExtractor(Protocol):
    """Propose memories from a finished turn. Confirmation is a human act."""

    def extract(self, turns: Sequence[ConversationTurn]) -> list[MemoryProposal]: ...


class MemoryStore(Protocol):
    """MemoryStore component."""

    def put(
        self,
        proposal: MemoryProposal,
        *,
        project_id: str,
        created_by: str,
        conversation_id: str | None = None,
    ) -> dict[str, Any]: ...

    def search(self, project_id: str, **filters: Any) -> list[dict[str, Any]]: ...

    def transition(self, project_id: str, memory_id: str, to: MemoryStatus, actor: str) -> dict[str, Any] | None: ...
