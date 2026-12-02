"""Memory layer for the copilot — docs/design/MEMORY_ARCHITECTURE.md.

Three tiers: the append-only event log (owned by the repository since P0),
this derived working-set package, and long-term project memories. Everything
an LLM sees is assembled here, exactly once, with provenance.
"""

from src.services.memory.compaction import commit_compaction, orphaned_compactions
from src.services.memory.context import build_context, render_messages, turns_from_messages
from src.services.memory.contracts import (
    BuiltContext,
    CompactionResult,
    Compactor,
    ContextBlock,
    ConversationTurn,
    MemoryExtractor,
    MemoryProposal,
    MemoryRecall,
    MemoryStore,
    RecalledMemory,
    TokenEstimator,
)
from src.services.memory.kinds import REGISTRY, known, requires_evidence, requires_ttl
from src.services.memory.naive import (
    CharTokenEstimator,
    NoopCompactor,
    PruneCompactor,
    RecencyMemoryRecall,
    RepositoryMemoryStore,
    RuleBasedMemoryExtractor,
)
from src.services.memory.vector import VectorMemoryRecall, build_memory_recall, index_confirmed_memory

__all__ = [
    "REGISTRY",
    "BuiltContext",
    "CharTokenEstimator",
    "CompactionResult",
    "Compactor",
    "ContextBlock",
    "ConversationTurn",
    "MemoryExtractor",
    "MemoryProposal",
    "MemoryRecall",
    "MemoryStore",
    "NoopCompactor",
    "PruneCompactor",
    "RecalledMemory",
    "RecencyMemoryRecall",
    "RepositoryMemoryStore",
    "RuleBasedMemoryExtractor",
    "TokenEstimator",
    "VectorMemoryRecall",
    "build_memory_recall",
    "build_context",
    "commit_compaction",
    "known",
    "index_confirmed_memory",
    "orphaned_compactions",
    "render_messages",
    "requires_evidence",
    "requires_ttl",
    "turns_from_messages",
]
