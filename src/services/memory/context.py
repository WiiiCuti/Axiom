"""The single convergence point for copilot prompts.

Rule (MEMORY_ARCHITECTURE.md §4): ``build_context()`` is the only function
allowed to assemble what an LLM sees, and it returns provenance in the same
call — audit and prompt are born together and cannot drift apart. The drift
guard test enforces that no ``SystemMessage``/``HumanMessage`` for the copilot
is constructed outside this package.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from src.services.memory.contracts import (
    BuiltContext,
    Compactor,
    ContextBlock,
    ConversationTurn,
    MemoryRecall,
    TokenEstimator,
)

# How much of the surface log enters the prompt before compaction is needed.
DEFAULT_HISTORY_TURNS = 10


def _history_text(turns: Sequence[ConversationTurn]) -> str:
    return "\n".join(f"{turn.role}: {turn.text}" for turn in turns if turn.text)


def build_context(
    *,
    query: str,
    system_text: str,
    project_id: str,
    turns: Sequence[ConversationTurn],
    facts_text: str = "",
    facts_artifact_ids: Sequence[str] = (),
    budget: int,
    recall: MemoryRecall,
    compactor: Compactor,
    estimator: TokenEstimator,
    recall_k: int = 5,
) -> BuiltContext:
    """Assemble the working set: system + memory recall + facts + surface log.

    The caller never formats prompts; it receives blocks and provenance. If
    the surface log exceeds ``budget``, the compactor decides which turns the
    model stops seeing (the log itself is never modified here — committing a
    shadow is a separate, explicit act in compaction.py).
    """

    recalled = recall.recall(project_id, query, k=recall_k)
    memory_text = "\n".join(
        f"- [{memory.memory_type}] {memory.content.get('text', memory.content)}" for memory in recalled
    )

    surface_turns = [turn for turn in turns if turn.surface][-DEFAULT_HISTORY_TURNS:]
    compaction_note = ""
    if surface_turns:
        probe = [ContextBlock(kind="history", text=_history_text(surface_turns))]
        if estimator.estimate(probe) > budget:
            result = compactor.compact(turns, budget)
            if result is not None:
                kept_seqs = set(result.shadowed_seqs)
                surface_turns = [t for t in surface_turns if t.seq not in kept_seqs]
                if result.summary_text:
                    compaction_note = result.summary_text

    blocks: list[ContextBlock] = [ContextBlock(kind="system", text=system_text)]
    if memory_text:
        blocks.append(
            ContextBlock(
                kind="memory",
                text=f"Project memory (verified facts and decisions):\n{memory_text}",
                memory_ids=tuple(memory.memory_id for memory in recalled),
            )
        )
    if facts_text:
        blocks.append(ContextBlock(kind="facts", text=facts_text, artifact_ids=tuple(facts_artifact_ids)))
    if compaction_note:
        blocks.append(ContextBlock(kind="compaction", text=f"(Earlier conversation summary)\n{compaction_note}"))
    if surface_turns:
        blocks.append(ContextBlock(kind="history", text=f"Conversation so far:\n{_history_text(surface_turns)}"))
    blocks.append(ContextBlock(kind="query", text=query))

    provenance = {
        "memory_ids_used": sorted({mid for block in blocks for mid in block.memory_ids}),
        "context_artifact_ids": sorted({aid for block in blocks for aid in block.artifact_ids}),
    }
    return BuiltContext(
        blocks=tuple(blocks),
        provenance=provenance,
        token_estimate=estimator.estimate(blocks),
    )


def render_messages(context: BuiltContext) -> list[Any]:
    """Turn a BuiltContext into chat messages — the only such constructor."""

    from langchain_core.messages import HumanMessage, SystemMessage

    system_blocks = [block for block in context.blocks if block.kind in ("system", "memory", "facts", "compaction")]
    user_blocks = [block for block in context.blocks if block.kind in ("history", "query")]

    system_text = "\n\n".join(block.text for block in system_blocks if block.text)
    user_text = "\n\n".join(block.text for block in user_blocks if block.text)
    return [
        SystemMessage(content=system_text),
        HumanMessage(content=user_text),
    ]


def turns_from_messages(messages: Sequence[dict[str, Any]]) -> list[ConversationTurn]:
    """Project repository message rows onto surface turns for build_context."""

    return [
        ConversationTurn(
            seq=row["seq"], role=row["role"], text=row.get("text", ""), surface=bool(row.get("surface", True))
        )
        for row in messages
    ]
