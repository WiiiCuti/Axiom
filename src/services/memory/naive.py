"""Axiom naive module."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from src.services.memory.contracts import (
    CompactionResult,
    ContextBlock,
    ConversationTurn,
    MemoryProposal,
    MemoryStatus,
    RecalledMemory,
)
from src.services.memory.kinds import REGISTRY


class CharTokenEstimator:
    """len(text) // 4 — fine for budget prediction, never for accounting."""

    def estimate(self, blocks: Sequence[ContextBlock]) -> int:
        return sum(max(1, len(block.text) // 4) for block in blocks if block.text)


class RecencyMemoryRecall:
    """Active memories, newest first, weighted by kind importance."""

    def __init__(self, repository: Any) -> None:
        self._repository = repository

    def recall(self, project_id: str, query: str, k: int = 5) -> list[RecalledMemory]:
        memories = self._repository.list_memories(project_id, include_inactive=False)
        scored: list[RecalledMemory] = []
        for memory in memories:
            if memory.get("status") != "active":
                continue
            weight = REGISTRY.get(memory.get("memory_type", ""))
            if weight is None:
                continue
            scored.append(
                RecalledMemory(
                    memory_id=memory["memory_id"],
                    memory_type=memory["memory_type"],
                    content=memory.get("content", {}),
                    score=weight.recall_weight,
                )
            )
        scored.sort(key=lambda item: (-item.score, item.memory_id))
        return scored[:k]


class NoopCompactor:
    """Never compacts — the derived view simply keeps the newest turns."""

    def compact(self, turns: Sequence[ConversationTurn], budget: int) -> CompactionResult | None:
        return None


class PruneCompactor:
    """Drop the oldest turns until the remaining surface fits the budget.

    Stateless and model-free: a safe first strategy that already prevents
    context overflow. The rows stay in the log; only the prompt view shrinks.
    """

    def __init__(self, estimator: Any) -> None:
        self._estimator = estimator

    def compact(self, turns: Sequence[ConversationTurn], budget: int) -> CompactionResult | None:
        surface = [turn for turn in turns if turn.surface]
        if len(surface) <= 1:
            return None

        def _cost(items: Sequence[ConversationTurn]) -> int:
            return sum(max(1, len(turn.text) // 4) for turn in items)

        total = _cost(surface)
        if total <= budget:
            return None
        kept = list(surface)
        dropped: list[ConversationTurn] = []
        while kept and _cost(kept) > budget and len(kept) > 1:
            dropped.append(kept.pop(0))
        if not dropped:
            return None
        return CompactionResult(
            summary_text="",
            shadowed_seqs=tuple(turn.seq for turn in dropped),
            token_before=total,
            token_after=_cost(kept),
        )


class RepositoryMemoryStore:
    """Adapter over WorkspaceRepository's existing memory CRUD — schema unchanged."""

    def __init__(self, repository: Any) -> None:
        self._repository = repository

    def put(
        self,
        proposal: MemoryProposal,
        *,
        project_id: str,
        created_by: str,
        conversation_id: str | None = None,
    ) -> dict[str, Any]:
        data: dict[str, Any] = {
            "project_id": project_id,
            "created_by": created_by,
            "memory_type": proposal.memory_type,
            "content": proposal.content,
            "evidence_ids": proposal.evidence_ids,
            "report_version_id": proposal.report_version_id,
            "status": "proposed",
        }
        if conversation_id or proposal.scope == "session":
            data["conversation_id"] = conversation_id
            data["ttl_seconds"] = proposal.ttl_seconds
        return self._repository.create_memory(data)

    def search(self, project_id: str, **filters: Any) -> list[dict[str, Any]]:
        return self._repository.list_memories(project_id, **filters)

    def transition(self, project_id: str, memory_id: str, to: MemoryStatus, actor: str) -> dict[str, Any] | None:
        if to == "active":
            return self._repository.confirm_memory(project_id, memory_id, actor)
        if to == "deleted":
            self._repository.delete_memory(project_id, memory_id)
            return None
        raise ValueError(f"Unsupported transition to {to!r} via repository store; use supersede_memory directly")


class RuleBasedMemoryExtractor:
    """Deterministic proposal mining from a finished turn (P5, G5.2).

    The improvement plan's anti-scope forbids a new free agent before G4, so
    proposals are pattern-matched from the user's own words — never invented
    by a model. Every proposal is born status='proposed'; activation stays a
    human act in the review UI. Unknown phrasings produce nothing: silence is
    honest, a wrong memory poisons every later context build.
    """

    TASK_MARKERS = (
        "todo",
        "lần sau",
        "next time",
        "ghi nhớ",
        "nhớ giúp",
        "remember to",
        "nhớ là",
        "cần làm",
        "tiếp theo hãy",
        "make sure to",
        "don't forget",
        "hãy nhớ",
        "cần nhớ",
        "nhớ rằng",
    )
    SCOPE_MARKERS = ("phạm vi nghiên cứu", "research scope", "trọng tâm là", "focus on")
    MAX_TEXT_CHARS = 280

    def __init__(self, max_proposals: int = 3) -> None:
        self._max_proposals = max_proposals

    def extract(self, turns: Sequence[ConversationTurn]) -> list[MemoryProposal]:
        proposals: list[MemoryProposal] = []
        for index, turn in enumerate(turns):
            if turn.role != "user" or not turn.text.strip():
                continue
            lowered = turn.text.casefold()
            reply = next((later for later in turns[index + 1 :] if later.role == "assistant"), None)
            memory_type: str | None = None
            if any(marker in lowered for marker in self.TASK_MARKERS):
                memory_type = "task"
            elif any(marker in lowered for marker in self.SCOPE_MARKERS):
                memory_type = "research_scope"
            elif lowered.rstrip().endswith("?") and (reply is None or not reply.text.strip()):
                # An unanswered question is worth remembering; an answered one is not.
                memory_type = "open_question"
            if memory_type is None:
                continue
            proposals.append(
                MemoryProposal(
                    memory_type=memory_type,
                    scope="project",
                    content={"text": turn.text.strip()[: self.MAX_TEXT_CHARS]},
                    evidence_ids=[f"seq:{turn.seq}"],
                    source_message_id=f"seq:{turn.seq}",
                )
            )
        return proposals[: self._max_proposals]
