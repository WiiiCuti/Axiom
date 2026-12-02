"""Axiom compaction module."""

from __future__ import annotations

import logging
from typing import Any

from sqlalchemy import update

from src.db.models import WorkspaceCompaction, WorkspaceMessage
from src.services.repositories.workspace import WorkspaceRepository, canonical_json, new_id, utc_now

logger = logging.getLogger(__name__)


def commit_compaction(
    repository: WorkspaceRepository,
    *,
    conversation_id: str,
    shadowed_seqs: list[int],
    token_before: int,
    token_after: int,
    strategy: str,
    summary_text: str = "",
    strategy_version: int = 1,
) -> str:
    """Durably shadow ``shadowed_seqs``; optionally append the summary turn.

    The summary is persisted as an assistant message whose client_message_id
    is the compaction id (unique per compaction), with meta carrying the
    bracket reference — the prompt view shows the summary in place of the
    shadowed range while the log keeps everything.
    """

    compaction_id = new_id("cmp")
    with repository._write_lock(), repository._connect() as connection:  # noqa: SLF001 - bracketed write
        # Step 1: announce intent first — a crash now leaves a sweepable orphan.
        connection.execute(
            WorkspaceCompaction.__table__.insert().values(
                compaction_id=compaction_id,
                conversation_id=conversation_id,
                summary_memory_id=None,
                shadowed_from_seq=min(shadowed_seqs) if shadowed_seqs else None,
                shadowed_to_seq=max(shadowed_seqs) if shadowed_seqs else None,
                shadowed_seqs_json=canonical_json(sorted(shadowed_seqs)),
                token_before=token_before,
                token_after=token_after,
                strategy=strategy,
                strategy_version=strategy_version,
                status="started",
                started_at=utc_now(),
                ended_at=None,
            )
        )
        # Step 2: shadow — the rows stay, only the prompt view loses them.
        if shadowed_seqs:
            connection.execute(
                update(WorkspaceMessage)
                .where(WorkspaceMessage.conversation_id == conversation_id, WorkspaceMessage.seq.in_(shadowed_seqs))
                .values(surface=False, shadowed_by=compaction_id)
            )
        # Step 3: commit LAST — everything before this line is recoverable.
        connection.execute(
            WorkspaceCompaction.__table__.update()
            .where(WorkspaceCompaction.compaction_id == compaction_id)
            .values(status="committed", ended_at=utc_now())
        )
    if summary_text:
        repository.create_assistant_message(
            conversation_id,
            summary_text,
            message_type="compaction_summary",
            client_message_id=f"cmp:{compaction_id}",
        )
    return compaction_id


def orphaned_compactions(repository: WorkspaceRepository) -> list[dict[str, Any]]:
    """Bracket rows left 'started' by a crash — surface decisions never landed."""

    from sqlalchemy import select

    with repository._connect() as connection:  # noqa: SLF001 - read helper
        rows = (
            connection.execute(select(WorkspaceCompaction.__table__).where(WorkspaceCompaction.status == "started"))
            .mappings()
            .all()
        )
    return [dict(row) for row in rows]
