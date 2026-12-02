"""P3 memory-layer invariant tests — MEMORY_ARCHITECTURE.md §7.

1. Replay determinism — build_context over the same inputs twice is identical.
2. Shadow lossless — after commit_compaction the log still folds to the same
   rows; only the surface flag changed.
3. Crash bracket — an orphan 'started' row is detectable and changed nothing.
4. Provenance match — memory_ids_used equals exactly what the memory blocks carry.
5. Seam swap — fake recall/compactor/estimator run through the same core.
6. Registry completeness — kinds cover the memory types the API accepts.
7. Drift guard — no copilot prompt is assembled outside src/services/memory/.
"""

from pathlib import Path

import pytest

from src.services.memory import (
    REGISTRY,
    CharTokenEstimator,
    NoopCompactor,
    PruneCompactor,
    RecencyMemoryRecall,
    RepositoryMemoryStore,
    build_context,
    commit_compaction,
    known,
    orphaned_compactions,
    render_messages,
    requires_evidence,
    requires_ttl,
    turns_from_messages,
)
from src.services.memory.contracts import CompactionResult, ConversationTurn, RecalledMemory
from src.services.repositories.workspace import WorkspaceRepository
from tests.database import test_database_url


class _FakeRecall:
    def __init__(self, items: list[RecalledMemory]) -> None:
        self.items = items

    def recall(self, project_id: str, query: str, k: int) -> list[RecalledMemory]:
        return self.items[:k]


class _FakeCompactor:
    def __init__(self, result: CompactionResult | None) -> None:
        self.result = result

    def compact(self, turns, budget):
        return self.result


def _turns(*texts: str) -> list[ConversationTurn]:
    return [
        ConversationTurn(seq=index + 1, role="user" if index % 2 == 0 else "assistant", text=text)
        for index, text in enumerate(texts)
    ]


def _build(recall=None, compactor=None, budget: int = 1000):
    return build_context(
        query="What methods were compared?",
        system_text="You are a grounded research assistant.",
        project_id="prj_test",
        turns=_turns("first question", "first answer", "second question"),
        facts_text="- [claim:c1] Claim: A beats B.",
        facts_artifact_ids=["c1"],
        budget=budget,
        recall=recall
        or _FakeRecall(
            [
                RecalledMemory(
                    memory_id="mem1", memory_type="research_scope", content={"text": "scope: RCTs only"}, score=1.0
                )
            ]
        ),
        compactor=compactor or NoopCompactor(),
        estimator=CharTokenEstimator(),
    )


def test_replay_determinism():
    first = _build()
    second = _build()
    assert first == second
    assert first.token_estimate == second.token_estimate


def test_provenance_matches_memory_blocks_exactly():
    built = _build()
    block_memory_ids = {mid for block in built.blocks for mid in block.memory_ids}
    assert set(built.provenance["memory_ids_used"]) == block_memory_ids == {"mem1"}
    assert built.provenance["context_artifact_ids"] == ["c1"]


def test_render_messages_places_blocks_in_system_and_user():
    built = _build()
    messages = render_messages(built)
    assert len(messages) == 2
    system_text = messages[0].content
    user_text = messages[1].content
    assert "grounded research assistant" in system_text
    assert "scope: RCTs only" in system_text  # memory block renders into system
    assert "[claim:c1] Claim: A beats B." in system_text  # facts render into system
    assert "What methods were compared?" in user_text
    assert "second question" in user_text  # history renders into user


def test_seam_swap_changes_behavior_without_core_changes():
    heavy = _FakeCompactor(
        CompactionResult(
            summary_text="Early turns about setup.", shadowed_seqs=(1, 2), token_before=100, token_after=20
        )
    )
    # Small budget forces the compaction path; the fake decides what to shadow.
    built = _build(compactor=heavy, budget=10)
    history = next(block for block in built.blocks if block.kind == "history")
    assert "first question" not in history.text  # shadowed by the fake compactor
    assert "second question" in history.text
    assert any(block.kind == "compaction" for block in built.blocks)


def test_prune_compactor_drops_oldest_to_fit():
    turns = _turns(*[f"turn number {i} with some padding text" for i in range(8)])
    compactor = PruneCompactor(CharTokenEstimator())
    result = compactor.compact(turns, budget=20)
    assert result is not None
    assert result.shadowed_seqs == tuple(range(1, 7))  # keeps the last two turns
    assert result.token_after <= 20


def test_registry_covers_all_contract_kinds():
    assert set(REGISTRY) == {
        "research_scope",
        "hypothesis",
        "decision",
        "reviewer_feedback",
        "open_question",
        "task",
        "conversation_summary",
    }
    assert requires_evidence("decision") and requires_evidence("reviewer_feedback")
    assert not requires_evidence("open_question")
    assert requires_ttl("conversation_summary")
    assert known("task") and not known("invented_type")


@pytest.fixture
def repository():
    return WorkspaceRepository(test_database_url())


def _conversation(repository: WorkspaceRepository):
    actor = repository.upsert_actor("act_mem_owner", display_name="Memory Owner")
    project = repository.create_project(actor["actor_id"], "Memory project", "memory fixtures")
    conversation, _ = repository.get_or_create_conversation(
        project["project_id"], actor["actor_id"], None, force_new=True
    )
    return project, conversation


def test_recency_recall_returns_only_active_memories(repository):
    project, _ = _conversation(repository)
    store = RepositoryMemoryStore(repository)
    from src.services.memory.contracts import MemoryProposal

    active = store.put(
        MemoryProposal(memory_type="open_question", scope="project", content={"text": "Why no rural cohorts?"}),
        project_id=project["project_id"],
        created_by="act_mem_owner",
    )
    confirmed = repository.confirm_memory(project["project_id"], active["memory_id"], "act_mem_owner")
    assert confirmed["status"] == "active"

    still_proposed = store.put(
        MemoryProposal(memory_type="task", scope="project", content={"text": "draft related work"}),
        project_id=project["project_id"],
        created_by="act_mem_owner",
    )
    assert still_proposed["status"] == "proposed"

    recalled = RecencyMemoryRecall(repository).recall(project["project_id"], "rural cohorts", k=5)
    ids = [item.memory_id for item in recalled]
    assert active["memory_id"] in ids
    assert still_proposed["memory_id"] not in ids


def test_commit_compaction_shadows_without_losing_rows(repository):
    project, conversation = _conversation(repository)
    conversation_id = conversation["conversation_id"]
    repository.save_user_message(conversation_id, "cm-1", "turn one")
    repository.save_user_message(conversation_id, "cm-2", "turn two")
    repository.save_user_message(conversation_id, "cm-3", "turn three")

    before = repository.list_messages(conversation_id)
    compaction_id = commit_compaction(
        repository,
        conversation_id=conversation_id,
        shadowed_seqs=[1, 2],
        token_before=100,
        token_after=30,
        strategy="prune",
    )

    after = repository.list_messages(conversation_id)
    assert len(after) == 3  # nothing deleted — shadow ≠ delete
    by_seq = {row["seq"]: row for row in after}
    assert by_seq[1]["surface"] is False and by_seq[1]["shadowed_by"] == compaction_id
    assert by_seq[2]["surface"] is False
    assert by_seq[3]["surface"] is True and by_seq[3]["shadowed_by"] is None

    # Fold is unaffected: the spine events still replay to identical rows.
    folded = repository.fold_messages(conversation_id)
    assert len(folded) == 3
    assert [item["text"] for item in folded] == [row["text"] for row in before]

    surface_turns = [t for t in turns_from_messages(after) if t.surface]
    assert [t.seq for t in surface_turns] == [3]


def test_crash_bracket_orphan_is_detectable(repository):
    project, conversation = _conversation(repository)
    conversation_id = conversation["conversation_id"]
    repository.save_user_message(conversation_id, "cm-1", "only turn")

    # Simulate a crash between 'started' and 'committed': insert the bracket
    # directly without running the shadow step.
    from src.db.models import WorkspaceCompaction
    from src.services.repositories.workspace import canonical_json, new_id, utc_now

    with repository._connect() as connection:  # noqa: SLF001 - crash simulation
        connection.execute(
            WorkspaceCompaction.__table__.insert().values(
                compaction_id=new_id("cmp"),
                conversation_id=conversation_id,
                shadowed_seqs_json=canonical_json([1]),
                strategy="prune",
                strategy_version=1,
                status="started",
                started_at=utc_now(),
            )
        )

    orphans = orphaned_compactions(repository)
    assert len(orphans) == 1
    assert orphans[0]["conversation_id"] == conversation_id

    # The orphan changed nothing: surface and fold are intact.
    rows = repository.list_messages(conversation_id)
    assert all(row["surface"] is True for row in rows)
    assert len(repository.fold_messages(conversation_id)) == 1


def test_drift_guard_no_prompt_assembly_outside_memory_package():
    """build_context is the only prompt constructor — grep-enforced (§4)."""
    root = Path(__file__).resolve().parents[2]
    forbidden = [
        root / "src" / "services" / "workspace.py",
        root / "src" / "api" / "routers" / "workspace.py",
    ]
    offenders = []
    for path in forbidden:
        content = path.read_text(encoding="utf-8")
        if "SystemMessage(" in content or "HumanMessage(" in content:
            offenders.append(path.relative_to(root))
    assert offenders == [], f"Prompt assembly drifted outside src/services/memory/: {offenders}"
