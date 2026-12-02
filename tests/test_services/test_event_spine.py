"""P0 invariant tests: ws_messages is a projection of the ws_events spine.

Locks the invariants from docs/design/MEMORY_ARCHITECTURE.md §7:
- replay determinism — folding the same log twice yields identical rows;
- projection rebuild — ws_messages can be deleted and rebuilt from events;
- per-conversation seq is monotonic and unique.
"""

import pytest

from src.db.models import WorkspaceMessageCitation
from src.services.repositories.workspace import WorkspaceRepository, new_id, utc_now
from tests.database import test_database_url

COMPARISON_FIELDS = (
    "message_id",
    "role",
    "message_type",
    "text",
    "client_message_id",
    "report_version_id",
    "limitations",
    "context_artifact_ids",
    "memory_ids_used",
)


@pytest.fixture
def repository():
    return WorkspaceRepository(test_database_url())


def _conversation(repository: WorkspaceRepository):
    actor = repository.upsert_actor("act_spine_owner", display_name="Spine Owner")
    project = repository.create_project(actor["actor_id"], "Spine project", "spine fixtures")
    conversation, _ = repository.get_or_create_conversation(
        project["project_id"], actor["actor_id"], None, force_new=True
    )
    return project, conversation


def _assistant_payload(text: str = "Grounded answer."):
    return {
        "message_type": "grounded_answer",
        "text": text,
        "report_version_id": None,
        "citations": [],
        "limitations": [{"type": "scope", "detail": "abstract corpus"}],
        "context_artifact_ids": ["rv_placeholder"],
        "memory_ids_used": ["mem_placeholder"],
    }


async def test_message_writes_append_spine_events(repository):
    _, conversation = _conversation(repository)
    conversation_id = conversation["conversation_id"]

    user_row = repository.save_user_message(conversation_id, "cmid-1", "Find papers on X.")
    stored, _ = repository.save_turn(conversation_id, "cmid-2", "Summarize Y.", _assistant_payload())

    events = repository.list_events(conversation_id)
    message_events = [event for event in events if event["event_type"].startswith("message/")]
    assert [event["event_type"] for event in message_events] == [
        "message/user",
        "message/user",
        "message/assistant",
    ]
    assert {event["entity_id"] for event in message_events} >= {user_row["message_id"], stored["message_id"]}
    for event in message_events:
        assert event["conversation_id"] == conversation_id


def test_fold_is_deterministic_and_matches_projection(repository):
    _, conversation = _conversation(repository)
    conversation_id = conversation["conversation_id"]

    repository.save_user_message(conversation_id, "cmid-1", "First question.")
    repository.save_turn(conversation_id, "cmid-2", "Second question.", _assistant_payload())

    first_fold = repository.fold_messages(conversation_id)
    second_fold = repository.fold_messages(conversation_id)
    assert first_fold == second_fold

    projection = repository.list_messages(conversation_id)
    assert len(projection) == len(first_fold) == 3
    for stored, folded in zip(projection, first_fold):
        for field in COMPARISON_FIELDS:
            assert stored[field] == folded[field], f"mismatch on {field}"
    assert sorted(row["seq"] for row in projection) == [1, 2, 3]


def test_rebuild_projection_from_spine_is_lossless(repository):
    _, conversation = _conversation(repository)
    conversation_id = conversation["conversation_id"]

    repository.save_user_message(conversation_id, "cmid-1", "Question before report.")
    stored, _ = repository.save_turn(conversation_id, "cmid-2", "Question after report.", _assistant_payload())

    # Citations are projection-external: attach one directly so the rebuild
    # must prove it snapshots and restores them.
    with repository._connect() as connection:  # noqa: SLF001 - test-only seeding
        connection.execute(
            WorkspaceMessageCitation.__table__.insert().values(
                citation_id=new_id("cit"),
                message_id=stored["message_id"],
                project_id=conversation["project_id"],
                report_version_id="rv_placeholder",
                paper_id="W1",
                evidence_id=None,
                quote="Grounded quote.",
                source_url="https://openalex.org/W1",
                valid=1,
                created_at=utc_now(),
            )
        )

    before_messages = repository.list_messages(conversation_id)
    before_citations = [c for row in before_messages for c in row["citations"]]

    result = repository.rebuild_message_projection(conversation_id)
    assert result["rebuilt_messages"] == 3
    assert result["restored_citations"] == len(before_citations)

    after_messages = repository.list_messages(conversation_id)
    for before, after in zip(before_messages, after_messages):
        for field in COMPARISON_FIELDS:
            assert before[field] == after[field], f"rebuild lost {field}"
    assert [c for row in after_messages for c in row["citations"]] == before_citations


def test_seq_monotonic_across_many_appends(repository):
    _, conversation = _conversation(repository)
    conversation_id = conversation["conversation_id"]

    for index in range(5):
        repository.save_user_message(conversation_id, f"cmid-{index}", f"Question {index}.")

    rows = repository.list_messages(conversation_id)
    assert sorted(row["seq"] for row in rows) == [1, 2, 3, 4, 5]
