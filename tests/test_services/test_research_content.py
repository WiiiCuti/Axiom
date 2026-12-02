from __future__ import annotations

import json

import pytest
from sqlalchemy import select, update

from src.db.research_models import ResearchCorpusPaper, ScientificPaperChunk, ScientificPaperContent
from src.db.session import session_scope
from src.services.repositories.research_corpus import ResearchContentRepository
from src.services.repositories.workspace import WorkspaceRepository


def _project_context(database_url: str) -> tuple[str, str]:
    projects = WorkspaceRepository(database_url)
    actor_id = "researcher_content_test"
    projects.upsert_actor(actor_id, display_name="Content Test")
    project = projects.create_project(actor_id, "Durable content", "Research content persistence test")
    return actor_id, project["project_id"]


def test_persist_public_content_is_idempotent_and_creates_chunks(postgres_test_url: str):
    actor_id, project_id = _project_context(postgres_test_url)
    repository = ResearchContentRepository(postgres_test_url)
    paper = {
        "paper_id": "W_durable_content",
        "title": "Durable research content",
        "authors": ["Researcher"],
        "year": 2026,
        "url": "https://openalex.org/W_durable_content",
        "abstract": "A public abstract.",
        "is_open_access": True,
    }

    first = repository.persist_public_content(
        project_id=project_id,
        actor_id=actor_id,
        paper=paper,
        text="First paragraph of durable full text.\n\nSecond paragraph with evidence.",
        source_url="https://example.test/paper.pdf",
        source_type="oa_pdf",
        parser_name="test_parser",
        parser_version="1",
    )
    second = repository.persist_public_content(
        project_id=project_id,
        actor_id=actor_id,
        paper=paper,
        text="First paragraph of durable full text.\n\nSecond paragraph with evidence.",
        source_url="https://example.test/paper.pdf",
        source_type="oa_pdf",
        parser_name="test_parser",
        parser_version="1",
    )

    assert first["created"] is True
    assert second["created"] is False
    assert first["content_id"] == second["content_id"]
    assert first["content_policy_id"] == second["content_policy_id"]
    assert first["chunk_ids"]
    with session_scope(postgres_test_url) as session:
        chunks = (
            session.execute(select(ScientificPaperChunk).where(ScientificPaperChunk.content_id == first["content_id"]))
            .scalars()
            .all()
        )
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    assert all(chunk.char_end > chunk.char_start for chunk in chunks)


def test_list_all_project_content_returns_active_content_with_scope(postgres_test_url: str):
    actor_id, project_id = _project_context(postgres_test_url)
    repository = ResearchContentRepository(postgres_test_url)
    for paper_id, text, scope in (
        ("W_all_full", "Full text evidence.", "full_text"),
        ("W_all_abstract", "Abstract evidence.", "abstract"),
    ):
        repository.persist_public_content(
            project_id=project_id,
            actor_id=actor_id,
            paper={"paper_id": paper_id, "title": paper_id, "url": f"https://example.test/{paper_id}"},
            text=text,
            source_url=f"https://example.test/{paper_id}.pdf",
            source_type="oa_pdf",
            content_scope=scope,
        )

    rows = repository.list_all_project_content(project_id=project_id)

    assert {(row["paper_id"], row["content_scope"]) for row in rows} == {
        ("W_all_full", "full_text"),
        ("W_all_abstract", "abstract"),
    }
    assert all({"content_id", "content_policy_id", "content_hash"} <= row.keys() for row in rows)


def test_persisted_chunks_retain_parser_section_and_page_metadata(postgres_test_url: str):
    actor_id, project_id = _project_context(postgres_test_url)
    repository = ResearchContentRepository(postgres_test_url)
    repository.chunk_chars = 12
    repository.chunk_overlap_chars = 0
    text = "Introtext.\n\nExperiment evidence."

    saved = repository.persist_public_content(
        project_id=project_id,
        actor_id=actor_id,
        paper={
            "paper_id": "W_sectioned_content",
            "title": "Sectioned durable research content",
            "url": "https://openalex.org/W_sectioned_content",
            "is_open_access": True,
        },
        text=text,
        source_url="https://example.test/sectioned.pdf",
        source_type="oa_pdf",
        section_spans=[
            {"section_name": "Introduction", "char_start": 0, "char_end": 10, "page_start": 1, "page_end": 1},
            {"section_name": "Experiments", "char_start": 12, "char_end": len(text), "page_start": 2, "page_end": 2},
        ],
    )

    with session_scope(postgres_test_url) as session:
        chunks = list(
            session.execute(
                select(ScientificPaperChunk)
                .where(ScientificPaperChunk.content_id == saved["content_id"])
                .order_by(ScientificPaperChunk.chunk_index)
            ).scalars()
        )
    assert (chunks[0].section_name, chunks[0].page_start, chunks[0].page_end) == ("Introduction", 1, 1)
    assert {(chunk.section_name, chunk.page_start, chunk.page_end) for chunk in chunks[1:]} == {
        ("Experiments", 2, 2),
    }


def test_finalized_content_core_fields_are_immutable(postgres_test_url: str):
    actor_id, project_id = _project_context(postgres_test_url)
    repository = ResearchContentRepository(postgres_test_url)
    saved = repository.persist_public_content(
        project_id=project_id,
        actor_id=actor_id,
        paper={
            "paper_id": "W_immutable_content",
            "title": "Immutable research content",
            "url": "https://openalex.org/W_immutable_content",
            "is_open_access": True,
        },
        text="Original durable text.",
        source_url="https://example.test/immutable.pdf",
        source_type="oa_pdf",
    )

    with pytest.raises(Exception, match="finalized scientific content is immutable"):
        with session_scope(postgres_test_url) as session:
            session.execute(
                update(ScientificPaperContent)
                .where(ScientificPaperContent.content_id == saved["content_id"])
                .values(normalized_text="A mutation must create a new content artifact.")
            )


def test_exploratory_import_seals_validated_report_membership(postgres_test_url: str):
    actor_id, project_id = _project_context(postgres_test_url)
    repository = ResearchContentRepository(postgres_test_url)
    report_version = WorkspaceRepository(postgres_test_url).create_report_version(
        project_id, {"papers": []}, actor_id, "exploratory import test"
    )
    corpus = repository.import_exploratory_report(
        project_id=project_id,
        actor_id=actor_id,
        report_version_id=report_version["report_version_id"],
        report={
            "papers": [
                {
                    "paper_id": "W_exploratory_1",
                    "title": "Exploratory evidence",
                    "authors": ["Researcher"],
                    "year": 2026,
                    "url": "https://openalex.org/W_exploratory_1",
                    "abstract": "A validated abstract for the exploratory corpus.",
                    "review_status": "valid",
                },
                {"paper_id": "W_excluded", "title": "Excluded", "review_status": "invalid"},
            ]
        },
    )

    assert corpus["status"] == "ready"
    assert corpus["included_count"] == 1
    with pytest.raises(Exception, match="sealed corpus membership is immutable"):
        with session_scope(postgres_test_url) as session:
            session.execute(
                update(ResearchCorpusPaper)
                .where(ResearchCorpusPaper.corpus_version_id == corpus["corpus_version_id"])
                .values(review_status="invalid")
            )


def test_corpus_chunks_returns_only_the_content_pinned_in_its_corpus(postgres_test_url: str):
    actor_id, project_id = _project_context(postgres_test_url)
    repository = ResearchContentRepository(postgres_test_url)
    report_version = WorkspaceRepository(postgres_test_url).create_report_version(
        project_id,
        {"papers": []},
        actor_id,
        "corpus chunk join test",
    )
    corpus = repository.import_exploratory_report(
        project_id=project_id,
        actor_id=actor_id,
        report_version_id=report_version["report_version_id"],
        report={
            "papers": [
                {
                    "paper_id": "W_pinned",
                    "title": "Pinned corpus paper",
                    "url": "https://example.test/pinned",
                    "abstract": "Pinned evidence.",
                    "review_status": "valid",
                }
            ]
        },
    )
    repository.persist_public_content(
        project_id=project_id,
        actor_id=actor_id,
        paper={"paper_id": "W_unrelated", "title": "Unrelated content", "url": "https://example.test/other"},
        text="This content is not a member of the corpus.",
        source_url="https://example.test/other.pdf",
        source_type="oa_pdf",
    )

    chunks = repository.corpus_chunks(
        project_id=project_id,
        corpus_version_id=corpus["corpus_version_id"],
    )

    assert [(chunk["paper_id"], chunk["chunk_text"]) for chunk in chunks] == [
        ("W_pinned", "Pinned evidence."),
    ]


def test_persist_public_content_records_licence_metadata(postgres_test_url: str):
    """G1.2 — licence rides the paper record into content metadata at ingest."""
    actor_id, project_id = _project_context(postgres_test_url)
    repository = ResearchContentRepository(postgres_test_url)
    paper = {
        "paper_id": "W_license_content",
        "title": "Licensed research content",
        "authors": ["Researcher"],
        "year": 2026,
        "url": "https://openalex.org/W_license_content",
        "abstract": "A public abstract.",
        "is_open_access": True,
        "source": "openalex",
        "license": "cc-by",
    }
    durable = repository.persist_public_content(
        project_id=project_id,
        actor_id=actor_id,
        paper=paper,
        text="Full text of a creative-commons licensed paper.",
        source_url="https://example.org/licensed.pdf",
        source_type="oa_pdf",
        content_scope="full_text",
    )
    with session_scope(postgres_test_url) as session:
        raw = session.execute(
            select(ScientificPaperContent.license_metadata_json).where(
                ScientificPaperContent.content_id == durable["content_id"]
            )
        ).scalar_one()
    meta = raw if isinstance(raw, dict) else json.loads(raw)
    assert meta == {"license": "cc-by", "source": "openalex"}
