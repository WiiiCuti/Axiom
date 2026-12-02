from __future__ import annotations

import pytest
from sqlalchemy import select

from src.db.research_models import (
    ResearchCorpusPaper,
    ResearchCorpusVersion,
    ResearchWorkflowJob,
    ScientificPaperChunk,
)
from src.db.session import session_scope
from src.services.axiom_corpus_bridge import AxiomCorpusBridge
from src.services.paper_ingestion import _detect_sections
from src.services.repositories.reviews import JobRepository
from src.services.repositories.workspace import WorkspaceRepository


def test_detect_sections_labels_markdown_headings() -> None:
    spans = _detect_sections("# Abstract\ntext\n## Methods\nbody\n### Future Work\nfuture")

    assert [span["section_name"] for span in spans] == ["abstract", "methods", "future work"]


@pytest.mark.asyncio
async def test_bridge_seals_full_text_corpus_and_enqueues_graph(postgres_test_url: str) -> None:
    actor_id = "axiom_bridge_actor"
    projects = WorkspaceRepository(postgres_test_url)
    projects.upsert_actor(actor_id, display_name="Bridge Actor")
    project = projects.create_project(actor_id, "Bridge project", "integration")
    paper = {
        "paper_id": "W_bridge",
        "title": "Bridge Evidence",
        "authors": ["Researcher"],
        "year": 2026,
        "url": "https://example.test/W_bridge",
        "pdf_url": "https://example.test/W_bridge.pdf",
        "abstract": "A short abstract.",
        "is_open_access": True,
    }

    result = await AxiomCorpusBridge(postgres_test_url).seal_and_enqueue(
        project_id=project["project_id"],
        actor_id=actor_id,
        axiom_job_id="job_bridge",
        papers=[paper],
        markdown_by_paper_id={
            "W_bridge": "# Abstract\nA short abstract.\n## Methods\nMethod Alpha was evaluated.\n## Future Work\nTest Dataset Beta.",
        },
    )

    with session_scope(postgres_test_url) as session:
        corpus = session.get(ResearchCorpusVersion, result["corpus_version_id"])
        graph_job = session.get(ResearchWorkflowJob, result["corpus_build_job_id"])
        members = (
            session.execute(
                select(ResearchCorpusPaper).where(ResearchCorpusPaper.corpus_version_id == result["corpus_version_id"])
            )
            .scalars()
            .all()
        )
        chunks = (
            session.execute(
                select(ScientificPaperChunk).where(ScientificPaperChunk.content_id == members[0].content_id)
            )
            .scalars()
            .all()
        )

    assert corpus is not None
    assert corpus.project_id == project["project_id"]
    assert corpus.origin == "exploratory_import"
    assert corpus.content_scope == "full_text"
    assert corpus.queryable is True
    assert len(members) == 1
    assert members[0].content_scope == "full_text"
    assert chunks
    assert {chunk.section_name for chunk in chunks}.issubset({"abstract", "methods", "future work"})
    assert graph_job is not None
    assert graph_job.job_type == "graph_build"
    assert graph_job.status == "queued"
    assert graph_job.input_json["corpus_version_id"] == result["corpus_version_id"]

    report = projects.create_report_version(
        project["project_id"], {"papers": [paper]}, actor_id, "integration", job_id="job_bridge"
    )
    conversation = projects.create_conversation(project["project_id"], actor_id, report["report_version_id"])
    chat_job_id = "job_bridge_chat"
    jobs = JobRepository(postgres_test_url)
    jobs.create_job(chat_job_id, actor_id, "researcher", "What does the corpus say?", 10)
    projects.link_review_job(
        project["project_id"], chat_job_id, actor_id, "project_review", conversation_id=conversation["conversation_id"]
    )
    claimed = dict(jobs.claim_queued_jobs(worker_id="test-worker"))
    assert claimed[chat_job_id]["corpus_version_id"] == result["corpus_version_id"]


@pytest.mark.asyncio
async def test_bridge_drops_one_paper_on_persist_failure_instead_of_the_whole_corpus(
    postgres_test_url: str,
) -> None:
    """Two source records for the same publication share a DOI; the global
    scientific_papers table allows only one paper_id per doi_normalized, and
    ON CONFLICT (paper_id) in _upsert_paper doesn't cover that second index.
    Losing the second paper is fine — losing the whole corpus is not.
    """
    actor_id = "axiom_bridge_doi_collision_actor"
    projects = WorkspaceRepository(postgres_test_url)
    projects.upsert_actor(actor_id, display_name="Bridge DOI Collision Actor")
    project = projects.create_project(actor_id, "Bridge DOI collision project", "integration")
    shared_doi = "10.1000/doi-collision"
    paper_a = {
        "paper_id": "W_doi_a",
        "title": "Same paper via OpenAlex",
        "authors": ["Researcher"],
        "year": 2026,
        "doi": shared_doi,
        "url": "https://example.test/W_doi_a",
        "abstract": "Abstract A.",
        "is_open_access": True,
    }
    paper_b = {
        "paper_id": "s2:doi_b",
        "title": "Same paper via Semantic Scholar",
        "authors": ["Researcher"],
        "year": 2026,
        "doi": shared_doi,
        "url": "https://example.test/s2_doi_b",
        "abstract": "Abstract B.",
        "is_open_access": True,
    }

    result = await AxiomCorpusBridge(postgres_test_url).seal_and_enqueue(
        project_id=project["project_id"],
        actor_id=actor_id,
        axiom_job_id="job_doi_collision",
        papers=[paper_a, paper_b],
        markdown_by_paper_id={},
    )

    with session_scope(postgres_test_url) as session:
        corpus = session.get(ResearchCorpusVersion, result["corpus_version_id"])
        members = (
            session.execute(
                select(ResearchCorpusPaper).where(ResearchCorpusPaper.corpus_version_id == result["corpus_version_id"])
            )
            .scalars()
            .all()
        )

    assert corpus is not None
    assert corpus.status == "ready"
    assert [member.paper_id for member in members] == ["W_doi_a"]


@pytest.mark.asyncio
async def test_bridge_reuses_the_same_corpus_and_graph_job(postgres_test_url: str) -> None:
    actor_id = "axiom_bridge_retry_actor"
    projects = WorkspaceRepository(postgres_test_url)
    projects.upsert_actor(actor_id, display_name="Bridge Retry Actor")
    project = projects.create_project(actor_id, "Bridge retry", "integration")
    kwargs = {
        "project_id": project["project_id"],
        "actor_id": actor_id,
        "axiom_job_id": "job_bridge_retry",
        "papers": [
            {
                "paper_id": "W_bridge_retry",
                "title": "Retry Evidence",
                "url": "https://example.test/retry",
                "abstract": "An abstract.",
                "is_open_access": True,
            }
        ],
        "markdown_by_paper_id": {},
    }
    bridge = AxiomCorpusBridge(postgres_test_url)

    first = await bridge.seal_and_enqueue(**kwargs)
    second = await bridge.seal_and_enqueue(**kwargs)

    assert second == first
    with session_scope(postgres_test_url) as session:
        corpus_count = (
            session.execute(
                select(ResearchCorpusVersion).where(ResearchCorpusVersion.project_id == project["project_id"])
            )
            .scalars()
            .all()
        )
    assert len(corpus_count) == 1


@pytest.mark.asyncio
async def test_bridge_accumulates_active_project_content_into_each_new_corpus(postgres_test_url: str) -> None:
    actor_id = "axiom_bridge_accumulate_actor"
    projects = WorkspaceRepository(postgres_test_url)
    projects.upsert_actor(actor_id, display_name="Bridge Accumulate Actor")
    project = projects.create_project(actor_id, "Bridge accumulate", "integration")
    bridge = AxiomCorpusBridge(postgres_test_url)

    first = await bridge.seal_and_enqueue(
        project_id=project["project_id"],
        actor_id=actor_id,
        axiom_job_id="job_accumulate_1",
        papers=[
            {
                "paper_id": "W_accumulate_1",
                "title": "First",
                "url": "https://example.test/1",
                "abstract": "First abstract.",
            }
        ],
        markdown_by_paper_id={},
    )
    second = await bridge.seal_and_enqueue(
        project_id=project["project_id"],
        actor_id=actor_id,
        axiom_job_id="job_accumulate_2",
        papers=[
            {
                "paper_id": "W_accumulate_2",
                "title": "Second",
                "url": "https://example.test/2",
                "abstract": "Second abstract.",
            }
        ],
        markdown_by_paper_id={},
    )

    with session_scope(postgres_test_url) as session:
        first_members = (
            session.execute(
                select(ResearchCorpusPaper).where(ResearchCorpusPaper.corpus_version_id == first["corpus_version_id"])
            )
            .scalars()
            .all()
        )
        second_members = (
            session.execute(
                select(ResearchCorpusPaper).where(ResearchCorpusPaper.corpus_version_id == second["corpus_version_id"])
            )
            .scalars()
            .all()
        )

    assert len(first_members) == 1
    assert {member.paper_id for member in second_members} == {"W_accumulate_1", "W_accumulate_2"}
