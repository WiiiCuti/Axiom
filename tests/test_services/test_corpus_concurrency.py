from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor

import pytest
from sqlalchemy import select

from src.db.research_models import ResearchCorpusVersion, ResearchWorkflowJob
from src.db.session import session_scope
from src.services.axiom_corpus_bridge import AxiomCorpusBridge
from src.services.repositories.research_corpus import ResearchContentRepository
from src.services.repositories.workspace import WorkspaceRepository


@pytest.mark.asyncio
async def test_different_jobs_identical_papers_reuse_corpus_without_integrity_error(
    postgres_test_url: str,
) -> None:
    actor_id = "axiom_bridge_dup_actor"
    projects = WorkspaceRepository(postgres_test_url)
    projects.upsert_actor(actor_id, display_name="Bridge Duplicate Actor")
    project = projects.create_project(actor_id, "Bridge duplicate test", "integration")

    paper = {
        "paper_id": "W_dup_paper_1",
        "title": "Duplicate Corpus Paper",
        "url": "https://example.test/dup1",
        "abstract": "Common duplicate abstract text.",
        "is_open_access": True,
    }

    bridge = AxiomCorpusBridge(postgres_test_url)

    # Job 1 seals corpus
    first = await bridge.seal_and_enqueue(
        project_id=project["project_id"],
        actor_id=actor_id,
        axiom_job_id="job_dup_1",
        papers=[paper],
        markdown_by_paper_id={},
    )

    # Job 2 with different axiom_job_id but identical paper content
    second = await bridge.seal_and_enqueue(
        project_id=project["project_id"],
        actor_id=actor_id,
        axiom_job_id="job_dup_2",
        papers=[paper],
        markdown_by_paper_id={},
    )

    # The second job should reuse the existing corpus_version_id
    assert second["corpus_version_id"] == first["corpus_version_id"]

    # Verify database state
    with session_scope(postgres_test_url) as session:
        corpus_list = (
            session.execute(
                select(ResearchCorpusVersion).where(ResearchCorpusVersion.project_id == project["project_id"])
            )
            .scalars()
            .all()
        )
        assert len(corpus_list) == 1
        assert corpus_list[0].corpus_version_id == first["corpus_version_id"]
        assert corpus_list[0].status == "ready"

        import_jobs = (
            session.execute(
                select(ResearchWorkflowJob).where(
                    ResearchWorkflowJob.project_id == project["project_id"],
                    ResearchWorkflowJob.job_type == "corpus_import",
                )
            )
            .scalars()
            .all()
        )
        assert len(import_jobs) == 2
        for j in import_jobs:
            assert j.status == "completed"
            assert j.result_resource_id == first["corpus_version_id"]


def test_multithreaded_concurrent_jobs_identical_papers_race_condition(
    postgres_test_url: str,
) -> None:
    actor_id = "axiom_bridge_thread_actor"
    projects = WorkspaceRepository(postgres_test_url)
    projects.upsert_actor(actor_id, display_name="Bridge Thread Actor")
    project = projects.create_project(actor_id, "Bridge thread race test", "integration")

    paper = {
        "paper_id": "W_race_paper_thread",
        "title": "Thread Race Corpus Paper",
        "url": "https://example.test/race_thread",
        "abstract": "Multithreaded race condition test abstract.",
        "is_open_access": True,
    }

    def run_worker(job_id: str) -> dict:
        bridge = AxiomCorpusBridge(postgres_test_url)
        return asyncio.run(
            bridge.seal_and_enqueue(
                project_id=project["project_id"],
                actor_id=actor_id,
                axiom_job_id=job_id,
                papers=[paper],
                markdown_by_paper_id={},
            )
        )

    # Use ThreadPoolExecutor to guarantee true parallel execution with distinct DB connections
    with ThreadPoolExecutor(max_workers=2) as executor:
        fut1 = executor.submit(run_worker, "job_thread_race_1")
        fut2 = executor.submit(run_worker, "job_thread_race_2")
        res1 = fut1.result()
        res2 = fut2.result()

    assert res1["corpus_version_id"] == res2["corpus_version_id"]

    with session_scope(postgres_test_url) as session:
        corpus_list = (
            session.execute(
                select(ResearchCorpusVersion).where(ResearchCorpusVersion.project_id == project["project_id"])
            )
            .scalars()
            .all()
        )
        assert len(corpus_list) == 1
        assert corpus_list[0].status == "ready"
        assert corpus_list[0].corpus_version_id == res1["corpus_version_id"]

        import_jobs = (
            session.execute(
                select(ResearchWorkflowJob).where(
                    ResearchWorkflowJob.project_id == project["project_id"],
                    ResearchWorkflowJob.job_type == "corpus_import",
                )
            )
            .scalars()
            .all()
        )
        assert len(import_jobs) == 2
        for j in import_jobs:
            assert j.status == "completed"
            assert j.result_resource_id == res1["corpus_version_id"]


def test_multithreaded_concurrent_jobs_different_papers_version_increment(
    postgres_test_url: str,
) -> None:
    actor_id = "axiom_version_thread_actor"
    projects = WorkspaceRepository(postgres_test_url)
    projects.upsert_actor(actor_id, display_name="Version Thread Actor")
    project = projects.create_project(actor_id, "Version increment race test", "integration")

    paper_a = {
        "paper_id": "W_paper_version_A",
        "title": "Paper A",
        "url": "https://example.test/paper_a",
        "abstract": "Abstract A for version increment test.",
        "is_open_access": True,
    }
    paper_b = {
        "paper_id": "W_paper_version_B",
        "title": "Paper B",
        "url": "https://example.test/paper_b",
        "abstract": "Abstract B for version increment test.",
        "is_open_access": True,
    }

    report_version_a = projects.create_report_version(project["project_id"], {"papers": []}, actor_id, "report A")
    report_version_b = projects.create_report_version(project["project_id"], {"papers": []}, actor_id, "report B")

    def run_worker(report_id: str, paper: dict) -> dict:
        repo = ResearchContentRepository(postgres_test_url)
        return repo.import_exploratory_report(
            project_id=project["project_id"],
            actor_id=actor_id,
            report_version_id=report_id,
            report={"papers": [paper]},
        )

    # Both threads create distinct corpora concurrently in the same project
    with ThreadPoolExecutor(max_workers=2) as executor:
        fut_a = executor.submit(run_worker, report_version_a["report_version_id"], paper_a)
        fut_b = executor.submit(run_worker, report_version_b["report_version_id"], paper_b)
        res_a = fut_a.result()
        res_b = fut_b.result()

    assert res_a["corpus_version_id"] != res_b["corpus_version_id"]

    with session_scope(postgres_test_url) as session:
        corpus_list = (
            session.execute(
                select(ResearchCorpusVersion)
                .where(ResearchCorpusVersion.project_id == project["project_id"])
                .order_by(ResearchCorpusVersion.version_number)
            )
            .scalars()
            .all()
        )
        assert len(corpus_list) == 2
        version_numbers = [c.version_number for c in corpus_list]
        assert version_numbers == [1, 2]
        for c in corpus_list:
            assert c.status == "ready"


def test_checkpoint_thread_id_conflict_detection(postgres_test_url: str) -> None:
    actor_id = "checkpoint_conflict_actor"
    projects = WorkspaceRepository(postgres_test_url)
    projects.upsert_actor(actor_id, display_name="Checkpoint Conflict Actor")
    project = projects.create_project(actor_id, "Checkpoint conflict test", "integration")
    repo = ResearchContentRepository(postgres_test_url)

    thread_id = "graph-build:test-project:test-corpus"
    base_input = {"corpus_version_id": "c1", "require_review": True, "citation_pairs": 5}

    # 1. Create initial job
    job1 = repo.create_workflow_job(
        project_id=project["project_id"],
        requested_by=actor_id,
        job_type="graph_build",
        dedupe_key="dedupe-1",
        input_json=base_input,
        checkpoint_thread_id=thread_id,
    )
    assert job1["checkpoint_thread_id"] == thread_id
    assert job1["job_type"] == "graph_build"

    # 2. Replay with identical input parameters succeeds and returns existing job
    job2 = repo.create_workflow_job(
        project_id=project["project_id"],
        requested_by=actor_id,
        job_type="graph_build",
        dedupe_key="dedupe-2",
        input_json=base_input,
        checkpoint_thread_id=thread_id,
    )
    assert job2["job_id"] == job1["job_id"]

    # 3. Request with conflicting input_json must raise ValueError
    conflicting_input = {"corpus_version_id": "c1", "require_review": False, "citation_pairs": 10}
    with pytest.raises(ValueError, match="already used for a different request"):
        repo.create_workflow_job(
            project_id=project["project_id"],
            requested_by=actor_id,
            job_type="graph_build",
            dedupe_key="dedupe-3",
            input_json=conflicting_input,
            checkpoint_thread_id=thread_id,
        )

    # 4. Request with conflicting job_type must raise ValueError
    with pytest.raises(ValueError, match="already used for a different request"):
        repo.create_workflow_job(
            project_id=project["project_id"],
            requested_by=actor_id,
            job_type="corpus_import",
            dedupe_key="dedupe-4",
            input_json=base_input,
            checkpoint_thread_id=thread_id,
        )
