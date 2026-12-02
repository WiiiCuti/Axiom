from __future__ import annotations

import pytest
from sqlalchemy import func, select, update

from src.corpus_curation.repository import CorpusCurationRepository
from src.corpus_curation.service import CorpusCurationService
from src.db.research_models import (
    ResearchCorpusPaper,
    ResearchCorpusVersion,
    ResearchScreeningDecision,
    ResearchSearchRunResult,
)
from src.db.session import session_scope
from src.services.repositories.workspace import WorkspaceRepository


class FakeSearchProvider:
    async def search(self, topic: str, max_results: int):
        del topic, max_results
        return (
            [
                {
                    "paper_id": "W_curation",
                    "title": "Curation Evidence",
                    "authors": ["Author"],
                    "year": 2025,
                    "doi": "10.1000/curation",
                    "url": "https://openalex.org/W_curation",
                    "abstract": "Method Alpha is evaluated on Dataset Beta.",
                    "is_open_access": True,
                    "language": "en",
                }
            ],
            [],
        )


def _project_and_protocol(database_url: str, *, with_criterion: bool):
    actor_id = "curation_reviewer"
    projects = WorkspaceRepository(database_url)
    projects.upsert_actor(actor_id, display_name="Curation Reviewer")
    project = projects.create_project(actor_id, "Curated project", "integration")
    repository = CorpusCurationRepository(database_url)
    protocol = repository.create_protocol(
        project_id=project["project_id"],
        actor_id=actor_id,
        values={
            "research_question": "How is Method Alpha evaluated?",
            "search_queries": ["Method Alpha evaluation"],
            "inclusion_criteria": (
                [{"criterion_id": "inc_empirical", "text": "Empirical study"}] if with_criterion else []
            ),
            "exclusion_criteria": [],
            "year_from": 2020,
            "year_to": 2026,
            "languages": ["en"],
            "source_names": ["openalex"],
            "review_mode": "systematic_assisted",
        },
    )
    repository.lock_protocol(project_id=project["project_id"], protocol_version_id=protocol["protocol_version_id"])
    return actor_id, project, protocol, repository


@pytest.mark.asyncio
async def test_curation_builds_reproducible_sealed_corpus(postgres_test_url: str):
    actor_id, project, protocol, _repository = _project_and_protocol(postgres_test_url, with_criterion=False)
    service = CorpusCurationService(postgres_test_url, search_provider=FakeSearchProvider())
    job = service.enqueue(
        project_id=project["project_id"],
        protocol_version_id=protocol["protocol_version_id"],
        actor_id=actor_id,
        max_results_per_query=10,
        shared_graph_version_id=None,
    )
    result = await service.run_job(
        job_id=job["job_id"],
        project_id=project["project_id"],
        protocol_version_id=protocol["protocol_version_id"],
        actor_id=actor_id,
        max_results_per_query=10,
        shared_graph_version_id=None,
    )

    assert result["status"] == "ready"
    assert result["included_count"] == 1
    with session_scope(postgres_test_url) as session:
        assert session.execute(select(func.count()).select_from(ResearchSearchRunResult)).scalar_one() == 1
        assert session.execute(select(func.count()).select_from(ResearchCorpusPaper)).scalar_one() == 1
    with pytest.raises(Exception, match="sealed corpus membership is immutable"):
        with session_scope(postgres_test_url) as session:
            session.execute(update(ResearchCorpusPaper).values(review_status="invalid"))


@pytest.mark.asyncio
async def test_reviewer_override_appends_and_cas_updates_current_pointer(postgres_test_url: str):
    actor_id, project, protocol, repository = _project_and_protocol(postgres_test_url, with_criterion=True)
    service = CorpusCurationService(postgres_test_url, search_provider=FakeSearchProvider())
    job = service.enqueue(
        project_id=project["project_id"],
        protocol_version_id=protocol["protocol_version_id"],
        actor_id=actor_id,
        max_results_per_query=10,
        shared_graph_version_id=None,
    )
    waiting = await service.run_job(
        job_id=job["job_id"],
        project_id=project["project_id"],
        protocol_version_id=protocol["protocol_version_id"],
        actor_id=actor_id,
        max_results_per_query=10,
        shared_graph_version_id=None,
    )
    queue = repository.screening_queue(project_id=project["project_id"], job_id=job["job_id"])
    assert waiting["status"] == "hitl_waiting"
    assert len(queue) == 1
    initial = queue[0]

    with pytest.raises(ValueError, match="current pointer changed"):
        repository.append_decision(
            project_id=project["project_id"],
            protocol_version_id=protocol["protocol_version_id"],
            paper_id=initial["paper_id"],
            stage="abstract",
            decision="include",
            reason_codes=[],
            criterion_results=[{"criterion_id": "inc_empirical", "result": "met"}],
            evidence_quote="Method Alpha",
            decision_source="reviewer",
            actor_id=actor_id,
            expected_current_decision_id="stale_pointer",
        )

    completed = service.submit_decision(
        job_id=job["job_id"],
        project_id=project["project_id"],
        actor_id=actor_id,
        values={
            "paper_id": initial["paper_id"],
            "stage": "abstract",
            "decision": "include",
            "reason_codes": [],
            "criterion_results": [{"criterion_id": "inc_empirical", "result": "met"}],
            "evidence_quote": "Method Alpha is evaluated on Dataset Beta.",
            "expected_current_decision_id": initial["screening_decision_id"],
        },
    )
    assert completed["status"] == "ready"
    with session_scope(postgres_test_url) as session:
        history_count = session.execute(
            select(func.count())
            .select_from(ResearchScreeningDecision)
            .where(
                ResearchScreeningDecision.paper_id == initial["paper_id"],
                ResearchScreeningDecision.stage == "abstract",
            )
        ).scalar_one()
        assert history_count == 2
        corpus = session.execute(
            select(ResearchCorpusVersion).where(ResearchCorpusVersion.project_id == project["project_id"])
        ).scalar_one()
        assert corpus.queryable is True
