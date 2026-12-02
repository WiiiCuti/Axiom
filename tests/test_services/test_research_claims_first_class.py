"""G1.3 — claims as first-class rows, not JSON-blob payload.

Acceptance from the improvement plan: a cross-project claim query must be
plain SQL against ``research_claims`` (campaign-4 data expectation: 16/23/16
valid claims per project), and repeated syncs must not duplicate or rewrite
claim history.
"""

from __future__ import annotations

from unittest.mock import AsyncMock

from src.services.repositories.reviews import JobRepository
from src.services.repositories.workspace import WorkspaceRepository
from src.services.workspace import WorkspaceService


def _report(job_id: str, n_claims: int) -> dict:
    return {
        "papers": [{"paper_id": "p1", "title": "t", "year": 2024, "url": "u"}],
        "papers_count": 1,
        "original_topic": "topic",
        "job_id": job_id,
        "claims": [
            {
                "claim_id": f"claim_{job_id}_{i}",
                "claim_type": "finding",
                "text": f"Claim {i} of {job_id}",
                "validation_status": "valid",
                "supporting_paper_ids": ["p1"],
                "evidence": [{"quote": "q"}],
            }
            for i in range(n_claims)
        ],
    }


def test_sync_materializes_first_class_claims(postgres_test_url):
    repository = WorkspaceRepository(postgres_test_url)
    jobs = JobRepository(postgres_test_url)
    service = WorkspaceService(repository, jobs, AsyncMock())

    actor = repository.upsert_actor("act_claims", display_name="Claims")
    project = repository.create_project(actor["actor_id"], "Claims project", "claims")
    project_id = project["project_id"]

    jobs.create_job("job_claims_1", actor["actor_id"], "researcher", "topic", 10, execution_mode="autonomous")
    jobs.complete_job("job_claims_1", _report("job_claims_1", 3))
    jobs.update_status("job_claims_1", "approved")
    repository.link_review_job(project_id, "job_claims_1", actor["actor_id"], "project_review")

    service.sync_project_versions(project_id, actor["actor_id"])

    claims = repository.claims_for_project(project_id)
    assert len(claims) == 3
    assert all(c["validation_status"] == "valid" for c in claims)
    assert {c["job_id"] for c in claims} == {"job_claims_1"}
    assert claims[0]["report_version_id"]  # traced to the snapshot that observed it


def test_repeated_sync_keeps_claim_history_stable(postgres_test_url):
    repository = WorkspaceRepository(postgres_test_url)
    jobs = JobRepository(postgres_test_url)
    service = WorkspaceService(repository, jobs, AsyncMock())

    actor = repository.upsert_actor("act_claims_2", display_name="Claims 2")
    project = repository.create_project(actor["actor_id"], "Claims project 2", "claims2")

    jobs.create_job("job_claims_2", actor["actor_id"], "researcher", "topic", 10, execution_mode="autonomous")
    jobs.complete_job("job_claims_2", _report("job_claims_2", 2))
    jobs.update_status("job_claims_2", "approved")
    repository.link_review_job(project["project_id"], "job_claims_2", actor["actor_id"], "project_review")

    first = service.sync_project_versions(project["project_id"], actor["actor_id"])
    first_at = repository.claims_for_project(project["project_id"])[0]["created_at"]
    # A later sync (e.g. after a GET) reprocesses the same report: history must
    # not duplicate, and append-only means the first observation survives.
    second = service.sync_project_versions(project["project_id"], actor["actor_id"])
    claims = repository.claims_for_project(project["project_id"])
    assert len(claims) == 2
    assert claims[0]["created_at"] == first_at
    assert len(first) == len(second) == 1  # one version, unchanged


def test_cross_project_claim_query_is_plain_sql(postgres_test_url):
    """The G1.3 goal: 'all valid claims across projects' without JSON parsing."""
    import json

    from sqlalchemy import text as sql_text

    from src.db.session import session_scope

    repository = WorkspaceRepository(postgres_test_url)
    jobs = JobRepository(postgres_test_url)
    service = WorkspaceService(repository, jobs, AsyncMock())

    actor = repository.upsert_actor("act_claims_3", display_name="Claims 3")
    totals = {}
    for name, count in (("proj_a", 2), ("proj_b", 3)):
        project = repository.create_project(actor["actor_id"], f"Cross {name}", name)
        job_id = f"job_cross_{name}"
        jobs.create_job(job_id, actor["actor_id"], "researcher", "topic", 10, execution_mode="autonomous")
        jobs.complete_job(job_id, _report(job_id, count))
        jobs.update_status(job_id, "approved")
        repository.link_review_job(project["project_id"], job_id, actor["actor_id"], "project_review")
        service.sync_project_versions(project["project_id"], actor["actor_id"])
        totals[project["project_id"]] = count

    with session_scope(postgres_test_url) as session:
        rows = session.execute(
            sql_text(
                "select project_id, count(*) from research_claims where validation_status = 'valid' group by project_id"
            )
        ).all()
    by_project = {row[0]: row[1] for row in rows}
    for project_id, count in totals.items():
        assert by_project[project_id] == count
    # payload fields survive the mirror intact
    sample = repository.claims_for_project(list(totals)[0])[0]
    assert isinstance(sample["supporting_paper_ids"], list) and sample["supporting_paper_ids"] == ["p1"]
    assert isinstance(sample["evidence_json"], list)
    json.dumps(sample["evidence_json"])  # JSON-serializable end to end
