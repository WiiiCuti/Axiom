"""Axiom test production graph module."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock

import pytest

from src.api.routers import reviews as routes
from src.services.repositories.reviews import _LEASE_TIMEOUT_SECONDS, JobRepository


def _make_result(claim_id: str = "claim_1", paper_id: str = "W001") -> dict:
    """Execute make result."""
    return {
        "papers": [
            {
                "paper_id": paper_id,
                "title": "Test Paper",
                "authors": ["Researcher A"],
                "year": 2024,
                "doi": None,
                "url": f"https://openalex.org/{paper_id}",
                "abstract": "A grounded test abstract.",
                "cited_by_count": 5,
                "is_open_access": True,
            }
        ],
        "claims": [
            {
                "claim_id": claim_id,
                "claim_type": "contribution",
                "text": "The paper reports a grounded result.",
                "supporting_paper_ids": [paper_id],
                "evidence": [{"paper_id": paper_id, "quote": "A grounded test abstract.", "section": "abstract"}],
                "validation_status": "valid",
                "validation_errors": [],
            }
        ],
        "evidence_rows": [
            {
                "paper_id": paper_id,
                "citation_label": "Researcher A (2024)",
                "title": "Test Paper",
                "year": 2024,
                "url": f"https://openalex.org/{paper_id}",
                "method_claim_id": None,
                "dataset_claim_id": None,
                "contribution_claim_id": claim_id,
                "limitation_claim_id": None,
            }
        ],
        "themes": [],
        "potential_gaps": [],
        "references": [
            {
                "paper_id": paper_id,
                "title": "Test Paper",
                "authors": ["Researcher A"],
                "year": 2024,
                "doi": None,
                "url": f"https://openalex.org/{paper_id}",
                "source": "openalex",
                "metadata_valid": True,
            }
        ],
        "scope_disclaimer": "Test disclaimer.",
        "decision_trace": [
            {
                "decision_id": "dec_001",
                "node": "validate_grounding",
                "action": "wait_for_human",
                "reason": "Grounding passed.",
                "created_at": "2026-08-01T00:00:00+00:00",
            }
        ],
        "validation_warnings": [],
        "papers_count": 1,
    }


def _approve_payload(claim_id: str = "claim_1", paper_id: str = "W001") -> dict:
    return {
        "reviewer_id": "reviewer_1",
        "role": "reviewer",
        "decisions": [{"claim_id": claim_id, "verdict": "supported", "note": "OK"}],
        "reference_checks": [{"paper_id": paper_id, "verdict": "valid", "note": "OK"}],
        "report_decision": "approve",
        "report_note": "Approved.",
    }


def _request_changes_payload(claim_id: str = "claim_1", paper_id: str = "W001") -> dict:
    return {
        "reviewer_id": "reviewer_1",
        "role": "reviewer",
        "decisions": [{"claim_id": claim_id, "verdict": "unsupported", "note": "Needs more evidence"}],
        "reference_checks": [{"paper_id": paper_id, "verdict": "valid", "note": "OK"}],
        "report_decision": "request_changes",
        "report_note": "Please revise.",
    }


def _final_state(status: str = "approved", action: str = "finish", review_rev: int = 0) -> dict:
    return {
        "status": status,
        "hitl_decision": "approve" if status == "approved" else "request_changes",
        "decisions": [
            {
                "decision_id": "dec_final",
                "node": "finalize",
                "action": action,
                "reason": f"Workflow completed with final status '{status}'.",
                "created_at": "2026-08-01T00:01:00+00:00",
            }
        ],
        "review_revision_attempt": review_rev,
        "grounding_revision_attempt": 0,
        "validation_warnings": [],
    }


@pytest.fixture
def repo(postgres_test_url):
    return JobRepository(postgres_test_url)


@pytest.fixture
def isolated_repo(postgres_test_url, monkeypatch):
    repository = JobRepository(postgres_test_url)
    monkeypatch.setattr(routes, "repository", repository)
    monkeypatch.setattr(routes.job_service, "repository", repository)
    monkeypatch.setattr(routes.job_service, "run", AsyncMock())
    monkeypatch.setattr(routes.job_service, "resume", AsyncMock())
    return repository


def test_1_no_rejected_claims_goes_to_hitl(repo):
    """Execute test 1 no rejected claims goes to hitl."""
    repo.create_job("job_1", "user_1", "researcher", "AI topic", 10)
    repo.complete_job("job_1", _make_result())
    status = repo.get_status("job_1")
    assert status["status"] == "hitl_waiting"
    assert status["valid_claims"] == 1


def test_2_grounding_revision_counter_tracked(repo):
    """Execute test 2 grounding revision counter tracked."""
    result = _make_result()
    result["grounding_revision_attempt"] = 1
    result["review_revision_attempt"] = 0
    repo.create_job("job_2", "user_1", "researcher", "AI topic", 10)
    repo.complete_job("job_2", result)
    status = repo.get_status("job_2")
    assert status["grounding_revision_attempt"] == 1
    assert status["review_revision_attempt"] == 0


def test_3_review_revision_counter_tracked(repo):
    """Execute test 3 review revision counter tracked."""
    result = _make_result()
    result["grounding_revision_attempt"] = 0
    result["review_revision_attempt"] = 1
    repo.create_job("job_3", "user_1", "researcher", "AI topic", 10)
    repo.complete_job("job_3", result)
    status = repo.get_status("job_3")
    assert status["review_revision_attempt"] == 1
    assert status["grounding_revision_attempt"] == 0


def test_4_second_request_changes_sets_changes_requested(repo):
    """Execute test 4 second request changes sets changes requested."""
    repo.create_job("job_4", "user_1", "researcher", "AI topic", 10)
    repo.complete_job("job_4", _make_result())
    repo.finalize_job("job_4", _final_state(status="changes_requested", action="finish", review_rev=1))
    status = repo.get_status("job_4")
    assert status["status"] == "changes_requested"


@pytest.mark.asyncio
async def test_5_review_at_changes_requested_returns_409(client, isolated_repo):
    """Execute test 5 review at changes requested returns 409."""
    isolated_repo.create_job("job_5", "user_5", "researcher", "AI topic", 10)
    isolated_repo.complete_job("job_5", _make_result())
    isolated_repo.update_status("job_5", "changes_requested")

    response = await client.post("/api/v1/reviews/job_5/review", json=_approve_payload())
    assert response.status_code == 409, f"Expected 409, got {response.status_code}: {response.json()}"


@pytest.mark.asyncio
async def test_6_review_at_approved_returns_409(client, isolated_repo):
    """Execute test 6 review at approved returns 409."""
    isolated_repo.create_job("job_6", "user_6", "researcher", "AI topic", 10)
    isolated_repo.complete_job("job_6", _make_result())
    isolated_repo.update_status("job_6", "approved")

    response = await client.post("/api/v1/reviews/job_6/review", json=_approve_payload())
    assert response.status_code == 409, f"Expected 409, got {response.status_code}: {response.json()}"


def test_7_approve_syncs_final_snapshot(repo):
    """Execute test 7 approve syncs final snapshot."""
    repo.create_job("job_7", "user_7", "researcher", "AI topic", 10)
    repo.complete_job("job_7", _make_result())
    repo.finalize_job("job_7", _final_state(status="approved", action="finish"))

    status = repo.get_status("job_7")
    assert status["status"] == "approved"
    assert status["last_decision"] is not None
    assert status["last_decision"]["action"] == "finish", (
        f"Expected 'finish', got '{status['last_decision']['action']}'. "
        "P0.4: final snapshot must be synced after approve."
    )


def test_8_lease_prevents_double_claim(repo):
    """Execute test 8 lease prevents double claim."""
    repo.create_job("job_8", "user_8", "researcher", "AI topic", 10)
    repo.complete_job("job_8", _make_result())
    repo.save_review(
        job_id="job_8",
        reviewer_id="reviewer_1",
        decisions=[{"claim_id": "claim_1", "verdict": "supported", "note": ""}],
        reference_checks=[{"paper_id": "W001", "verdict": "valid", "note": ""}],
        report_decision="approve",
        report_note="",
    )
    first_claim = repo.get_resuming_jobs()
    assert len(first_claim) == 1

    second_claim = repo.get_resuming_jobs()
    assert len(second_claim) == 0, "Lease must prevent double-claim of the same job"


def test_9_recovery_after_lease_expiry(repo):
    """Execute test 9 recovery after lease expiry."""
    repo.create_job("job_9", "user_9", "researcher", "AI topic", 10)
    repo.complete_job("job_9", _make_result())
    repo.save_review(
        job_id="job_9",
        reviewer_id="reviewer_1",
        decisions=[{"claim_id": "claim_1", "verdict": "supported", "note": ""}],
        reference_checks=[{"paper_id": "W001", "verdict": "valid", "note": ""}],
        report_decision="approve",
        report_note="",
    )

    first_claim = repo.get_resuming_jobs()
    assert len(first_claim) == 1

    expired_ts = (datetime.now(UTC) - timedelta(seconds=_LEASE_TIMEOUT_SECONDS + 10)).isoformat()
    with repo._connect() as conn:
        conn.execute("UPDATE review_jobs SET resume_claimed_at=%s WHERE id='job_9'", (expired_ts,))

    recovered = repo.get_resuming_jobs()
    assert len(recovered) == 1, "Job should be recoverable after lease expiry"
    assert recovered[0][0] == "job_9"


def test_10_metrics_exclude_non_approved_jobs(repo):
    """Execute test 10 metrics exclude non approved jobs."""
    repo.create_job("job_10", "user_10", "researcher", "AI topic", 10)
    repo.complete_job("job_10", _make_result())
    repo.save_review(
        job_id="job_10",
        reviewer_id="reviewer_1",
        decisions=[{"claim_id": "claim_1", "verdict": "supported", "note": ""}],
        reference_checks=[{"paper_id": "W001", "verdict": "valid", "note": ""}],
        report_decision="request_changes",
        report_note="Not ready",
    )

    metrics = repo.get_review_metrics()
    assert metrics["claims_reviewed"] == 0, (
        f"Expected 0 reviewed claims for non-approved jobs, got {metrics['claims_reviewed']}"
    )
    assert metrics["quality_gate_passed"] is False
