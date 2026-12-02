from unittest.mock import AsyncMock

import pytest

from src.api.routers import reviews as routes
from src.services.full_text import ResolvedFullText
from src.services.repositories.reviews import JobRepository


@pytest.fixture
def isolated_repository(postgres_test_url, monkeypatch):
    repository = JobRepository(postgres_test_url)
    monkeypatch.setattr(routes, "repository", repository)
    monkeypatch.setattr(routes.job_service, "repository", repository)
    monkeypatch.setattr(routes.job_service, "run", AsyncMock())
    monkeypatch.setattr(routes.job_service, "resume", AsyncMock())
    return repository


def completed_result() -> dict:
    paper = {
        "paper_id": "W001",
        "title": "Grounded paper",
        "authors": ["Researcher"],
        "year": 2024,
        "doi": None,
        "url": "https://openalex.org/W001",
        "abstract": "A grounded abstract with enough information for the API contract.",
        "cited_by_count": 10,
        "is_open_access": True,
        "relevance_score": 0.92,
        "rank": 1,
    }
    claim = {
        "claim_id": "claim_1",
        "claim_type": "contribution",
        "text": "The paper reports a grounded result.",
        "supporting_paper_ids": ["W001"],
        "evidence": [
            {
                "paper_id": "W001",
                "quote": "A grounded abstract",
                "section": "abstract",
            }
        ],
        "validation_status": "valid",
        "validation_errors": [],
    }
    return {
        "original_topic": "Grounded AI",
        "search_query": "Grounded AI",
        "query_history": ["Grounded AI"],
        "papers": [paper],
        "claims": [claim],
        "evidence_rows": [
            {
                "paper_id": "W001",
                "citation_label": "Researcher (2024)",
                "title": "Grounded paper",
                "year": 2024,
                "url": "https://openalex.org/W001",
                "method_claim_id": None,
                "dataset_claim_id": None,
                "contribution_claim_id": "claim_1",
                "limitation_claim_id": None,
            }
        ],
        "themes": [],
        "potential_gaps": [],
        "references": [
            {
                "paper_id": "W001",
                "title": "Grounded paper",
                "authors": ["Researcher"],
                "year": 2024,
                "doi": None,
                "url": "https://openalex.org/W001",
                "source": "openalex",
                "metadata_valid": True,
            }
        ],
        "scope_disclaimer": "Dựa trên 1 bài và đang chờ Reviewer xác nhận.",
        "decision_trace": [
            {
                "decision_id": "decision_1",
                "node": "validate_grounding",
                "action": "wait_for_human",
                "reason": "Claim đã vượt validation.",
                "created_at": "2026-07-29T00:00:00+00:00",
            }
        ],
        "revision_log": [],
        "source_warnings": [],
        "validation_warnings": [],
        "search_attempt": 1,
        "grounding_revision_attempt": 0,
        "review_revision_attempt": 0,
        "papers_count": 1,
    }


@pytest.mark.asyncio
async def test_health(client):
    response = await client.get("/health")
    assert response.status_code == 200
    assert response.json()["service"] == "axiom-agent"


@pytest.mark.asyncio
async def test_agent_status_exposes_route_without_credentials(client, monkeypatch):
    class TestSettings:
        llm_failover_enabled = True

    monkeypatch.setattr(routes, "get_settings", TestSettings)
    monkeypatch.setattr(
        routes,
        "get_llm_route_status",
        lambda: [
            {"provider": "google", "model": "gemini-test"},
            {"provider": "openrouter", "model": "provider/model"},
        ],
    )

    response = await client.get("/api/v1/status")

    assert response.status_code == 200
    assert response.json() == {
        "status": "configured",
        "agent": "Axiom LangGraph",
        "providers": [
            {"provider": "google", "model": "gemini-test"},
            {"provider": "openrouter", "model": "provider/model"},
        ],
        "failover_enabled": True,
        "runtime_verified": False,
        "detail": (
            "Provider configuration is complete. Runtime quota and connectivity "
            "are verified only when a review invokes the provider."
        ),
    }
    assert "key" not in response.text.lower()


@pytest.mark.asyncio
async def test_create_job_and_poll_status(client, isolated_repository):
    response = await client.post(
        "/api/v1/reviews",
        json={
            "topic": "Graph neural networks in drug discovery",
            "max_results": 10,
            "user_id": "researcher_1",
            "role": "researcher",
        },
    )
    assert response.status_code == 202
    payload = response.json()
    assert payload["thread_id"] == payload["job_id"]
    assert payload["status"] == "queued"

    # The API only persists durable queued work; a worker claims it separately.
    status_response = await client.get(f"/api/v1/reviews/{payload['job_id']}/status")
    assert status_response.status_code == 200
    assert status_response.json()["status"] == "queued"

    claimed = dict(isolated_repository.claim_queued_jobs(limit=5, worker_id="test-worker"))
    initial_state = claimed[payload["job_id"]]
    assert initial_state["original_topic"] == "Graph neural networks in drug discovery"
    assert "topic" not in initial_state


@pytest.mark.asyncio
async def test_reviewer_only_endpoints_enforce_role(client, isolated_repository):
    create_response = await client.post(
        "/api/v1/reviews",
        json={
            "topic": "A valid research topic",
            "max_results": 10,
            "user_id": "reviewer_1",
            "role": "reviewer",
        },
    )
    assert create_response.status_code == 403
    list_response = await client.get("/api/v1/reviews?role=researcher")
    assert list_response.status_code == 403


@pytest.mark.asyncio
async def test_result_uses_claim_based_contract_without_legacy_markdown(
    client,
    isolated_repository,
):
    repository = isolated_repository
    repository.create_job("job_1", "researcher_1", "researcher", "Grounded AI", 10)
    repository.complete_job("job_1", completed_result())

    response = await client.get("/api/v1/reviews/job_1")
    assert response.status_code == 200
    payload = response.json()
    assert payload["claims"][0]["claim_id"] == "claim_1"
    assert payload["evidence_rows"][0]["contribution_claim_id"] == "claim_1"
    assert payload["references"][0]["metadata_valid"] is True
    assert payload["papers"][0]["rank"] == 1
    assert payload["papers"][0]["relevance_score"] == 0.92
    assert payload["original_topic"] == "Grounded AI"
    assert payload["search_query"] == "Grounded AI"
    assert payload["query_history"] == ["Grounded AI"]
    assert payload["revision_log"] == []
    assert payload["review_summary"]["total_claims"] == 1
    assert "comparison_matrix_md" not in payload
    assert "research_gap_report_md" not in payload
    assert "papers_summary" not in payload


@pytest.mark.asyncio
async def test_result_exposes_unmet_quality_after_budget_stop(client, isolated_repository):
    from src.services.jobs import _result_from_state

    verdict = {"passed": False, "deficiencies": [{"code": "NO_VERIFIED_GAPS"}]}
    budget = {"allowed": False, "reason": "remedy_rounds_exhausted"}
    result = {
        **completed_result(),
        **_result_from_state(
            {
                "original_topic": "Grounded AI",
                "critic_verdict": verdict,
                "budget_status": budget,
            }
        ),
    }
    isolated_repository.create_job("job_quality", "researcher_1", "researcher", "Grounded AI", 10)
    isolated_repository.complete_job("job_quality", result)
    response = await client.get("/api/v1/reviews/job_quality")
    assert response.status_code == 200
    assert response.json()["quality_status"] == "needs_remedy"
    assert response.json()["critic_verdict"] == verdict
    assert response.json()["budget_status"] == budget


@pytest.mark.asyncio
async def test_accept_paper_automatically_resolves_and_indexes_full_text(client, isolated_repository, monkeypatch):
    isolated_repository.create_job("job_embedding", "researcher_1", "researcher", "Grounded AI", 10)
    isolated_repository.complete_job("job_embedding", completed_result())

    class FakeStore:
        collection = "axiom_papers_gemini_embedding_2"
        embedding_model = "gemini-embedding-2"
        embedding_dimensions = 768

        async def index_accepted_paper(self, paper, full_text, job_id):
            assert paper["paper_id"] == "W001"
            assert full_text == "Resolved full text with methods and results."
            assert job_id == "job_embedding"
            return 3

    class FakeResolver:
        async def resolve(self, paper):
            assert paper["paper_id"] == "W001"
            return ResolvedFullText("Resolved full text with methods and results.", "https://example.test/paper.pdf")

        async def close(self):
            return None

    monkeypatch.setattr(routes, "QdrantVectorStore", FakeStore)
    monkeypatch.setattr(routes, "FullTextResolver", FakeResolver)

    response = await client.post("/api/v1/reviews/job_embedding/papers/W001/accept")

    assert response.status_code == 200, response.text
    assert response.json()["indexed_chunks"] == 3
    result = isolated_repository.get_result("job_embedding")
    metadata = result["embedding_index"]["accepted_papers"]["W001"]
    assert metadata["tier"] == "accepted_fulltext"
    assert metadata["content_scope"] == "full_text"
    assert metadata["chunk_count"] == 3
    assert metadata["review_status"] == "valid"
    assert metadata["accepted_by"] == "user"
    assert metadata["full_text_source"] == "https://example.test/paper.pdf"
    assert "full_text" not in metadata
    assert result["papers"][0]["review_status"] == "valid"
    assert result["references"][0]["review_status"] == "valid"


@pytest.mark.asyncio
async def test_accept_paper_returns_clear_error_when_no_full_text_is_available(
    client, isolated_repository, monkeypatch
):
    isolated_repository.create_job("job_missing_full_text", "researcher_1", "researcher", "Grounded AI", 10)
    isolated_repository.complete_job("job_missing_full_text", completed_result())

    class FakeResolver:
        async def resolve(self, _paper):
            raise routes.FullTextUnavailableError("No open-access PDF was found for this paper.")

        async def close(self):
            return None

    monkeypatch.setattr(routes, "FullTextResolver", FakeResolver)

    response = await client.post("/api/v1/reviews/job_missing_full_text/papers/W001/accept")

    assert response.status_code == 422
    assert response.json()["detail"] == "No open-access PDF was found for this paper."
    result = isolated_repository.get_result("job_missing_full_text")
    assert "review_status" not in result["papers"][0]


@pytest.mark.asyncio
async def test_new_report_references_are_pending_until_user_validates(client, isolated_repository):
    isolated_repository.create_job("job_pending_references", "researcher_1", "researcher", "Grounded AI", 10)
    isolated_repository.complete_job("job_pending_references", completed_result())

    response = await client.get("/api/v1/reviews/job_pending_references")

    assert response.status_code == 200
    assert response.json()["papers"][0]["review_status"] == "pending"
    assert response.json()["references"][0]["review_status"] == "pending"


@pytest.mark.asyncio
async def test_reject_paper_marks_it_invalid_without_creating_full_text_embeddings(client, isolated_repository):
    isolated_repository.create_job("job_reject_paper", "researcher_1", "researcher", "Grounded AI", 10)
    isolated_repository.complete_job("job_reject_paper", completed_result())

    response = await client.post("/api/v1/reviews/job_reject_paper/papers/W001/reject")

    assert response.status_code == 200, response.text
    assert response.json()["review_status"] == "invalid"
    result = isolated_repository.get_result("job_reject_paper")
    assert result["papers"][0]["review_status"] == "invalid"
    assert result["references"][0]["review_status"] == "invalid"
    assert result.get("embedding_index", {}).get("accepted_papers", {}) == {}


@pytest.mark.asyncio
async def test_review_cannot_approve_pending_reference(client, isolated_repository):
    isolated_repository.create_job("job_pending_approval", "researcher_1", "researcher", "Grounded AI", 10)
    isolated_repository.complete_job("job_pending_approval", completed_result())

    response = await client.post(
        "/api/v1/reviews/job_pending_approval/review",
        json={
            "reviewer_id": "reviewer_1",
            "role": "reviewer",
            "decisions": [{"claim_id": "claim_1", "verdict": "supported"}],
            "reference_checks": [{"paper_id": "W001", "verdict": "pending"}],
            "report_decision": "approve",
        },
    )

    assert response.status_code == 422
    assert response.json()["detail"]["pending_paper_ids"] == ["W001"]


@pytest.mark.asyncio
async def test_review_cannot_approve_unverified_claim(client, isolated_repository):
    isolated_repository.create_job("job_unverified_claim", "researcher_1", "researcher", "Grounded AI", 10)
    isolated_repository.complete_job("job_unverified_claim", completed_result())

    response = await client.post(
        "/api/v1/reviews/job_unverified_claim/review",
        json={
            "reviewer_id": "reviewer_1",
            "role": "reviewer",
            "decisions": [{"claim_id": "claim_1", "verdict": "unsupported"}],
            "reference_checks": [{"paper_id": "W001", "verdict": "invalid"}],
            "report_decision": "approve",
        },
    )

    assert response.status_code == 422
    assert response.json()["detail"]["unverified_claim_ids"] == ["claim_1"]


@pytest.mark.asyncio
async def test_reviewer_can_review_claims_and_references(
    client,
    isolated_repository,
):
    repository = isolated_repository
    repository.create_job("job_1", "researcher_1", "researcher", "Grounded AI", 10)
    repository.complete_job("job_1", completed_result())

    response = await client.post(
        "/api/v1/reviews/job_1/review",
        json={
            "reviewer_id": "reviewer_1",
            "role": "reviewer",
            "decisions": [
                {
                    "claim_id": "claim_1",
                    "verdict": "supported",
                    "note": "Evidence hỗ trợ trực tiếp.",
                }
            ],
            "reference_checks": [
                {
                    "paper_id": "W001",
                    "verdict": "valid",
                    "note": "Metadata khớp OpenAlex.",
                }
            ],
            "report_decision": "approve",
            "report_note": "Đã đối chiếu.",
        },
    )
    assert response.status_code == 202
    assert response.json()["status"] == "resuming"
    assert response.json()["claim_support_accuracy"] == 1.0
    assert response.json()["reference_validity"] == 1.0

    repository.update_status("job_1", "approved")
    result = await client.get("/api/v1/reviews/job_1")
    assert result.status_code == 200
    assert result.json()["review_summary"] == {
        "total_claims": 1,
        "reviewed_claims": 1,
        "supported_claims": 1,
        "unsupported_claims": 0,
    }
    assert result.json()["review"] == {
        "reviewer_id": "reviewer_1",
        "report_decision": "approve",
        "report_note": "Đã đối chiếu.",
        "reviewed_at": result.json()["review"]["reviewed_at"],
        "decisions": [
            {
                "claim_id": "claim_1",
                "verdict": "supported",
                "note": "Evidence hỗ trợ trực tiếp.",
            }
        ],
        "reference_checks": [
            {
                "paper_id": "W001",
                "verdict": "valid",
                "note": "Metadata khớp OpenAlex.",
            }
        ],
    }


@pytest.mark.asyncio
async def test_live_status_exposes_progress_snapshot(client, isolated_repository):
    repository = isolated_repository
    repository.create_job("job_progress", "researcher_1", "researcher", "Grounded AI", 10)
    repository.update_progress(
        "job_progress",
        "validate_grounding",
        14,
        {
            "valid_claims": 3,
            "search_attempt": 1,
            "grounding_revision_attempt": 1,
            "search_query": "Grounded AI",
            "query_history": ["Grounded AI"],
            "last_decision": {"action": "revise_claims", "reason": "One claim needs revision."},
            "warnings": ["A validation warning"],
        },
    )

    response = await client.get("/api/v1/reviews/job_progress/status")

    assert response.status_code == 200
    assert response.json()["valid_claims"] == 3
    assert response.json()["search_attempt"] == 1
    assert response.json()["grounding_revision_attempt"] == 1
    assert response.json()["search_query"] == "Grounded AI"
    assert response.json()["last_decision"]["action"] == "revise_claims"
    assert response.json()["warnings"] == ["A validation warning"]


@pytest.mark.asyncio
async def test_reviewer_queue_can_filter_hitl_jobs(client, isolated_repository):
    repository = isolated_repository
    repository.create_job("job_waiting", "researcher_1", "researcher", "Waiting", 10)
    repository.complete_job("job_waiting", completed_result())
    repository.create_job("job_error", "researcher_2", "researcher", "Error", 10)
    repository.fail_job("job_error", "failed")

    response = await client.get("/api/v1/reviews?role=reviewer&status=hitl_waiting")

    assert response.status_code == 200
    assert [item["job_id"] for item in response.json()] == ["job_waiting"]


@pytest.mark.asyncio
async def test_saved_evaluation_can_be_loaded(client, isolated_repository):
    repository = isolated_repository
    repository.create_job("job_eval", "researcher_1", "researcher", "Evaluation", 10)
    repository.complete_job("job_eval", completed_result())
    repository.save_review(
        "job_eval",
        "reviewer_1",
        [{"claim_id": "claim_1", "verdict": "supported", "note": "OK"}],
        [{"paper_id": "W001", "verdict": "valid", "note": "OK"}],
        "approve",
        "Approved",
    )
    repository.update_status("job_eval", "approved")
    repository.save_evaluation("job_eval", "reviewer_1", 120, 20, 4.5, "Useful")

    response = await client.get("/api/v1/reviews/job_eval/evaluation")

    assert response.status_code == 200
    assert response.json()["manual_minutes"] == 120
    assert response.json()["assisted_minutes"] == 20
    assert response.json()["usefulness_score"] == 4.5


@pytest.mark.asyncio
async def test_openapi_schema_builds_and_keeps_request_bodies_out_of_the_query_string(client):
    """A route annotation that is used but never imported silently degrades.

    FastAPI cannot resolve the forward reference, demotes the body parameter to a
    query parameter (so the endpoint always 422s) and OpenAPI generation fails for
    the whole app. Asserting the schema builds catches that class of regression.
    """
    response = await client.get("/openapi.json")

    assert response.status_code == 200, response.text
    schema = response.json()
    degraded = [
        f"{method.upper()} {path}"
        for path, operations in schema["paths"].items()
        for method, operation in operations.items()
        if isinstance(operation, dict)
        for parameter in operation.get("parameters", [])
        if parameter.get("in") == "query" and parameter["name"] in {"request", "payload", "body"}
    ]
    assert degraded == []


@pytest.mark.asyncio
async def test_result_survives_a_blank_pdf_url_from_a_provider(client, isolated_repository):
    """An empty pdf_url must not fail the whole report.

    Search providers return "" as readily as they omit the key. While ranking
    stripped pdf_url entirely the value never reached the response model; once the
    field was carried through, one blank string made the entire review unreadable.
    """
    result = completed_result()
    result["papers"][0]["pdf_url"] = ""
    isolated_repository.create_job("job_blank_pdf", "researcher_1", "researcher", "Grounded AI", 10)
    isolated_repository.complete_job("job_blank_pdf", result)

    response = await client.get("/api/v1/reviews/job_blank_pdf")

    assert response.status_code == 200, response.text
    assert response.json()["papers"][0]["pdf_url"] is None
