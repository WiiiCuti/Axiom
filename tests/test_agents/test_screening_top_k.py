"""Offline screening policy checks; provider calls are replaced by fixtures."""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from src.agents.nodes import axiom
from src.config import get_settings
from src.research_programs.schemas import ProgramRequest
from src.services.jobs import _progress_payload
from src.services.vector_store import VectorStoreError
from tests.test_agents.test_program_literature_policy import candidates, program_state


def install(monkeypatch, *, label="direct", output="valid", ranker="low"):
    calls = []
    monkeypatch.setattr(get_settings(), "qdrant_enabled", True)
    monkeypatch.setattr(get_settings(), "qdrant_fallback_enabled", False)

    class Store:
        collection = "fixture"
        embedding_model = "fixture-model"

        def __init__(self, **kwargs):
            pass

        async def index_and_rank(self, papers, query, job_id, limit):
            calls.append(("rank", limit))
            if ranker == "error":
                raise VectorStoreError("fixture failure")
            if ranker == "empty":
                return []
            return [{**p, "relevance_score": 0.3 - i * 0.01, "rank": i + 1} for i, p in enumerate(papers[:limit])]

    async def judge(payload):
        calls.append(("judge", payload))
        if output == "error":
            raise ValueError("fixture invalid structured output")
        ids = [pid for pid in ("sensor1", "sensor2") if f"ID: {pid}\n" in payload["papers_text"]]
        if output == "missing":
            ids = ids[:-1]
        elif output == "duplicate":
            ids.append(ids[0])
        elif output == "foreign":
            ids.append("unknown")
        decisions = [SimpleNamespace(paper_id=pid, label=label, reason="Fixture verdict") for pid in ids]
        if output == "conflict" and ids:
            decisions.append(SimpleNamespace(paper_id=ids[0], label="irrelevant", reason="Fixture conflict"))
        return SimpleNamespace(decisions=decisions)

    monkeypatch.setattr(axiom, "QdrantVectorStore", Store)
    monkeypatch.setattr(axiom, "_StructuredLLMInvoker", lambda *a, **kw: SimpleNamespace(ainvoke=judge))
    return calls


def state(mode="top_k", k=2):
    ctx = {"domain_terms": ["gas sensor"], "screening_mode": mode}
    if mode == "top_k":
        ctx["screening_top_k"] = k
    return program_state(papers=candidates(), literature_context=ctx, search_attempt=2)


@pytest.mark.asyncio
async def test_default_rejects_low_scores_but_preserves_audit(monkeypatch):
    calls = install(monkeypatch)
    result = await axiom.screen_papers_node(state("threshold"))
    diag = _progress_payload(result)["screening_diagnostics"]
    assert result["error"] and diag["reason"] == "below_embedding_threshold"
    assert len(diag["ranked_candidates"]) == 2
    assert diag["ranked_candidates"][0]["relevance_score"] == 0.3
    assert diag["ranking_query"] == state()["normalized_question"]
    assert diag["embedding_model"] == "fixture-model"
    assert diag["judge_submitted"] == 0
    assert not any(c[0] == "judge" for c in calls)


@pytest.mark.asyncio
async def test_top_k_reads_low_scores_without_counting_as_threshold_pass(monkeypatch):
    install(monkeypatch)
    result = await axiom.screen_papers_node(state())
    diag = result["screening_diagnostics"]
    assert len(result["papers"]) == 2
    assert diag["embedding_passed"] == 0
    assert diag["judge_submitted"] == 2
    assert len(diag["judge_decisions"]) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("label", ["supporting", "background", "irrelevant"])
async def test_top_k_does_not_relax_coverage_or_backfill(monkeypatch, label):
    install(monkeypatch, label=label)
    result = await axiom.screen_papers_node(state())
    assert result["papers"] == [] and result["error"]
    assert result["screening_diagnostics"]["reason"] == "insufficient_direct_coverage"


@pytest.mark.asyncio
async def test_top_k_caps_judge_input(monkeypatch):
    calls = install(monkeypatch)
    result = await axiom.screen_papers_node(state(k=1))
    assert calls[0] == ("rank", 1)
    assert result["screening_diagnostics"]["judge_submitted"] == 1
    assert result["error"]  # one direct paper alone is insufficient


@pytest.mark.asyncio
@pytest.mark.parametrize("ranker,reason", [("empty", "ranker_empty"), ("error", "embedding_unavailable")])
async def test_empty_and_error_are_not_low_scores(monkeypatch, ranker, reason):
    calls = install(monkeypatch, ranker=ranker)
    result = await axiom.screen_papers_node(state())
    assert result["screening_diagnostics"]["reason"] == reason
    assert result["papers"] == []
    assert not any(c[0] == "judge" for c in calls)


@pytest.mark.asyncio
@pytest.mark.parametrize("output", ["missing", "conflict", "error"])
async def test_invalid_judge_never_certifies_evidence(monkeypatch, output):
    # missing: the fixture keeps dropping the last ID on every retry, so it stays
    # unassessed. conflict: sensor1 always gets direct+irrelevant, so it is
    # discarded each time and never certified. error: judge raises on the chunk.
    install(monkeypatch, output=output)
    result = await axiom.screen_papers_node(state())
    assert result["papers"] == [] and result["error"]
    diag = result.get("screening_diagnostics", {})
    if output == "error":
        assert diag["reason"] == "relevance_judge_unavailable"
        return
    assert diag["reason"] == "invalid_judge_output"
    assert diag["judge_unassessed"] == 1
    unassessed = "sensor2" if output == "missing" else "sensor1"
    assert [f["paper_id"] for f in diag["judge_failed_ids"]] == [unassessed]
    assert unassessed not in diag["direct_paper_ids"]
    if output == "conflict":
        assert diag["judge_recovery"]["conflicting_ids"] >= 1


@pytest.mark.asyncio
@pytest.mark.parametrize("output", ["duplicate", "foreign"])
async def test_recoverable_judge_noise_keeps_valid_decisions(monkeypatch, output):
    # duplicate: identical repeated label is accepted once. foreign: the unknown
    # ID is dropped while requested decisions are kept.
    install(monkeypatch, output=output)
    result = await axiom.screen_papers_node(state())
    diag = result["screening_diagnostics"]
    assert not result.get("error")
    assert sorted(p["paper_id"] for p in result["papers"]) == ["sensor1", "sensor2"]
    assert "unknown" not in diag["direct_paper_ids"]
    assert diag["judge_unassessed"] == 0
    key = "duplicate_ids" if output == "duplicate" else "extra_ids"
    assert diag["judge_recovery"][key] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("score", [float("nan"), float("inf"), "0.9", None])
async def test_invalid_ranker_scores_are_not_relevance_rejections(monkeypatch, score):
    install(monkeypatch)

    async def rank(self, papers, query, job_id, limit):
        return [{**papers[0], "relevance_score": score, "rank": 1}]

    monkeypatch.setattr(axiom.QdrantVectorStore, "index_and_rank", rank)
    result = await axiom.screen_papers_node(state())
    assert result["screening_diagnostics"]["reason"] == "invalid_ranker_output"
    assert result["papers"] == []


@pytest.mark.asyncio
async def test_top_k_retry_without_domain_does_not_restore_rejected_input(monkeypatch):
    install(monkeypatch, label="irrelevant")
    s = state()
    s["literature_context"].pop("domain_terms")
    s["required_terms"] = []
    result = await axiom.screen_papers_node(s)
    assert result["error"] and result["papers"] == []


@pytest.mark.parametrize(
    "mode,k", [("top_k", None), ("top_k", 0), ("top_k", 31), ("top_k", True), ("threshold", 2), ("bogus", None)]
)
def test_invalid_mission_policy_rejected(mode, k):
    with pytest.raises(ValidationError):
        ProgramRequest(
            objective="Investigate classification evidence",
            scope="Development-only experiments",
            literature_screening_mode=mode,
            literature_screening_top_k=k,
        )


def test_mission_defaults_and_opt_in():
    kwargs = dict(objective="Investigate classification evidence", scope="Development-only experiments")
    assert ProgramRequest(**kwargs).literature_screening_mode == "threshold"
    assert (
        ProgramRequest(
            **kwargs, literature_screening_mode="top_k", literature_screening_top_k=10
        ).literature_screening_top_k
        == 10
    )


@pytest.mark.asyncio
async def test_program_dispatch_carries_frozen_screening_policy():
    from src.research_programs.service import ResearchProgramService

    captured = []
    repo = SimpleNamespace(
        dispatch=lambda program, callback: callback(),
        save=lambda *a, **kw: None,
    )
    literature = SimpleNamespace(submit=lambda program, cycle: captured.append(dict(cycle["literature_context"])))
    service = ResearchProgramService(repo, literature=literature, experiments=object())
    program = {
        "program_id": "fixture",
        "project_id": "fixture",
        "revision": 0,
        "deadline": (datetime.now(UTC) + timedelta(hours=1)).isoformat(),
        "mission": {"literature_screening_mode": "top_k", "literature_screening_top_k": 7},
        "state": {
            "phase": "literature_dispatch",
            "cycles": [
                {"number": 1, "review_job_id": "fixture-review", "literature_context": {"domain_terms": ["gas sensor"]}}
            ],
        },
    }
    await service.tick(program)
    assert captured == [{"domain_terms": ["gas sensor"], "screening_mode": "top_k", "screening_top_k": 7}]
    assert program["state"]["phase"] == "literature_wait"
