"""Chunked relevance judging. No network, no LLM."""

from types import SimpleNamespace

import pytest

from src.agents.nodes import axiom
from src.config import get_settings
from src.research_programs.literature_outcome import screening_evidence
from tests.test_agents.test_program_literature_policy import paper, program_state


def papers(n):
    return [
        paper(f"s{i:02d}", f"Gas sensor drift study {i}", f"Gas sensor drift compensation in array {i}.")
        for i in range(n)
    ]


def install(monkeypatch, fail_chunks=(), fail_mode="error"):
    calls = []
    monkeypatch.setattr(get_settings(), "qdrant_enabled", True)
    monkeypatch.setattr(get_settings(), "qdrant_fallback_enabled", False)

    class Store:
        collection = "fixture"
        embedding_model = "fixture-model"

        def __init__(self, **kwargs):
            pass

        async def index_and_rank(self, items, query, job_id, limit):
            return [{**p, "relevance_score": 0.9 - i * 0.01, "rank": i + 1} for i, p in enumerate(items)]

    # Papers of a failing chunk fail on every call (first call and recovery retries).
    failing = {f"s{c * 10 + i:02d}" for c in fail_chunks for i in range(10)}

    async def judge(payload):
        ids = [line[4:] for line in payload["papers_text"].split("\n") if line.startswith("ID: ")]
        calls.append(ids)
        if failing & set(ids):
            if fail_mode == "error":
                raise ValueError("fixture judge outage")
            ids = [pid for pid in ids if pid not in failing]  # persistently drops these IDs
        # Reverse order so the merge must restore the candidate order.
        return SimpleNamespace(
            decisions=[SimpleNamespace(paper_id=pid, label="direct", reason="ok") for pid in reversed(ids)]
        )

    monkeypatch.setattr(axiom, "QdrantVectorStore", Store)
    monkeypatch.setattr(axiom, "_StructuredLLMInvoker", lambda *a, **kw: SimpleNamespace(ainvoke=judge))
    return calls


def state(n):
    ctx = {"domain_terms": ["gas sensor"], "screening_mode": "top_k", "screening_top_k": min(n, 30)}
    return program_state(papers=papers(n), literature_context=ctx, search_attempt=2, max_results=30)


@pytest.mark.asyncio
async def test_25_papers_three_chunks_merged_in_order(monkeypatch):
    calls = install(monkeypatch)
    result = await axiom.screen_papers_node(state(25))
    diag = result["screening_diagnostics"]
    assert [len(c) for c in calls] == [10, 10, 5]
    assert (
        [d["paper_id"] for d in diag["judge_decisions"]]
        == diag["judge_candidate_ids"]
        == [f"s{i:02d}" for i in range(25)]
    )
    assert [c["status"] for c in diag["judge_chunks"]] == ["ok"] * 3
    assert diag["judge_failed_ids"] == [] and diag["direct"] == 25
    assert not result.get("error")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fail_mode,reason", [("error", "relevance_judge_unavailable"), ("missing", "invalid_judge_output")]
)
async def test_one_chunk_failing_keeps_partial_results(monkeypatch, fail_mode, reason):
    install(monkeypatch, fail_chunks={1}, fail_mode=fail_mode)
    result = await axiom.screen_papers_node(state(25))
    diag = result["screening_diagnostics"]
    assert [c["status"] for c in diag["judge_chunks"]] == ["ok", "failed", "ok"]
    assert diag["judge_chunks"][1]["reason"] == reason
    assert [f["paper_id"] for f in diag["judge_failed_ids"]] == [f"s{i:02d}" for i in range(10, 20)]
    assert {(f["chunk_index"], f["reason"]) for f in diag["judge_failed_ids"]} == {(1, reason)}
    judged = [f"s{i:02d}" for i in (*range(10), *range(20, 25))]
    assert [d["paper_id"] for d in diag["judge_decisions"]] == judged
    assert diag["direct_paper_ids"] == judged and diag["direct"] == 15
    ev = screening_evidence(diag)
    assert ev["assessed"] and ev["judge_partial"] and ev["judge_failed_count"] == 10
    assert any(w.startswith("RELEVANCE_JUDGE_PARTIAL") for w in result["source_warnings"])


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_mode", ["error", "missing"])
async def test_all_chunks_failing_is_not_assessed(monkeypatch, fail_mode):
    install(monkeypatch, fail_chunks={0, 1, 2}, fail_mode=fail_mode)
    result = await axiom.screen_papers_node(state(25))
    diag = result["screening_diagnostics"]
    assert result["error"] and result["papers"] == []
    assert len(diag["judge_failed_ids"]) == 25
    assert not screening_evidence(diag)["assessed"]


@pytest.mark.asyncio
@pytest.mark.parametrize("n", [1, 10])
async def test_up_to_ten_papers_single_call_unchanged(monkeypatch, n):
    calls = install(monkeypatch)
    result = await axiom.screen_papers_node(state(n))
    diag = result["screening_diagnostics"]
    assert len(calls) == 1 and len(calls[0]) == n
    assert "judge_chunks" not in diag and "judge_failed_ids" not in diag
    assert len(diag["judge_decisions"]) == n


@pytest.mark.asyncio
async def test_single_chunk_failure_behaves_as_before(monkeypatch):
    install(monkeypatch, fail_chunks={0})
    result = await axiom.screen_papers_node(state(5))
    diag = result["screening_diagnostics"]
    assert diag["reason"] == "relevance_judge_unavailable"
    assert any(w.startswith("RELEVANCE_JUDGE_UNAVAILABLE") for w in result["source_warnings"])


@pytest.mark.asyncio
async def test_context_overrides_batch_size(monkeypatch):
    calls = install(monkeypatch)
    st = state(12)
    st["literature_context"]["judge_batch_size"] = 4
    await axiom.screen_papers_node(st)
    assert [len(c) for c in calls] == [4, 4, 4]
