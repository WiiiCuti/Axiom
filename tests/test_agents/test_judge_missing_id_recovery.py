"""Missing-ID recovery in chunked relevance judging. No network, no LLM."""

from types import SimpleNamespace

import pytest

from src.agents.nodes import axiom
from src.research_programs.literature_outcome import screening_evidence
from tests.test_agents.test_judge_chunking import install, state


def scripted(monkeypatch, script):
    """script(call_index, requested_ids) -> list of returned ids (may raise)."""
    calls = install(monkeypatch)

    async def judge(payload):
        ids = [line[4:] for line in payload["papers_text"].split("\n") if line.startswith("ID: ")]
        calls.append(ids)
        out = script(len(calls) - 1, ids)
        return SimpleNamespace(decisions=[SimpleNamespace(paper_id=pid, label="direct", reason="ok") for pid in out])

    monkeypatch.setattr(axiom, "_StructuredLLMInvoker", lambda *a, **kw: SimpleNamespace(ainvoke=judge))
    return calls


@pytest.mark.asyncio
async def test_full_valid_chunks_make_no_extra_calls(monkeypatch):
    calls = scripted(monkeypatch, lambda i, ids: ids)
    diag = (await axiom.screen_papers_node(state(25)))["screening_diagnostics"]
    assert [len(c) for c in calls] == [10, 10, 5]
    rec = diag["judge_recovery"]
    assert rec["retry_calls"] == rec["missing_ids"] == rec["unassessed"] == rec["chunks_invalid_before_recovery"] == 0
    assert diag["direct"] == 25


@pytest.mark.asyncio
async def test_partial_response_recovered_by_retry(monkeypatch):
    # First call omits the last two IDs (as observed live); the retry returns them.
    calls = scripted(monkeypatch, lambda i, ids: ids[:-2] if i == 0 else ids)
    result = await axiom.screen_papers_node(state(10))
    diag = result["screening_diagnostics"]
    assert calls[1] == ["s08", "s09"] and len(calls) == 2
    assert [d["paper_id"] for d in diag["judge_decisions"]] == [f"s{i:02d}" for i in range(10)]
    rec = diag["judge_recovery"]
    assert (rec["missing_ids"], rec["retry_calls"], rec["recovered"], rec["unassessed"]) == (2, 1, 2, 0)
    assert (
        diag["judge_chunks"][0]["status"] == "ok"
        and diag["judge_chunks"][0]["initial_reason"] == "invalid_judge_output"
    )
    assert diag["judge_failed_ids"] == [] and diag["direct"] == 10 and not result.get("error")


@pytest.mark.asyncio
async def test_extra_and_duplicate_ids_dropped(monkeypatch):
    calls = scripted(monkeypatch, lambda i, ids: [*ids, ids[0], "ghost", "s99"])
    result = await axiom.screen_papers_node(state(5))
    diag = result["screening_diagnostics"]
    assert len(calls) == 1
    ids = [d["paper_id"] for d in diag["judge_decisions"]]
    assert ids == [f"s{i:02d}" for i in range(5)]
    rec = diag["judge_recovery"]
    assert (rec["extra_ids"], rec["duplicate_ids"], rec["unassessed"]) == (2, 1, 0)
    assert "ghost" not in diag["direct_paper_ids"] and diag["direct"] == 5


@pytest.mark.asyncio
async def test_conflicting_duplicate_is_rejudged(monkeypatch):
    calls = install(monkeypatch)

    async def judge(payload):
        ids = [line[4:] for line in payload["papers_text"].split("\n") if line.startswith("ID: ")]
        calls.append(ids)
        out = [SimpleNamespace(paper_id=pid, label="direct", reason="ok") for pid in ids]
        if len(calls) == 1:
            out.append(SimpleNamespace(paper_id=ids[0], label="irrelevant", reason="conflict"))
        return SimpleNamespace(decisions=out)

    monkeypatch.setattr(axiom, "_StructuredLLMInvoker", lambda *a, **kw: SimpleNamespace(ainvoke=judge))
    diag = (await axiom.screen_papers_node(state(5)))["screening_diagnostics"]
    assert calls[1] == ["s00"]
    rec = diag["judge_recovery"]
    assert (rec["conflicting_ids"], rec["recovered"], rec["unassessed"]) == (1, 1, 0)
    assert diag["direct"] == 5 and diag["judge_unassessed"] == 0


@pytest.mark.asyncio
async def test_retry_cannot_smuggle_unrequested_id(monkeypatch):
    # Retry for s09 also returns s03 (already judged, not requested in that call) -> dropped.
    calls = scripted(monkeypatch, lambda i, ids: ids[:-1] if i == 0 else [*ids, "s03"])
    diag = (await axiom.screen_papers_node(state(10)))["screening_diagnostics"]
    assert calls[1] == ["s09"]
    assert diag["judge_recovery"]["extra_ids"] == 1 and diag["direct"] == 10


@pytest.mark.asyncio
async def test_still_missing_is_unassessed_not_dropped(monkeypatch):
    # s07 is never returned; everything else is. Retries + halving cannot recover it.
    calls = scripted(monkeypatch, lambda i, ids: [p for p in ids if p != "s07"])
    result = await axiom.screen_papers_node(state(25))
    diag = result["screening_diagnostics"]
    rec = diag["judge_recovery"]
    assert rec["unassessed"] == 1 and rec["missing_ids"] == 1 and rec["retry_calls"] == 2
    assert len(calls) == 5
    assert [f["paper_id"] for f in diag["judge_failed_ids"]] == ["s07"]
    assert diag["judge_chunks"][0]["status"] == "partial" and diag["judge_chunks"][0]["unassessed_ids"] == ["s07"]
    assert "s07" not in {d["paper_id"] for d in diag["judge_decisions"]} and diag["direct"] == 24
    ev = screening_evidence(diag)
    assert ev["judge_partial"] and ev["judge_failed_count"] == 1
    assert any(w.startswith("RELEVANCE_JUDGE_PARTIAL: 1 of 25") for w in result["source_warnings"])


@pytest.mark.asyncio
async def test_retries_then_halving_down_to_single(monkeypatch):
    # Initial call and both retry rounds return nothing for s06..s09; halving then succeeds per single paper.
    def script(i, ids):
        if i <= 2:
            return [p for p in ids if p < "s06"]
        return ids if len(ids) == 1 else []

    calls = scripted(monkeypatch, script)
    diag = (await axiom.screen_papers_node(state(10)))["screening_diagnostics"]
    assert calls[1] == calls[2] == ["s06", "s07", "s08", "s09"]
    assert ["s06", "s07"] in calls and ["s06"] in calls and ["s09"] in calls
    rec = diag["judge_recovery"]
    assert rec["unassessed"] == 0 and rec["recovered"] == 4 and diag["direct"] == 10


@pytest.mark.asyncio
async def test_retry_exception_does_not_fail_chunk(monkeypatch):
    def script(i, ids):
        if i == 0:
            return ids[:-1]
        raise ValueError("fixture outage")

    scripted(monkeypatch, script)
    result = await axiom.screen_papers_node(state(10))
    diag = result["screening_diagnostics"]
    assert diag["judge_recovery"]["unassessed"] == 1 and diag["direct"] == 9
    assert [f["paper_id"] for f in diag["judge_failed_ids"]] == ["s09"]
