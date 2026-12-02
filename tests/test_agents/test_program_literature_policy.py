"""Program retrieval regressions. No provider, embedding service or sandbox calls."""

import asyncio
import contextlib
import errno
import socket
import sys
import traceback
from types import SimpleNamespace

import pytest
from langgraph.graph import END, StateGraph

from src.agents import graph
from src.agents.literature_policy import (
    DEFAULT_MIN_EMBEDDING_SCORE,
    DEFAULT_REQUIRED_SUPPORTING,
    anchor_queries,
    can_repair_screening,
    check_direct_coverage,
    min_embedding_score,
    required_supporting_papers,
    select_candidates,
)
from src.agents.nodes import axiom
from src.agents.prompts.query_refinement import QueryRefinementResult
from src.agents.state import AgentState
from src.config import get_settings
from src.services.jobs import _progress_payload
from tests.test_agents.test_graph import paper


def program_state(**overrides):
    return {
        "original_topic": "Which mechanisms explain gas sensor drift?",
        "normalized_question": "Which mechanisms explain gas sensor drift?",
        "sub_queries": ["gas sensor drift compensation"],
        "query_history": ["gas sensor drift compensation"],
        "literature_context": {"domain_terms": ["gas sensor", "electronic nose"]},
        "required_terms": ["Yeo-Johnson transformation", "macro-F1 stability"],
        "excluded_terms": ["intrusion detection"],
        "search_attempt": 1,
        "max_search_attempts": 3,
        "max_results": 2,
        "execution_mode": "autonomous",
    } | overrides


def candidates():
    return [
        paper("sensor1", "Gas sensor drift compensation", "We study drift mechanisms in a gas sensor array."),
        paper("sensor2", "Gas sensor temporal drift", "Gas sensor calibration and drift under changing conditions."),
        paper("noise", "Intrusion detection compensation", "Gas sensor metadata for intrusion detection."),
        paper("other", "Feature transformation", "Yeo-Johnson transformation improves macro-F1 stability."),
    ]


def test_relaxed_required_phrases_keep_domain_and_exclusions():
    state = program_state()
    selected, diagnostics = select_candidates(candidates(), state, state["sub_queries"], 10)
    assert {p["paper_id"] for p in selected} == {"sensor1", "sensor2"}
    assert diagnostics["strict_lexical_candidates"] == 0
    assert diagnostics["required_terms_relaxed"] is True
    assert all("relevance_label" not in p for p in selected)  # still unchecked candidates
    legacy = state | {"literature_context": {}}
    assert select_candidates(candidates()[:2], legacy, state["sub_queries"], 10)[0] == []


def test_queries_keep_domain_without_duplicating_existing_anchor():
    assert anchor_queries(["robust calibration", "electronic nose calibration"], ["gas sensor", "electronic nose"]) == [
        "gas sensor robust calibration",
        "electronic nose calibration",
    ]


@pytest.mark.parametrize("label, expected", [("direct", 2), ("irrelevant", 0)])
async def test_relaxation_still_requires_llm_relevance_and_never_reuses_rejected_papers(monkeypatch, label, expected):
    state = program_state(papers=candidates(), search_attempt=2)
    monkeypatch.setattr(get_settings(), "qdrant_enabled", True)

    class Store:
        collection = "fixture"

        def __init__(self, **kwargs):
            pass

        async def index_and_rank(self, papers, query, job_id, limit):
            assert {p["paper_id"] for p in papers} == {"sensor1", "sensor2"}
            return [{**p, "relevance_score": 0.8, "rank": i + 1} for i, p in enumerate(papers)]

    async def judge(payload):
        return SimpleNamespace(
            decisions=[
                SimpleNamespace(paper_id=pid, label=label, reason="Fixture verdict") for pid in ("sensor1", "sensor2")
            ]
        )

    monkeypatch.setattr(axiom, "QdrantVectorStore", Store)
    monkeypatch.setattr(axiom, "_StructuredLLMInvoker", lambda *a, **kw: SimpleNamespace(ainvoke=judge))
    result = await axiom.screen_papers_node(state)
    assert len(result["papers"]) == expected
    diagnostics = _progress_payload(result)["screening_diagnostics"]
    assert diagnostics["required_terms_relaxed"] is True
    if expected == 0:
        assert result["error"]
        assert diagnostics["reason"] == "insufficient_direct_coverage"
        assert result["_ledger"][-1]["emitted"] == 0


async def test_missing_embedding_is_resource_failure_not_search_repair(monkeypatch):
    monkeypatch.setattr(get_settings(), "qdrant_enabled", False)
    state = program_state(papers=candidates())
    result = await axiom.screen_papers_node(state)
    assert result["screening_diagnostics"]["reason"] == "embedding_unavailable"
    assert graph.after_screen_papers(state | result) == "fail"


@pytest.mark.parametrize(
    "change",
    [
        {"literature_context": {}},
        {"screening_repair_count": 1},
        {"search_attempt": 3},
        {"search_health": [{"attempt": 1, "failed_sources": ["arxiv"]}]},
    ],
)
def test_repair_respects_legacy_mode_attempt_budget_and_provider_failures(change):
    state = program_state(error="No relevant papers", screening_diagnostics={"reason": "no_lexical_candidates"})
    assert can_repair_screening(state)
    assert not can_repair_screening(state | change)


@pytest.mark.parametrize("initial_counter", ["missing", None, 0])
async def test_refine_query_node_real_execution_with_missing_none_or_zero_counter(monkeypatch, initial_counter):
    """1. Real refine_query_node execution with counter missing/None/0 and LLM stub returning fresh query.

    Must not crash with TypeError, sets counter=1, clears error, clears papers.
    """

    async def fake_ainvoke(payload):
        return QueryRefinementResult(
            diagnosis="Narrow scope to nearest centroid",
            sub_queries=["phoneme classification nearest centroid elena"],
        )

    monkeypatch.setattr(axiom, "_StructuredLLMInvoker", lambda *a, **kw: SimpleNamespace(ainvoke=fake_ainvoke))

    base = {
        "original_topic": "Phoneme classification nearest centroid",
        "search_query": "Phoneme classification",
        "query_history": ["Phoneme classification"],
        "papers": [paper("p1", "Old paper", "Abstract")],
        "error": "Không có bài báo nào phù hợp để tổng hợp cho truy vấn này.",
        "search_attempt": 1,
        "max_search_attempts": 3,
        "literature_context": {"domain_terms": ["phoneme", "elena"]},
        "screening_diagnostics": {"reason": "insufficient_direct_coverage", "received": 40},
        "search_health": [
            {
                "attempt": 1,
                "successful_sources": ["openalex"],
                "failed_sources": ["arxiv"],
                "result_count": 40,
            }
        ],
    }
    if initial_counter != "missing":
        base["screening_repair_count"] = initial_counter

    state = program_state(**base)
    # Ensure can_repair_screening recognizes this state before node execution
    assert can_repair_screening(state)

    result = await axiom.refine_query_node(state)

    assert result["screening_repair_count"] == 1
    assert result.get("error") is None
    assert result["papers"] == []
    assert result["search_query"] == "phoneme classification nearest centroid elena"
    assert "phoneme classification nearest centroid elena" in result["sub_queries"]
    # Check that after_refine_query routes to search
    assert graph.after_refine_query(state | result) == "search_academic_sources"


@pytest.mark.parametrize("failure_mode", ["llm_exception", "repeated_query"])
async def test_refine_query_node_none_counter_consumes_repair_on_llm_failure_or_repeated_query(
    monkeypatch, failure_mode
):
    """2. Counter None with LLM stub failing or returning repeated query.

    Must consume repair (counter=1), preserve error, and route to fail (never loop or reach search/snowball).
    """

    async def fake_ainvoke(payload):
        if failure_mode == "llm_exception":
            raise RuntimeError("LLM rate limit / timeout")
        # repeated query already in query_history
        return QueryRefinementResult(
            diagnosis="Stale repeat",
            sub_queries=["phoneme classification"],
        )

    monkeypatch.setattr(axiom, "_StructuredLLMInvoker", lambda *a, **kw: SimpleNamespace(ainvoke=fake_ainvoke))

    state = program_state(
        original_topic="Phoneme classification",
        search_query="phoneme classification",
        query_history=["phoneme classification"],
        papers=[paper("p1", "Old paper", "Abstract")],
        error="Không có bài báo nào phù hợp để tổng hợp cho truy vấn này.",
        search_attempt=1,
        max_search_attempts=3,
        screening_repair_count=None,
        literature_context={"domain_terms": ["phoneme", "elena"]},
        screening_diagnostics={"reason": "insufficient_direct_coverage", "received": 40},
        search_health=[
            {
                "attempt": 1,
                "successful_sources": ["openalex"],
                "failed_sources": ["arxiv"],
                "result_count": 40,
            }
        ],
    )

    result = await axiom.refine_query_node(state)

    # Repair is consumed even on model failure or stale query
    assert result["screening_repair_count"] == 1
    assert result.get("error") is not None
    # Routing must fail; does not continue to search
    assert graph.after_refine_query(state | result) == "fail"


def test_can_repair_screening_partial_failure_zero_results_with_diagnostics_received_blocks_repair():
    """3. Current attempt partial failure returns 0 results, even when diagnostics.received=185.

    Must block repair: diagnostics.received cannot rescue a zero-result attempt.
    """
    state = program_state(
        error="Không có bài báo nào phù hợp",
        screening_diagnostics={"reason": "insufficient_direct_coverage", "received": 185},
        search_health=[
            {
                "attempt": 1,
                "successful_sources": ["openalex"],
                "failed_sources": ["arxiv"],
                "result_count": 0,
            }
        ],
    )
    assert not can_repair_screening(state)
    assert graph.after_screen_papers(state) == "fail"


def test_can_repair_screening_older_attempt_results_do_not_rescue_current_outage_or_missing_health():
    """4. Attempt 1 has results, but attempt 2 has outage or missing health entry."""
    # Sub-case A: Attempt 2 has outage
    state_outage = program_state(
        search_attempt=2,
        max_search_attempts=4,
        error="Total search outage in attempt 2",
        screening_diagnostics={"reason": "no_lexical_candidates", "received": 0},
        search_health=[
            {
                "attempt": 1,
                "successful_sources": ["openalex"],
                "failed_sources": [],
                "result_count": 50,
            },
            {
                "attempt": 2,
                "successful_sources": [],
                "failed_sources": ["openalex", "arxiv"],
                "result_count": 0,
            },
        ],
    )
    assert not can_repair_screening(state_outage)
    assert graph.after_screen_papers(state_outage) == "fail"

    # Sub-case B: Attempt 2 missing entirely from health
    state_missing = program_state(
        search_attempt=2,
        max_search_attempts=4,
        error="Attempt 2 missing health",
        screening_diagnostics={"reason": "no_lexical_candidates", "received": 0},
        search_health=[
            {
                "attempt": 1,
                "successful_sources": ["openalex"],
                "failed_sources": [],
                "result_count": 50,
            }
        ],
    )
    assert not can_repair_screening(state_missing)
    assert graph.after_screen_papers(state_missing) == "fail"


def test_can_repair_screening_indeterminate_health_entries_block_repair():
    """5. Current health entry has empty source lists, or missing metadata.

    Must block repair and must not crash on missing keys.
    """
    # Empty source lists
    state_empty = program_state(
        error="Empty source lists",
        screening_diagnostics={"reason": "no_lexical_candidates", "received": 0},
        search_health=[
            {
                "attempt": 1,
                "successful_sources": [],
                "failed_sources": [],
                "result_count": 0,
            }
        ],
    )
    assert not can_repair_screening(state_empty)
    assert graph.after_screen_papers(state_empty) == "fail"

    # Bare entry with missing keys
    state_bare = program_state(
        error="Bare health entry",
        screening_diagnostics={"reason": "no_lexical_candidates", "received": 0},
        search_health=[{"attempt": 1}],
    )
    assert not can_repair_screening(state_bare)
    assert graph.after_screen_papers(state_bare) == "fail"


def test_can_repair_screening_indeterminate_positive_count_does_not_combine_with_zero_result_success():
    """6. Entry success=0 combined with indeterminate entry having count>0 must not certify data.

    Only an entry that itself has successful_sources AND positive result_count qualifies.
    """
    # Entry 1: success reported but result_count=0
    # Entry 2: result_count=25 but successful_sources=[]
    state_split = program_state(
        error="Partial failure with unattached counts",
        screening_diagnostics={"reason": "insufficient_direct_coverage", "received": 25},
        search_health=[
            {
                "attempt": 1,
                "successful_sources": ["openalex"],
                "failed_sources": ["arxiv"],
                "result_count": 0,
            },
            {
                "attempt": 1,
                "successful_sources": [],
                "failed_sources": [],
                "result_count": 25,
            },
        ],
    )
    assert not can_repair_screening(state_split)
    assert graph.after_screen_papers(state_split) == "fail"

    # Valid case: successful_sources and result_count>0 are together in the same entry
    state_valid = program_state(
        error="Valid partial failure",
        screening_diagnostics={"reason": "insufficient_direct_coverage", "received": 25},
        search_health=[
            {
                "attempt": 1,
                "successful_sources": ["openalex"],
                "failed_sources": ["arxiv"],
                "result_count": 25,
                "warnings": ["arxiv: 406 Not Acceptable"],
            }
        ],
    )
    assert can_repair_screening(state_valid)
    assert graph.after_screen_papers(state_valid) == "refine_query"
    # failed_sources and warnings must remain preserved
    assert state_valid["search_health"][0]["failed_sources"] == ["arxiv"]
    assert state_valid["search_health"][0]["warnings"] == ["arxiv: 406 Not Acceptable"]


def test_can_repair_screening_negative_controls():
    """7. Negative controls: total outage, service errors, domain missing, budget exhausted."""
    # Service error: embedding_unavailable
    state_emb = program_state(
        error="Embedding error",
        screening_diagnostics={"reason": "embedding_unavailable", "received": 40},
        search_health=[{"attempt": 1, "successful_sources": ["openalex"], "result_count": 40}],
    )
    assert not can_repair_screening(state_emb)

    # Missing domain
    state_nodomain = program_state(
        literature_context={},
        error="Quality rejection",
        screening_diagnostics={"reason": "no_lexical_candidates", "received": 40},
        search_health=[{"attempt": 1, "successful_sources": ["openalex"], "result_count": 40}],
    )
    assert not can_repair_screening(state_nodomain)

    # Search budget exhausted
    state_nobudget = program_state(
        search_attempt=3,
        max_search_attempts=3,
        error="Quality rejection",
        screening_diagnostics={"reason": "no_lexical_candidates", "received": 40},
        search_health=[{"attempt": 3, "successful_sources": ["openalex"], "result_count": 40}],
    )
    assert not can_repair_screening(state_nobudget)

    # Already repaired once
    state_repaired = program_state(
        screening_repair_count=1,
        error="Quality rejection",
        screening_diagnostics={"reason": "no_lexical_candidates", "received": 40},
        search_health=[{"attempt": 1, "successful_sources": ["openalex"], "result_count": 40}],
    )
    assert not can_repair_screening(state_repaired)


def test_can_repair_screening_historical_jobs_counterfactual_none_and_missing():
    """Verify historical checkpoints route to refine_query with both None and missing key."""
    for has_none in [True, False]:
        hist_state = {
            "error": "Không có bài báo nào phù hợp để tổng hợp cho truy vấn này.",
            "search_attempt": 1,
            "max_search_attempts": 4,
            "literature_context": {
                "domain_terms": ["phoneme", "openml", "elena", "keel"],
                "method_terms": ["nearest centroid", "classifier fusion", "logistic regression"],
                "screening_mode": "top_k",
                "screening_top_k": 10,
            },
            "screening_diagnostics": {
                "reason": "insufficient_direct_coverage",
                "received": 185,
                "direct": 0,
                "supporting": 0,
                "domain_candidates": 22,
                "lexical_candidates": 14,
            },
            "search_health": [
                {
                    "requested_query": "Phoneme dataset classification kernel methods performance",
                    "executed_query": "Phoneme dataset classification kernel methods performance",
                    "successful_sources": ["openalex", "semantic_scholar"],
                    "failed_sources": ["arxiv"],
                    "warnings": ["arxiv: 406 Not Acceptable"],
                    "result_count": 43,
                    "attempt": 1,
                },
                {
                    "requested_query": "Ensemble models vs nearest-centroid Phoneme dataset",
                    "executed_query": "Ensemble models vs nearest-centroid Phoneme dataset",
                    "successful_sources": ["openalex", "semantic_scholar"],
                    "failed_sources": ["arxiv"],
                    "warnings": ["arxiv: 406 Not Acceptable"],
                    "result_count": 35,
                    "attempt": 1,
                },
            ],
        }
        if has_none:
            hist_state["screening_repair_count"] = None

        assert can_repair_screening(hist_state)
        assert graph.after_screen_papers(hist_state) == "refine_query"


async def test_stategraph_screening_repair_full_cycle_and_stop(monkeypatch):
    """End-to-end StateGraph execution: screening rejection -> routing -> refine_query -> search -> screening -> stop.

    Verifies call counts, query propagation, search attempt increment, single-repair limit,
    and clean termination without fabricated coverage.
    """
    call_counts = {"screen": 0, "refine": 0, "search": 0}
    captured_queries = []

    async def fake_ainvoke(payload):
        call_counts["refine"] += 1
        return QueryRefinementResult(
            diagnosis="Refine to phoneme ELENA classification",
            sub_queries=["phoneme ELENA kernel methods classification"],
        )

    monkeypatch.setattr(axiom, "_StructuredLLMInvoker", lambda *a, **kw: SimpleNamespace(ainvoke=fake_ainvoke))

    async def screen_node(state):
        call_counts["screen"] += 1
        # Rejects both on attempt 1 and attempt 2 (insufficient direct coverage)
        return {
            "papers": [],
            "error": "Không có bài báo nào phù hợp để tổng hợp cho truy vấn này.",
            "screening_diagnostics": {
                "reason": "insufficient_direct_coverage",
                "received": len(state.get("papers", [])),
                "direct": 0,
                "supporting": 0,
            },
        }

    async def search_node(state):
        call_counts["search"] += 1
        captured_queries.append(state.get("sub_queries"))
        attempt = state.get("search_attempt", 1) + 1
        # Search produces 20 candidate papers on attempt 2
        return {
            "search_attempt": attempt,
            "papers": [paper(f"p_{attempt}_{i}", f"Title {i}", "Abstract") for i in range(20)],
            "search_health": list(state.get("search_health", []))
            + [
                {
                    "attempt": attempt,
                    "successful_sources": ["openalex"],
                    "failed_sources": ["arxiv"],
                    "result_count": 20,
                }
            ],
        }

    async def fail_node(state):
        return {"status": "error"}

    async def snowball_node(state):
        pytest.fail("Bypassed screening to snowball_expand!")

    builder = StateGraph(AgentState)
    builder.add_node("screen_papers", screen_node)
    builder.add_node("refine_query", axiom.refine_query_node)
    builder.add_node("search_academic_sources", search_node)
    builder.add_node("fail", fail_node)
    builder.add_node("snowball_expand", snowball_node)

    builder.set_entry_point("screen_papers")
    builder.add_conditional_edges("screen_papers", graph.after_screen_papers)
    builder.add_conditional_edges("refine_query", graph.after_refine_query)
    builder.add_edge("search_academic_sources", "screen_papers")
    builder.add_edge("fail", END)
    builder.add_edge("snowball_expand", END)

    initial_state = program_state(
        search_query="phoneme classification",
        sub_queries=["phoneme classification"],
        query_history=["phoneme classification"],
        papers=[paper("p0", "Initial", "Abstract")],
        search_attempt=1,
        max_search_attempts=3,
        screening_repair_count=None,
        literature_context={"domain_terms": ["phoneme", "elena"]},
        screening_diagnostics={"reason": "insufficient_direct_coverage", "received": 40},
        search_health=[
            {
                "attempt": 1,
                "successful_sources": ["openalex"],
                "failed_sources": ["arxiv"],
                "result_count": 40,
            }
        ],
    )

    async with _collect_asyncio_tasks_if_hanging(4.0, "full_cycle_test"):
        final_state = await builder.compile().ainvoke(initial_state, {"recursion_limit": 12})

    # Verifications:
    # 1. screen_node ran exactly twice (attempt 1 rejection -> attempt 2 rejection)
    assert call_counts["screen"] == 2
    # 2. refine_query ran exactly once
    assert call_counts["refine"] == 1
    # 3. search ran exactly once with the new refined query
    assert call_counts["search"] == 1
    assert captured_queries == [["phoneme ELENA kernel methods classification"]]
    # 4. Final state reflects stopped on failure after exactly 1 repair
    assert final_state["status"] == "error"
    assert final_state["screening_repair_count"] == 1
    assert final_state["search_attempt"] == 2


@contextlib.asynccontextmanager
async def _collect_asyncio_tasks_if_hanging(timeout_seconds: float = 4.0, test_name: str = "test"):
    """Watchdog that collects and logs all asyncio tasks and thread stacks if execution takes > timeout_seconds."""
    loop = asyncio.get_running_loop()

    async def _watchdog():
        try:
            await asyncio.sleep(timeout_seconds)
            sys.stderr.write(f"\n\n{'=' * 25} ASYNCIO DIAGNOSTIC AT WAIT POINT ({test_name}) {'=' * 25}\n")
            tasks = [t for t in asyncio.all_tasks(loop) if t is not asyncio.current_task()]
            sys.stderr.write(f"Total active asyncio tasks: {len(tasks)}\n")
            for idx, task in enumerate(tasks):
                sys.stderr.write(
                    f"\n[Task {idx}] Name: {task.get_name()} | Done: {task.done()} | Cancelled: {task.cancelled()}\n"
                )
                sys.stderr.write(f"  Coro: {task.get_coro()}\n")
                stack = task.get_stack()
                sys.stderr.write(f"  Stack ({len(stack)} frames):\n")
                for frame in stack:
                    sys.stderr.write(
                        f'    File "{frame.f_code.co_filename}", line {frame.f_lineno}, in {frame.f_code.co_name}\n'
                    )
            sys.stderr.write(f"\n{'-' * 20} Active Thread Stacks {'-' * 20}\n")
            for thread_id, frame in sys._current_frames().items():
                sys.stderr.write(f"\nThread {thread_id}:\n")
                traceback.print_stack(frame, file=sys.stderr)
            sys.stderr.write(f"{'=' * 75}\n\n")
        except asyncio.CancelledError:
            pass

    watcher_task = asyncio.create_task(_watchdog(), name=f"watchdog_{test_name}")
    try:
        yield
    finally:
        watcher_task.cancel()
        try:
            await watcher_task
        except asyncio.CancelledError:
            pass


@pytest.mark.parametrize("model_result", ["fresh", "repeated", "unavailable"])
async def test_graph_repair_is_bounded_and_clears_error_only_for_new_query(monkeypatch, model_result):
    async def refine(payload):
        assert "no_lexical_candidates" in payload["deficiency"]
        if model_result == "unavailable":
            raise RuntimeError("Provider unavailable")
        return QueryRefinementResult(
            diagnosis="Use domain terminology",
            sub_queries=[
                "gas sensor calibration mechanisms" if model_result == "fresh" else "gas sensor drift compensation"
            ],
        )

    monkeypatch.setattr(axiom, "_StructuredLLMInvoker", lambda *a, **kw: SimpleNamespace(ainvoke=refine))
    searches = []

    async def search(state):
        searches.append(state["sub_queries"])
        assert state.get("error") is None
        assert state["papers"] == []
        return {"search_attempt": state["search_attempt"] + 1}

    async def screen(state):
        return {
            "papers": [],
            "error": "No relevant papers",
            "screening_diagnostics": {"reason": "no_lexical_candidates"},
        }

    async def fail(state):
        return {"status": "error"}

    async def snowball(state):
        pytest.fail("Bypassed screening")

    builder = StateGraph(AgentState)
    builder.add_node("screen_papers", screen)
    builder.add_node("refine_query", axiom.refine_query_node)
    builder.add_node("search_academic_sources", search)
    builder.add_node("fail", fail)
    builder.add_node("snowball_expand", snowball)
    builder.set_entry_point("screen_papers")
    builder.add_conditional_edges("screen_papers", graph.after_screen_papers)
    builder.add_conditional_edges("refine_query", graph.after_refine_query)
    builder.add_edge("search_academic_sources", "screen_papers")
    builder.add_edge("fail", END)
    builder.add_edge("snowball_expand", END)

    async with _collect_asyncio_tasks_if_hanging(4.0, f"graph_repair_{model_result}"):
        result = await builder.compile().ainvoke(program_state(papers=candidates()), {"recursion_limit": 12})

    assert result["status"] == "error"
    assert result["screening_repair_count"] == 1
    assert len(searches) == (1 if model_result == "fresh" else 0)


async def test_graph_repair_does_not_open_unintended_network_sockets(monkeypatch):
    """Ensure graph repair screening loop remains completely in-memory with zero outbound network calls."""
    connection_attempts = []

    def guarded_connect(self, address):
        connection_attempts.append(("connect", address))
        sys.stderr.write(f"\n[NETWORK GUARD] Blocked connect({address})\n")
        raise ConnectionRefusedError(f"Unintended outbound network connection to {address} during unit test")

    def guarded_connect_ex(self, address):
        connection_attempts.append(("connect_ex", address))
        sys.stderr.write(f"\n[NETWORK GUARD] Blocked connect_ex({address})\n")
        return errno.ECONNREFUSED

    def guarded_create_connection(address, *args, **kwargs):
        connection_attempts.append(("socket_create_connection", address))
        sys.stderr.write(f"\n[NETWORK GUARD] Blocked socket.create_connection({address})\n")
        raise ConnectionRefusedError(f"Unintended socket.create_connection to {address}")

    def guarded_getaddrinfo(host, port, *args, **kwargs):
        connection_attempts.append(("getaddrinfo", (host, port)))
        sys.stderr.write(f"\n[NETWORK GUARD] Blocked getaddrinfo({host}, {port})\n")
        raise socket.gaierror(errno.EAI_NONAME, f"Blocked getaddrinfo to {host}:{port}")

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", guarded_connect_ex)
    monkeypatch.setattr(socket, "create_connection", guarded_create_connection)
    monkeypatch.setattr(socket, "getaddrinfo", guarded_getaddrinfo)

    loop = asyncio.get_running_loop()

    async def guarded_loop_create_connection(*args, **kwargs):
        connection_attempts.append(("loop_create_connection", args, kwargs))
        sys.stderr.write(f"\n[NETWORK GUARD] Blocked loop.create_connection({args})\n")
        raise ConnectionRefusedError(f"Unintended loop.create_connection to {args}")

    async def guarded_loop_getaddrinfo(host, port, *args, **kwargs):
        connection_attempts.append(("loop_getaddrinfo", (host, port)))
        sys.stderr.write(f"\n[NETWORK GUARD] Blocked loop.getaddrinfo({host}, {port})\n")
        raise socket.gaierror(errno.EAI_NONAME, f"Blocked loop.getaddrinfo to {host}:{port}")

    monkeypatch.setattr(loop, "create_connection", guarded_loop_create_connection)
    monkeypatch.setattr(loop, "getaddrinfo", guarded_loop_getaddrinfo)

    async def refine(payload):
        return QueryRefinementResult(diagnosis="Refined", sub_queries=["gas sensor calibration mechanisms"])

    monkeypatch.setattr(axiom, "_StructuredLLMInvoker", lambda *a, **kw: SimpleNamespace(ainvoke=refine))

    async def screen(state):
        return {
            "papers": [],
            "error": "No relevant papers",
            "screening_diagnostics": {"reason": "no_lexical_candidates"},
        }

    async def search(state):
        return {"search_attempt": state["search_attempt"] + 1}

    async def fail(state):
        return {"status": "error"}

    async def snowball(state):
        pytest.fail("Bypassed screening")

    builder = StateGraph(AgentState)
    builder.add_node("screen_papers", screen)
    builder.add_node("refine_query", axiom.refine_query_node)
    builder.add_node("search_academic_sources", search)
    builder.add_node("fail", fail)
    builder.add_node("snowball_expand", snowball)
    builder.set_entry_point("screen_papers")
    builder.add_conditional_edges("screen_papers", graph.after_screen_papers)
    builder.add_conditional_edges("refine_query", graph.after_refine_query)
    builder.add_edge("search_academic_sources", "screen_papers")
    builder.add_edge("fail", END)
    builder.add_edge("snowball_expand", END)

    async with _collect_asyncio_tasks_if_hanging(4.0, "network_guard_test"):
        result = await builder.compile().ainvoke(program_state(papers=candidates()), {"recursion_limit": 12})

    assert result["status"] == "error"
    assert result["screening_repair_count"] == 1
    assert len(connection_attempts) == 0, f"Unintended network connections attempted: {connection_attempts}"


def test_policy_defaults_for_jobs_without_context():
    """Ordinary reviews and old checkpoints get strict defaults."""
    for state in ({}, {"literature_context": {}}, {"literature_context": None}):
        assert min_embedding_score(state) == DEFAULT_MIN_EMBEDDING_SCORE == 0.4
        assert required_supporting_papers(state) == DEFAULT_REQUIRED_SUPPORTING == 2


def test_pilot_gas_policy_overrides_defaults():
    """Gas pilot configures relaxed thresholds through literature_context."""
    state = {"literature_context": {"min_embedding_score": 0.28, "required_supporting": 1}}
    assert min_embedding_score(state) == 0.28
    assert required_supporting_papers(state) == 1


def test_policy_zero_values_are_valid_not_fallback():
    """0.0 and 0 are legitimate policy values, not triggers for default fallback."""
    state = {"literature_context": {"min_embedding_score": 0.0, "required_supporting": 0}}
    assert min_embedding_score(state) == 0.0
    assert required_supporting_papers(state) == 0


def test_policy_partial_config_uses_defaults_for_missing():
    """When only one policy field is set, the other uses the system default."""
    state = {"literature_context": {"min_embedding_score": 0.28}}
    assert min_embedding_score(state) == 0.28
    assert required_supporting_papers(state) == DEFAULT_REQUIRED_SUPPORTING

    state2 = {"literature_context": {"required_supporting": 1}}
    assert min_embedding_score(state2) == DEFAULT_MIN_EMBEDDING_SCORE
    assert required_supporting_papers(state2) == 1


def test_policy_invalid_types_fallback_to_defaults():
    """Invalid types (strings, negatives) are ignored and defaults apply."""
    state = {"literature_context": {"min_embedding_score": "high", "required_supporting": "two"}}
    assert min_embedding_score(state) == DEFAULT_MIN_EMBEDDING_SCORE
    assert required_supporting_papers(state) == DEFAULT_REQUIRED_SUPPORTING


@pytest.mark.parametrize(
    "direct, supporting, req_supporting, expected_ok",
    [
        # 2+ direct always passes regardless of supporting
        (2, 0, 2, True),
        (2, 0, 1, True),
        (3, 0, 2, True),
        # 1 direct + enough supporting
        (1, 2, 2, True),  # default policy: 1d + 2s = OK
        (1, 1, 1, True),  # pilot Gas: 1d + 1s = OK
        (1, 0, 0, True),  # required_supporting=0: only need 1d
        # 1 direct + not enough supporting
        (1, 1, 2, False),  # default policy: 1d + 1s < 2 required
        (1, 0, 1, False),  # pilot Gas: 1d + 0s < 1 required
        # 0 direct always fails
        (0, 5, 2, False),
        (0, 5, 1, False),
        (0, 5, 0, False),
        (0, 0, 0, False),
    ],
)
def test_check_direct_coverage_combinations(direct, supporting, req_supporting, expected_ok):
    state = {"literature_context": {"required_supporting": req_supporting}}
    ok, msg = check_direct_coverage(state, direct, supporting)
    assert ok is expected_ok
    if not ok:
        assert "INSUFFICIENT_DIRECT_COVERAGE" in msg


def test_coverage_warning_message_matches_policy():
    """Warning messages must accurately reflect the required_supporting value."""
    _, msg0 = check_direct_coverage({"literature_context": {"required_supporting": 0}}, 0, 0)
    assert "1 direct paper" in msg0

    _, msg1 = check_direct_coverage({"literature_context": {"required_supporting": 1}}, 0, 0)
    assert "1 supporting paper" in msg1

    _, msg2 = check_direct_coverage({"literature_context": {"required_supporting": 2}}, 0, 0)
    assert "2 supporting papers" in msg2

    # Default (no context) should produce the same message as required_supporting=2
    _, msg_default = check_direct_coverage({}, 0, 0)
    assert msg_default == msg2


@pytest.mark.parametrize(
    "score, pilot_passes, default_passes",
    [
        (0.2799, False, False),  # Just below pilot threshold
        (0.2800, True, False),  # Exactly at pilot threshold
        (0.3200, True, False),  # Between pilot and default
        (0.3999, True, False),  # Just below default threshold
        (0.4000, True, True),  # Exactly at default threshold
        (0.5000, True, True),  # Above both thresholds
    ],
)
async def test_embedding_threshold_boundary(monkeypatch, score, pilot_passes, default_passes):
    """Verify that the embedding filter uses the per-job threshold, not the global constant."""
    monkeypatch.setattr(get_settings(), "qdrant_enabled", True)

    async def judge(payload):
        return SimpleNamespace(
            decisions=[
                SimpleNamespace(paper_id=pid, label="direct", reason="Offline boundary fixture")
                for pid in ("sensor1", "sensor2")
            ]
        )

    monkeypatch.setattr(axiom, "_StructuredLLMInvoker", lambda *a, **kw: SimpleNamespace(ainvoke=judge))

    class Store:
        collection = "fixture"

        def __init__(self, **kwargs):
            pass

        async def index_and_rank(self, papers, query, job_id, limit):
            return [{**p, "relevance_score": score, "rank": i + 1} for i, p in enumerate(papers)]

    monkeypatch.setattr(axiom, "QdrantVectorStore", Store)

    # Test with pilot Gas policy (0.28)
    pilot_state = program_state(
        papers=candidates(),
        literature_context={"domain_terms": ["gas sensor"], "min_embedding_score": 0.28, "required_supporting": 1},
    )
    result_pilot = await axiom.screen_papers_node(pilot_state)
    pilot_embedding_passed = result_pilot["screening_diagnostics"].get("embedding_passed", 0)
    assert (pilot_embedding_passed > 0) == pilot_passes, (
        f"score={score} pilot_passes={pilot_passes} got embedding_passed={pilot_embedding_passed}"
    )

    # Test with default policy (no min_embedding_score in context)
    default_state = program_state(
        papers=candidates(),
        literature_context={"domain_terms": ["gas sensor"]},
    )
    result_default = await axiom.screen_papers_node(default_state)
    default_embedding_passed = result_default["screening_diagnostics"].get("embedding_passed", 0)
    assert (default_embedding_passed > 0) == default_passes, (
        f"score={score} default_passes={default_passes} got embedding_passed={default_embedding_passed}"
    )


@pytest.mark.parametrize(
    "req_supporting, label_pairs, expect_papers",
    [
        # 1 direct + 1 supporting: passes pilot (req=1), fails default (req=2)
        (1, [("sensor1", "direct"), ("sensor2", "supporting")], True),
        (2, [("sensor1", "direct"), ("sensor2", "supporting")], False),
        # 2 direct: passes both
        (1, [("sensor1", "direct"), ("sensor2", "direct")], True),
        (2, [("sensor1", "direct"), ("sensor2", "direct")], True),
    ],
)
async def test_coverage_policy_controls_screening_outcome(monkeypatch, req_supporting, label_pairs, expect_papers):
    state = program_state(
        papers=candidates(),
        search_attempt=2,
        literature_context={
            "domain_terms": ["gas sensor"],
            "min_embedding_score": 0.28,
            "required_supporting": req_supporting,
        },
    )
    monkeypatch.setattr(get_settings(), "qdrant_enabled", True)

    class Store:
        collection = "fixture"

        def __init__(self, **kwargs):
            pass

        async def index_and_rank(self, papers, query, job_id, limit):
            return [{**p, "relevance_score": 0.8, "rank": i + 1} for i, p in enumerate(papers)]

    async def judge(payload):
        label_map = dict(label_pairs)
        return SimpleNamespace(
            decisions=[
                SimpleNamespace(paper_id=pid, label=label_map.get(pid, "irrelevant"), reason="Fixture")
                for pid in label_map
            ]
        )

    monkeypatch.setattr(axiom, "QdrantVectorStore", Store)
    monkeypatch.setattr(axiom, "_StructuredLLMInvoker", lambda *a, **kw: SimpleNamespace(ainvoke=judge))
    result = await axiom.screen_papers_node(state)
    assert bool(result["papers"]) == expect_papers
    diagnostics = result["screening_diagnostics"]
    assert diagnostics["required_supporting"] == req_supporting


def test_domain_scoping_excludes_out_of_domain_before_embedding():
    """Out-of-domain papers are filtered at lexical stage, never reach embedding."""
    all_papers = [
        paper("gas1", "Gas sensor drift correction", "Electronic nose drift compensation in gas sensor arrays."),
        paper("nlp1", "Transformer language model", "Attention mechanisms improve NLP benchmark performance."),
        paper("gas2", "Gas sensor array calibration", "Gas sensor calibration methods for electronic nose devices."),
        paper("cv1", "Image classification neural network", "Convolutional networks for visual recognition tasks."),
    ]
    state = program_state(
        papers=all_papers,
        required_terms=[],
        excluded_terms=[],
    )
    selected, diagnostics = select_candidates(all_papers, state, ["gas sensor drift"], 10)
    # Only gas sensor papers should pass domain filtering
    selected_ids = {p["paper_id"] for p in selected}
    assert "gas1" in selected_ids
    assert "gas2" in selected_ids
    assert "nlp1" not in selected_ids
    assert "cv1" not in selected_ids
    assert diagnostics["domain_candidates"] == 2


@pytest.mark.parametrize(
    "lit_context, expect_score, expect_supporting",
    [
        # Default policy (no context / empty)
        ({}, 0.40, 2),
        # Pilot Gas policy
        ({"domain_terms": ["gas sensor"], "min_embedding_score": 0.28, "required_supporting": 1}, 0.28, 1),
        # Zero values policy
        ({"domain_terms": ["gas sensor"], "min_embedding_score": 0.0, "required_supporting": 0}, 0.0, 0),
    ],
)
async def test_effective_policy_recorded_when_lexical_filtering_rejects_all(
    lit_context, expect_score, expect_supporting
):
    """When papers fail lexical filtering (no_lexical_candidates), diagnostics must
    record the effective policy min_embedding_score and required_supporting.
    """
    out_of_domain = [
        paper("p1", "Cooking pasta at home", "Boil water and add salt for Italian pasta."),
    ]
    state = program_state(
        papers=out_of_domain,
        literature_context=lit_context or {"domain_terms": ["gas sensor"]},
    )
    result = await axiom.screen_papers_node(state)
    diag = result["screening_diagnostics"]
    assert diag["reason"] == "no_lexical_candidates"
    assert diag["min_embedding_score"] == expect_score
    assert diag["required_supporting"] == expect_supporting


@pytest.mark.parametrize(
    "lit_context, expect_score, expect_supporting",
    [
        # Default policy
        ({}, 0.40, 2),
        # Pilot Gas policy
        ({"domain_terms": ["gas sensor"], "min_embedding_score": 0.28, "required_supporting": 1}, 0.28, 1),
        # Zero values policy
        ({"domain_terms": ["gas sensor"], "min_embedding_score": 0.0, "required_supporting": 0}, 0.0, 0),
    ],
)
async def test_effective_policy_recorded_when_embedding_threshold_rejects_all(
    monkeypatch, lit_context, expect_score, expect_supporting
):
    """When all papers pass lexical but fail embedding threshold (below_embedding_threshold),
    diagnostics must record the effective policy min_embedding_score and required_supporting.
    """
    in_domain = [
        paper("p1", "Gas sensor drift measurement", "A sensor array for gas detection."),
    ]
    state = program_state(
        papers=in_domain,
        literature_context=lit_context or {"domain_terms": ["gas sensor"]},
    )
    monkeypatch.setattr(get_settings(), "qdrant_enabled", True)

    class LowScoreStore:
        collection = "fixture"

        def __init__(self, **kwargs):
            pass

        async def index_and_rank(self, papers, query, job_id, limit):
            return [{**p, "relevance_score": -0.5, "rank": 1} for p in papers]

    monkeypatch.setattr(axiom, "QdrantVectorStore", LowScoreStore)
    result = await axiom.screen_papers_node(state)
    diag = result["screening_diagnostics"]
    assert diag["reason"] == "below_embedding_threshold"
    assert diag["min_embedding_score"] == expect_score
    assert diag["required_supporting"] == expect_supporting


async def test_screening_papers_emits_log_trace_on_evaluation(monkeypatch):
    """screen_papers_node must emit a structured log_trace event recording screening attrition and policy."""
    trace_calls = []

    def fake_log_trace(operation, event, **fields):
        trace_calls.append({"operation": operation, "event": event, **fields})

    monkeypatch.setattr(axiom, "log_trace", fake_log_trace)
    monkeypatch.setattr(get_settings(), "qdrant_enabled", True)

    class LowScoreStore:
        collection = "fixture"

        def __init__(self, **kwargs):
            pass

        async def index_and_rank(self, papers, query, job_id, limit):
            return [{**p, "relevance_score": -0.5, "rank": 1} for p in papers]

    monkeypatch.setattr(axiom, "QdrantVectorStore", LowScoreStore)

    papers = [paper("p1", "Gas sensor drift measurement", "A sensor array for gas detection.")]
    state = program_state(
        papers=papers,
        literature_context={"domain_terms": ["gas sensor"], "min_embedding_score": 0.28, "required_supporting": 1},
    )

    result = await axiom.screen_papers_node(state)
    assert result.get("error") is not None

    screening_traces = [t for t in trace_calls if t["operation"] == "screening_papers"]
    assert len(screening_traces) == 1
    trace = screening_traces[0]
    assert trace["event"] == "evaluated"
    assert trace["status"] == "failed"
    assert trace["reason"] == "below_embedding_threshold"
    assert trace["min_embedding_score"] == 0.28
    assert trace["required_supporting"] == 1
    assert trace["received"] == 1
    assert trace["accepted"] == 0
    assert trace["embedding_passed"] == 0
    assert "latency_ms" in trace
