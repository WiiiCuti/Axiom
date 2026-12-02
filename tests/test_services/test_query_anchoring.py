"""Domain-term anchoring of provider queries (no network).

The anchor terms come from the caller (literature_context.domain_terms); nothing
here is topic-specific except the recorded live sub-queries used as fixtures.
"""

import json
from pathlib import Path
from urllib.parse import parse_qs, unquote_plus

import httpx
import pytest

from src.agents.literature_policy import anchor_queries
from src.agents.nodes import axiom
from src.services import academic_search
from src.services.academic_search import (
    AcademicSearchService,
    _anchor_search_query,
    _arxiv_search_query,
    _ArxivThrottle,
)

LIVE = Path(__file__).resolve().parents[2] / "audit/screening_repair_live_vsw7x43s"
DOMAIN = ["phoneme", "openml", "elena", "keel"]
# 01_search_input.json + 04_search_input.json sub_queries (audit/ is untracked).
SUB_QUERIES = [
    "Phoneme dataset classification kernel methods performance",
    "Ensemble models vs nearest-centroid Phoneme dataset",
    "Non-linear decision boundaries Phoneme ELENA benchmark",
    "Comparative classification accuracy Phoneme dataset OpenML",
    "Kernel SVM vs nearest-centroid Phoneme classification",
    "Phoneme dataset ELENA classification performance",
    "Phoneme dataset KEEL benchmark nearest-centroid",
    "classification accuracy Phoneme dataset kernel SVM",
    "ensemble models vs nearest-centroid Phoneme dataset ELENA",
    "non-linear decision boundaries Phoneme dataset benchmark",
]


def _clauses(encoded: str) -> list[str]:
    return unquote_plus(encoded).split(" AND ")


def test_fixture_matches_recorded_live_inputs():
    if not LIVE.exists():
        pytest.skip("audit/ not present")
    recorded = []
    for name in ("01_search_input.json", "04_search_input.json"):
        data = json.loads((LIVE / name).read_text())
        assert data["literature_context"]["domain_terms"] == DOMAIN
        recorded += data["sub_queries"]
    assert recorded == SUB_QUERIES


def test_every_real_sub_query_keeps_a_domain_clause_on_arxiv():
    built = {q: _arxiv_search_query(q, anchor_terms=DOMAIN) for q in SUB_QUERIES}
    for query, encoded in built.items():
        clauses = _clauses(encoded)
        assert clauses[0] == "all:phoneme", query
        assert len(clauses) <= 3 and len(set(clauses)) == len(clauses)
    # The case that returned 0 results live: the domain word is no longer cut.
    assert built["Kernel SVM vs nearest-centroid Phoneme classification"] == "all:phoneme+AND+all:kernel+AND+all:svm"
    assert built["Non-linear decision boundaries Phoneme ELENA benchmark"] == (
        "all:phoneme+AND+all:%22non+linear%22+AND+all:decision"
    )
    # Already-anchored builds are unchanged apart from clause order.
    assert built["Phoneme dataset KEEL benchmark nearest-centroid"] == "all:phoneme+AND+all:dataset+AND+all:keel"


def test_without_anchor_terms_the_builder_is_unchanged():
    for query in SUB_QUERIES:
        assert _arxiv_search_query(query, anchor_terms=None) == _arxiv_search_query(query)
        assert _arxiv_search_query(query, anchor_terms=[]) == _arxiv_search_query(query)


def test_first_present_anchor_wins_over_list_order():
    # "openml" is in the query, "phoneme" is not: keep the term the query used.
    assert _clauses(_arxiv_search_query("benchmark suites on OpenML for tabular data", anchor_terms=DOMAIN))[0] == (
        "all:openml"
    )


def test_absent_anchor_is_inserted_and_fills_remaining_slots():
    assert _arxiv_search_query("kernel svm benchmark accuracy", anchor_terms=["cifar-10", "imagenet"]) == (
        "all:%22cifar+10%22+AND+all:kernel+AND+all:svm"
    )


def test_multi_word_anchor_is_one_phrase_and_not_duplicated_by_hyphen_form():
    built = _arxiv_search_query("nearest-centroid shrinkage gene expression", anchor_terms=["nearest centroid"])
    assert _clauses(built) == ['all:"nearest centroid"', "all:shrinkage", "all:gene"]


def test_anchor_terms_without_content_are_ignored():
    assert _arxiv_search_query("kernel svm", anchor_terms=["", "  ", "the"]) == _arxiv_search_query("kernel svm")


def test_openalex_s2_query_anchor_rule():
    assert _anchor_search_query("Kernel SVM vs nearest-centroid Phoneme classification", DOMAIN) == (
        "Kernel SVM vs nearest-centroid Phoneme classification"
    )
    assert _anchor_search_query("kernel svm benchmark", DOMAIN) == "phoneme kernel svm benchmark"
    assert _anchor_search_query("kernel svm benchmark", None) == "kernel svm benchmark"
    # Same decision as the node-level policy for every real sub-query.
    assert [_anchor_search_query(q, DOMAIN) for q in SUB_QUERIES] == anchor_queries(SUB_QUERIES, DOMAIN)


@pytest.fixture
def no_arxiv_wait(monkeypatch):
    now = [0.0]

    async def sleep(seconds):
        now[0] += seconds

    monkeypatch.setattr(academic_search, "_ARXIV_THROTTLE", _ArxivThrottle(3.0, clock=lambda: now[0], sleep=sleep))


def _capturing_service(monkeypatch):
    seen: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        params = parse_qs(request.url.query.decode())
        if request.url.host == "api.openalex.org":
            seen["openalex"] = params["search"][0]
            return httpx.Response(200, json={"results": []})
        if request.url.host == "api.semanticscholar.org":
            seen["semantic_scholar"] = params["query"][0]
            return httpx.Response(200, json={"data": []})
        if request.url.host == "export.arxiv.org":
            seen["arxiv"] = unquote_plus(str(request.url).split("search_query=")[1].split("&")[0])
            return httpx.Response(200, text='<feed xmlns="http://www.w3.org/2005/Atom"></feed>')
        raise AssertionError(request.url.host)

    service = AcademicSearchService(client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(service.settings, "web_discovery_metadata_enabled", False)
    return service, seen


async def test_service_sends_anchored_query_to_every_provider(monkeypatch, no_arxiv_wait):
    service, seen = _capturing_service(monkeypatch)
    _papers, _warnings, health = await service.search_metadata_all_sources(
        "Kernel SVM vs nearest-centroid Phoneme classification", 10, anchor_terms=DOMAIN
    )
    assert seen["openalex"] == seen["semantic_scholar"] == "Kernel SVM vs nearest-centroid Phoneme classification"
    assert seen["arxiv"] == "all:phoneme AND all:kernel AND all:svm"
    assert health["anchor_terms"] == DOMAIN
    assert health["failed_sources"] == []


async def test_anchor_survives_keyword_rewrite_that_drops_it(monkeypatch, no_arxiv_wait):
    async def rewrite(_topic):  # a non-ASCII question rewritten by the LLM without the domain word
        return "kernel methods versus nearest centroid classifier accuracy"

    monkeypatch.setattr(academic_search, "_extract_search_keywords", rewrite)
    service, seen = _capturing_service(monkeypatch)
    _papers, _warnings, health = await service.search_downloadable_with_health(
        "Phương pháp kernel trên bộ dữ liệu Phoneme", 10, anchor_terms=DOMAIN
    )
    expected = "phoneme kernel methods versus nearest centroid classifier accuracy"
    assert seen["openalex"] == seen["semantic_scholar"] == health["executed_query"] == expected
    assert seen["arxiv"].startswith("all:phoneme AND ")


async def test_service_without_anchor_terms_sends_the_query_unchanged(monkeypatch, no_arxiv_wait):
    service, seen = _capturing_service(monkeypatch)
    await service.search_metadata_all_sources("kernel svm benchmark", 10)
    assert seen["openalex"] == seen["semantic_scholar"] == "kernel svm benchmark"
    assert seen["arxiv"] == "all:kernel AND all:svm AND all:benchmark"


async def test_search_node_passes_domain_terms_as_anchor_terms(monkeypatch):
    calls = []

    async def fake_search(payload):
        calls.append(payload)
        return {"papers": [], "warnings": [], "health": {"successful_sources": ["openalex"], "failed_sources": []}}

    class FakeTool:
        ainvoke = staticmethod(fake_search)

    monkeypatch.setattr(axiom, "search_academic_sources", FakeTool())
    result = await axiom.search_academic_sources_node(
        {
            "original_topic": "kernel methods vs nearest centroid",
            "sub_queries": ["kernel svm benchmark", SUB_QUERIES[4]],
            "literature_context": {"domain_terms": DOMAIN},
            "max_results": 10,
        }
    )
    assert [c["query"] for c in calls] == ["phoneme kernel svm benchmark", SUB_QUERIES[4]]
    assert all(c["anchor_terms"] == DOMAIN for c in calls)
    assert result["sub_queries"] == ["phoneme kernel svm benchmark", SUB_QUERIES[4]]
