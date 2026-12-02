"""Co-occurrence retrieval strategy (flag literature_cooccurrence_search). No network."""

from types import SimpleNamespace

import httpx

from src.agents.nodes import axiom
from src.config import Settings, get_settings
from src.services import academic_search
from src.services.academic_search import (
    AcademicSearchService,
    cooccurrence_pairs,
    openalex_cooccurrence_filter,
)

ABSTRACT = " ".join(f"word{i}" for i in range(60))


def work(wid, title, pdf=None):
    return {
        "id": f"https://openalex.org/{wid}",
        "display_name": title,
        "authorships": [{"author": {"display_name": "A. Author"}}],
        "doi": f"https://doi.org/10.1/{wid.lower()}",
        "abstract_inverted_index": {w: [i] for i, w in enumerate(ABSTRACT.split())},
        "publication_year": 2001,
        "best_oa_location": {"pdf_url": pdf} if pdf else None,
        "primary_location": {"landing_page_url": f"https://example.org/{wid}"},
    }


def service_with(handler):
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return AcademicSearchService(client=client), client


def test_flag_defaults_false():
    assert Settings.model_fields["literature_cooccurrence_search"].default is False


def test_pairs_first_term_with_each_other_capped_at_three():
    assert cooccurrence_pairs(["ds", "a", "b", "c", "d"]) == [("ds", "a"), ("ds", "b"), ("ds", "c")]
    assert cooccurrence_pairs(["ds", "DS", " a "]) == [("ds", "a")]
    assert cooccurrence_pairs(["ds"]) == [] and cooccurrence_pairs(None) == []
    # filter syntax characters cannot inject extra filters / OR clauses
    assert cooccurrence_pairs(["ds", "a,b|c:d"]) == [("ds", "a b c d")]
    assert openalex_cooccurrence_filter("ds", "a") == "title_and_abstract.search:ds,title_and_abstract.search:a"


async def test_metadata_only_pairs_send_filter_tag_and_count():
    seen = []

    def handler(request):
        params = dict(request.url.params)
        seen.append(params)
        if params["filter"].endswith(":alpha"):
            body = {"meta": {"count": 2}, "results": [work("W1", "Paper One"), work("W2", "Paper Two")]}
        else:
            body = {"meta": {"count": 1}, "results": [work("W1", "Paper One"), {"id": "bad"}]}
        return httpx.Response(200, json=body)

    service, client = service_with(handler)
    papers, warnings, health = await service.search_openalex_cooccurrence(
        [("ds", "alpha"), ("ds", "beta")], 25, require_downloadable=False
    )
    await client.aclose()
    assert [p["filter"] for p in seen] == [
        "title_and_abstract.search:ds,title_and_abstract.search:alpha",
        "title_and_abstract.search:ds,title_and_abstract.search:beta",
    ]
    assert all("search" not in p and p["per_page"] == "25" for p in seen)
    assert warnings == []
    assert sorted(p["paper_id"] for p in papers) == ["W1", "W2"]  # deduplicated
    assert all(p["retrieval_strategy"] == "cooccurrence" for p in papers)
    assert health["metadata_only"] is True and health["result_count"] == 2
    alpha, beta = health["pairs"]
    assert (alpha["provider_total"], alpha["returned"], alpha["kept"], alpha["status"]) == (2, 2, 2, "ok")
    assert (beta["provider_total"], beta["returned"], beta["kept"]) == (1, 2, 1)


async def test_pdf_gate_applies_when_not_metadata_only(monkeypatch):
    def handler(request):
        return httpx.Response(
            200,
            json={
                "meta": {"count": 2},
                "results": [work("W1", "With Pdf", pdf="https://example.org/w1.pdf"), work("W2", "No Pdf")],
            },
        )

    service, client = service_with(handler)

    async def verify(papers):
        return list(papers)

    monkeypatch.setattr(service, "_verify_downloadable", verify)
    papers, _, health = await service.search_openalex_cooccurrence([("ds", "a")], 10, require_downloadable=True)
    await client.aclose()
    assert [p["paper_id"] for p in papers] == ["W1"]
    assert health["pairs"][0]["kept"] == 1 and health["metadata_only"] is False


async def test_retry_on_429_and_failed_pair_does_not_stop_others(monkeypatch):
    sleeps = []

    async def no_sleep(delay):
        sleeps.append(delay)

    monkeypatch.setattr(academic_search.asyncio, "sleep", no_sleep)
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        flt = request.url.params["filter"]
        if flt.endswith(":a") and calls["n"] == 1:
            return httpx.Response(429, json={})
        if flt.endswith(":bad"):
            return httpx.Response(400, json={"error": "bad filter"})
        return httpx.Response(200, json={"meta": {"count": 1}, "results": [work("W9", "Ok")]})

    service, client = service_with(handler)
    papers, warnings, health = await service.search_openalex_cooccurrence(
        [("ds", "a"), ("ds", "bad"), ("ds", "c")], 10, require_downloadable=False
    )
    await client.aclose()
    assert sleeps == [2.0]  # existing OpenAlex back-off
    assert [e["status"] for e in health["pairs"]] == ["ok", "error", "ok"]
    assert health["pairs"][1]["error_type"] == "OpenAlexClientError"
    assert len(warnings) == 1 and health["failed_sources"] == ["openalex"]
    assert [p["paper_id"] for p in papers] == ["W9"]


def _paper(pid, title, **extra):
    return {
        "paper_id": pid,
        "title": title,
        "authors": ["A"],
        "abstract": ABSTRACT,
        "doi": None,
        "source": "openalex",
        **extra,
    }


async def _run_node(monkeypatch, *, flag, metadata_first, domain):
    monkeypatch.setattr(get_settings(), "literature_cooccurrence_search", flag)
    monkeypatch.setattr(get_settings(), "literature_metadata_first", metadata_first)
    co_calls = []

    async def fake_search(payload):
        return {
            "papers": [_paper("W1", "Shared Paper"), _paper("W2", "Subquery Only")],
            "warnings": [],
            "health": {"successful_sources": ["openalex"], "failed_sources": []},
        }

    async def fake_co(pairs, limit, *, metadata_only):
        co_calls.append({"pairs": pairs, "limit": limit, "metadata_only": metadata_only})
        papers = [
            _paper("W1", "Shared Paper", retrieval_strategy="cooccurrence", cooccurrence_pair=list(pairs[0])),
            _paper("W3", "Cooc Only", retrieval_strategy="cooccurrence", cooccurrence_pair=list(pairs[0])),
        ]
        return {
            "papers": papers,
            "warnings": [],
            "health": {
                "strategy": "cooccurrence",
                "successful_sources": ["openalex"],
                "failed_sources": [],
                "pairs": [
                    {"pair": list(p), "status": "ok", "provider_total": 2, "returned": 2, "kept": 2} for p in pairs
                ],
            },
        }

    monkeypatch.setattr(axiom, "search_academic_sources", SimpleNamespace(ainvoke=fake_search))
    monkeypatch.setattr(axiom, "search_openalex_cooccurrence", fake_co)
    state = {
        "original_topic": "q",
        "sub_queries": ["ds method"],
        "literature_context": {"domain_terms": domain},
        "max_results": 10,
    }
    return await axiom.search_academic_sources_node(state), co_calls


async def test_node_flag_off_never_calls_cooccurrence(monkeypatch):
    result, co_calls = await _run_node(monkeypatch, flag=False, metadata_first=True, domain=["ds", "a", "b"])
    assert co_calls == []
    assert all("retrieval_strategy" not in p for p in result["papers"])


async def test_node_flag_on_merges_dedups_tags_and_records_pairs(monkeypatch):
    domain = ["ds", "a", "b", "c", "d"]
    result, co_calls = await _run_node(monkeypatch, flag=True, metadata_first=True, domain=domain)
    assert len(co_calls) == 1
    assert co_calls[0]["pairs"] == [("ds", "a"), ("ds", "b"), ("ds", "c")]
    assert co_calls[0]["metadata_only"] is True
    by_id = {p["paper_id"]: p for p in result["papers"]}
    assert sorted(by_id) == ["W1", "W2", "W3"]
    assert by_id["W1"]["retrieval_strategy"] == "cooccurrence" and by_id["W1"]["also_found_by_subquery"] is True
    assert by_id["W3"]["also_found_by_subquery"] is False
    assert "retrieval_strategy" not in by_id["W2"]
    co_health = [h for h in result["search_health"] if h.get("strategy") == "cooccurrence"]
    assert len(co_health) == 1 and [e["pair"] for e in co_health[0]["pairs"]] == [["ds", "a"], ["ds", "b"], ["ds", "c"]]


async def test_node_flag_on_without_metadata_first_keeps_pdf_gate(monkeypatch):
    _, co_calls = await _run_node(monkeypatch, flag=True, metadata_first=False, domain=["ds", "a"])
    assert co_calls[0]["metadata_only"] is False


async def test_node_flag_on_single_term_or_failure_is_soft(monkeypatch):
    _, co_calls = await _run_node(monkeypatch, flag=True, metadata_first=True, domain=["ds"])
    assert co_calls == []

    async def boom(pairs, limit, *, metadata_only):
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(get_settings(), "literature_cooccurrence_search", True)
    monkeypatch.setattr(axiom, "search_openalex_cooccurrence", boom)

    async def fake_search(payload):
        return {
            "papers": [_paper("W2", "Subquery Only")],
            "warnings": [],
            "health": {"successful_sources": ["openalex"], "failed_sources": []},
        }

    monkeypatch.setattr(axiom, "search_academic_sources", SimpleNamespace(ainvoke=fake_search))
    result = await axiom.search_academic_sources_node(
        {
            "original_topic": "q",
            "sub_queries": ["ds m"],
            "literature_context": {"domain_terms": ["ds", "a"]},
            "max_results": 10,
        }
    )
    assert [p["paper_id"] for p in result["papers"]] == ["W2"] and "error" not in result
    assert any(
        h.get("strategy") == "cooccurrence" and h["failed_sources"] == ["openalex"] for h in result["search_health"]
    )
