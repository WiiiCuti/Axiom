"""Metadata-first retrieval and the abstract-only direct-label policy (owner decision 2026-10-02).

No network: providers, Qdrant, the PDF check and the LLM judge are all faked.
"""

from types import SimpleNamespace

import pytest

from src.agents.literature_policy import apply_direct_quote_rule, direct_evidence_counts, validate_direct_quote
from src.agents.nodes import axiom
from src.agents.tools import openalex as search_tool
from src.config import get_settings
from src.services import paper_ingestion
from tests.test_agents.test_graph import paper

DOMAIN = ["phoneme", "openml", "elena", "keel"]
ABSTRACT = (
    "We compare 11 classifier fusion models on the   Phoneme data set from the ELENA database. "
    "The decision templates reached the lowest error rate of all combiners."
)


def judged(label="direct", quote=None, basis="abstract_only", abstract=ABSTRACT, pid="p1"):
    return {
        **paper(pid, "Decision templates", abstract),
        "relevance_label": label,
        "relevance_reason": "fixture",
        "evidence_quote": quote,
        "evidence_basis": basis,
    }


def test_verbatim_quote_with_domain_term_keeps_abstract_only_direct():
    quote = "compare 11 classifier fusion models on the Phoneme data set"  # whitespace + case differ
    assert validate_direct_quote(judged(quote=quote.upper()), DOMAIN) == (True, "verbatim_quote_ok")


def test_paraphrased_quote_is_downgraded():
    out = apply_direct_quote_rule([judged(quote="Eleven fusion models were compared on Phoneme")], DOMAIN)
    assert out[0]["relevance_label"] == "supporting"
    assert out[0]["direct_validation"] == {
        "verdict": "downgraded",
        "reason": "quote_not_verbatim_in_abstract",
        "original_label": "direct",
    }


def test_verbatim_quote_without_domain_term_downgrades_abstract_only():
    quote = "The decision templates reached the lowest error rate of all combiners."
    out = apply_direct_quote_rule([judged(quote=quote)], DOMAIN)
    assert out[0]["relevance_label"] == "supporting"
    assert out[0]["direct_validation"]["reason"] == "quote_lacks_domain_term"


def test_full_text_paper_with_fabricated_quote_is_downgraded():
    out = apply_direct_quote_rule(
        [judged(quote="SVM beat nearest centroid by 9% on Phoneme", basis="full_text")], DOMAIN
    )
    assert out[0]["relevance_label"] == "supporting"
    assert out[0]["direct_validation"]["reason"] == "quote_not_verbatim_in_abstract"


def test_full_text_verbatim_quote_needs_no_domain_term():
    quote = "The decision templates reached the lowest error rate of all combiners."
    out = apply_direct_quote_rule([judged(quote=quote, basis="full_text")], DOMAIN)
    assert out[0]["relevance_label"] == "direct"
    assert out[0]["direct_validation"]["verdict"] == "kept"


def test_missing_quote_and_missing_domain_terms_downgrade_and_other_labels_untouched():
    supporting = judged(label="supporting", quote=None)
    out = apply_direct_quote_rule([judged(quote=None), supporting], DOMAIN)
    assert out[0]["direct_validation"]["reason"] == "missing_evidence_quote"
    assert out[1] == supporting
    quote = "compare 11 classifier fusion models on the Phoneme data set"
    assert validate_direct_quote(judged(quote=quote), []) == (False, "abstract_only_without_domain_terms")


def test_gate_counts_split_by_basis_and_infer_legacy_papers():
    papers = [
        judged(pid="a", basis="abstract_only"),
        judged(pid="b", basis="full_text"),
        judged(pid="c", label="supporting"),
        {**paper("legacy", "t", "x"), "relevance_label": "direct", "pdf_url": "https://x.org/a.pdf"},
    ]
    assert direct_evidence_counts(papers) == {"direct_abstract_only_count": 1, "direct_full_text_count": 2}


def _node_state():
    return {
        "original_topic": "kernel methods vs nearest centroid",
        "sub_queries": ["phoneme kernel svm benchmark"],
        "literature_context": {"domain_terms": DOMAIN},
        "max_results": 10,
    }


async def _node_payloads(monkeypatch, flag):
    monkeypatch.setattr(get_settings(), "literature_metadata_first", flag)
    calls = []

    async def fake_search(payload):
        calls.append(payload)
        return {"papers": [], "warnings": [], "health": {"successful_sources": ["openalex"], "failed_sources": []}}

    monkeypatch.setattr(axiom, "search_academic_sources", SimpleNamespace(ainvoke=fake_search))
    await axiom.search_academic_sources_node(_node_state())
    return calls


async def test_flag_off_node_sends_the_unchanged_payload(monkeypatch):
    limit = max(10, get_settings().max_ranked_papers)
    assert await _node_payloads(monkeypatch, False) == [
        {"query": "phoneme kernel svm benchmark", "limit": limit, "include_health": True, "anchor_terms": DOMAIN}
    ]


async def test_flag_on_node_requests_metadata_only(monkeypatch):
    limit = max(10, get_settings().max_ranked_papers)
    assert await _node_payloads(monkeypatch, True) == [
        {
            "query": "phoneme kernel svm benchmark",
            "limit": limit,
            "include_health": True,
            "anchor_terms": DOMAIN,
            "metadata_only": True,
        }
    ]


class RecordingService:
    calls: list = []

    def __init__(self, *args, **kwargs):
        pass

    async def search_downloadable_with_health(self, query, limit, *, anchor_terms=None):
        self.calls.append(("search_downloadable_with_health", query, limit, anchor_terms))
        return [], [], {"successful_sources": ["openalex"], "failed_sources": []}

    async def search_metadata_all_sources(self, query, limit, *, anchor_terms=None):
        self.calls.append(("search_metadata_all_sources", query, limit, anchor_terms))
        return [], [], {"successful_sources": ["openalex"], "failed_sources": []}

    async def search_all_sources(self, query, limit, *, anchor_terms=None):
        self.calls.append(("search_all_sources", query, limit, anchor_terms))
        return [], []

    async def close(self):
        pass


@pytest.mark.parametrize(
    "payload, expected",
    [
        (
            {"query": "q", "limit": 20, "include_health": True, "anchor_terms": DOMAIN},
            [("search_downloadable_with_health", "q", 20, DOMAIN)],
        ),
        ({"query": "q", "limit": 20}, [("search_all_sources", "q", 20, None)]),
        (
            {"query": "q", "limit": 20, "include_health": True, "anchor_terms": DOMAIN, "metadata_only": True},
            [("search_metadata_all_sources", "q", 20, DOMAIN)],
        ),
        ({"query": "q", "limit": 20, "metadata_only": True}, [("search_metadata_all_sources", "q", 20, None)]),
    ],
)
async def test_tool_routes_to_pdf_gate_unless_metadata_only(monkeypatch, payload, expected):
    RecordingService.calls = []
    monkeypatch.setattr(search_tool, "AcademicSearchService", RecordingService)
    await search_tool.search_academic_sources.ainvoke(payload)
    assert RecordingService.calls == expected


def _verifier(downloadable_ids, seen, *, fail=False):
    class FakeService:
        def __init__(self, *args, **kwargs):
            pass

        async def verify_downloadable(self, papers):
            seen.append([p["paper_id"] for p in papers])
            if fail:
                raise RuntimeError("network down")
            return [p for p in papers if p["paper_id"] in downloadable_ids]

        async def close(self):
            pass

    return FakeService


async def test_assign_evidence_basis_and_fail_safe(monkeypatch):
    seen = []
    papers = [judged(pid="a", basis=None), judged(pid="b", basis=None)]
    monkeypatch.setattr(axiom, "AcademicSearchService", _verifier({"a"}, seen))
    tagged = await axiom._assign_evidence_basis(papers, [])
    assert [p["evidence_basis"] for p in tagged] == ["full_text", "abstract_only"]
    warnings = []
    monkeypatch.setattr(axiom, "AcademicSearchService", _verifier({"a"}, seen, fail=True))
    tagged = await axiom._assign_evidence_basis(papers, warnings)
    assert [p["evidence_basis"] for p in tagged] == ["abstract_only", "abstract_only"]
    assert warnings and warnings[0].startswith("DOWNLOAD_VERIFICATION_UNAVAILABLE")


SENSOR_ABSTRACTS = {
    "s1": "We study drift mechanisms in a gas sensor array and report a 12% lower error after compensation.",
    "s2": "Gas sensor calibration under changing conditions reduces drift by half in our experiments.",
    "s3": "Gas sensor baseline methods are surveyed for context.",
}


def _screen_state():
    return {
        "original_topic": "Which mechanisms explain gas sensor drift?",
        "normalized_question": "Which mechanisms explain gas sensor drift?",
        "sub_queries": ["gas sensor drift compensation"],
        "query_history": ["gas sensor drift compensation"],
        "literature_context": {"domain_terms": ["gas sensor"], "required_supporting": 1},
        "required_terms": [],
        "excluded_terms": [],
        "search_attempt": 1,
        "max_search_attempts": 3,
        "max_results": 5,
        "execution_mode": "autonomous",
        "papers": [
            {**paper(pid, f"Gas sensor drift {pid}", text), "pdf_url": f"https://x.org/{pid}.pdf"}
            for pid, text in SENSOR_ABSTRACTS.items()
        ],
    }


async def _screen(monkeypatch, decisions, downloadable, *, flag=True):
    monkeypatch.setattr(get_settings(), "qdrant_enabled", True)
    monkeypatch.setattr(get_settings(), "literature_metadata_first", flag)

    class Store:
        collection = "fixture"

        def __init__(self, **kwargs):
            pass

        async def index_and_rank(self, papers, query, job_id, limit):
            return [{**p, "relevance_score": 0.9, "rank": i + 1} for i, p in enumerate(papers)]

    async def judge(_payload):
        return SimpleNamespace(
            decisions=[
                SimpleNamespace(paper_id=pid, label=label, reason="Fixture verdict", evidence_quote=quote)
                for pid, (label, quote) in decisions.items()
            ]
        )

    seen = []
    monkeypatch.setattr(axiom, "QdrantVectorStore", Store)
    monkeypatch.setattr(axiom, "_StructuredLLMInvoker", lambda *a, **kw: SimpleNamespace(ainvoke=judge))
    monkeypatch.setattr(axiom, "AcademicSearchService", _verifier(downloadable, seen))
    return await axiom.screen_papers_node(_screen_state()), seen


async def test_flag_on_screening_verifies_only_kept_papers_and_counts_by_basis(monkeypatch):
    decisions = {
        "s1": ("direct", "drift mechanisms in a gas sensor array and report a 12% lower error"),
        "s2": ("direct", "reduces drift by half in our experiments"),  # verbatim, full text, no domain term needed
        "s3": ("background", None),
    }
    result, seen = await _screen(monkeypatch, decisions, downloadable={"s2"})
    assert seen == [["s1", "s2"]]  # background paper never reaches the PDF check
    by_id = {p["paper_id"]: p for p in result["papers"]}
    assert by_id["s1"]["evidence_basis"] == "abstract_only"
    assert by_id["s2"]["evidence_basis"] == "full_text"
    assert {p["relevance_label"] for p in by_id.values()} == {"direct"}
    diagnostics = result["screening_diagnostics"]
    assert diagnostics["direct_abstract_only_count"] == 1
    assert diagnostics["direct_full_text_count"] == 1
    assert diagnostics["direct"] == 2
    ledger = result["_ledger"][-1]
    assert ledger["stage"] == "screen_papers"
    assert ledger["detail"]["direct_abstract_only_count"] == 1
    assert ledger["detail"]["direct_full_text_count"] == 1


async def test_flag_on_downgrade_of_abstract_only_direct_can_fail_the_gate(monkeypatch):
    decisions = {
        "s1": ("direct", "a 12% lower error after compensation"),  # verbatim but names no domain term
        "s2": ("direct", "Calibration halves drift."),  # fabricated
        "s3": ("background", None),
    }
    result, _seen = await _screen(monkeypatch, decisions, downloadable=set())
    assert result["papers"] == [] and result["error"]
    diagnostics = result["screening_diagnostics"]
    assert diagnostics["direct"] == 0 and diagnostics["supporting"] == 2
    # IDs propagate to the program cycle for exploratory eligibility and labelling.
    assert diagnostics["direct_paper_ids"] == []
    assert sorted(diagnostics["supporting_paper_ids"]) == ["s1", "s2"]
    reasons = {row["paper_id"]: row["reason"] for row in diagnostics["direct_validation"]}
    assert reasons == {"s1": "quote_lacks_domain_term", "s2": "quote_not_verbatim_in_abstract"}


async def test_flag_off_screening_does_not_verify_or_validate(monkeypatch):
    decisions = {"s1": ("direct", None), "s2": ("direct", None), "s3": ("background", None)}
    result, seen = await _screen(monkeypatch, decisions, downloadable=set(), flag=False)
    assert seen == []
    assert [p["relevance_label"] for p in result["papers"]] == ["direct", "direct"]
    assert all("evidence_basis" not in p and "evidence_quote" not in p for p in result["papers"])
    assert result["screening_diagnostics"]["direct_full_text_count"] == 2  # PDF-gated corpus


async def test_ingestion_never_fetches_abstract_only_paper(monkeypatch, tmp_path):
    async def forbidden_fetch(*args, **kwargs):
        raise AssertionError("abstract_only paper must not be fetched")

    monkeypatch.setattr(paper_ingestion, "fetch_public_document", forbidden_fetch)
    record = {**judged(), "pdf_url": "https://example.org/paper.pdf"}
    documents, warnings = await paper_ingestion.ingest_papers([record], "job", root=tmp_path)
    assert documents[0]["downloaded"] is False
    assert warnings == ["PDF_SKIPPED_ABSTRACT_ONLY:p1"]
    markdown = (tmp_path / "job" / "p1.md").read_text(encoding="utf-8")
    assert "evidence basis: abstract_only" in markdown and "Phoneme data set" in markdown
    assert axiom._pdf_attrition(warnings) == {"abstract_only_policy": 1}


async def test_fulltext_contexts_skip_abstract_only_papers(monkeypatch):
    monkeypatch.setattr(get_settings(), "qdrant_enabled", True)
    asked = []

    class Store:
        def __init__(self, **kwargs):
            pass

        async def retrieve_claim_evidence(self, topic, job_id, paper_ids, limit):
            asked.extend(paper_ids)
            return [{"quote": "full text passage", "source_level": "full_text"}]

    monkeypatch.setattr(axiom, "QdrantVectorStore", Store)
    papers = [judged(pid="abs"), judged(pid="full", basis="full_text")]
    contexts = await axiom._fulltext_first_contexts(papers, "topic", {"job_id": "j"})
    assert asked == ["full"]
    assert contexts["abs"] == {"text": ABSTRACT, "source_level": "abstract"}
    assert contexts["full"]["source_level"] == "full_text"
