import httpx
import pytest

from src.agents.nodes.axiom import (
    extract_evidence_node,
    plan_search_node,
    search_academic_sources_node,
    synthesize_claims_node,
    validate_grounding_node,
)
from src.agents.state import AgentState, Paper
from src.services.academic_search import AcademicSearchService, rank_papers


def paper(
    paper_id: str,
    title: str,
    abstract: str,
    *,
    year: int = 2024,
    citations: int = 0,
) -> Paper:
    return {
        "paper_id": paper_id,
        "title": title,
        "authors": ["Ada Researcher", "Bao Reviewer"],
        "year": year,
        "doi": None,
        "url": f"https://openalex.org/{paper_id}",
        "abstract": abstract,
        "cited_by_count": citations,
        "is_open_access": True,
    }


def test_rank_papers_prefers_topic_overlap():
    papers = [
        paper("1", "Marine biology survey", "We study coral reefs.", citations=100),
        paper(
            "2",
            "Graph neural networks for drug discovery",
            "A graph neural network predicts molecular properties.",
        ),
    ]
    ranked = rank_papers(papers, "graph neural networks drug discovery", limit=2)
    assert ranked[0]["paper_id"] == "2"
    assert ranked[0]["rank"] == 1
    assert 0 <= ranked[0]["relevance_score"] <= 1


def test_deduplicate_prefers_record_with_richer_abstract():
    short = paper("W001", "Same Paper Reported by Two Providers", "Short abstract.")
    rich = {**short, "paper_id": "W002"}
    rich["abstract"] = "A much richer abstract with methods, data, and results."
    deduplicated = AcademicSearchService._deduplicate([short, rich])
    assert len(deduplicated) == 1
    assert deduplicated[0]["paper_id"] == "W002"


def test_canonical_arxiv_id_strips_versions():
    from src.services.academic_search import canonical_arxiv_id

    assert canonical_arxiv_id("2504.10916v2") == "2504.10916"
    assert canonical_arxiv_id("2504.10916") == "2504.10916"
    assert canonical_arxiv_id("cs/0112017v3") == "cs/0112017"
    assert canonical_arxiv_id("2504.10916v1") == canonical_arxiv_id("2504.10916v2")


def test_arxiv_parser_emits_canonical_identity_with_pinned_content_urls():
    from src.services.academic_search import AcademicSearchService

    atom = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>http://arxiv.org/abs/2504.10916v2</id>
        <title>  A Study of Vision Transformers </title>
        <summary>This study evaluates vision transformers across several medical imaging modalities including computed tomography and magnetic resonance imaging, comparing them against convolutional neural network baselines on public benchmark datasets, and reports accuracy, dice score, calibration, and training cost results together with an ablation over patch sizes and pretraining regimes.</summary>
        <published>2025-04-15T00:00:00Z</published>
        <author><name>A. Author</name></author>
      </entry>
    </feed>"""

    class FakeResponse:
        status_code = 200
        text = atom

        def raise_for_status(self):
            pass

    class FakeClient:
        async def get(self, *args, **kwargs):
            return FakeResponse()

    service = AcademicSearchService(client=FakeClient())

    async def run():
        return await service._search_arxiv("vision transformers", 5)

    import asyncio

    papers = asyncio.run(run())
    assert len(papers) == 1
    record = papers[0]
    # Identity is canonical; content URLs stay pinned to the fetched version.
    assert record["paper_id"] == "arxiv:2504.10916"
    assert record["doi"] == "10.48550/arXiv.2504.10916"
    assert record["url"].endswith("/abs/2504.10916v2")
    assert record["pdf_url"].endswith("/pdf/2504.10916v2.pdf")


def test_agent_contains_contract_nodes():
    from src.agents.graph import uncompiled_graph

    expected_nodes = {
        "plan_search",
        "search_academic_sources",
        "assess_sources",
        "refine_query",
        "screen_papers",
        "extract_evidence",
        "synthesize_claims",
        "validate_grounding",
        "revise_claims",
        "human_review",
        "finalize",
        "fail",
        "general_knowledge",
        "corpus_query",
    }
    assert expected_nodes.issubset(uncompiled_graph.nodes.keys())


def test_intent_guardrail_routes_non_search_queries_without_the_axiom_pipeline():
    from src.agents.graph import after_intent_guardrail

    assert after_intent_guardrail({"intent": "general_knowledge"}) == "general_knowledge"
    assert after_intent_guardrail({"intent": "chat_corpus"}) == "corpus_query"
    assert after_intent_guardrail({"intent": "unsafe"}) == "out_of_scope"


@pytest.mark.asyncio
async def test_compiled_plan_search_preserves_the_requested_topic():
    from langgraph.graph import END, StateGraph

    requested_topic = (
        "The Effect of AI-Generated Personalized Feedback on Self-Regulated "
        "Learning Among University Students in Online Courses"
    )
    workflow = StateGraph(AgentState)
    workflow.add_node("plan_search", plan_search_node)
    workflow.set_entry_point("plan_search")
    workflow.add_edge("plan_search", END)

    result = await workflow.compile().ainvoke({"original_topic": requested_topic})

    assert result["original_topic"] == requested_topic
    # search_query is now the normalized_question (canonical research question)
    # It may differ in wording but must be non-empty and semantically equivalent
    assert isinstance(result["search_query"], str) and len(result["search_query"]) > 0
    assert len(result.get("query_history", [])) > 0


@pytest.mark.asyncio
async def test_plan_search_rejects_missing_topic_instead_of_using_a_default():
    with pytest.raises(ValueError, match="Missing original_topic"):
        await plan_search_node({})


@pytest.mark.asyncio
async def test_openalex_search_overfetches_before_ranking(monkeypatch):
    calls = []

    async def fake_search(payload):
        calls.append(payload)
        return []

    class FakeSearchTool:
        ainvoke = staticmethod(fake_search)

    monkeypatch.setattr("src.agents.nodes.axiom.search_academic_sources", FakeSearchTool())

    result = await search_academic_sources_node(
        {
            "original_topic": "personalized feedback and self-regulated learning",
            "search_query": "personalized feedback and self-regulated learning",
            "max_results": 10,
        }
    )

    assert calls == [
        {
            "query": "personalized feedback and self-regulated learning",
            "limit": 20,
            "include_health": True,
        }
    ]
    assert result["papers"] == []


@pytest.mark.asyncio
async def test_validated_claim_is_linked_to_evidence_row_without_fabricated_outputs(monkeypatch):
    from src.agents.prompts.extraction import BatchExtractionResult, ExtractedClaim, ExtractedQuote, PaperExtraction
    from src.agents.prompts.gap_synthesis import GapSynthesisResult
    from src.agents.prompts.validation import EntailmentResult

    class MockLLM:
        def with_structured_output(self, schema):
            if schema == BatchExtractionResult:

                class MockExtractor:
                    async def ainvoke(self, *args, **kwargs):
                        return BatchExtractionResult(
                            extracted_papers=[
                                PaperExtraction(
                                    paper_id="W001",
                                    claims=[
                                        ExtractedClaim(
                                            claim_type="contribution",
                                            text="We report a grounded result",
                                            evidence_quotes=[ExtractedQuote(quote="We report a grounded result")],
                                            relevance="direct",
                                            relevance_reason="Directly supports the research question.",
                                        )
                                    ],
                                )
                            ]
                        )

                class MockPipe:
                    def __or__(self, other):
                        return MockExtractor()

                monkeypatch.setattr("src.agents.nodes.axiom.get_extraction_prompt", lambda: MockPipe())
                return MockExtractor()
            elif schema == GapSynthesisResult:

                class MockSynthesizer:
                    async def ainvoke(self, *args, **kwargs):
                        return GapSynthesisResult(potential_gaps=[])

                class MockPipe:
                    def __or__(self, other):
                        return MockSynthesizer()

                monkeypatch.setattr("src.agents.nodes.axiom.get_gap_synthesis_prompt", lambda: MockPipe())
                return MockSynthesizer()
            elif schema == EntailmentResult:

                class MockEntailment:
                    async def ainvoke(self, *args, **kwargs):
                        return EntailmentResult(entails=True, reason="Mock passed")

                class MockPipe:
                    def __or__(self, other):
                        return MockEntailment()

                monkeypatch.setattr("src.agents.nodes.axiom.get_entailment_prompt", lambda: MockPipe())
                return MockEntailment()
            return self

    class MockPrompt:
        def __or__(self, other):
            return other

    monkeypatch.setattr("src.agents.nodes.axiom.get_llm_candidates", lambda: [MockLLM()])
    monkeypatch.setattr("src.agents.nodes.axiom.get_extraction_prompt", lambda: MockPrompt())
    monkeypatch.setattr("src.agents.nodes.axiom.get_gap_synthesis_prompt", lambda: MockPrompt())
    monkeypatch.setattr("src.agents.nodes.axiom.get_entailment_prompt", lambda: MockPrompt())

    class MockRouter:
        async def generate(self, _candidate, _prompt, schema, _inputs, **_kwargs):
            if schema == BatchExtractionResult:
                return type(
                    "Result", (), {"value": await MockLLM().with_structured_output(schema).ainvoke(), "usage": None}
                )()
            if schema == GapSynthesisResult:
                return type(
                    "Result", (), {"value": await MockLLM().with_structured_output(schema).ainvoke(), "usage": None}
                )()
            if schema == EntailmentResult:
                return type(
                    "Result", (), {"value": await MockLLM().with_structured_output(schema).ainvoke(), "usage": None}
                )()
            raise AssertionError(f"unexpected schema: {schema}")

    monkeypatch.setattr("src.agents.nodes.axiom.get_structured_output_router", lambda: MockRouter())
    source = paper(
        "W001",
        "Grounded paper",
        "We report a grounded result based on the supplied evidence. "
        "The remainder of the abstract provides additional context.",
    )
    state = {"papers": [source], "original_topic": "grounded review"}
    state.update(await extract_evidence_node(state))
    state.update(await validate_grounding_node(state))
    state.update(await synthesize_claims_node(state))

    assert [claim["claim_type"] for claim in state["claims"]] == ["contribution"]
    assert state["evidence_rows"][0]["contribution_claim_id"] == state["claims"][0]["claim_id"]
    assert state["evidence_rows"][0]["method_claim_id"] is None
    assert state["themes"] == []
    assert state["potential_gaps"] == []


@pytest.mark.asyncio
async def test_academic_search_uses_only_openalex_and_returns_canonical_work_id():
    abstract_words = " ".join(["grounded"] * 60)
    positions = {"grounded": list(range(60))}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "example.org":
            # The hardened downloader requires both a PDF signature and a
            # binary MIME type; a bare magic header is not trusted.
            return httpx.Response(
                200,
                content=b"%PDF-1.4 fake pdf body",
                headers={"content-type": "application/pdf"},
                request=request,
            )
        assert request.url.host == "api.openalex.org"
        assert request.url.params["per_page"] == "40"
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "id": "https://openalex.org/W123",
                        "display_name": "Grounded OpenAlex Paper",
                        "authorships": [{"author": {"display_name": "Ada Researcher"}}],
                        "publication_year": 2024,
                        "doi": "https://doi.org/10.1234/grounded",
                        "abstract_inverted_index": positions,
                        "cited_by_count": 12,
                        "open_access": {"is_oa": True},
                        "primary_location": {"pdf_url": "https://example.org/w123.pdf"},
                    }
                ]
            },
            request=request,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        service = AcademicSearchService(client)
        papers, warnings = await service.search("grounded review", 10)

    assert len(abstract_words) >= 200
    assert warnings == []
    assert papers[0]["paper_id"] == "W123"
    assert papers[0]["url"] == "https://doi.org/10.1234/grounded"


@pytest.mark.asyncio
async def test_search_openalex_preserves_papers_across_attempts(monkeypatch):
    existing_paper = paper("W001", "Existing Paper", "Abstract text")

    async def fake_search(payload):
        return []

    class FakeSearchTool:
        ainvoke = staticmethod(fake_search)

    monkeypatch.setattr("src.agents.nodes.axiom.search_academic_sources", FakeSearchTool())

    state = {
        "original_topic": "niche topic",
        "search_query": "niche topic survey review overview",
        "search_attempt": 1,
        "papers": [existing_paper],
        "max_results": 10,
    }

    result = await search_academic_sources_node(state)
    assert result["papers"] == [existing_paper]
    assert result["search_attempt"] == 2
