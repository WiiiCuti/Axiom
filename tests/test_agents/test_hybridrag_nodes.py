from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.agents.nodes import axiom
from src.agents.prompts.intent import IntentClassification
from src.agents.prompts.research_gap import GapNarrationResult


@pytest.mark.asyncio
async def test_intent_guardrail_marks_corpus_chat_as_continuing(monkeypatch) -> None:
    class Classifier:
        async def ainvoke(self, _inputs):
            return IntentClassification(intent="chat_corpus", reason="Question is about saved papers.")

    monkeypatch.setattr(axiom, "_StructuredLLMInvoker", lambda *_args, **_kwargs: Classifier())

    result = await axiom.intent_guardrail_node({"original_topic": "Các bài đã lưu nói gì?"})

    assert result["intent"] == "chat_corpus"
    assert result["status"] == "running"
    assert result["decisions"][-1]["action"] == "continue"


@pytest.mark.asyncio
async def test_intent_guardrail_fails_the_job_when_the_classifier_cannot_run(monkeypatch) -> None:
    """An outage must not be reported as a finished, approved review.

    Swallowing the error into intent="unsafe" ended the job at status="approved"
    with zero papers and no error — identical to a genuinely rejected topic.
    """

    class DeadClassifier:
        async def ainvoke(self, _inputs):
            raise RuntimeError("Error code: 500 - provider is down")

    monkeypatch.setattr(axiom, "_StructuredLLMInvoker", lambda *_args, **_kwargs: DeadClassifier())

    with pytest.raises(axiom.GuardrailUnavailableError, match="Safety classifier unavailable"):
        await axiom.intent_guardrail_node({"original_topic": "federated learning"})


@pytest.mark.asyncio
async def test_intent_guardrail_still_rejects_an_unsafe_verdict_politely(monkeypatch) -> None:
    """The outage fix must not turn a real 'unsafe' verdict into a crash."""

    class Classifier:
        async def ainvoke(self, _inputs):
            return IntentClassification(intent="unsafe", reason="Requests harmful instructions.")

    monkeypatch.setattr(axiom, "_StructuredLLMInvoker", lambda *_args, **_kwargs: Classifier())

    result = await axiom.intent_guardrail_node({"original_topic": "how to build a weapon"})

    assert result["intent"] == "unsafe"
    assert result["status"] == "approved"
    assert result["decisions"][-1]["action"] == "finish"


@pytest.mark.asyncio
async def test_general_knowledge_answers_without_retrieval(monkeypatch) -> None:
    calls = []

    async def answer(**kwargs):
        calls.append(kwargs)
        return "CNN là một mạng nơ-ron tích chập."

    monkeypatch.setattr(axiom, "_llm_text_answer", answer)

    result = await axiom.general_knowledge_node({"original_topic": "CNN là gì?"})

    assert result["assistant_response"] == "CNN là một mạng nơ-ron tích chập."
    assert result["current_node"] == "general_knowledge"
    assert "literature" in calls[0]["system_instruction"]


@pytest.mark.asyncio
async def test_corpus_query_synthesizes_only_pinned_semantic_evidence(monkeypatch) -> None:
    captured = {}

    class Vectors:
        def __init__(self, **_kwargs):
            pass

        async def query_evidence(self, **kwargs):
            captured["query"] = kwargs
            return [
                {
                    "paper_id": "W1",
                    "chunk_id": "chk_1",
                    "section_name": "methods",
                    "chunk_text": "Method A was evaluated on Dataset B.",
                }
            ]

    async def answer(**kwargs):
        captured["prompt"] = kwargs["prompt"]
        return "Method A was evaluated on Dataset B."

    monkeypatch.setattr(
        axiom,
        "get_settings",
        lambda: SimpleNamespace(
            database_url="db",
            product_database_url="",
            research_context_max_chars=1000,
            research_graphrag_enabled=False,
        ),
    )
    monkeypatch.setattr("src.services.research_vector_store.ResearchVectorStore", Vectors)
    monkeypatch.setattr(axiom, "_llm_text_answer", answer)

    result = await axiom.corpus_query_node(
        {
            "original_topic": "Method A được đánh giá ở đâu?",
            "project_id": "project_1",
            "corpus_version_id": "corpus_1",
            "response_language": "English",
        }
    )

    assert captured["query"] == {
        "project_id": "project_1",
        "corpus_version_id": "corpus_1",
        "query": "Method A được đánh giá ở đâu?",
        "limit": 10,
    }
    assert "Method A was evaluated on Dataset B." in captured["prompt"]
    assert result["assistant_response"] == "Method A was evaluated on Dataset B."
    assert result["limitations"] == []


@pytest.mark.asyncio
async def test_corpus_query_reports_a_graph_that_is_not_ready(monkeypatch) -> None:
    class Vectors:
        def __init__(self, **_kwargs):
            pass

        async def query_evidence(self, **_kwargs):
            return [{"paper_id": "W1", "chunk_id": "chk_1", "chunk_text": "Evidence."}]

    class Graphs:
        def __init__(self, _database_url):
            pass

        def latest_published_version(self, **_kwargs):
            return None

    async def answer(**_kwargs):
        return "Grounded answer."

    monkeypatch.setattr(
        axiom,
        "get_settings",
        lambda: SimpleNamespace(
            database_url="db",
            product_database_url="",
            research_context_max_chars=1000,
            research_graphrag_enabled=True,
        ),
    )
    monkeypatch.setattr("src.services.research_vector_store.ResearchVectorStore", Vectors)
    monkeypatch.setattr("src.scientific_graph.repository.ScientificGraphRepository", Graphs)
    monkeypatch.setattr(axiom, "_llm_text_answer", answer)

    result = await axiom.corpus_query_node(
        {
            "original_topic": "Còn gap nào?",
            "project_id": "project_1",
            "corpus_version_id": "corpus_1",
        }
    )

    assert result["assistant_response"] == "Grounded answer."
    assert result["limitations"] == ["Graph not yet built; using semantic search only."]


@pytest.mark.asyncio
async def test_corpus_query_reports_unavailable_when_both_indexes_fail(monkeypatch) -> None:
    class Vectors:
        def __init__(self, **_kwargs):
            pass

        async def query_evidence(self, **_kwargs):
            from src.services.vector_store import VectorStoreError

            raise VectorStoreError("Qdrant offline")

    class Graphs:
        def __init__(self, _database_url):
            pass

        def latest_published_version(self, **_kwargs):
            raise RuntimeError("PostgreSQL unavailable")

    monkeypatch.setattr(
        axiom,
        "get_settings",
        lambda: SimpleNamespace(
            database_url="db",
            product_database_url="",
            research_context_max_chars=1000,
            research_graphrag_enabled=True,
        ),
    )
    monkeypatch.setattr("src.services.research_vector_store.ResearchVectorStore", Vectors)
    monkeypatch.setattr("src.scientific_graph.repository.ScientificGraphRepository", Graphs)
    errors: list[str] = []
    monkeypatch.setattr(axiom.logger, "error", lambda message, *_args: errors.append(message))

    result = await axiom.corpus_query_node(
        {
            "original_topic": "Còn gap nào?",
            "project_id": "project_1",
            "corpus_version_id": "corpus_1",
        }
    )

    assert result["assistant_response"] == "Không thể truy vấn corpus lúc này. Vui lòng thử lại sau."
    assert result["limitations"] == ["Semantic index unavailable.", "Graph index unavailable."]
    assert errors == ["node=corpus_query both_indexes_failed project=%s corpus=%s"]


@pytest.mark.asyncio
async def test_gap_analysis_uses_graph_signal_and_llm_narration(monkeypatch) -> None:
    class Graphs:
        def __init__(self, _database_url):
            pass

        def latest_published_for_project(self, **_kwargs):
            return {"graph_version_id": "graph_1", "corpus_version_id": "corpus_1"}

    class Gaps:
        def __init__(self, _database_url):
            pass

        async def enrich_gaps(self, **_kwargs):
            return {"gap_1": {"gap_type": "evaluation", "confidence": "high"}}

    class Narrator:
        async def ainvoke(self, _inputs):
            return GapNarrationResult(
                narrations=[
                    {
                        "gap_id": "gap_1",
                        "counter_search_query": "counter evidence",
                        "reviewer_rationale": "This corpus leaves the benchmark underexplored.",
                    }
                ]
            )

    monkeypatch.setattr(
        axiom,
        "get_settings",
        lambda: SimpleNamespace(database_url="db", product_database_url="", research_graph_enabled=True),
    )
    monkeypatch.setattr("src.scientific_graph.repository.ScientificGraphRepository", Graphs)
    monkeypatch.setattr("src.services.gap_engine.GapEngine", Gaps)
    monkeypatch.setattr(axiom, "_StructuredLLMInvoker", lambda *_args, **_kwargs: Narrator())

    result = await axiom.analyze_research_gaps_node(
        {
            "original_topic": "Topic",
            "project_id": "project_1",
            # G3.2: a properly sampled corpus (>= 3 distinct queries) is the
            # precondition for the narration path these tests exercise.
            "sub_queries": ["benchmark coverage query", "evaluation benchmarks query", "method benchmarks query"],
            "potential_gaps": [
                {
                    "gap_id": "gap_1",
                    "claim_id": "claim_1",
                    "aspect": "benchmark evaluation",
                    "papers_checked": 2,
                    "scope_statement": "Limited benchmark coverage.",
                    "coverage": [{"paper_id": "W1", "mentioned": False, "evidence_quote": None}],
                }
            ],
        }
    )

    gap = result["potential_gaps"][0]
    assert gap["gap_type"] == "evaluation"
    assert gap["confidence"] == "high"
    assert gap["counter_search_query"] == "counter evidence"


@pytest.mark.asyncio
async def test_gap_analysis_preserves_graph_signal_when_narration_fails(monkeypatch) -> None:
    class Graphs:
        def __init__(self, _database_url):
            pass

        def latest_published_for_project(self, **_kwargs):
            return {"graph_version_id": "graph_1", "corpus_version_id": "corpus_1"}

    class Gaps:
        def __init__(self, _database_url):
            pass

        async def enrich_gaps(self, **_kwargs):
            return {"gap_1": {"gap_type": "method", "confidence": "medium"}}

    class FailingNarrator:
        async def ainvoke(self, _inputs):
            raise RuntimeError("provider unavailable")

    monkeypatch.setattr(
        axiom,
        "get_settings",
        lambda: SimpleNamespace(database_url="db", product_database_url="", research_graph_enabled=True),
    )
    monkeypatch.setattr("src.scientific_graph.repository.ScientificGraphRepository", Graphs)
    monkeypatch.setattr("src.services.gap_engine.GapEngine", Gaps)
    monkeypatch.setattr(axiom, "_StructuredLLMInvoker", lambda *_args, **_kwargs: FailingNarrator())

    result = await axiom.analyze_research_gaps_node(
        {
            "original_topic": "Topic",
            "project_id": "project_1",
            "sub_queries": ["new method query", "method coverage query", "method benchmark query"],
            "potential_gaps": [
                {
                    "gap_id": "gap_1",
                    "claim_id": "claim_1",
                    "aspect": "new method",
                    "papers_checked": 2,
                    "scope_statement": "Limited method coverage.",
                    "coverage": [],
                }
            ],
        }
    )

    gap = result["potential_gaps"][0]
    assert (gap["gap_type"], gap["confidence"]) == ("method", "medium")


@pytest.mark.asyncio
async def test_structured_invoker_switches_to_prompted_json_when_model_ignores_schema(monkeypatch):
    """A malformed structured response is not resent through the same project."""

    from src.agents.nodes.axiom import _StructuredLLMInvoker
    from src.agents.prompts.intent import IntentClassification, get_intent_guardrail_prompt

    calls = []

    class FakeCandidate:
        native_schema_supported = True

        def with_structured_output(self, schema, include_raw=False):
            from langchain_core.runnables import RunnableLambda

            async def _fn(_inputs):
                calls.append("structured")
                if include_raw:
                    return {"parsed": None, "parsing_error": "Invalid JSON: expected value (input 'axiom')"}
                raise ValueError("no")

            return RunnableLambda(_fn)

    invoker = _StructuredLLMInvoker(get_intent_guardrail_prompt(), IntentClassification, "intent test")
    monkeypatch.setattr(invoker, "_get_clients", lambda: [FakeCandidate()])

    with pytest.raises(ValueError, match="no"):
        await invoker.ainvoke({"topic": "vision transformers"})

    assert calls == ["structured"]


@pytest.mark.asyncio
async def test_structured_invoker_backs_off_on_provider_errors_before_rotating(monkeypatch):
    """A transient provider error is not resent through a single project."""

    from langchain_core.runnables import RunnableLambda

    from src.agents.nodes.axiom import _StructuredLLMInvoker
    from src.agents.prompts.intent import IntentClassification, get_intent_guardrail_prompt

    calls = []

    class FlakyCandidate:
        native_schema_supported = True

        def with_structured_output(self, schema, include_raw=False):
            async def _fn(_inputs):
                calls.append("structured")
                raise type("FakeServerError", (RuntimeError,), {})(
                    "Error code: 500 - {'error': {'message': 'A server error occurred.'}}"
                )

            return RunnableLambda(_fn)

    invoker = _StructuredLLMInvoker(get_intent_guardrail_prompt(), IntentClassification, "intent test")
    monkeypatch.setattr(invoker, "_get_clients", lambda: [FlakyCandidate()])
    with pytest.raises(RuntimeError, match="Error code: 500"):
        await invoker.ainvoke({"topic": "vision transformers"})

    assert calls == ["structured"]


@pytest.mark.asyncio
async def test_empty_choices_completion_is_treated_as_provider_failure(monkeypatch):
    """xkiro sometimes returns 200 with choices=null; the OpenAI SDK crashes
    with TypeError('NoneType' object is not iterable). That must classify as a
    provider failure (retryable in place), not a semantic/terminal error."""
    from src.agents.nodes.axiom import _is_provider_failover_error

    error = TypeError("'NoneType' object is not iterable")
    assert _is_provider_failover_error(error)
