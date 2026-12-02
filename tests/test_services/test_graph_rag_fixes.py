"""Fix A/B/C regression tests for the HybridRAG bottlenecks.

A — fact-based questions must reach a wide-scope retrieval path (the old
    keyword classifier defaulted them to author_actions, whose narrow scope
    set and excluded semantic chunks starved the context pack).
B — synthesizer citation-pack mismatches get a bounded repair loop (max two
    retries over the SAME validated pack) and then fail cleanly as
    insufficient_evidence instead of raising ValueError → HTTP 409.
C — the chat GraphRAG path accepts an optional explicit intent override for
    debugging and benchmarking; auto-routing stays the default.
"""

from __future__ import annotations

from types import SimpleNamespace

from src.api.routers import workspace as research_copilot
from src.models.schemas.scientific_graph import GraphQueryRequest, GroundedSynthesis
from src.models.schemas.workspace import CopilotGraphRAGRequest
from src.retrieval.graph_rag import GraphRAGService

ALL_SCOPES = {"author_study", "baseline_evaluation", "related_work", "background", "negated", "uncertain"}
AUTHOR_SCOPES = {"author_study", "baseline_evaluation"}


class RecordingRepository:
    def __init__(self):
        self.scope_filters = []

    def version(self, **_kwargs):
        return {
            "graph_version_id": "graph_1",
            "corpus_version_id": "corpus_1",
            "status": "published",
            "queryable": True,
            "extraction_schema_version": "scientific_core",
        }

    def find_seed_entities(self, **_kwargs):
        return [{"entity_id": "ent_method", "snapshot_canonical_name": "Method A"}]

    def neighbors(self, **kwargs):
        self.scope_filters.append(kwargs["allowed_assertion_scopes"])
        return {"edges": [{"edge_assertion_id": "edge_1"}], "entities": [], "max_hops": kwargs["max_hops"]}

    def contexts_for_edges(self, **_kwargs):
        return [
            {
                "context_id": "ctx_1",
                "paper_id": "W1",
                "chunk_id": "chk_1",
                "content_policy_id": "cpol_1",
                "knowledge_scope": "project",
                "promotion_id": None,
                "edge_assertion_ids": ["edge_1"],
                "graph_path": [],
                "quote": "Method A uses Dataset B.",
                "source_url": "https://example.test",
                "content_scope": "abstract",
                "relevance_score": 1.0,
            }
        ]


class RecordingVectorStore:
    def __init__(self):
        self.calls = []

    async def query_evidence(self, **kwargs):
        self.calls.append(kwargs)
        return [
            {
                "paper_id": "W2",
                "chunk_id": "chk_semantic",
                "content_policy_id": "cpol_2",
                "knowledge_scope": "project",
                "chunk_text": "Semantic evidence about Method A.",
                "source_url": "https://example.test/semantic",
                "score": 0.9,
            }
        ]


class ScriptedSynthesizer:
    """Return one GroundedSynthesis per attempt; record every invocation."""

    def __init__(self, outcomes: list[GroundedSynthesis]):
        self._outcomes = list(outcomes)
        self.attempts: list[list[str]] = []

    async def synthesize(self, *, question, contexts, **_kwargs):
        self.attempts.append([item["context_id"] for item in contexts])
        return self._outcomes.pop(0)


def _service(repository=None, synthesizer=None, vector_store=None, **overrides):
    service = object.__new__(GraphRAGService)
    service.repository = repository or RecordingRepository()
    service.synthesizer = synthesizer or _GoodSynthesizer()
    service.context_max_chars = 10_000
    service.max_traversed_edges = 200
    service.vector_store = vector_store
    for key, value in overrides.items():
        setattr(service, key, value)
    return service


class _GoodSynthesizer:
    async def synthesize(self, *, question, contexts, **_kwargs):
        return GroundedSynthesis(answer="Method A uses Dataset B.", citation_context_ids=["ctx_1"])


async def test_fact_question_defaults_to_wide_scopes():
    repository = RecordingRepository()
    result = await _service(repository=repository).query(
        project_id="prj_1",
        request=GraphQueryRequest(
            question="Which datasets are used to evaluate the prediction models?",
            graph_version_id="graph_1",
        ),
    )
    assert result["answer_status"] == "grounded_answer"
    assert result["query_intent"] == "facts"
    assert repository.scope_filters == [ALL_SCOPES]


async def test_facts_intent_includes_hybrid_semantic_chunks():
    vector_store = RecordingVectorStore()
    await _service(vector_store=vector_store).query(
        project_id="prj_1",
        request=GraphQueryRequest(
            question="Which metrics are reported for performance?",
            graph_version_id="graph_1",
        ),
    )
    assert len(vector_store.calls) == 1  # hybrid + facts ⇒ semantic chunks included


async def test_author_action_phrases_keep_author_actions_intent():
    repository = RecordingRepository()
    result = await _service(repository=repository).query(
        project_id="prj_1",
        request=GraphQueryRequest(
            question="What did the authors of this paper propose and evaluate?",
            graph_version_id="graph_1",
        ),
    )
    assert result["query_intent"] == "author_actions"
    assert repository.scope_filters == [AUTHOR_SCOPES]


async def test_author_actions_intent_excludes_semantic_chunks():
    vector_store = RecordingVectorStore()
    result = await _service(vector_store=vector_store).query(
        project_id="prj_1",
        request=GraphQueryRequest(
            question="What did the authors propose?",
            graph_version_id="graph_1",
        ),
    )
    assert vector_store.calls == []
    assert any("excluded from an author-action" in item for item in result["limitations"])


def test_mentions_keyword_routing_unchanged():
    request = GraphQueryRequest(
        question="What do the papers mention about substructure learning?",
        graph_version_id="graph_1",
    )
    assert GraphRAGService._query_intent(request) == "mentions"
    guard = GraphQueryRequest(question="Please mention all models that performed well.", graph_version_id="g")
    assert GraphRAGService._query_intent(guard) == "facts"  # bare "mention" is not a mentions question


def test_explicit_intent_override_beats_keywords():
    request = GraphQueryRequest(
        question="What do the papers mention about substructure learning?",
        graph_version_id="graph_1",
        intent="author_actions",
    )
    assert GraphRAGService._query_intent(request) == "author_actions"


async def test_valid_citation_answers_without_retry():
    synthesizer = _GoodSynthesizer()
    result = await _service(synthesizer=synthesizer).query(
        project_id="prj_1",
        request=GraphQueryRequest(question="Which dataset does Method A use?", graph_version_id="graph_1"),
    )
    assert result["answer_status"] == "grounded_answer"


async def test_invalid_citation_retries_twice_then_fails_clean():
    synthesizer = ScriptedSynthesizer(
        [
            GroundedSynthesis(answer="x", citation_context_ids=["ctx_bogus"]),
            GroundedSynthesis(answer="x", citation_context_ids=["ctx_bogus"]),
            GroundedSynthesis(answer="x", citation_context_ids=["ctx_other"]),
        ]
    )
    result = await _service(synthesizer=synthesizer).query(
        project_id="prj_1",
        request=GraphQueryRequest(question="Which dataset does Method A use?", graph_version_id="graph_1"),
    )
    assert result["answer_status"] == "insufficient_evidence"
    assert "citation" in (result.get("reason") or "").casefold()
    assert len(synthesizer.attempts) == 3  # 1 initial + 2 bounded retries
    # Every attempt saw the same validated pack.
    assert synthesizer.attempts == [["ctx_1"], ["ctx_1"], ["ctx_1"]]


async def test_retry_with_repaired_citations_succeeds():
    synthesizer = ScriptedSynthesizer(
        [
            GroundedSynthesis(answer="Method A uses Dataset B.", citation_context_ids=["ctx_1", "ctx_bogus"]),
            GroundedSynthesis(answer="Method A uses Dataset B.", citation_context_ids=["ctx_1"]),
        ]
    )
    result = await _service(synthesizer=synthesizer).query(
        project_id="prj_1",
        request=GraphQueryRequest(question="Which dataset does Method A use?", graph_version_id="graph_1"),
    )
    assert result["answer_status"] == "grounded_answer"
    assert len(synthesizer.attempts) == 2


async def test_empty_answer_after_retry_fails_clean():
    synthesizer = ScriptedSynthesizer(
        [
            GroundedSynthesis(answer="Method A uses Dataset B.", citation_context_ids=["ctx_bogus"]),
            GroundedSynthesis(answer="", citation_context_ids=[]),
        ]
    )
    result = await _service(synthesizer=synthesizer).query(
        project_id="prj_1",
        request=GraphQueryRequest(question="Which dataset does Method A use?", graph_version_id="graph_1"),
    )
    assert result["answer_status"] == "insufficient_evidence"


class _CapturingGraphRAGService:
    captured: dict = {}

    def __init__(self, _database_url: str) -> None:
        pass

    async def query(self, *, project_id: str, request):
        _CapturingGraphRAGService.captured = {
            "intent": request.intent,
            "graph_version_id": request.graph_version_id,
            "question": request.question,
        }
        return {
            "answer_status": "insufficient_evidence",
            "reason": "no evidence",
            "project_id": project_id,
            "graph_version_id": request.graph_version_id,
            "corpus_version_id": "corpus_1",
            "shared_graph_version_id": None,
            "content_scope": "project",
            "citations": [],
            "limitations": [],
        }


async def test_chat_graph_rag_forwards_intent_override(monkeypatch):
    monkeypatch.setattr(research_copilot, "GraphRAGService", _CapturingGraphRAGService)
    monkeypatch.setattr(
        research_copilot,
        "get_settings",
        lambda: SimpleNamespace(research_graphrag_enabled=True, product_database_url="", database_url="test"),
    )

    message = await research_copilot._graph_rag_assistant_message(
        project_id="prj_1",
        report_version_id="report_1",
        question="Which dataset?",
        request=CopilotGraphRAGRequest(graph_version_id="graph_1", intent="facts"),
    )
    assert message["message_type"] == "insufficient_evidence"
    assert _CapturingGraphRAGService.captured["intent"] == "facts"


async def test_chat_graph_rag_defaults_to_auto_intent(monkeypatch):
    monkeypatch.setattr(research_copilot, "GraphRAGService", _CapturingGraphRAGService)
    monkeypatch.setattr(
        research_copilot,
        "get_settings",
        lambda: SimpleNamespace(research_graphrag_enabled=True, product_database_url="", database_url="test"),
    )

    await research_copilot._graph_rag_assistant_message(
        project_id="prj_1",
        report_version_id="report_1",
        question="Which dataset?",
        request=CopilotGraphRAGRequest(graph_version_id="graph_1"),
    )
    assert _CapturingGraphRAGService.captured["intent"] == "auto"
