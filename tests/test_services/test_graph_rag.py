from __future__ import annotations

import os
from typing import Any

import pytest
from sqlalchemy import select

from src.db.research_models import ResearchCorpusPaper, ScientificPaperChunk
from src.db.session import session_scope
from src.models.schemas.scientific_graph import GraphQueryRequest, GroundedSynthesis
from src.retrieval.graph_rag import GraphRAGService
from src.scientific_graph.repository import ScientificGraphRepository
from src.services.repositories.research_corpus import ResearchContentRepository
from src.services.repositories.workspace import WorkspaceRepository


class FakeGraphRepository:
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
        assert kwargs["max_hops"] <= 2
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


class FakeSynthesizer:
    async def synthesize(self, **_kwargs):
        return GroundedSynthesis(answer="Method A uses Dataset B.", citation_context_ids=["ctx_1"])


class FirstContextSynthesizer:
    """Deterministic synthesis that exercises the persisted retrieval path."""

    async def synthesize(self, *, contexts, **_kwargs):
        return GroundedSynthesis(
            answer=contexts[0]["quote"],
            citation_context_ids=[contexts[0]["context_id"]],
        )


class FakeVectorStore:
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
                "content_scope": "full_text",
                "score": 0.9,
            }
        ]


class PathGraphRepository(FakeGraphRepository):
    def find_seed_entities(self, **_kwargs):
        return [
            {"entity_id": "ent_method", "snapshot_canonical_name": "Method A"},
            {"entity_id": "ent_dataset", "snapshot_canonical_name": "Dataset B"},
        ]

    def neighbors(self, **_kwargs):
        raise AssertionError("path mode must not use local-neighbor traversal")

    def shortest_path(self, **kwargs):
        assert kwargs["source_entity_id"] == "ent_method"
        assert kwargs["target_entity_id"] == "ent_dataset"
        return [{"edge_assertion_id": "edge_1"}]


@pytest.mark.asyncio
async def test_graph_rag_returns_only_validated_context_citations():
    service = object.__new__(GraphRAGService)
    service.repository = FakeGraphRepository()
    service.synthesizer = FakeSynthesizer()
    service.context_max_chars = 1000
    request = GraphQueryRequest(question="Method A uses which dataset?", graph_version_id="graph_1", max_hops=2)

    result = await service.query(project_id="prj_1", request=request)

    assert result["answer_status"] == "grounded_answer"
    assert result["citations"][0]["context_id"] == "ctx_1"
    assert "global novelty" in result["limitations"][1]
    # Fix A: fact questions default to the wide "facts" intent (all scopes)
    # instead of author_actions, whose narrow scopes starved the context pack.
    assert result["query_intent"] == "facts"
    assert service.repository.scope_filters == [
        {"author_study", "baseline_evaluation", "related_work", "background", "negated", "uncertain"}
    ]


def _published_graph_fixture(postgres_test_url: str):
    """Execute published graph fixture."""

    actor_id = "graph_rag_integration"
    projects = WorkspaceRepository(postgres_test_url)
    projects.upsert_actor(actor_id, display_name="GraphRAG Integration")
    project = projects.create_project(actor_id, "GraphRAG integration", "integration")
    report = projects.create_report_version(project["project_id"], {"papers": []}, actor_id, "test")
    content = ResearchContentRepository(postgres_test_url)
    corpus = content.import_exploratory_report(
        project_id=project["project_id"],
        actor_id=actor_id,
        report_version_id=report["report_version_id"],
        report={
            "papers": [
                {
                    "paper_id": "W_graphrag_integration",
                    "title": "GraphRAG Evidence",
                    "authors": ["Researcher"],
                    "year": 2026,
                    "url": "https://example.test/W_graphrag_integration",
                    "abstract": "Method Alpha is evaluated on Dataset Beta.",
                    "review_status": "valid",
                }
            ]
        },
    )
    job = content.create_workflow_job(
        project_id=project["project_id"],
        requested_by=actor_id,
        job_type="graph_build",
        dedupe_key=corpus["corpus_version_id"],
        input_json={"corpus_version_id": corpus["corpus_version_id"]},
        checkpoint_thread_id=f"graph:{corpus['corpus_version_id']}",
    )
    with session_scope(postgres_test_url) as session:
        membership = session.execute(
            select(ResearchCorpusPaper).where(ResearchCorpusPaper.corpus_version_id == corpus["corpus_version_id"])
        ).scalar_one()
        chunk = session.execute(
            select(ScientificPaperChunk).where(ScientificPaperChunk.content_id == membership.content_id)
        ).scalar_one()

    graphs = ScientificGraphRepository(postgres_test_url)
    graph = graphs.create_version(
        project_id=project["project_id"],
        corpus_version_id=corpus["corpus_version_id"],
        actor_id=actor_id,
        job_id=job["job_id"],
        extraction_schema_version="scientific_core",
    )
    method = graphs.resolve_entity(
        project_id=project["project_id"], entity_type="METHOD", canonical_name="Method Alpha"
    )
    dataset = graphs.resolve_entity(
        project_id=project["project_id"], entity_type="DATASET", canonical_name="Dataset Beta"
    )
    edge = graphs.add_validated_edge(
        graph_version_id=graph["graph_version_id"],
        project_id=project["project_id"],
        source_entity_id=method["entity_id"],
        relation_type="EVALUATES_ON",
        target_entity_id=dataset["entity_id"],
        extraction_job_id=job["job_id"],
        confidence=0.9,
        corpus_version_id=corpus["corpus_version_id"],
        paper_id=membership.paper_id,
        content_id=membership.content_id,
        chunk_id=chunk.chunk_id,
        quote=chunk.chunk_text,
        quote_char_start=0,
        quote_char_end=len(chunk.chunk_text),
        assertion_scope="author_study",
        relation_role="test",
        dataset_role="test",
    )
    group = graphs.create_experiment_group(
        project_id=project["project_id"],
        paper_id=membership.paper_id,
        corpus_version_id=corpus["corpus_version_id"],
        label="main",
        section_name="Experiments",
        task_entity_id=None,
        setup={},
        source_confidence=0.9,
        extraction_job_id=job["job_id"],
    )
    graphs.link_experiment_assertion(
        project_id=project["project_id"],
        experiment_group_id=group["experiment_group_id"],
        edge_assertion_id=edge["edge_assertion_id"],
        member_role="test",
    )
    graphs.validate_experiment_group(project_id=project["project_id"], experiment_group_id=group["experiment_group_id"])
    graphs.mark_reviewing(project_id=project["project_id"], graph_version_id=graph["graph_version_id"])
    graphs.publish(project_id=project["project_id"], graph_version_id=graph["graph_version_id"])

    return project, corpus, graph, edge


@pytest.mark.asyncio
async def test_graph_rag_reads_a_published_graph_backed_by_a_sealed_corpus(postgres_test_url: str):
    """Exercise the database path from corpus evidence to a grounded answer."""

    project, corpus, graph, edge = _published_graph_fixture(postgres_test_url)
    stored_chunks = ResearchContentRepository(postgres_test_url).corpus_chunks(
        project_id=project["project_id"], corpus_version_id=corpus["corpus_version_id"]
    )
    assert len(stored_chunks) == 1
    assert {
        key: stored_chunks[0][key]
        for key in (
            "paper_id",
            "title",
            "chunk_text",
            "content_scope",
            "publication_status",
            "evidence_quality",
        )
    } == {
        "paper_id": "W_graphrag_integration",
        "title": "GraphRAG Evidence",
        "chunk_text": "Method Alpha is evaluated on Dataset Beta.",
        "content_scope": "abstract",
        "publication_status": "unknown",
        "evidence_quality": "normal",
    }
    assert stored_chunks[0]["content_hash"] and stored_chunks[0]["chunk_hash"]

    service = GraphRAGService(postgres_test_url, synthesizer=FirstContextSynthesizer())
    result = await service.query(
        project_id=project["project_id"],
        request=GraphQueryRequest(
            question="Was Method Alpha evaluated on Dataset Beta?",
            graph_version_id=graph["graph_version_id"],
            mode="local",
        ),
    )

    assert result["answer_status"] == "grounded_answer"
    # Fix A: this evaluation fact question now routes to the wide "facts"
    # intent; the author_study edge remains eligible (subset of the wide set).
    assert result["query_intent"] == "facts"
    assert result["corpus_version_id"] == corpus["corpus_version_id"]
    assert result["citations"][0]["edge_assertion_ids"] == [edge["edge_assertion_id"]]
    assert result["citations"][0]["quote"] == "Method Alpha is evaluated on Dataset Beta."


@pytest.mark.asyncio
@pytest.mark.external
@pytest.mark.skipif(
    os.getenv("RUN_LIVE_LLM_TESTS") != "1",
    reason="Set RUN_LIVE_LLM_TESTS=1 to invoke the configured LLM provider.",
)
async def test_graph_rag_live_llm_returns_only_persisted_evidence(postgres_test_url: str):
    """Smoke-test the configured LLM against one persisted, bounded graph."""

    project, corpus, graph, edge = _published_graph_fixture(postgres_test_url)
    result = await GraphRAGService(postgres_test_url).query(
        project_id=project["project_id"],
        request=GraphQueryRequest(
            question="Was Method Alpha evaluated on Dataset Beta?",
            graph_version_id=graph["graph_version_id"],
            mode="local",
        ),
    )

    assert result["answer_status"] == "grounded_answer"
    assert result["corpus_version_id"] == corpus["corpus_version_id"]
    assert result["citations"][0]["edge_assertion_ids"] == [edge["edge_assertion_id"]]
    assert result["citations"][0]["quote"] == "Method Alpha is evaluated on Dataset Beta."
    stored_chunk = ResearchContentRepository(postgres_test_url).corpus_chunks(
        project_id=project["project_id"], corpus_version_id=corpus["corpus_version_id"]
    )[0]
    print(
        {
            "input": {
                "question": "Was Method Alpha evaluated on Dataset Beta?",
                "graph_schema": "scientific_core",
                "mode": "local",
            },
            "stored": {
                "paper_id": stored_chunk["paper_id"],
                "content_scope": stored_chunk["content_scope"],
                "chunk_id": stored_chunk["chunk_id"],
                "chunk_text": stored_chunk["chunk_text"],
                "content_hash_prefix": stored_chunk["content_hash"][:12],
                "chunk_hash_prefix": stored_chunk["chunk_hash"][:12],
            },
            "output": {
                "answer": result["answer"],
                "citation_context_ids": [item["context_id"] for item in result["citations"]],
                "citation_chunk_ids": [item["chunk_id"] for item in result["citations"]],
                "limitations": result["limitations"],
            },
        }
    )


@pytest.mark.asyncio
async def test_graph_rag_allows_related_work_only_for_explicit_mention_intent():
    service = object.__new__(GraphRAGService)
    service.repository = FakeGraphRepository()
    service.synthesizer = FakeSynthesizer()
    service.context_max_chars = 1000
    service.max_traversed_edges = 200
    service.vector_store = None

    result = await service.query(
        project_id="prj_1",
        request=GraphQueryRequest(
            question="Does this paper mention Method A?",
            graph_version_id="graph_1",
        ),
    )

    assert result["query_intent"] == "mentions"
    assert "related_work" in service.repository.scope_filters[0]


def test_auto_intent_does_not_treat_a_generic_verb_as_a_related_work_question():
    request = GraphQueryRequest(
        question="Please mention all models that performed well.",
        graph_version_id="graph_1",
    )

    # Not a mentions question (bare "mention" without a paper/study subject)
    # and not about authors — Fix A routes this fact-style question to the
    # wide "facts" intent rather than the old narrow author_actions default.
    assert GraphRAGService._query_intent(request) == "facts"


@pytest.mark.asyncio
async def test_graph_rag_rejects_a_legacy_graph_schema():
    class LegacyGraphRepository(FakeGraphRepository):
        def version(self, **_kwargs):
            return {**super().version(), "extraction_schema_version": "scientific_graph_v1"}

    service = object.__new__(GraphRAGService)
    service.repository = LegacyGraphRepository()
    with pytest.raises(ValueError, match="scientific_core"):
        await service.query(
            project_id="prj_1",
            request=GraphQueryRequest(question="Method A uses which dataset?", graph_version_id="graph_1"),
        )


def test_shared_retrieval_requires_pinned_version():
    with pytest.raises(ValueError, match="shared_graph_version_id"):
        GraphQueryRequest(
            question="Cross project evidence",
            graph_version_id="graph_1",
            retrieval_scope="project_plus_shared",
        )


@pytest.mark.asyncio
async def test_hybrid_mode_queries_the_pinned_corpus_evidence_index():
    service = object.__new__(GraphRAGService)
    service.repository = FakeGraphRepository()
    service.synthesizer = FakeSynthesizer()
    service.context_max_chars = 10_000
    service.max_traversed_edges = 200
    service.vector_store = FakeVectorStore()

    await service.query(
        project_id="prj_1",
        request=GraphQueryRequest(
            question="Does this paper mention Method A?",
            graph_version_id="graph_1",
            intent="mentions",
        ),
    )

    assert service.vector_store.calls == [
        {
            "project_id": "prj_1",
            "corpus_version_id": "corpus_1",
            "query": "Does this paper mention Method A?",
            "limit": 20,
        }
    ]


@pytest.mark.asyncio
async def test_hybrid_semantic_context_keeps_source_quality_warning():
    class PreprintVectorStore(FakeVectorStore):
        async def query_evidence(self, **kwargs):
            rows = await super().query_evidence(**kwargs)
            rows[0].update({"publication_status": "preprint", "evidence_quality": "caution"})
            return rows

    service = object.__new__(GraphRAGService)
    service.repository = FakeGraphRepository()
    service.synthesizer = FakeSynthesizer()
    service.context_max_chars = 10_000
    service.max_traversed_edges = 200
    service.vector_store = PreprintVectorStore()

    result = await service.query(
        project_id="prj_1",
        request=GraphQueryRequest(
            question="Does this paper mention Method A?",
            graph_version_id="graph_1",
            intent="mentions",
        ),
    )

    assert any("preprint or caution-quality" in item for item in result["limitations"])


@pytest.mark.asyncio
async def test_path_mode_uses_bounded_paths_between_resolved_entities():
    service = object.__new__(GraphRAGService)
    service.repository = PathGraphRepository()
    service.synthesizer = FakeSynthesizer()
    service.context_max_chars = 10_000
    service.max_traversed_edges = 200
    service.vector_store = None

    result = await service.query(
        project_id="prj_1",
        request=GraphQueryRequest(question="Does Method A use Dataset B?", graph_version_id="graph_1", mode="path"),
    )

    assert result["answer_status"] == "grounded_answer"
    assert result["graph_paths"] == [
        {"source_entity_id": "ent_method", "target_entity_id": "ent_dataset", "edges": ["edge_1"]}
    ]


# Fix B — bounded citation-repair loop
# The synthesizer is allowed to cite only IDs from the validated pack. On
# mismatch, the query retries against the SAME pack with a repair prompt that
# lists the allowed IDs and the previously-invalid ones. After
# MAX_SYNTHESIS_ATTEMPTS failures the query returns ``insufficient_evidence``
# rather than raising — the grounding gate itself never relaxes.


class _RecordingSynthesizer:
    """Synthesizer that records every call and returns a scripted verdict."""

    def __init__(self, returns: list[GroundedSynthesis]) -> None:
        self.returns = list(returns)
        self.calls: list[dict[str, Any]] = []

    async def synthesize(self, *, question, contexts, valid_context_ids=None, invalid_context_ids=None, **_kwargs):
        self.calls.append(
            {
                "question": question,
                "contexts": contexts,
                "valid_context_ids": valid_context_ids,
                "invalid_context_ids": invalid_context_ids,
            }
        )
        if not self.returns:
            raise AssertionError("Synthesizer ran out of scripted returns")
        return self.returns.pop(0)


def _make_graph_service_with_recording_synth(synth: _RecordingSynthesizer) -> GraphRAGService:
    service = object.__new__(GraphRAGService)
    service.repository = FakeGraphRepository()
    service.synthesizer = synth
    service.context_max_chars = 10_000
    service.max_traversed_edges = 200
    service.vector_store = None
    return service


@pytest.mark.asyncio
async def test_bounded_retry_accepts_valid_citation_on_first_try() -> None:
    """A citation that is in the pack passes without invoking the repair prompt."""
    synth = _RecordingSynthesizer(
        [GroundedSynthesis(answer="Method A uses Dataset B.", citation_context_ids=["ctx_1"])]
    )
    service = _make_graph_service_with_recording_synth(synth)

    result = await service.query(
        project_id="prj_1",
        request=GraphQueryRequest(question="Method A uses which dataset?", graph_version_id="graph_1"),
    )

    assert result["answer_status"] == "grounded_answer"
    assert result["citations"][0]["context_id"] == "ctx_1"
    assert len(synth.calls) == 1
    # First attempt does not pass the repair-prompt payload.
    assert synth.calls[0]["valid_context_ids"] is None
    assert synth.calls[0]["invalid_context_ids"] is None


@pytest.mark.asyncio
async def test_bounded_retry_recovers_when_synthesizer_fixes_its_citation() -> None:
    """A bad-then-good synthesizer succeeds on the second attempt."""
    synth = _RecordingSynthesizer(
        [
            # Attempt 1: hallucinated ID
            GroundedSynthesis(answer="Method A uses Dataset B.", citation_context_ids=["ctx_does_not_exist"]),
            # Attempt 2: cites the real ID
            GroundedSynthesis(answer="Method A uses Dataset B.", citation_context_ids=["ctx_1"]),
        ]
    )
    service = _make_graph_service_with_recording_synth(synth)

    result = await service.query(
        project_id="prj_1",
        request=GraphQueryRequest(question="Method A uses which dataset?", graph_version_id="graph_1"),
    )

    assert result["answer_status"] == "grounded_answer"
    assert result["citations"][0]["context_id"] == "ctx_1"
    assert len(synth.calls) == 2
    # Attempt 1 ran the base prompt; attempt 2 ran the repair prompt with the
    # bad ID surfaced and the allowed list spelled out.
    assert synth.calls[0]["valid_context_ids"] is None
    assert synth.calls[1]["valid_context_ids"] == ["ctx_1"]
    assert synth.calls[1]["invalid_context_ids"] == ["ctx_does_not_exist"]
    # Repair prompt must reuse the SAME context pack — no new contexts.
    assert [item["context_id"] for item in synth.calls[1]["contexts"]] == ["ctx_1"]


@pytest.mark.asyncio
async def test_bounded_retry_fails_cleanly_when_synthesizer_keeps_hallucinating() -> None:
    """If the synthesizer never produces a valid citation, the query fails without raising."""
    synth = _RecordingSynthesizer(
        [
            GroundedSynthesis(answer="Method A uses Dataset B.", citation_context_ids=["bad_a"]),
            GroundedSynthesis(answer="Method A uses Dataset B.", citation_context_ids=["bad_b"]),
            GroundedSynthesis(answer="Method A uses Dataset B.", citation_context_ids=["bad_c"]),
        ]
    )
    service = _make_graph_service_with_recording_synth(synth)

    result = await service.query(
        project_id="prj_1",
        request=GraphQueryRequest(question="Method A uses which dataset?", graph_version_id="graph_1"),
    )

    assert result["answer_status"] == "insufficient_evidence"
    assert result["citations"] == []
    assert "citation_validation_failed" in result["reason"] or "Citation validation failed" in result["reason"]
    # MAX_SYNTHESIS_ATTEMPTS = 1 initial + 2 repairs; we exhausted all of them.
    assert len(synth.calls) == GraphRAGService.MAX_SYNTHESIS_ATTEMPTS
    # Repair prompt reuses the validated pack; it does not allow the model to
    # invent new contexts to match its hallucinated IDs.
    assert all([item["context_id"] for item in call["contexts"]] == ["ctx_1"] for call in synth.calls)


@pytest.mark.asyncio
async def test_bounded_retry_handles_mixed_valid_and_invalid_citations() -> None:
    """Citations must be a subset of the pack — partial validity still fails the attempt."""
    synth = _RecordingSynthesizer(
        [
            # One valid, one invented — repair prompt must surface BOTH.
            GroundedSynthesis(
                answer="Method A uses Dataset B.",
                citation_context_ids=["ctx_1", "ctx_invented"],
            ),
            GroundedSynthesis(answer="Method A uses Dataset B.", citation_context_ids=["ctx_1"]),
        ]
    )
    service = _make_graph_service_with_recording_synth(synth)

    result = await service.query(
        project_id="prj_1",
        request=GraphQueryRequest(question="Method A uses which dataset?", graph_version_id="graph_1"),
    )

    assert result["answer_status"] == "grounded_answer"
    assert [item["context_id"] for item in result["citations"]] == ["ctx_1"]
    assert synth.calls[1]["invalid_context_ids"] == ["ctx_invented"]


@pytest.mark.asyncio
async def test_bounded_retry_preserves_a_structural_error() -> None:
    """A bad graph schema must still raise — bounded repair is for citations only."""

    class LegacyGraphRepository(FakeGraphRepository):
        def version(self, **_kwargs):
            return {**super().version(), "extraction_schema_version": "scientific_graph_v1"}

    service = object.__new__(GraphRAGService)
    service.repository = LegacyGraphRepository()
    service.synthesizer = _RecordingSynthesizer([])
    with pytest.raises(ValueError, match="scientific_core"):
        await service.query(
            project_id="prj_1",
            request=GraphQueryRequest(question="Method A uses which dataset?", graph_version_id="graph_1"),
        )
