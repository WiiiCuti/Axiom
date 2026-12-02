from __future__ import annotations

import pytest

from src.config import get_settings
from src.services.research_vector_store import ResearchVectorStore


class FakeEmbedder:
    model = "embedding-test"
    last_model = "embedding-test"

    @property
    def dimensions(self):
        return get_settings().gemini_embedding_dimensions

    async def embed(self, texts):
        return [[0.1] * get_settings().gemini_embedding_dimensions for _ in texts]


class FakeQdrantClient:
    def __init__(self):
        self.created = []
        self.deleted = []
        self.uploads = []

    def collection_exists(self, _collection):
        return False

    def create_collection(self, **kwargs):
        self.created.append(kwargs)

    def delete(self, **kwargs):
        self.deleted.append(kwargs)

    def upload_collection(self, **kwargs):
        self.uploads.append(kwargs)


class FakeCorpusRepository:
    rows = []

    def __init__(self, _database_url):
        pass

    def corpus_chunks(self, **_kwargs):
        return self.rows


@pytest.mark.asyncio
async def test_research_vector_payload_is_scoped_to_policy_and_project():
    client = FakeQdrantClient()
    store = ResearchVectorStore(client=client, embedder=FakeEmbedder())
    chunks = [
        {
            "paper_id": "W1",
            "content_id": "cnt_1",
            "content_policy_id": "cpol_1",
            "content_hash": "content_hash",
            "chunk_id": "chk_1",
            "chunk_hash": "chunk_hash",
            "chunk_index": 0,
            "chunk_text": "Evidence text.",
            "content_scope": "full_text",
            "title": "Evidence paper",
            "publication_year": 2026,
            "doi_normalized": None,
            "source_url": "https://example.test/paper",
            "publication_status": "preprint",
            "evidence_quality": "caution",
        }
    ]

    indexed = await store.index_content(project_id="prj_1", chunks=chunks)

    assert indexed == 1
    assert len(client.created) == 1
    assert len(client.deleted) == 1
    payload = client.uploads[0]["payload"][0]
    assert payload["project_id"] == "prj_1"
    assert payload["content_policy_id"] == "cpol_1"
    assert payload["chunk_id"] == "chk_1"
    assert payload["publication_status"] == "preprint"
    assert payload["evidence_quality"] == "caution"
    assert "Evidence text." in payload["indexed_text"]


@pytest.mark.asyncio
async def test_project_query_reauthorizes_qdrant_results_and_hydrates_quality(monkeypatch):
    store = ResearchVectorStore(client=FakeQdrantClient(), embedder=FakeEmbedder())
    FakeCorpusRepository.rows = [
        {
            "paper_id": "W1",
            "content_id": "cnt_1",
            "content_policy_id": "cpol_allowed",
            "content_hash": "content_hash",
            "chunk_id": "chk_allowed",
            "chunk_hash": "chunk_hash",
            "chunk_index": 0,
            "chunk_text": "Authoritative evidence.",
            "content_scope": "full_text",
            "section_name": "Results",
            "page_start": 4,
            "page_end": 4,
            "title": "Evidence paper",
            "publication_year": 2026,
            "doi_normalized": None,
            "source_url": "https://example.test/paper",
            "publication_status": "preprint",
            "evidence_quality": "caution",
        }
    ]
    monkeypatch.setattr("src.services.research_vector_store.ResearchContentRepository", FakeCorpusRepository)
    store._query = lambda *_args: [
        {"content_policy_id": "revoked", "chunk_id": "chk_revoked", "chunk_text": "Do not return", "score": 0.99},
        {"content_policy_id": "cpol_allowed", "chunk_id": "chk_allowed", "chunk_text": "Stale text", "score": 0.8},
    ]

    rows = await store.query_evidence(
        project_id="prj_1",
        corpus_version_id="corpus_1",
        query="evidence",
        limit=10,
    )

    assert rows == [{**FakeCorpusRepository.rows[0], "score": 0.8}]


@pytest.mark.asyncio
async def test_corpus_and_shared_memberships_have_distinct_point_ids():
    client = FakeQdrantClient()
    store = ResearchVectorStore(client=client, embedder=FakeEmbedder())
    chunks = [
        {
            "paper_id": "W1",
            "content_id": "cnt_1",
            "content_policy_id": "cpol_shared",
            "content_hash": "content_hash",
            "chunk_id": "chk_1",
            "chunk_hash": "chunk_hash",
            "chunk_index": 0,
            "chunk_text": "Evidence text.",
            "content_scope": "full_text",
            "title": "Evidence paper",
            "publication_year": 2026,
            "doi_normalized": None,
            "source_url": "https://example.test/paper",
        }
    ]

    await store.index_corpus_chunks(project_id="prj_1", corpus_version_id="corpus_1", chunks=chunks)
    await store.index_corpus_chunks(project_id="prj_1", corpus_version_id="corpus_2", chunks=chunks)
    await store.promote_shared_chunks(shared_graph_version_id="shared_1", promotion_id="promotion_1", chunks=chunks)

    assert client.uploads[0]["ids"] != client.uploads[1]["ids"]
    shared_payload = client.uploads[2]["payload"][0]
    assert shared_payload["shared_graph_version_id"] == "shared_1"
    assert shared_payload["promotion_id"] == "promotion_1"
    assert shared_payload["knowledge_scope"] == "shared"
    assert "project_id" not in shared_payload
