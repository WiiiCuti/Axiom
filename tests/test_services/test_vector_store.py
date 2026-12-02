import json
from types import SimpleNamespace

import httpx
import pytest

from src.services import vector_store
from src.services.vector_store import EmbeddingClient, QdrantVectorStore


class _FakeModels:
    class VectorParams:
        def __init__(self, size, distance):
            self.size = size
            self.distance = distance

    class Distance:
        COSINE = "cosine"

    class MatchValue:
        def __init__(self, value):
            self.value = value

    class FieldCondition:
        def __init__(self, key, match):
            self.key = key
            self.match = match

    class Filter:
        def __init__(self, must):
            self.must = must


class _FakeEmbedder:
    model = "fake-embedding-model"
    dimensions = 3

    async def embed(self, texts, input_type: str = "passage"):
        return [[float(index), 0.5, 0.25] for index, _ in enumerate(texts, start=1)]


class _FakeQdrantClient:
    def __init__(self):
        self.created = False
        self.upload = None
        self.deletes = []
        self.query = None
        self.query_filter = None

    def collection_exists(self, _collection):
        return self.created

    def create_collection(self, **_kwargs):
        self.created = True

    def delete(self, **kwargs):
        self.deletes.append(kwargs)

    def upload_collection(self, **kwargs):
        self.upload = kwargs

    def query_points(self, **kwargs):
        self.query_filter = kwargs["query_filter"]
        self.query = kwargs["query"]
        payloads = list(reversed(self.upload["payload"])) if self.upload else []
        return SimpleNamespace(
            points=[
                SimpleNamespace(payload=payload, score=0.91 - (index * 0.19)) for index, payload in enumerate(payloads)
            ]
        )


def _paper(paper_id="W1"):
    return {
        "paper_id": paper_id,
        "title": "First",
        "authors": ["A"],
        "year": 2024,
        "doi": None,
        "url": f"https://openalex.org/{paper_id}",
        "abstract": "First abstract about graph learning.",
        "cited_by_count": 1,
        "is_open_access": True,
    }


@pytest.mark.asyncio
async def test_candidate_tier_embeds_only_title_and_abstract(monkeypatch):
    monkeypatch.setattr(vector_store, "models", _FakeModels)
    client = _FakeQdrantClient()
    store = QdrantVectorStore(client=client, embedder=_FakeEmbedder())

    ranked = await store.index_and_rank([_paper(), _paper("W2")], "molecular graph learning", "job_1", 2)

    assert client.created is True
    assert all(payload["embedding_tier"] == "candidate" for payload in client.upload["payload"])
    assert all(payload["content_scope"] == "title_abstract" for payload in client.upload["payload"])
    assert all("Full text" not in payload["indexed_text"] for payload in client.upload["payload"])
    assert client.upload["vectors"] == [[1.0, 0.5, 0.25], [2.0, 0.5, 0.25]]
    assert client.query == [1.0, 0.5, 0.25]
    assert client.query_filter.must[1].key == "embedding_tier"
    assert client.query_filter.must[1].match.value == "candidate"
    assert [paper["paper_id"] for paper in ranked] == ["W2", "W1"]


@pytest.mark.asyncio
async def test_accepted_tier_chunks_full_text_and_preserves_candidate(monkeypatch):
    monkeypatch.setattr(vector_store, "models", _FakeModels)
    client = _FakeQdrantClient()
    store = QdrantVectorStore(client=client, embedder=_FakeEmbedder())
    store.chunk_size = 50
    store.chunk_overlap = 10

    chunks = await store.index_accepted_paper(
        _paper("W10"),
        "Sentence one provides evidence. Sentence two provides more evidence. Sentence three completes the paper.",
        "job_42",
    )

    assert chunks > 1
    assert all(payload["embedding_tier"] == "accepted_fulltext" for payload in client.upload["payload"])
    assert [payload["chunk_index"] for payload in client.upload["payload"]] == list(range(chunks))
    assert all(payload["chunk_count"] == chunks for payload in client.upload["payload"])
    assert all(payload["chunk_sha256"] for payload in client.upload["payload"])
    delete_filter = client.deletes[-1]["points_selector"]
    assert [(item.key, item.match.value) for item in delete_filter.must] == [
        ("job_id", "job_42"),
        ("embedding_tier", "accepted_fulltext"),
        ("paper_id", "W10"),
    ]


def test_chunk_full_text_keeps_overlap_and_normalizes_whitespace():
    chunks = QdrantVectorStore.chunk_full_text("  alpha beta gamma delta epsilon zeta  ", 16, 5)

    assert chunks == ["alpha beta gamma", "gamma delta", "delta epsilon", "epsilon zeta"]


@pytest.mark.asyncio
async def test_gemini_embedding_client_batches_requests_with_configured_model(
    gemini_embedding_settings,
):
    requests = []

    async def handler(request):
        requests.append(request)
        count = len(json.loads(request.content)["requests"])
        return httpx.Response(200, json={"embeddings": [{"values": [0.25] * 768} for _ in range(count)]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        embedder = EmbeddingClient(client=client)
        embedder.api_keys = ["test-key"]
        embedder.batch_size = 1
        vectors = await embedder.embed(["one", "two"])

    assert len(vectors) == 2
    assert len(requests) == 2
    assert "gemini-embedding-2:batchEmbedContents" in str(requests[0].url)
    assert json.loads(requests[0].content)["requests"][0]["output_dimensionality"] == 768


@pytest.mark.asyncio
async def test_gemini_embedding_client_rotates_key_after_quota_response(gemini_embedding_settings):
    request_keys = []

    async def handler(request):
        request_keys.append(request.headers["x-goog-api-key"])
        if request_keys[-1] == "exhausted-key":
            return httpx.Response(429, json={"error": {"status": "RESOURCE_EXHAUSTED"}})
        return httpx.Response(200, json={"embeddings": [{"values": [0.25] * 768}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        embedder = EmbeddingClient(client=client)
        embedder.api_keys = ["exhausted-key", "available-key"]
        vectors = await embedder.embed(["one"])

    assert len(vectors) == 1
    assert request_keys == ["exhausted-key", "available-key"]


@pytest.mark.asyncio
async def test_ranking_round_trip_keeps_the_open_access_pdf_link(monkeypatch):
    """Ranking rebuilds Paper dicts from the Qdrant payload.

    Anything the payload omits is gone for the rest of the run. Dropping pdf_url
    made every accepted paper report PDF_UNAVAILABLE, so the download, MarkItDown
    conversion, section detection and full-text chunking never ran — every claim
    ended up grounded in an abstract instead.
    """
    monkeypatch.setattr(vector_store, "models", _FakeModels)
    client = _FakeQdrantClient()
    store = QdrantVectorStore(client=client, embedder=_FakeEmbedder())
    paper = {**_paper("W7"), "pdf_url": "https://example.test/W7.pdf", "source": "openalex"}

    ranked = await store.index_and_rank([paper], "graph learning", "job_pdf", 1)

    assert [item["paper_id"] for item in ranked] == ["W7"]
    assert ranked[0]["pdf_url"] == "https://example.test/W7.pdf"
    assert ranked[0]["source"] == "openalex"
