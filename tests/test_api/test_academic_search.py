import logging
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from src.services.academic_search import (
    _SEMANTIC_SCHOLAR_MIN_INTERVAL_SECONDS,
    AcademicSearchService,
    OpenAlexClientError,
    OpenAlexError,
    OpenAlexRateLimitError,
    OpenAlexServerError,
)


class _FakePdfStreamResponse:
    def __init__(self, status_code: int = 200, content: bytes = b"%PDF-1.4 fake pdf body"):
        self.status_code = status_code
        self._content = content
        self.headers = {"content-type": "application/pdf"}

    def raise_for_status(self) -> None:
        return None

    async def aiter_bytes(self):
        yield self._content


class _FakeStreamContext:
    def __init__(self, response: _FakePdfStreamResponse):
        self._response = response

    async def __aenter__(self):
        return self._response

    async def __aexit__(self, *exc_info):
        return False


def _stub_downloadable_pdf(mock_client: AsyncMock) -> None:
    """Make every candidate's pdf_url verify as a real, downloadable PDF."""
    mock_client.stream = MagicMock(return_value=_FakeStreamContext(_FakePdfStreamResponse()))


async def _allow_download_url(_url: str) -> None:
    """Mocked downloader URLs are not expected to resolve during unit tests."""


@pytest.mark.asyncio
async def test_search_openalex_success():
    mock_client = AsyncMock()
    _stub_downloadable_pdf(mock_client)
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "results": [
            {
                "id": "W12345",
                "display_name": "Test Paper",
                "doi": "https://doi.org/10.1234/abc",
                "authorships": [{"author": {"display_name": "Author A"}}],
                "publication_year": 2024,
                "best_oa_location": {"pdf_url": "https://example.org/w12345.pdf"},
                "abstract_inverted_index": {
                    word: [i]
                    for i, word in enumerate(
                        "This is a mock abstract that is intentionally made very long to bypass the two hundred characters limit imposed by the validation logic in the OpenAlex academic search service adapter. We need to make sure this is really long so we don't get filtered out. Here are some more words to fill the space.".split()
                    )
                },
            }
        ]
    }
    mock_response.raise_for_status.return_value = None
    mock_client.get.return_value = mock_response

    service = AcademicSearchService(client=mock_client, download_url_validator=_allow_download_url)
    papers, warnings = await service.search("test topic", 10)

    assert len(papers) == 1
    assert papers[0]["paper_id"] == "W12345"
    assert papers[0]["title"] == "Test Paper"
    assert mock_client.get.call_count == 1


@pytest.mark.asyncio
async def test_search_openalex_drops_a_paper_with_no_downloadable_pdf():
    """A paper this pipeline cannot fetch full text for must never reach
    ranking or the corpus — every downstream stage (evidence extraction,
    graph build) is built around full-text evidence."""
    mock_client = AsyncMock()
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "results": [
            {
                "id": "W12345",
                "display_name": "Test Paper",
                "doi": "https://doi.org/10.1234/abc",
                "authorships": [{"author": {"display_name": "Author A"}}],
                "publication_year": 2024,
                "abstract_inverted_index": {
                    word: [i]
                    for i, word in enumerate(
                        "This is a mock abstract that is intentionally made very long to bypass the two hundred characters limit imposed by the validation logic in the OpenAlex academic search service adapter. We need to make sure this is really long so we don't get filtered out. Here are some more words to fill the space.".split()
                    )
                },
                "best_oa_location": {},
                "primary_location": {},
            }
        ]
    }
    mock_response.raise_for_status.return_value = None
    mock_client.get.return_value = mock_response

    service = AcademicSearchService(client=mock_client)
    papers, _warnings = await service.search("test topic", 10)

    assert papers == []


@pytest.mark.asyncio
async def test_metadata_search_keeps_abstract_only_paper_without_downloading(monkeypatch):
    """Counter-search must see literature metadata even when ingestion cannot."""
    client = AsyncMock()
    service = AcademicSearchService(client=client, download_url_validator=_allow_download_url)
    monkeypatch.setattr(service.settings, "web_discovery_metadata_enabled", False)
    abstract_only = {
        "paper_id": "W_metadata_only",
        "title": "Abstract-only counter-search record",
        "authors": ["Author A"],
        "year": 2024,
        "doi": "10.1234/metadata-only",
        "url": "https://example.org/metadata-only",
        "abstract": "A" * 250,
        "cited_by_count": 1,
        "is_open_access": False,
        "source": "openalex",
        "publication_date": "2024-01-01",
    }
    with (
        patch("src.services.academic_search._extract_search_keywords", new_callable=AsyncMock, return_value="executed"),
        patch.object(service, "_search_openalex_with_retry", new_callable=AsyncMock, return_value=[abstract_only]),
        patch.object(service, "_search_semantic_scholar", new_callable=AsyncMock, return_value=[]),
        patch.object(service, "_search_arxiv", new_callable=AsyncMock, return_value=[]),
        patch.object(service, "_search_crossref_metadata", new_callable=AsyncMock) as crossref,
        patch.object(service, "_verify_downloadable", new_callable=AsyncMock) as verify_downloadable,
    ):
        papers, warnings, health = await service.search_metadata_all_sources("requested", 10)

    assert papers == [abstract_only]
    assert warnings == []
    assert health["requested_query"] == "requested"
    assert health["executed_query"] == "executed"
    assert health["successful_sources"] == ["openalex", "semantic_scholar", "arxiv"]
    crossref.assert_not_awaited()
    verify_downloadable.assert_not_awaited()


@pytest.mark.asyncio
async def test_metadata_search_adds_crossref_only_when_phase_e_flag_is_enabled(monkeypatch):
    client = AsyncMock()
    service = AcademicSearchService(client=client)
    crossref_paper = {
        "paper_id": "doi:10.1000/web-result",
        "title": "Web metadata result",
        "authors": [],
        "year": 2025,
        "doi": "10.1000/web-result",
        "url": "https://doi.org/10.1000/web-result",
        "abstract": "",
        "cited_by_count": 0,
        "is_open_access": False,
        "source": "crossref_web_metadata",
    }
    monkeypatch.setattr(service.settings, "web_discovery_metadata_enabled", True)
    with (
        patch("src.services.academic_search._extract_search_keywords", new_callable=AsyncMock, return_value="executed"),
        patch.object(service, "_search_openalex_with_retry", new_callable=AsyncMock, return_value=[]),
        patch.object(service, "_search_semantic_scholar", new_callable=AsyncMock, return_value=[]),
        patch.object(service, "_search_arxiv", new_callable=AsyncMock, return_value=[]),
        patch.object(
            service, "_search_crossref_metadata", new_callable=AsyncMock, return_value=[crossref_paper]
        ) as crossref,
        patch.object(service, "_verify_downloadable", new_callable=AsyncMock) as verify_downloadable,
    ):
        papers, _warnings, health = await service.search_metadata_all_sources("requested", 10)

    assert papers == [crossref_paper]
    assert "crossref_web_metadata" in health["successful_sources"]
    crossref.assert_awaited_once_with("executed", 10)
    verify_downloadable.assert_not_awaited()


@pytest.mark.asyncio
async def test_phase_e_crossref_normalizes_metadata_without_document_url_fetch():
    async def handler(request: httpx.Request) -> httpx.Response:
        assert request.url == httpx.URL("https://api.crossref.org/works?query.bibliographic=medical+imaging&rows=10")
        return httpx.Response(
            200,
            json={
                "message": {
                    "items": [
                        {
                            "DOI": "10.1000/Example",
                            "title": ["A Web-Discovered Paper"],
                            "author": [{"given": "Ada", "family": "Lovelace"}],
                            "issued": {"date-parts": [[2025, 3, 8]]},
                            "abstract": "<jats:p>Metadata abstract.</jats:p>",
                            "is-referenced-by-count": 4,
                        }
                    ]
                }
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        papers = await AcademicSearchService(client=client)._search_crossref_metadata("medical imaging", 10)

    assert papers == [
        {
            "paper_id": "doi:10.1000/example",
            "title": "A Web-Discovered Paper",
            "authors": ["Ada Lovelace"],
            "year": 2025,
            "doi": "10.1000/Example",
            "url": "https://doi.org/10.1000/Example",
            "abstract": "Metadata abstract.",
            "cited_by_count": 4,
            "is_open_access": False,
            "source": "crossref_web_metadata",
            "publication_date": "2025-03-08",
        }
    ]


@pytest.mark.asyncio
async def test_existing_multi_source_search_still_requires_download_verification():
    """The metadata path must not weaken the production full-text path."""
    client = AsyncMock()
    service = AcademicSearchService(client=client)
    downloadable = {
        "paper_id": "W_downloadable",
        "title": "Downloadable production record",
        "authors": ["Author A"],
        "year": 2024,
        "doi": None,
        "url": "https://example.org/downloadable",
        "abstract": "A" * 250,
        "cited_by_count": 1,
        "is_open_access": True,
        "source": "openalex",
        "pdf_url": "https://example.org/downloadable.pdf",
    }
    with (
        patch("src.services.academic_search._extract_search_keywords", new_callable=AsyncMock, return_value="executed"),
        patch.object(service, "_search_openalex_with_retry", new_callable=AsyncMock, return_value=[downloadable]),
        patch.object(service, "_search_semantic_scholar", new_callable=AsyncMock, return_value=[]),
        patch.object(service, "_search_arxiv", new_callable=AsyncMock, return_value=[]),
        patch.object(
            service, "_verify_downloadable", new_callable=AsyncMock, return_value=[downloadable]
        ) as verify_downloadable,
    ):
        papers, warnings = await service.search_all_sources("requested", 10)

    assert papers == [downloadable]
    assert warnings == []
    verify_downloadable.assert_awaited_once_with([downloadable])


def test_deduplicate_preserves_titles_with_reversed_relation():
    common = {
        "authors": ["Author A"],
        "year": 2024,
        "doi": None,
        "url": "https://example.org/paper",
        "abstract": "A" * 250,
        "cited_by_count": 1,
        "is_open_access": True,
        "source": "openalex",
    }
    papers = AcademicSearchService._deduplicate(
        [
            {**common, "paper_id": "W_alpha_beta", "title": "Alpha improves Beta"},
            {**common, "paper_id": "W_beta_alpha", "title": "Beta improves Alpha"},
        ]
    )
    assert [paper["paper_id"] for paper in papers] == ["W_alpha_beta", "W_beta_alpha"]


@pytest.mark.asyncio
async def test_search_openalex_does_not_send_placeholder_email():
    mock_client = AsyncMock()
    mock_response = MagicMock()
    mock_response.json.return_value = {"results": []}
    mock_response.raise_for_status.return_value = None
    mock_client.get.return_value = mock_response

    service = AcademicSearchService(client=mock_client)
    service.settings.openalex_email = "your-email@example.com"
    await service.search("test topic", 10)

    params = mock_client.get.call_args.kwargs["params"]
    assert "mailto" not in params


@pytest.mark.asyncio
async def test_search_openalex_sanitizes_query():
    mock_client = AsyncMock()
    mock_response = MagicMock()
    mock_response.json.return_value = {"results": []}
    mock_response.raise_for_status.return_value = None
    mock_client.get.return_value = mock_response

    service = AcademicSearchService(client=mock_client)
    # Pin the optional identifiers so a developer .env cannot add params here.
    service.settings.openalex_email = ""
    service.settings.openalex_api_key = ""
    await service.search("  AI & health? #review\x00  tiếng Việt  ", 10)

    assert mock_client.get.call_args.args[0] == "https://api.openalex.org/works"
    assert mock_client.get.call_args.kwargs["params"] == {
        "search": "AI & health? #review tiếng Việt",
        "per_page": 40,
    }


@pytest.mark.asyncio
async def test_search_openalex_rejects_empty_sanitized_query():
    mock_client = AsyncMock()
    service = AcademicSearchService(client=mock_client)

    with pytest.raises(OpenAlexError, match="empty after sanitization"):
        await service.search("\x00\x1f", 10)

    mock_client.get.assert_not_called()


@pytest.mark.asyncio
async def test_search_openalex_sends_configured_api_key():
    mock_client = AsyncMock()
    mock_response = MagicMock()
    mock_response.json.return_value = {"results": []}
    mock_response.raise_for_status.return_value = None
    mock_client.get.return_value = mock_response

    service = AcademicSearchService(client=mock_client)
    service.settings.openalex_api_key = "test-openalex-key"
    await service.search("test topic", 10)

    assert mock_client.get.call_args.kwargs["params"]["api_key"] == "test-openalex-key"


@pytest.mark.asyncio
async def test_semantic_scholar_drops_a_paper_with_no_open_access_pdf():
    mock_client = AsyncMock()
    mock_response = MagicMock(status_code=200)
    mock_response.raise_for_status.return_value = None
    mock_response.json.return_value = {
        "data": [
            {
                "paperId": "abc123",
                "title": "Closed-access paper",
                "abstract": "x" * 250,
                "authors": [{"name": "Author A"}],
                "year": 2024,
                "externalIds": {},
                "citationCount": 0,
                "openAccessPdf": None,
                "url": "https://www.semanticscholar.org/paper/abc123",
            }
        ]
    }
    mock_client.get.return_value = mock_response

    service = AcademicSearchService(client=mock_client)
    papers = await service._search_semantic_scholar("test topic", 10)

    assert papers == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("retry_after", "expected_sleep"),
    [
        # 7a46991: the 429 back-off never drops below the Semantic Scholar minimum request interval.
        ("2.5", _SEMANTIC_SCHOLAR_MIN_INTERVAL_SECONDS),
        # A Retry-After above the floor is honoured as given.
        ("5", 5.0),
    ],
)
async def test_semantic_scholar_retries_429_after_retry_after_header(retry_after, expected_sleep):
    assert _SEMANTIC_SCHOLAR_MIN_INTERVAL_SECONDS > 2.5
    mock_client = AsyncMock()
    rate_limited = httpx.Response(
        429,
        headers={"Retry-After": retry_after},
        request=httpx.Request("GET", "https://api.semanticscholar.org/graph/v1/paper/search"),
    )
    success = MagicMock(status_code=200)
    success.raise_for_status.return_value = None
    success.json.return_value = {"data": []}
    mock_client.get.side_effect = [rate_limited, success]

    service = AcademicSearchService(client=mock_client)
    with (
        patch.object(AcademicSearchService, "_wait_for_semantic_scholar_slot", new_callable=AsyncMock) as wait_for_slot,
        patch("src.services.academic_search.asyncio.sleep", new_callable=AsyncMock) as mock_sleep,
    ):
        papers = await service._search_semantic_scholar("test topic", 10)

    assert papers == []
    assert mock_client.get.call_count == 2
    assert wait_for_slot.await_count == 2
    mock_sleep.assert_awaited_once_with(expected_sleep)


@pytest.mark.asyncio
async def test_multi_source_search_warns_and_returns_other_source_results(caplog):
    client = AsyncMock()
    _stub_downloadable_pdf(client)
    service = AcademicSearchService(client=client, download_url_validator=_allow_download_url)
    arxiv_paper = {
        "paper_id": "arxiv:1234.5678",
        "title": "Arxiv Paper",
        "authors": ["Author A"],
        "year": 2024,
        "doi": "10.48550/arXiv.1234.5678",
        "url": "https://arxiv.org/abs/1234.5678",
        "abstract": "A" * 250,
        "cited_by_count": 0,
        "is_open_access": True,
        "source": "arxiv",
        "pdf_url": "https://arxiv.org/pdf/1234.5678.pdf",
    }
    with (
        patch("src.services.academic_search._extract_search_keywords", new_callable=AsyncMock, return_value="test"),
        patch.object(
            service,
            "_search_openalex_with_retry",
            new_callable=AsyncMock,
            side_effect=OpenAlexRateLimitError("limited"),
        ),
        patch.object(
            service,
            "_search_semantic_scholar",
            new_callable=AsyncMock,
            side_effect=httpx.HTTPStatusError(
                "limited", request=httpx.Request("GET", "https://api.semanticscholar.org"), response=httpx.Response(429)
            ),
        ),
        patch.object(service, "_search_arxiv", new_callable=AsyncMock, return_value=[arxiv_paper]),
        caplog.at_level(logging.WARNING, logger="src.services.academic_search"),
    ):
        papers, warnings = await service.search_all_sources("test", 10)

    assert papers == [arxiv_paper]
    assert len(warnings) == 2
    assert "continuing with remaining sources" in caplog.text


@pytest.mark.asyncio
@patch("asyncio.sleep", new_callable=AsyncMock)
async def test_search_openalex_rate_limit_retry(mock_sleep):
    mock_client = AsyncMock()

    rate_limit_response = httpx.Response(429, request=httpx.Request("GET", "https://api.openalex.org/works"))
    rate_limit_error = httpx.HTTPStatusError(
        "Too Many Requests", request=rate_limit_response.request, response=rate_limit_response
    )

    mock_client.get.side_effect = [rate_limit_error, rate_limit_error, rate_limit_error]

    service = AcademicSearchService(client=mock_client)

    with pytest.raises(OpenAlexRateLimitError) as exc_info:
        await service.search("test topic", 10)

    assert "rate limit exceeded after 2 retries" in str(exc_info.value)
    assert mock_client.get.call_count == 3
    assert mock_sleep.call_count == 2


@pytest.mark.asyncio
@patch("asyncio.sleep", new_callable=AsyncMock)
async def test_search_openalex_server_error_retry(mock_sleep):
    mock_client = AsyncMock()

    server_error_response = httpx.Response(503, request=httpx.Request("GET", "https://api.openalex.org/works"))
    server_error = httpx.HTTPStatusError(
        "Service Unavailable", request=server_error_response.request, response=server_error_response
    )

    mock_client.get.side_effect = [server_error, server_error, server_error]

    service = AcademicSearchService(client=mock_client)

    with pytest.raises(OpenAlexServerError) as exc_info:
        await service.search("test topic", 10)

    assert "server error (503) after 2 retries" in str(exc_info.value)
    assert mock_client.get.call_count == 3
    assert mock_sleep.call_count == 2


@pytest.mark.asyncio
@patch("asyncio.sleep", new_callable=AsyncMock)
async def test_search_openalex_client_error_no_retry(mock_sleep):
    mock_client = AsyncMock()

    client_error_response = httpx.Response(400, request=httpx.Request("GET", "https://api.openalex.org/works"))
    client_error = httpx.HTTPStatusError(
        "Bad Request", request=client_error_response.request, response=client_error_response
    )

    mock_client.get.side_effect = [client_error]

    service = AcademicSearchService(client=mock_client)

    with pytest.raises(OpenAlexClientError) as exc_info:
        await service.search("test topic", 10)

    assert "client error: 400. Do not retry" in str(exc_info.value)
    assert mock_client.get.call_count == 1
    assert mock_sleep.call_count == 0


@pytest.mark.asyncio
@patch("asyncio.sleep", new_callable=AsyncMock)
async def test_search_openalex_network_error_retry(mock_sleep):
    mock_client = AsyncMock()

    network_error = httpx.RequestError("Network unreachable")
    mock_client.get.side_effect = [network_error, network_error, network_error]

    service = AcademicSearchService(client=mock_client)

    with pytest.raises(OpenAlexServerError) as exc_info:
        await service.search("test topic", 10)

    assert "network error after 2 retries" in str(exc_info.value)
    assert mock_client.get.call_count == 3
    assert mock_sleep.call_count == 2
