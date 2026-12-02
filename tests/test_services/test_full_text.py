import logging

import httpx
import pytest

from src.services.full_text import FullTextResolver


async def _allow_download_url(_url: str) -> None:
    """MockTransport URLs are deliberately non-resolving test hostnames."""


@pytest.mark.asyncio
async def test_resolve_prefers_full_text_already_stored_with_the_paper():
    resolver = FullTextResolver()
    try:
        resolved = await resolver.resolve(
            {
                "paper_id": "W1",
                "full_text": "  Existing\nfull text.  ",
                "section_spans": [
                    {"section_name": "Methods", "char_start": 0, "char_end": 22, "page_start": 1, "page_end": 1},
                ],
            }
        )
    finally:
        await resolver.close()

    assert resolved.text == "Existing full text."
    assert resolved.source == "stored_full_text"
    assert resolved.section_spans[0]["section_name"] == "Methods"


@pytest.mark.asyncio
async def test_resolve_downloads_openalex_open_access_pdf_when_no_text_is_stored(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="axiom.trace")
    caplog.set_level(logging.INFO, logger="axiom.external")

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/works/W1":
            return httpx.Response(
                200,
                json={"best_oa_location": {"pdf_url": "https://files.example.test/paper.pdf"}},
            )
        if request.url.host == "files.example.test":
            return httpx.Response(200, headers={"content-type": "application/pdf"}, content=b"%PDF-sample")
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        resolver = FullTextResolver(client=client, download_url_validator=_allow_download_url)
        monkeypatch.setattr(resolver, "_extract_pdf_text", lambda _content: "Downloaded paper text.")
        resolved = await resolver.resolve({"paper_id": "W1"})

    assert resolved.text == "Downloaded paper text."
    assert resolved.source == "https://files.example.test/paper.pdf"
    assert "trace_event operation=full_text_resolve event=started status=ok" in caplog.text
    assert "trace_event operation=full_text_resolve event=completed status=ok" in caplog.text
    assert "service=openalex operation=full_text_lookup status=ok" in caplog.text
    assert "files.example.test" not in caplog.text


@pytest.mark.asyncio
async def test_resolve_follows_pdf_attachment_when_openalex_pdf_url_returns_html(monkeypatch):
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/works/W1":
            return httpx.Response(
                200,
                json={
                    "best_oa_location": {
                        "is_oa": True,
                        "pdf_url": "https://publisher.example.test/counter/pdf/article",
                    }
                },
            )
        if request.url.path == "/counter/pdf/article":
            return httpx.Response(
                200,
                headers={"content-type": "text/html"},
                text='<html><body><a href="/downloads/article.pdf">Download PDF</a></body></html>',
            )
        if request.url.path == "/downloads/article.pdf":
            return httpx.Response(200, headers={"content-type": "application/pdf"}, content=b"%PDF-sample")
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        resolver = FullTextResolver(client=client, download_url_validator=_allow_download_url)
        monkeypatch.setattr(resolver, "_extract_pdf_text", lambda _content: "Recovered full paper text.")
        resolved = await resolver.resolve({"paper_id": "W1"})

    assert resolved.text == "Recovered full paper text."
    assert resolved.source == "https://publisher.example.test/downloads/article.pdf"


@pytest.mark.asyncio
async def test_resolve_uses_open_access_article_html_when_no_pdf_is_available():
    article_text = "Research finding. " * 150

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/works/W1":
            return httpx.Response(
                200,
                json={
                    "best_oa_location": {
                        "is_oa": True,
                        "landing_page_url": "https://repository.example.test/articles/W1",
                    }
                },
            )
        if request.url.path == "/articles/W1":
            return httpx.Response(
                200,
                headers={"content-type": "text/html"},
                text=f"<html><body><article>{article_text}</article></body></html>",
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        resolver = FullTextResolver(client=client, download_url_validator=_allow_download_url)
        resolved = await resolver.resolve({"paper_id": "W1"})

    assert resolved.text == article_text.strip()
    assert resolved.source == "https://repository.example.test/articles/W1"


@pytest.mark.asyncio
async def test_resolve_retains_recognized_html_sections_for_scientific_chunking():
    article_text = "Methods content. " * 100 + "Results content. " * 100

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/works/W1":
            return httpx.Response(
                200,
                json={
                    "best_oa_location": {
                        "is_oa": True,
                        "landing_page_url": "https://repository.example.test/articles/W1",
                    }
                },
            )
        if request.url.path == "/articles/W1":
            return httpx.Response(
                200,
                headers={"content-type": "text/html"},
                text=f"<article><h2>Methods</h2><p>{article_text}</p><h2>Results</h2><p>{article_text}</p></article>",
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        resolved = await FullTextResolver(client=client, download_url_validator=_allow_download_url).resolve(
            {"paper_id": "W1"}
        )

    assert [span["section_name"] for span in resolved.section_spans] == ["Methods", "Results"]
    assert resolved.section_spans[0]["char_end"] == resolved.section_spans[1]["char_start"]
