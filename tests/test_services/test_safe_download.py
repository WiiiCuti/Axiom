"""Hermetic tests for the shared existing-download safety boundary."""

from __future__ import annotations

import subprocess

import httpx
import pytest

from src.services import paper_ingestion, safe_download
from src.services.safe_download import (
    DownloadLimitExceededError,
    UnsafeDownloadURLError,
    fetch_public_document,
    is_markup_document,
    is_pdf_document,
    validate_public_http_url,
)


async def _allow_url(_url: str) -> None:
    return None


@pytest.mark.asyncio
async def test_validator_rejects_private_and_non_http_targets():
    for url in ("http://127.0.0.1/x", "http://[::1]/x", "http://localhost/x", "file:///tmp/a.pdf"):
        with pytest.raises(UnsafeDownloadURLError):
            await validate_public_http_url(url)


@pytest.mark.asyncio
async def test_validator_rejects_hostname_that_resolves_to_private_ip(monkeypatch):
    class PrivateOnlyResolver:
        async def getaddrinfo(self, *_args, **_kwargs):
            return [(2, 1, 6, "", ("10.0.0.8", 443))]

    monkeypatch.setattr(safe_download.asyncio, "get_running_loop", lambda: PrivateOnlyResolver())

    with pytest.raises(UnsafeDownloadURLError):
        await validate_public_http_url("https://metadata.example/paper.pdf")


@pytest.mark.asyncio
async def test_fetch_revalidates_each_redirect_and_returns_final_document(caplog):
    caplog.set_level("INFO", logger="axiom.external")
    requested: list[str] = []

    async def validator(url: str) -> None:
        requested.append(url)
        if url.endswith("/private"):
            raise UnsafeDownloadURLError("redirect target is private")

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/start":
            return httpx.Response(302, headers={"location": "/paper"})
        if request.url.path == "/paper":
            return httpx.Response(200, headers={"content-type": "application/pdf"}, content=b"%PDF-1.7")
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        document = await fetch_public_document(
            client, "https://public.example/start", max_bytes=1024, validator=validator
        )

    assert document.content == b"%PDF-1.7"
    assert document.final_url == "https://public.example/paper"
    assert requested == ["https://public.example/start", "https://public.example/paper"]
    assert "service=safe_download operation=fetch status=ok" in caplog.text
    assert "url_sha256=" in caplog.text
    assert "https://public.example" not in caplog.text


@pytest.mark.asyncio
async def test_fetch_stops_before_body_exceeds_limit():
    async def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "application/pdf"}, content=b"%PDF-" + b"x" * 20)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(DownloadLimitExceededError):
            await fetch_public_document(client, "https://public.example/paper", max_bytes=10, validator=_allow_url)


def test_document_type_requires_matching_mime_and_magic():
    assert is_pdf_document(b"%PDF-1.7", "application/pdf")
    assert not is_pdf_document(b"<html>paywall</html>", "application/pdf")
    assert not is_pdf_document(b"%PDF-1.7", "text/html")
    assert is_markup_document(b"<html><article>text</article></html>", "text/html; charset=utf-8")
    assert not is_markup_document(b"%PDF-1.7", "text/html")
    assert not is_markup_document(b"<html>text</html>", "application/pdf")


def test_pdf_extraction_uses_limited_child_process(monkeypatch, caplog):
    caplog.set_level("INFO", logger="axiom.external")
    captured: dict[str, object] = {}

    def fake_run(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return subprocess.CompletedProcess(args[0], 0, stdout=b"Parsed text", stderr=b"")

    monkeypatch.setattr(paper_ingestion.subprocess, "run", fake_run)

    assert paper_ingestion.extract_pdf_text_sandboxed(b"%PDF-1.7 sample") == "Parsed text"
    assert captured["args"] == ([paper_ingestion.sys.executable, "-m", "src.services.pdf_extract_worker"],)
    assert captured["kwargs"]["timeout"] == paper_ingestion.PDF_PARSE_TIMEOUT_SECONDS
    assert captured["kwargs"]["input"] == b"%PDF-1.7 sample"
    assert captured["kwargs"]["env"]["AXIOM_PDF_PARSE_CPU_SECONDS"] == str(paper_ingestion.PDF_PARSE_TIMEOUT_SECONDS)
    assert "service=pdf_parser operation=extract status=ok" in caplog.text
    assert "input_bytes=15" in caplog.text


def test_pdf_extraction_rejects_worker_failure(monkeypatch):
    monkeypatch.setattr(
        paper_ingestion.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args[0], 3, stdout=b"", stderr=b"bad PDF"),
    )

    with pytest.raises(ValueError, match="parser rejected"):
        paper_ingestion.extract_pdf_text_sandboxed(b"%PDF-1.7 sample")
