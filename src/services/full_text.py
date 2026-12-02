"""Resolve open-access full text for accepted literature-review papers."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from html.parser import HTMLParser
from time import monotonic
from typing import Any
from urllib.parse import urljoin

import httpx

from src.config import get_settings
from src.services.observability import identifier_fingerprint, log_external, log_trace
from src.services.paper_ingestion import (
    MAX_GLUED_WORD_RATE,
    _detect_sections,
    _strip_control_characters,
    extract_pdf_text_sandboxed,
    glued_word_rate,
)
from src.services.safe_download import (
    fetch_public_document,
    is_markup_document,
    is_pdf_document,
    validate_public_http_url,
)


class FullTextResolutionError(RuntimeError):
    """Base error for automatic accepted-paper full-text resolution."""


class FullTextUnavailableError(FullTextResolutionError):
    """Raised when no usable open-access full text is available."""


@dataclass(frozen=True)
class ResolvedFullText:
    text: str
    source: str
    section_spans: tuple[dict[str, Any], ...] = field(default_factory=tuple)


class _ArticleHTMLParser(HTMLParser):
    """Collect readable article text and likely PDF attachments without extra dependencies."""

    _IGNORED_TAGS = {"script", "style", "noscript", "svg", "nav", "footer", "header"}
    _BLOCK_TAGS = {"article", "br", "div", "li", "p", "section", "h1", "h2", "h3", "h4"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._ignored_depth = 0
        self.text_parts: list[str] = []
        self.links: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self._IGNORED_TAGS:
            self._ignored_depth += 1
            return
        if tag in self._BLOCK_TAGS:
            self.text_parts.append("\n")
        if tag != "a":
            return
        href = dict(attrs).get("href")
        if href and (".pdf" in href.lower() or "download" in href.lower()):
            self.links.append(href)

    def handle_endtag(self, tag: str) -> None:
        if tag in self._IGNORED_TAGS and self._ignored_depth:
            self._ignored_depth -= 1
            return
        if tag in self._BLOCK_TAGS:
            self.text_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._ignored_depth and data.strip():
            self.text_parts.append(data)


class FullTextResolver:
    """Use persisted text first, then retrieve usable OA PDF, XML, or article HTML."""

    _MIN_MARKUP_FULLTEXT_CHARS = 2_000

    def __init__(
        self, client: httpx.AsyncClient | None = None, *, download_url_validator=validate_public_http_url
    ) -> None:
        settings = get_settings()
        self._owned_client = client is None
        self.client = client or httpx.AsyncClient(
            timeout=settings.full_text_download_timeout,
            follow_redirects=False,
            trust_env=False,
            headers={"User-Agent": "AxiomAgent/0.1 (accepted-paper retrieval)"},
        )
        self.settings = settings
        self._download_url_validator = download_url_validator

    async def close(self) -> None:
        if self._owned_client:
            await self.client.aclose()

    async def resolve(self, paper: Mapping[str, Any]) -> ResolvedFullText:
        started_at = monotonic()
        paper_id = str(paper.get("paper_id") or "").strip()
        trace_paper_id = paper_id or "missing"
        log_trace("full_text_resolve", "started", paper_id=trace_paper_id)
        stored = self._stored_text(paper)
        if stored:
            spans = self._provided_section_spans(paper) or self._derive_section_spans(stored)
            log_trace(
                "full_text_resolve",
                "completed",
                latency_ms=(monotonic() - started_at) * 1000,
                paper_id=trace_paper_id,
                source_type="stored",
                text_chars=len(stored),
            )
            return ResolvedFullText(stored, "stored_full_text", spans)

        if not paper_id:
            log_trace("full_text_resolve", "completed", status="rejected", paper_id=trace_paper_id)
            raise FullTextUnavailableError("Paper is missing a stable identifier for automatic full-text retrieval")

        try:
            document_urls = await self._openalex_fulltext_urls(paper_id)
        except FullTextResolutionError:
            log_trace(
                "full_text_resolve",
                "completed",
                status="error",
                latency_ms=(monotonic() - started_at) * 1000,
                paper_id=trace_paper_id,
                error_stage="metadata_lookup",
            )
            raise
        if not document_urls:
            log_trace(
                "full_text_resolve",
                "completed",
                status="unavailable",
                latency_ms=(monotonic() - started_at) * 1000,
                paper_id=trace_paper_id,
                error_stage="no_open_access_location",
            )
            raise FullTextUnavailableError(
                "No open-access full-text location was found for this paper. Choose another open-access source."
            )

        failures: list[str] = []
        deferred_html: list[tuple[str, str]] = []
        seen_urls: set[str] = set()
        while document_urls:
            document_url = document_urls.pop(0)
            if document_url in seen_urls:
                continue
            seen_urls.add(document_url)
            try:
                content, media_type = await self._download_document(document_url)
                if self._is_pdf(content, media_type):
                    text = self._extract_pdf_text(content)
                    # Sections cut the same way paper_ingestion cuts them for the
                    # batch-ingest path, so a paper accepted through this endpoint
                    # scopes its claims (author_study vs related_work) the same way
                    # regardless of which path brought it in.
                    log_trace(
                        "full_text_resolve",
                        "completed",
                        latency_ms=(monotonic() - started_at) * 1000,
                        paper_id=trace_paper_id,
                        source_type="pdf",
                        source_sha256=identifier_fingerprint(document_url),
                        attempted_locations=len(seen_urls),
                        text_chars=len(text),
                    )
                    return ResolvedFullText(text, document_url, tuple(_detect_sections(text)))

                if not self._is_markup(content, media_type):
                    raise FullTextUnavailableError("The open-access file is neither a PDF nor readable article markup")

                text, attachment_urls = self._extract_markup_text(content, document_url)
                for attachment_url in attachment_urls:
                    if attachment_url not in seen_urls:
                        document_urls.append(attachment_url)
                if attachment_urls:
                    deferred_html.append((text, document_url))
                    continue
                if text:
                    log_trace(
                        "full_text_resolve",
                        "completed",
                        latency_ms=(monotonic() - started_at) * 1000,
                        paper_id=trace_paper_id,
                        source_type="markup",
                        source_sha256=identifier_fingerprint(document_url),
                        attempted_locations=len(seen_urls),
                        text_chars=len(text),
                    )
                    return ResolvedFullText(text, document_url, self._derive_section_spans(text))
                raise FullTextUnavailableError("The open-access article page has no usable full text")
            except FullTextResolutionError as exc:
                failures.append(str(exc))
                log_trace(
                    "full_text_attempt",
                    "completed",
                    status="error",
                    paper_id=trace_paper_id,
                    source_sha256=identifier_fingerprint(document_url),
                    error_type=type(exc).__name__,
                )

        for text, document_url in deferred_html:
            if text:
                log_trace(
                    "full_text_resolve",
                    "completed",
                    latency_ms=(monotonic() - started_at) * 1000,
                    paper_id=trace_paper_id,
                    source_type="markup_fallback",
                    source_sha256=identifier_fingerprint(document_url),
                    attempted_locations=len(seen_urls),
                    text_chars=len(text),
                )
                return ResolvedFullText(text, document_url, self._derive_section_spans(text))

        detail = failures[-1] if failures else "The available open-access document could not be downloaded"
        log_trace(
            "full_text_resolve",
            "completed",
            status="unavailable",
            latency_ms=(monotonic() - started_at) * 1000,
            paper_id=trace_paper_id,
            attempted_locations=len(seen_urls),
            failure_count=len(failures),
        )
        raise FullTextUnavailableError(
            f"Could not extract usable full text from the available open-access sources: {detail}"
        )

    @staticmethod
    def _stored_text(paper: Mapping[str, Any]) -> str | None:
        value = FullTextResolver._stored_source_text(paper)
        return " ".join(value.split()) if value is not None else None

    @staticmethod
    def _stored_source_text(paper: Mapping[str, Any]) -> str | None:
        for key in ("full_text", "fulltext", "pdf_text", "content"):
            value = paper.get(key)
            if isinstance(value, str):
                if value.strip():
                    return value
        return None

    @staticmethod
    def _provided_section_spans(paper: Mapping[str, Any]) -> tuple[dict[str, Any], ...]:
        raw_spans = paper.get("section_spans")
        source_text = FullTextResolver._stored_source_text(paper)
        if not isinstance(raw_spans, list) or source_text is None:
            return ()
        _, source_offsets = FullTextResolver._collapse_whitespace_with_offsets(source_text)
        spans: list[dict[str, Any]] = []
        for raw in raw_spans:
            if not isinstance(raw, Mapping):
                continue
            start, end = raw.get("char_start"), raw.get("char_end")
            if not isinstance(start, int) or not isinstance(end, int):
                continue
            retained = [
                index
                for index, source_offset in enumerate(source_offsets)
                if source_offset is not None and start <= source_offset < end
            ]
            if not retained:
                continue
            span = dict(raw)
            span["char_start"] = retained[0]
            span["char_end"] = retained[-1] + 1
            spans.append(span)
        return tuple(spans)

    @staticmethod
    def _collapse_whitespace_with_offsets(value: str) -> tuple[str, list[int | None]]:
        output: list[str] = []
        offsets: list[int | None] = []
        for match in re.finditer(r"\S+", value):
            if output:
                output.append(" ")
                offsets.append(None)
            token = match.group()
            output.extend(token)
            offsets.extend(range(match.start(), match.end()))
        return "".join(output), offsets

    async def _openalex_fulltext_urls(self, paper_id: str) -> list[str]:
        started_at = monotonic()
        params: dict[str, str] = {}
        email = self.settings.openalex_email.strip()
        if email and email.lower() != "your-email@example.com":
            params["mailto"] = email
        try:
            response = await self.client.get(f"https://api.openalex.org/works/{paper_id}", params=params)
            if response.status_code == 404:
                log_external(
                    "openalex",
                    "full_text_lookup",
                    status="not_found",
                    latency_ms=(monotonic() - started_at) * 1000,
                    paper_id=paper_id,
                )
                return []
            response.raise_for_status()
        except httpx.HTTPError as exc:
            log_external(
                "openalex",
                "full_text_lookup",
                status="error",
                latency_ms=(monotonic() - started_at) * 1000,
                paper_id=paper_id,
                error_type=type(exc).__name__,
            )
            raise FullTextUnavailableError(f"OpenAlex full-text lookup failed: {exc}") from exc

        try:
            work = response.json()
        except ValueError as exc:
            log_external(
                "openalex",
                "full_text_lookup",
                status="invalid_response",
                latency_ms=(monotonic() - started_at) * 1000,
                paper_id=paper_id,
                error_type=type(exc).__name__,
            )
            raise FullTextUnavailableError("OpenAlex full-text lookup returned an invalid response") from exc
        locations = [
            work.get("best_oa_location"),
            work.get("primary_location"),
            *(work.get("locations") or []),
        ]
        pdf_urls: list[str] = []
        landing_urls: list[str] = []
        for location in locations:
            if not isinstance(location, dict):
                continue
            if location.get("is_oa") is False:
                continue
            pdf_url = location.get("pdf_url")
            if self._is_remote_url(pdf_url) and pdf_url not in pdf_urls:
                pdf_urls.append(pdf_url)
            landing_url = location.get("landing_page_url")
            if self._is_remote_url(landing_url) and landing_url not in landing_urls:
                landing_urls.append(landing_url)
        locations = pdf_urls + landing_urls
        log_external(
            "openalex",
            "full_text_lookup",
            status="ok",
            latency_ms=(monotonic() - started_at) * 1000,
            paper_id=paper_id,
            location_count=len(locations),
        )
        return locations

    async def _download_document(self, url: str) -> tuple[bytes, str]:
        try:
            document = await fetch_public_document(
                self.client,
                url,
                max_bytes=self.settings.full_text_max_download_bytes,
                validator=self._download_url_validator,
            )
        except (httpx.HTTPError, ValueError) as exc:
            raise FullTextUnavailableError(f"Open-access document download failed: {exc}") from exc
        return document.content, document.media_type

    @staticmethod
    def _is_remote_url(value: Any) -> bool:
        return isinstance(value, str) and value.startswith(("https://", "http://"))

    @staticmethod
    def _is_pdf(content: bytes, media_type: str) -> bool:
        return is_pdf_document(content, media_type)

    @staticmethod
    def _is_markup(content: bytes, media_type: str) -> bool:
        return is_markup_document(content, media_type)

    @staticmethod
    def _extract_markup_text(content: bytes, source_url: str) -> tuple[str, list[str]]:
        parser = _ArticleHTMLParser()
        try:
            parser.feed(content.decode("utf-8", errors="replace"))
            parser.close()
        except Exception as exc:
            raise FullTextUnavailableError("The open-access article markup could not be read") from exc

        text = "\n".join(" ".join(line.split()) for line in "".join(parser.text_parts).splitlines() if line.strip())
        if len(text) < FullTextResolver._MIN_MARKUP_FULLTEXT_CHARS:
            text = ""
        links = [
            urljoin(source_url, href)
            for href in parser.links
            if urljoin(source_url, href).startswith(("https://", "http://"))
        ]
        return text, list(dict.fromkeys(links))

    @staticmethod
    def _extract_pdf_text(pdf_bytes: bytes) -> str:
        # Uses the same bounded subprocess as paper_ingestion, so an accepted
        # paper is held to the same extraction standard regardless of its path.
        try:
            text = extract_pdf_text_sandboxed(pdf_bytes)
        except (OSError, ValueError) as exc:
            raise FullTextUnavailableError("The open-access file is not a readable text PDF") from exc
        text = _strip_control_characters(text)
        normalized = "\n".join(" ".join(line.split()) for line in text.splitlines() if line.strip())
        if not normalized:
            raise FullTextUnavailableError("The open-access PDF has no extractable text")
        damage = glued_word_rate(normalized)
        if damage > MAX_GLUED_WORD_RATE:
            raise FullTextUnavailableError(f"PDF text extraction glued {damage:.1f}% of words together")
        return normalized

    @staticmethod
    def _derive_section_spans(text: str) -> tuple[dict[str, Any], ...]:
        """Keep explicit conventional headings; unrecognised text stays unknown."""
        heading = re.compile(
            r"^(?:\d+(?:\.\d+)*\.?\s+)?(?:abstract|introduction|related work|background|"
            r"methods?|materials and methods|experiments?|results?|discussion|conclusion|"
            r"limitations?|references|bibliography)$",
            re.IGNORECASE,
        )
        headings = [
            (match.start(), " ".join(match.group().split()))
            for match in re.finditer(r"(?m)^.*$", text)
            if heading.match(match.group().strip())
        ]
        return tuple(
            {
                "section_name": name,
                "char_start": start,
                "char_end": headings[index + 1][0] if index + 1 < len(headings) else len(text),
            }
            for index, (start, name) in enumerate(headings)
        )
