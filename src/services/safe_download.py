"""Small, shared safety boundary for existing open-access downloads.

The research pipeline obtains URLs from scholarly metadata, but those URLs are
still untrusted network input. This module does not discover URLs or ingest
papers; it only constrains how existing download paths fetch them.
"""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import socket
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from time import monotonic
from urllib.parse import urljoin, urlsplit

import httpx

from src.services.observability import identifier_fingerprint, log_external

# httpx logs "HTTP Request: GET <full url>" at INFO once the root logger is at INFO (src/main.py sets it
# at import). That line reveals the raw URL (and any api_key query parameter) that this module's own
# observability deliberately reduces to url_sha256, so the library logger is kept at WARNING.
logging.getLogger("httpx").setLevel(logging.WARNING)

MAX_REDIRECTS = 3


class UnsafeDownloadURLError(ValueError):
    """Raised when a URL or redirect target is not a public HTTP(S) address."""


class DownloadLimitExceededError(ValueError):
    """Raised before a streamed response exceeds its caller's byte limit."""


@dataclass(frozen=True)
class DownloadedDocument:
    content: bytes
    media_type: str
    final_url: str


URLValidator = Callable[[str], Awaitable[None]]


def _is_public_ip(value: str) -> bool:
    address = ipaddress.ip_address(value)
    return address.is_global


async def validate_public_http_url(url: str) -> None:
    """Reject private, local, malformed, and DNS-private download targets."""
    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
        raise UnsafeDownloadURLError("download URL must be a credential-free HTTP(S) URL")
    hostname = parsed.hostname.rstrip(".").casefold()
    if hostname in {"localhost", "localhost.localdomain"} or hostname.endswith(".local"):
        raise UnsafeDownloadURLError("download URL resolves to a local hostname")
    try:
        is_public_ip = _is_public_ip(hostname)
    except ValueError:
        # Not a literal IP address: resolve it below and validate every result.
        pass
    else:
        if not is_public_ip:
            raise UnsafeDownloadURLError("download URL targets a non-public IP address")
        return

    try:
        records = await asyncio.get_running_loop().getaddrinfo(
            hostname,
            parsed.port or (443 if parsed.scheme == "https" else 80),
            type=socket.SOCK_STREAM,
        )
    except OSError as exc:
        raise UnsafeDownloadURLError("download hostname could not be resolved") from exc
    addresses = {record[4][0] for record in records}
    if not addresses or any(not _is_public_ip(address) for address in addresses):
        raise UnsafeDownloadURLError("download hostname has a non-public address")


async def fetch_public_document(
    client: httpx.AsyncClient,
    url: str,
    *,
    max_bytes: int,
    validator: URLValidator = validate_public_http_url,
    first_chunk_only: bool = False,
) -> DownloadedDocument:
    """Follow a bounded, validated redirect chain and stream a bounded body."""
    started_at = monotonic()
    url_fingerprint = identifier_fingerprint(url)

    def emit(status: str, **fields: object) -> None:
        log_external(
            "safe_download",
            "fetch",
            status=status,
            latency_ms=(monotonic() - started_at) * 1000,
            url_sha256=url_fingerprint,
            **fields,
        )

    current_url = url
    for redirect_count in range(MAX_REDIRECTS + 1):
        try:
            await validator(current_url)
        except ValueError as exc:
            emit("blocked", error_type=type(exc).__name__, redirect_count=redirect_count)
            raise
        try:
            async with client.stream("GET", current_url, follow_redirects=False) as response:
                if response.status_code in {301, 302, 303, 307, 308}:
                    location = response.headers.get("location")
                    if not location:
                        emit("invalid_response", error_type="MissingRedirectLocation", redirect_count=redirect_count)
                        raise UnsafeDownloadURLError("download redirect has no location")
                    current_url = urljoin(current_url, location)
                    continue
                response.raise_for_status()
                content = bytearray()
                async for chunk in response.aiter_bytes():
                    if not chunk:
                        continue
                    if len(content) + len(chunk) > max_bytes:
                        emit(
                            "limit_exceeded",
                            bytes_received=len(content),
                            max_bytes=max_bytes,
                            redirect_count=redirect_count,
                        )
                        raise DownloadLimitExceededError("download exceeds the configured byte limit")
                    content.extend(chunk)
                    if first_chunk_only:
                        document = DownloadedDocument(
                            bytes(content), response.headers.get("content-type", "").lower(), current_url
                        )
                        emit(
                            "ok",
                            bytes_received=len(document.content),
                            media_type=document.media_type,
                            redirect_count=redirect_count,
                            first_chunk_only=True,
                        )
                        return document
                if not content:
                    emit("invalid_response", error_type="EmptyResponse", redirect_count=redirect_count)
                    raise ValueError("download response is empty")
                document = DownloadedDocument(
                    bytes(content), response.headers.get("content-type", "").lower(), current_url
                )
                emit(
                    "ok",
                    bytes_received=len(document.content),
                    media_type=document.media_type,
                    redirect_count=redirect_count,
                    first_chunk_only=False,
                )
                return document
        except httpx.HTTPError as exc:
            emit("error", error_type=type(exc).__name__, redirect_count=redirect_count)
            raise
    emit("redirect_limit", max_redirects=MAX_REDIRECTS)
    raise UnsafeDownloadURLError(f"download exceeded {MAX_REDIRECTS} redirects")


def is_pdf_document(content: bytes, media_type: str) -> bool:
    """Require both an allowed binary MIME type and the PDF file signature."""
    allowed_mime = "application/pdf" in media_type or "application/octet-stream" in media_type
    return allowed_mime and content.lstrip().startswith(b"%PDF-")


def is_markup_document(content: bytes, media_type: str) -> bool:
    """Check markup MIME plus a conservative HTML/XML signature."""
    allowed_mime = any(marker in media_type for marker in ("text/html", "application/xhtml", "xml"))
    prefix = content.lstrip()[:200].lower()
    magic = prefix.startswith((b"<!doctype html", b"<html", b"<?xml", b"<article"))
    return allowed_mime and magic
