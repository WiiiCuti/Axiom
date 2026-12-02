"""Correlation context, secret redaction, and structured external-call logging.

Design goals (live-run triage without wasting LLM tokens):

- Every log line can be tied back to a request/job through contextvars, so a
  single failed live run shows *where* (node/call site), *why* (error category)
  and *under which provider/model/service* it failed.
- No prompt/response content is ever logged. Behind the explicit
  ``log_llm_payloads`` debug flag only lengths and SHA-256 hashes are emitted.
- Error messages are redacted before they reach logs or the database — provider
  HTTP errors frequently embed URLs that contain API keys.
"""

from __future__ import annotations

import hashlib
import logging
import re
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar, Token
from typing import Any

from src.config import get_settings

_request_id: ContextVar[str | None] = ContextVar("request_id", default=None)
_job_id: ContextVar[str | None] = ContextVar("job_id", default=None)
_project_id: ContextVar[str | None] = ContextVar("project_id", default=None)
_conversation_id: ContextVar[str | None] = ContextVar("conversation_id", default=None)
_report_version_id: ContextVar[str | None] = ContextVar("report_version_id", default=None)

_FIELDS: dict[str, ContextVar[str | None]] = {
    "request_id": _request_id,
    "job_id": _job_id,
    "project_id": _project_id,
    "conversation_id": _conversation_id,
    "report_version_id": _report_version_id,
}


def current_context() -> dict[str, str]:
    """Return the currently bound correlation IDs (omitting unset ones)."""

    return {name: var.get() for name, var in _FIELDS.items() if var.get()}


@contextmanager
def bind_log_context(**ids: str | None) -> Iterator[None]:
    """Bind correlation IDs for the duration of a block (async-safe).

    Contextvars are copied into tasks spawned inside the block, so background
    work started during a request or job inherits its IDs automatically.
    """

    tokens: list[tuple[ContextVar[str | None], Token]] = []
    try:
        for name, value in ids.items():
            var = _FIELDS.get(name)
            if var is not None and value:
                tokens.append((var, var.set(str(value))))
        yield
    finally:
        for var, token in reversed(tokens):
            var.reset(token)


def set_request_id(request_id: str | None) -> Token | None:
    """Bind the HTTP request ID (used by the request middleware)."""

    return _request_id.set(request_id) if request_id else None


def reset_request_id(token: Token | None) -> None:
    if token is not None:
        _request_id.reset(token)


def _context_segment() -> str:
    parts = [f"{name}={value}" for name, value in current_context().items()]
    return " ".join(parts) + " " if parts else ""


class ContextAwareFormatter(logging.Formatter):
    """Prepend bound correlation IDs to every formatted log line.

    The ``%(context_fields)s`` placeholder is always populated here, so no
    handler can raise on a missing attribute.
    """

    def format(self, record: logging.LogRecord) -> str:
        record.context_fields = _context_segment()
        return super().format(record)


_REDACTION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # Google API keys (AIza…, 35 chars)
    (re.compile(r"AIza[0-9A-Za-z_\-]{10,}"), "AIza***REDACTED***"),
    # OpenAI-style keys (sk-…)
    (re.compile(r"\bsk-[0-9A-Za-z_\-]{16,}\b"), "sk-***REDACTED***"),
    # Bearer / Authorization headers
    (re.compile(r"(?i)bearer\s+[0-9A-Za-z._\-]{8,}"), "Bearer ***REDACTED***"),
    (re.compile(r"(?i)authorization['\"]?\s*[:=]\s*['\"]?[0-9A-Za-z._\-]{8,}"), "authorization=***REDACTED***"),
    # Query-string / JSON key parameters: api_key=…, key=…, token=…, secret=…
    (
        re.compile(
            r"(?i)\b(api[_\-]?key|access[_\-]?token|refresh[_\-]?token|key|token|secret|password)['\"]?\s*[:=]\s*['\"]?([0-9A-Za-z._\-]{8,})"
        ),
        r"\1=***REDACTED***",
    ),
)


def redact_secrets(text: str | None) -> str | None:
    """Mask credential-shaped substrings before logging or persisting them."""

    if not text:
        return text
    for pattern, replacement in _REDACTION_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


def payload_fingerprint(text: str | None) -> dict[str, Any]:
    """Length + SHA-256 of an LLM payload — never the content itself."""

    if text is None:
        return {"chars": None, "sha256": None}
    return {"chars": len(text), "sha256": hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:16]}


def payload_debug_enabled() -> bool:
    """Full payload logging never exists; even lengths/hashes stay behind a flag."""

    return bool(getattr(get_settings(), "log_llm_payloads", False))


_external_logger = logging.getLogger("axiom.external")
_trace_logger = logging.getLogger("axiom.trace")


def identifier_fingerprint(value: str) -> str:
    """Stable short identifier for a query or URL without logging its content."""

    return hashlib.sha256(value.encode("utf-8", errors="replace")).hexdigest()[:16]


def log_trace(
    operation: str,
    event: str,
    *,
    status: str = "ok",
    latency_ms: float | None = None,
    level: int = logging.INFO,
    **fields: Any,
) -> None:
    """Emit a correlation-aware lifecycle event without research payloads.

    Callers must pass fingerprints rather than raw user queries, URLs, paper
    abstracts, or provider responses. Correlation IDs are supplied by the
    formatter through contextvars.
    """

    suffix = "".join(
        f" {key}={redact_secrets(str(value)) if isinstance(value, str) else value}" for key, value in fields.items()
    )
    _trace_logger.log(
        level,
        "trace_event operation=%s event=%s status=%s latency_ms=%s%s",
        operation,
        event,
        status,
        round(latency_ms, 1) if latency_ms is not None else None,
        suffix,
    )


def log_external(
    service: str,
    operation: str,
    *,
    status: str = "ok",
    latency_ms: float | None = None,
    level: int = logging.INFO,
    **fields: Any,
) -> None:
    """One consistent, greppable line per external-service call.

    ``service`` is one of openalex/semantic_scholar/arxiv/qdrant/redis/postgres;
    ``operation`` names the call (search, index_candidates, delete_job_vectors…).
    Values are rendered with ``%s`` and passed through :func:`redact_secrets`
    so a provider error quoting a keyed URL cannot leak the key.
    """

    suffix = "".join(
        f" {key}={redact_secrets(str(value)) if isinstance(value, str) else value}" for key, value in fields.items()
    )
    _external_logger.log(
        level,
        "external_call service=%s operation=%s status=%s latency_ms=%s%s",
        service,
        operation,
        status,
        round(latency_ms, 1) if latency_ms is not None else None,
        suffix,
    )
