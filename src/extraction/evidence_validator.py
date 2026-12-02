"""Deterministic guard: an extracted edge needs an exact source quote."""

from __future__ import annotations

import re

_ELLIPSIS = re.compile(r"\s*(?:\.{3}|…)\s*")
_MAX_RESOLVED_QUOTE_CHARS = 700


def validate_exact_evidence(chunk_text: str, quote: str, char_start: int, char_end: int) -> bool:
    if not quote or char_start < 0 or char_end <= char_start or char_end > len(chunk_text):
        return False
    return chunk_text[char_start:char_end] == quote


def _whitespace_equivalent_matches(text: str, fragment: str) -> list[re.Match[str]]:
    """Find spans that differ from a fragment only in consecutive whitespace."""

    tokens = [token for token in re.split(r"\s+", fragment.strip()) if token]
    if not tokens:
        return []
    pattern = re.compile(r"\s+".join(re.escape(token) for token in tokens))
    return list(pattern.finditer(text))


def resolve_exact_evidence_quote(chunk_text: str, candidate_quote: str) -> str | None:
    """Return a unique, verbatim source span for an LLM candidate quote.

    Direct matches are retained. Whitespace-only normalisation is repaired, and
    a model-created ellipsis is expanded only when its surrounding anchors pick
    out exactly one short source span. This never invents a quote: ambiguity or
    any non-source wording returns ``None``.
    """

    if not candidate_quote:
        return None
    if candidate_quote in chunk_text:
        return candidate_quote

    direct_whitespace_matches = _whitespace_equivalent_matches(chunk_text, candidate_quote)
    if len(direct_whitespace_matches) == 1:
        return direct_whitespace_matches[0].group(0)

    anchors = [anchor for anchor in _ELLIPSIS.split(candidate_quote) if anchor.strip()]
    if len(anchors) < 2 or any(len("".join(anchor.split())) < 8 for anchor in anchors):
        return None
    anchor_matches = [_whitespace_equivalent_matches(chunk_text, anchor) for anchor in anchors]
    if any(not matches for matches in anchor_matches):
        return None

    spans = [(match.start(), match.end()) for match in anchor_matches[0]]
    for matches in anchor_matches[1:]:
        spans = [
            (start, match.end())
            for start, end in spans
            for match in matches
            if match.start() >= end and match.end() - start <= _MAX_RESOLVED_QUOTE_CHARS
        ]
        if not spans:
            return None
    if len(spans) != 1:
        return None
    start, end = spans[0]
    return chunk_text[start:end]
