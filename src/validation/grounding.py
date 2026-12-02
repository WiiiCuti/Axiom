"""Axiom grounding module."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_ABSOLUTE_WORDING_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\bno (study|research|paper|work) has (ever )?(examined|studied|investigated|explored)\b", re.I),
    re.compile(r"\bnever (been )?(researched|studied|examined|investigated)\b", re.I),
    re.compile(r"\bno existing (literature|research|study)\b", re.I),
]


@dataclass
class ValidationResult:
    """ValidationResult component."""

    paper_id: str
    passed: bool
    issues: list[str] = field(default_factory=list)


def check_evidence_quote(evidence_quote: str, abstract: str) -> str | None:
    """Execute check evidence quote."""
    if not evidence_quote or evidence_quote.strip().lower() in ("", "n/a", "not stated in abstract"):
        return "evidence_quote không được để trống"

    quote_clean = " ".join(evidence_quote.lower().split())
    abstract_clean = " ".join(abstract.lower().split())

    if quote_clean not in abstract_clean:
        short = evidence_quote[:80]
        return f"evidence_quote không tìm thấy trong abstract: «{short}…»"

    return None


def check_absolute_wording(text: str) -> str | None:
    """Execute check absolute wording."""
    for pattern in _ABSOLUTE_WORDING_PATTERNS:
        match = pattern.search(text)
        if match:
            return f"Khẳng định tuyệt đối bị loại: «{match.group()}»"
    return None


def check_citation_integrity(paper_id: str, doi: str | None, url: str) -> str | None:
    """Execute check citation integrity."""
    if doi and not re.match(r"^10\.\d{4,}/\S+$", doi):
        return f"DOI sai định dạng: {doi}"

    if url and "openalex.org" in url:
        expected_suffix = paper_id.upper()
        if expected_suffix not in url.upper():
            return f"OpenAlex URL không khớp paper_id '{paper_id}': {url}"

    return None


def validate_summary(
    paper_id: str,
    abstract: str,
    evidence_quote: str,
    contribution: str,
    limitations: str,
    doi: str | None,
    url: str,
) -> ValidationResult:
    """Execute validate summary."""
    issues: list[str] = []

    err = check_evidence_quote(evidence_quote, abstract)
    if err:
        issues.append(err)

    for text_field in (contribution, limitations):
        err = check_absolute_wording(text_field)
        if err:
            issues.append(err)

    err = check_citation_integrity(paper_id, doi, url)
    if err:
        issues.append(err)

    return ValidationResult(
        paper_id=paper_id,
        passed=len(issues) == 0,
        issues=issues,
    )
