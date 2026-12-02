"""Axiom paper ingestion module."""

from __future__ import annotations

import asyncio
import os
import re
import subprocess
import sys
from pathlib import Path
from time import monotonic
from typing import Any

import httpx

from src.agents.state import Paper
from src.services.observability import log_external, log_trace
from src.services.safe_download import fetch_public_document, is_pdf_document, validate_public_http_url

MAX_PDF_BYTES = 25 * 1024 * 1024
PDF_PARSE_TIMEOUT_SECONDS = 30
PDF_PARSE_MAX_MEMORY_BYTES = 1024 * 1024 * 1024
# Above this share of run-together words, an extraction is treated as failed even
# though it produced text. Grounding requires a quote to match the stored text
# exactly, so a glued region can never be cited and its relations are discarded in
# silence — a corpus labelled full_text that quietly cites nothing is worse than an
# honest abstract. Measured on real papers: PyMuPDF 0.36%, MarkItDown 6.74%.
MAX_GLUED_WORD_RATE = 3.0
CHUNK_SIZE = 1800
CHUNK_OVERLAP = 250

_SECTION_MAP: list[tuple[tuple[str, ...], str]] = [
    (("future work", "future direction", "open problem", "open issue"), "future work"),
    (("limitation", "constraint", "weakness", "shortcoming"), "limitations"),
    (("method", "approach", "methodology", "framework", "proposed"), "methods"),
    (("result", "experiment", "evaluation", "performance", "finding"), "results"),
    (("conclusion", "summary", "closing"), "conclusion"),
    (("abstract",), "abstract"),
    (("introduction",), "introduction"),
    (("related work", "prior work", "background", "literature"), "related work"),
    (("discussion",), "discussion"),
    (("dataset", "data collection", "corpus"), "dataset"),
]


_GLUED_WORD = re.compile(r"\b[a-z]{2,}[A-Z][a-zA-Z]{2,}\b")
_OVERLONG_WORD = re.compile(r"\b[A-Za-z]{22,}\b")


def glued_word_rate(text: str) -> float:
    """Percentage of words that lost their spacing during extraction."""
    words = len(text.split())
    if not words:
        return 100.0
    broken = len(_GLUED_WORD.findall(text)) + len(_OVERLONG_WORD.findall(text))
    return 100.0 * broken / words


# PDFs carry NUL and other control bytes that PostgreSQL text columns reject
# outright. Persisting the corpus failed on the first paper that contained one,
# and because the bridge logs that failure as a warning the review simply finished
# with no corpus at all.
_CONTROL_CHARACTERS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _strip_control_characters(text: str) -> str:
    """Drop bytes no text column accepts, keeping tab and newline."""
    return _CONTROL_CHARACTERS.sub("", text)


def _chunks(text: str) -> list[str]:
    normalized = re.sub(r"\s+", " ", text).strip()
    if not normalized:
        return []
    step = max(1, CHUNK_SIZE - CHUNK_OVERLAP)
    return [
        normalized[i : i + CHUNK_SIZE]
        for i in range(0, len(normalized), step)
        if normalized[i : i + CHUNK_SIZE].strip()
    ]


def _normalize_section(heading: str) -> str:
    lowered = _HEADING_NUMBERING.sub("", heading.strip()).casefold().strip()
    for keywords, canonical in _SECTION_MAP:
        if any(keyword in lowered for keyword in keywords):
            return canonical
    return lowered or "unknown"


# A paper marks its sections with type, not with characters, so the extracted text
# carries them as ordinary lines. Matching only Markdown headings found nothing and
# left the whole body under one synthetic label — which made every assertion,
# including ones lifted from Related Work and References, look like the authors'
# own study to the scope layer.
_SECTION_HEADINGS = (
    "abstract",
    "introduction",
    "background",
    "related work",
    "prior work",
    "previous work",
    "literature review",
    "motivation",
    "preliminaries",
    "notation",
    "problem statement",
    "method",
    "methods",
    "methodology",
    "approach",
    "proposed method",
    "model",
    "architecture",
    "implementation",
    "experiment",
    "experiments",
    "experimental setup",
    "experimental results",
    "setup",
    "dataset",
    "datasets",
    "data",
    "evaluation",
    "results",
    "analysis",
    "ablation",
    "ablation study",
    "discussion",
    "discussions",
    "limitation",
    "limitations",
    "threats to validity",
    "future work",
    "conclusion",
    "conclusions",
    "acknowledgment",
    "acknowledgments",
    "acknowledgement",
    "acknowledgements",
    "reference",
    "references",
    "bibliography",
    "appendix",
)
_PLAIN_HEADING = re.compile(
    r"^[ \t]{0,6}"
    r"(?:\d{1,2}(?:\.\d{1,2})*\.?[ \t]+|[IVXLC]{1,6}\.[ \t]+|[A-Z]\.[ \t]+)?"
    r"(?P<name>[A-Za-z][A-Za-z \t\-/&]{2,60}?)"
    r"[ \t]*:?[ \t]*$",
    re.MULTILINE,
)


# "5 RELATED WORK", "IV. Experiments", "A. Setup" — the number belongs to the
# document's outline, not to the section's name.
_HEADING_NUMBERING = re.compile(r"^(?:\d{1,2}(?:\.\d{1,2})*\.?|[IVXLC]{1,6}\.|[A-Z]\.)[ \t]+", re.IGNORECASE)


def _is_known_section(heading: str) -> bool:
    """Whether a line names a section the scope layer knows how to treat."""
    stripped = _HEADING_NUMBERING.sub("", heading.strip())
    lowered = " ".join(stripped.casefold().split())
    squashed = lowered.replace(" ", "")
    return any(lowered == known or squashed == known.replace(" ", "") for known in _SECTION_HEADINGS)


def _plain_heading_matches(text: str):
    """Yield (start, end, name) for lines naming a known academic section.

    Restricted to a known vocabulary on purpose: a loose "short line looks like a
    heading" rule turns figure captions and author names into sections, and a wrong
    section name is worse than none because it feeds the scope decision.
    """
    for match in _PLAIN_HEADING.finditer(text):
        # Spacing survives extraction unevenly, so compare with spaces removed too.
        raw = match.group("name").strip()
        if _is_known_section(raw):
            yield match.start(), match.end(), raw


def _detect_sections(markdown: str) -> list[dict[str, int | str]]:
    """Return heading spans for durable full-text chunk metadata."""
    spans: list[dict[str, int | str]] = []
    current_name, current_start = "unknown", 0
    # Extracted paper text is plain, so a leading "#" there is the author's own
    # notation — "# Devices (N)" means a count, not a heading. Hold Markdown
    # headings to the same known-section vocabulary as plain lines.
    markdown_headings = [
        (match.start(), match.end(), match.group(1))
        for match in re.finditer(r"^#{1,3}\s+(.+)$", markdown, re.MULTILINE)
        if _is_known_section(match.group(1))
    ]
    markers = sorted(markdown_headings + list(_plain_heading_matches(markdown)))
    for start, end, heading in markers:
        if start > current_start:
            spans.append(
                {
                    "section_name": _normalize_section(current_name),
                    "char_start": current_start,
                    "char_end": start,
                }
            )
        current_name = heading.strip()
        current_start = end
        if current_start < len(markdown) and markdown[current_start] == "\n":
            current_start += 1
    if current_start < len(markdown):
        spans.append(
            {
                "section_name": _normalize_section(current_name),
                "char_start": current_start,
                "char_end": len(markdown),
            }
        )
    return spans


def _to_markdown(paper: Paper, body: str) -> str:
    """Add stable paper metadata around the extracted body text."""
    authors = ", ".join(paper.get("authors", []))
    return (
        f"# {paper['title']}\n\n"
        f"- **Paper ID:** `{paper['paper_id']}`\n"
        f"- **Authors:** {authors}\n"
        f"- **Year:** {paper.get('year') or 'Unknown'}\n"
        f"- **Source:** {paper.get('source', 'academic API')}\n"
        f"- **URL:** {paper['url']}\n\n"
        "## Extracted paper text\n\n"
        f"{body}\n"
    )


def _safe_name(paper_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", paper_id)[:120]


def extract_pdf_text_sandboxed(pdf_bytes: bytes) -> str:
    """Extract PDF text in a bounded child process, never in the API process."""
    started_at = monotonic()
    if not pdf_bytes.lstrip().startswith(b"%PDF-"):
        log_external("pdf_parser", "extract", status="rejected", input_bytes=len(pdf_bytes), error_type="NotPdf")
        raise ValueError("input is not a PDF")
    worker_environment = dict(os.environ)
    worker_environment.update(
        {
            "AXIOM_PDF_PARSE_CPU_SECONDS": str(PDF_PARSE_TIMEOUT_SECONDS),
            "AXIOM_PDF_PARSE_MAX_MEMORY_BYTES": str(PDF_PARSE_MAX_MEMORY_BYTES),
        }
    )
    try:
        completed = subprocess.run(
            [sys.executable, "-m", "src.services.pdf_extract_worker"],
            input=pdf_bytes,
            capture_output=True,
            timeout=PDF_PARSE_TIMEOUT_SECONDS,
            env=worker_environment,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        log_external(
            "pdf_parser",
            "extract",
            status="timeout",
            latency_ms=(monotonic() - started_at) * 1000,
            input_bytes=len(pdf_bytes),
        )
        raise ValueError("PDF parsing exceeded the time limit") from exc
    if completed.returncode:
        log_external(
            "pdf_parser",
            "extract",
            status="rejected",
            latency_ms=(monotonic() - started_at) * 1000,
            input_bytes=len(pdf_bytes),
            exit_code=completed.returncode,
        )
        raise ValueError("PDF parser rejected the document")
    text = completed.stdout.decode("utf-8", errors="replace")
    log_external(
        "pdf_parser",
        "extract",
        status="ok",
        latency_ms=(monotonic() - started_at) * 1000,
        input_bytes=len(pdf_bytes),
        extracted_chars=len(text),
    )
    return text


def _convert_pdf_to_markdown(path: Path, paper: Paper) -> str:
    """Extract a PDF in a bounded subprocess before RAG chunking.

    Measured against MarkItDown, pypdf and pdfplumber on real downloaded papers,
    PyMuPDF glued 0.36% of words together versus MarkItDown's 6.74%, recovered 22%
    more text and ran ~24x faster. Gluing matters more than it looks: grounding
    requires a quote to match the stored text exactly, so a region of run-together
    words can never be cited and its relations are discarded in silence.

    Re-run the comparison with ``python -m tests.e2e_suite.converters``.
    """
    body = extract_pdf_text_sandboxed(path.read_bytes())
    body = _strip_control_characters(body).strip()
    if not body:
        raise ValueError("PyMuPDF returned no text")
    return _to_markdown(paper, body)


async def ingest_papers(
    papers: list[Paper],
    job_id: str,
    root: str | Path = "/tmp/axiom-papers",
    *,
    download_url_validator=validate_public_http_url,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Download OA PDFs where possible; always return abstract fallback chunks."""
    started_at = monotonic()
    log_trace("paper_ingestion", "started", job_id=job_id, paper_count=len(papers))
    directory = Path(root) / job_id
    directory.mkdir(parents=True, exist_ok=True)
    warnings: list[str] = []

    async with httpx.AsyncClient(
        timeout=30, follow_redirects=False, trust_env=False, headers={"User-Agent": "AxiomAgent/0.1"}
    ) as client:

        async def one(paper: Paper) -> dict[str, Any]:
            abstract_only = paper.get("evidence_basis") == "abstract_only"
            if abstract_only:
                # Metadata-first policy: no verified legal full text, so the
                # abstract is the paper's only content and nothing is fetched.
                fallback = _to_markdown(
                    paper,
                    f"## Abstract (evidence basis: abstract_only; no full text)\n\n{paper['abstract']}",
                )
            else:
                fallback = _to_markdown(paper, f"## Abstract\n\n{paper['abstract']}")
            pdf_url = paper.get("pdf_url")
            if abstract_only or not pdf_url:
                markdown_path = directory / f"{_safe_name(paper['paper_id'])}.md"
                markdown_path.write_text(fallback, encoding="utf-8")
                warnings.append(
                    f"PDF_SKIPPED_ABSTRACT_ONLY:{paper['paper_id']}"
                    if abstract_only
                    else f"PDF_UNAVAILABLE:{paper['paper_id']}"
                )
                log_trace(
                    "paper_ingestion_paper",
                    "completed",
                    status="fallback",
                    job_id=job_id,
                    paper_id=paper["paper_id"],
                    error_type="AbstractOnly" if abstract_only else "MissingPdfUrl",
                )
                return {
                    "paper": paper,
                    "chunks": _chunks(fallback),
                    "downloaded": False,
                    "markdown_path": str(markdown_path),
                }
            path = directory / f"{_safe_name(paper['paper_id'])}.pdf"
            try:
                if not path.exists():
                    document = await fetch_public_document(
                        client,
                        str(pdf_url),
                        max_bytes=MAX_PDF_BYTES,
                        validator=download_url_validator,
                    )
                    if not is_pdf_document(document.content, document.media_type):
                        raise ValueError("response is not a supported PDF")
                    path.write_bytes(document.content)
                else:
                    with path.open("rb") as cached:
                        if not cached.read(1024).lstrip().startswith(b"%PDF-"):
                            raise ValueError("cached file is not a supported PDF")
                markdown = await asyncio.to_thread(_convert_pdf_to_markdown, path, paper)
                markdown_path = path.with_suffix(".md")
                markdown_path.write_text(markdown, encoding="utf-8")
                chunks = _chunks(markdown)
                if not chunks:
                    raise ValueError("PDF text extraction returned no text")
                damage = glued_word_rate(markdown)
                if damage > MAX_GLUED_WORD_RATE:
                    raise ValueError(f"PDF text extraction glued {damage:.1f}% of words together")
                return {
                    "paper": paper,
                    "chunks": chunks,
                    "downloaded": True,
                    "pdf_path": str(path),
                    "markdown_path": str(markdown_path),
                }
            except Exception as exc:
                warnings.append(f"PDF_FALLBACK:{paper['paper_id']}:{exc}")
                log_trace(
                    "paper_ingestion_paper",
                    "completed",
                    status="fallback",
                    job_id=job_id,
                    paper_id=paper["paper_id"],
                    error_type=type(exc).__name__,
                )
                markdown_path = path.with_suffix(".md")
                markdown_path.write_text(fallback, encoding="utf-8")
                return {
                    "paper": paper,
                    "chunks": _chunks(fallback),
                    "downloaded": False,
                    "markdown_path": str(markdown_path),
                }

        documents = await asyncio.gather(*(one(paper) for paper in papers))
    result = list(documents)
    downloaded_count = sum(1 for document in result if document["downloaded"])
    log_trace(
        "paper_ingestion",
        "completed",
        latency_ms=(monotonic() - started_at) * 1000,
        job_id=job_id,
        paper_count=len(papers),
        downloaded_count=downloaded_count,
        fallback_count=len(result) - downloaded_count,
        warning_count=len(warnings),
    )
    return result, warnings
