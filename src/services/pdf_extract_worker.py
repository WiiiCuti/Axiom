"""Bounded subprocess worker for extracting text from an untrusted PDF.

This module deliberately has a tiny interface: PDF bytes on stdin, UTF-8 text
on stdout, diagnostics on stderr.  It is started by ``paper_ingestion`` with
CPU, memory, and wall-clock limits, so a malformed document cannot run inside
the API/agent process.
"""

from __future__ import annotations

import os
import sys

MAX_PDF_INPUT_BYTES = 25 * 1024 * 1024
MAX_EXTRACTED_TEXT_CHARS = 20 * 1024 * 1024


def _apply_resource_limits() -> None:
    """Limit this worker before it reads or parses untrusted input."""
    try:
        import resource

        cpu_seconds = int(os.environ["AXIOM_PDF_PARSE_CPU_SECONDS"])
        memory_bytes = int(os.environ["AXIOM_PDF_PARSE_MAX_MEMORY_BYTES"])
        if cpu_seconds <= 0 or memory_bytes <= 0:
            raise ValueError("resource limits must be positive")
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 1))
        resource.setrlimit(resource.RLIMIT_AS, (memory_bytes, memory_bytes))
    except (ImportError, KeyError, OSError, ValueError):
        # Windows has no resource module; the parent wall-clock limit remains.
        pass


def main() -> int:
    _apply_resource_limits()
    pdf_bytes = sys.stdin.buffer.read(MAX_PDF_INPUT_BYTES + 1)
    if not pdf_bytes or len(pdf_bytes) > MAX_PDF_INPUT_BYTES:
        print("PDF input is empty or exceeds the worker limit", file=sys.stderr)
        return 2
    try:
        import pymupdf

        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as document:
            text = "\n".join(page.get_text() for page in document)
    except Exception as exc:
        print(f"PDF parsing failed: {type(exc).__name__}", file=sys.stderr)
        return 3
    if not text or len(text) > MAX_EXTRACTED_TEXT_CHARS:
        print("PDF yielded no text or exceeded the worker output limit", file=sys.stderr)
        return 4
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
