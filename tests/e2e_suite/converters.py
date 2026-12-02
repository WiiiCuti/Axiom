"""So sánh các bộ chuyển PDF → text theo tiêu chí giữ được cấu trúc mục.

    python -m tests.e2e_suite.converters --pdf-dir <thư mục chứa pdf thật>

Vì sao cần đo thay vì chọn theo cảm tính: MarkItDown chuyển PDF ra 104 000 ký tự
văn bản sạch nhưng **không có một heading nào của bài báo**. Toàn bộ nội dung nằm
dưới một nhãn duy nhất, nên mọi khẳng định rút ra — kể cả từ phần Related Work và
References — đều bị gán scope ``author_study``, tức coi như phát hiện của chính
tác giả bài đó.

Điểm số ở đây không phải "ra được bao nhiêu chữ" mà là **khôi phục được bao nhiêu
mục học thuật thật**, vì đó mới là thứ tầng scope và tầng lọc references cần.
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Những mục mà tầng scope trong graph_build thực sự dùng tới.
WANTED_SECTIONS = (
    "abstract",
    "introduction",
    "related work",
    "background",
    "method",
    "experiment",
    "evaluation",
    "result",
    "discussion",
    "conclusion",
    "reference",
)

# Heading trong bài báo hiếm khi là Markdown; chúng là dòng ngắn, thường đánh số.
_HEADING_LINE = re.compile(
    r"^\s{0,4}(?:\d{1,2}(?:\.\d{1,2})*\.?\s+|[IVXLC]{1,5}\.\s+|#{1,4}\s+)?([A-Z][A-Za-z \-/&]{2,60})\s*$"
)


def _heading_candidates(text: str) -> list[str]:
    """Dòng trông như tiêu đề mục, bất kể bộ chuyển có đánh dấu Markdown hay không."""
    found: list[str] = []
    for line in text.splitlines():
        match = _HEADING_LINE.match(line)
        if not match:
            continue
        heading = match.group(1).strip()
        # Câu văn xuôi bị bắt nhầm sẽ dài và nhiều từ chức năng.
        if len(heading.split()) <= 6 and not heading.endswith((".", ",", ";")):
            found.append(heading)
    return found


# Chữ bị dính vào nhau ('ofMathematical') là hỏng nặng hơn mất heading: tầng
# grounding đòi trích dẫn khớp *chính xác* với văn bản đã lưu, nên một vùng chữ
# dính là một vùng không bao giờ trích dẫn được, và quan hệ ở đó bị loại âm thầm.
_GLUED_WORD = re.compile(r"\b[a-z]{2,}[A-Z][a-zA-Z]{2,}\b")
_OVERLONG_WORD = re.compile(r"\b[A-Za-z]{22,}\b")


def _damage_rate(text: str) -> float:
    words = len(text.split())
    if not words:
        return 100.0
    broken = len(_GLUED_WORD.findall(text)) + len(_OVERLONG_WORD.findall(text))
    return 100.0 * broken / words


_PROBE_PAPER = {
    "paper_id": "probe",
    "title": "Probe",
    "authors": ["A"],
    "year": 2020,
    "doi": None,
    "url": "https://example.test/probe",
    "abstract": "probe",
    "cited_by_count": 0,
    "is_open_access": True,
}


def _score(text: str) -> dict[str, Any]:
    """Score with the pipeline's own detector, not a lookalike.

    An earlier version of this tool counted heading-shaped lines with its own
    regex and reported every converter as roughly equal. Measured through
    ``_detect_sections`` — the function the product actually runs — PyMuPDF finds
    50 sections where pypdf finds 34, and catches prior-work attribution in twice
    as many papers. Measure what is consumed, not a proxy for it.
    """
    from src.services.graph_build import GraphBuildService
    from src.services.paper_ingestion import _detect_sections, _to_markdown

    document = _to_markdown(_PROBE_PAPER, text)
    named = [str(span["section_name"]) for span in _detect_sections(document) if span["section_name"] != "unknown"]
    return {
        "chars": len(text),
        "words": len(text.split()),
        "sections": len(named),
        "related_work": sum(
            1 for name in named if GraphBuildService._section_scope(name, "author_study") == "related_work"
        ),
        "references": sum(1 for name in named if GraphBuildService._is_references_section(name)),
        "damage": _damage_rate(text),
    }


def convert_markitdown(path: Path) -> str:
    from markitdown import MarkItDown

    return str(MarkItDown().convert(str(path)).text_content or "")


def convert_pypdf(path: Path) -> str:
    from pypdf import PdfReader

    return "\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)


def convert_pdfplumber(path: Path) -> str:
    import pdfplumber

    with pdfplumber.open(str(path)) as pdf:
        return "\n".join(page.extract_text() or "" for page in pdf.pages)


def convert_pymupdf_text(path: Path) -> str:
    import pymupdf

    with pymupdf.open(str(path)) as document:
        return "\n".join(page.get_text() for page in document)


def convert_pymupdf_headings(path: Path) -> str:
    """Suy ra heading từ cỡ chữ, rồi phát ra Markdown thật.

    Bài báo đánh dấu mục bằng kiểu chữ chứ không bằng ký tự, nên cỡ chữ là tín
    hiệu duy nhất còn lại sau khi PDF bị làm phẳng thành văn bản.
    """
    import pymupdf

    lines: list[tuple[float, str]] = []
    with pymupdf.open(str(path)) as document:
        for page in document:
            for block in page.get_text("dict")["blocks"]:
                for line in block.get("lines", []):
                    spans = line.get("spans", [])
                    if not spans:
                        continue
                    text = "".join(span["text"] for span in spans).strip()
                    if text:
                        lines.append((max(span["size"] for span in spans), text))

    if not lines:
        return ""
    sizes = sorted((size for size, _ in lines))
    body_size = sizes[len(sizes) // 2]
    rendered: list[str] = []
    for size, text in lines:
        is_heading = size > body_size * 1.08 and len(text.split()) <= 8
        rendered.append(f"## {text}" if is_heading else text)
    return "\n".join(rendered)


def convert_anydoc(path: Path) -> str:
    """Firecrawl's Rust converter, MIT licensed and fully local."""
    import anydoc

    return anydoc.to_markdown(str(path))


def convert_docling(path: Path) -> str:
    """IBM's layout-model converter — detects headings via a trained document model.

    Forced to CPU: this box's installed torch CUDA build doesn't match the GPU
    (``no kernel image is available for execution on the device``).
    """
    import os

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    from docling.document_converter import DocumentConverter

    return DocumentConverter().convert(str(path)).document.export_to_markdown()


def convert_pdftotext(path: Path) -> str:
    """Poppler's extractor, the engine behind most Linux PDF tooling."""
    import subprocess

    result = subprocess.run(
        ["pdftotext", str(path), "-"],
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    return result.stdout


def convert_pdftotext_layout(path: Path) -> str:
    """Poppler in layout mode, which keeps columns and headings on their own lines."""
    import subprocess

    result = subprocess.run(
        ["pdftotext", "-layout", str(path), "-"],
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    return result.stdout


CONVERTERS: dict[str, Callable[[Path], str]] = {
    "markitdown (Microsoft)": convert_markitdown,
    "anydoc (Firecrawl)": convert_anydoc,
    "docling (IBM)": convert_docling,
    "pypdf": convert_pypdf,
    "pdftotext": convert_pdftotext,
    "pdftotext -layout": convert_pdftotext_layout,
    "pdfplumber": convert_pdfplumber,
    "pymupdf (đang dùng)": convert_pymupdf_text,
    "pymupdf (cỡ chữ→heading)": convert_pymupdf_headings,
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pdf-dir", required=True, help="Thư mục chứa PDF thật đã tải về")
    parser.add_argument("--limit", type=int, default=4)
    args = parser.parse_args()

    pdfs = sorted(Path(args.pdf_dir).glob("*.pdf"))[: args.limit]
    if not pdfs:
        print(f"Không có PDF nào trong {args.pdf_dir}")
        return 1

    print(f"\n  SO SÁNH BỘ CHUYỂN PDF — {len(pdfs)} bài thật")
    print("  " + "─" * 100)
    print(f"  {'BỘ CHUYỂN':<28}{'TỪ':>9}{'CHỮ HỎNG':>10}{'MỤC':>6}{'RELATED':>9}{'REFS':>6}{'GIÂY':>7}")
    print("  " + "─" * 100)

    totals: dict[str, dict[str, Any]] = {}
    for name, convert in CONVERTERS.items():
        words = sections = related = references = 0
        seconds = 0.0
        damage: list[float] = []
        for pdf in pdfs:
            started = time.perf_counter()
            try:
                text = convert(pdf)
            except Exception as exc:  # noqa: BLE001 — bộ chuyển hỏng vẫn phải so được
                print(f"  {name:<28}  LỖI: {type(exc).__name__}: {exc}")
                text = ""
            seconds += time.perf_counter() - started
            result = _score(text)
            words += result["words"]
            sections += result["sections"]
            related += result["related_work"]
            references += result["references"]
            damage.append(result["damage"])
        mean_damage = sum(damage) / len(damage) if damage else 100.0
        totals[name] = {
            "sections": sections,
            "related_work": related,
            "references": references,
            "seconds": seconds,
            "damage": mean_damage,
        }
        print(f"  {name:<28}{words:>9}{mean_damage:>9.2f}%{sections:>6}{related:>9}{references:>6}{seconds:>7.1f}")

    print("  " + "─" * 100)
    print(
        "  RELATED = số đoạn được gán scope related_work (prior work không bị quy cho tác giả)\n"
        "  REFS    = số đoạn thư mục tham khảo được nhận ra để bỏ qua khi trích xuất"
    )
    print("  " + "─" * 100)
    # Chữ hỏng loại bỏ ứng viên trước: trích dẫn không khớp thì bằng chứng mất.
    # Trong số còn dùng được, cấu trúc mới là thứ quyết định quy gán đúng hay sai.
    usable = {name: row for name, row in totals.items() if row["damage"] <= 3.0} or totals
    best = max(usable.items(), key=lambda item: (item[1]["related_work"], item[1]["sections"]))
    print(
        f"\n  Tốt nhất: {best[0]} — chữ hỏng {best[1]['damage']:.2f}%, "
        f"{best[1]['sections']} mục, {best[1]['related_work']} đoạn related_work, "
        f"{best[1]['seconds']:.1f}s\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
