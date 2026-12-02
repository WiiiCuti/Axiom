"""Section names decide how an assertion is attributed, so they must be real.

``graph_build`` maps a section name to an assertion scope and uses it to skip the
bibliography. When extraction produced no usable section names, the whole paper sat
under one synthetic label and every claim — including ones lifted from Related Work
and from the reference list — was scoped as the authors' own study.
"""

from __future__ import annotations

from src.services.graph_build import GraphBuildService
from src.services.paper_ingestion import _detect_sections, _to_markdown

PAPER = {
    "paper_id": "W1",
    "title": "On the Convergence of FedAvg on Non-IID Data",
    "authors": ["Xiang Li"],
    "year": 2020,
    "doi": None,
    "url": "https://openalex.org/W1",
    "abstract": "Federated averaging under heterogeneous data.",
    "cited_by_count": 12,
    "is_open_access": True,
}

# Shaped like real extracted text: headings are ordinary lines, and the body
# legitimately contains "#" as the author's shorthand for a count.
BODY = """Xiang Li
School of Mathematical Sciences

ABSTRACT
Federated averaging converges under non-IID data with a decaying learning rate.

1. INTRODUCTION
Federated learning trains a shared model across many devices.

# Devices (N)
100

RELATED WORK
Earlier analyses assumed identical client distributions.

4. EXPERIMENTS
We evaluate FedAvg on MNIST and CIFAR-10.

REFERENCES
[1] McMahan et al. Communication-efficient learning.
"""


def _sections() -> list[dict]:
    return _detect_sections(_to_markdown(PAPER, BODY))


def _named(name: str) -> dict | None:
    return next((span for span in _sections() if span["section_name"] == name), None)


def test_plain_text_headings_are_recognised_as_sections():
    names = [span["section_name"] for span in _sections()]

    assert "abstract" in names
    assert "introduction" in names
    assert "related work" in names
    assert "references" in names


def test_a_hash_inside_the_body_is_not_a_heading():
    """ "# Devices (N)" is the author's notation for a count, not a section."""
    names = [str(span["section_name"]) for span in _sections()]

    assert not any("devices" in name for name in names)


def test_related_work_keeps_prior_work_out_of_the_authors_scope():
    span = _named("related work")

    assert span is not None
    assert GraphBuildService._section_scope(str(span["section_name"]), "author_study") == "related_work"


def test_the_reference_list_is_recognised_so_extraction_can_skip_it():
    span = _named("references")

    assert span is not None
    assert GraphBuildService._is_references_section(str(span["section_name"]))


def test_text_before_the_first_known_section_stays_uncertain():
    """Front matter must not inherit a confident scope it has not earned."""
    first = _sections()[0]

    assert first["section_name"] == "unknown"
    assert GraphBuildService._section_scope(str(first["section_name"]), "author_study") == "uncertain"


def test_sections_cover_the_document_without_overlapping():
    spans = _sections()

    for earlier, later in zip(spans, spans[1:], strict=False):
        assert earlier["char_end"] <= later["char_start"]


def test_extraction_that_glues_words_together_is_rejected():
    """Text can be present and still be unusable as evidence.

    Grounding matches a quote against the stored text character for character, so
    a region of run-together words can never be cited: its relations are dropped
    without a word. A corpus labelled full_text that quietly cites nothing is worse
    than an honest abstract, so the extraction is failed instead.
    """
    from src.services.paper_ingestion import MAX_GLUED_WORD_RATE, glued_word_rate

    clean = "Federated averaging converges under non-IID data with a decaying rate."
    glued = "FederatedAveragingConverges underNonIID dataWithDecaying SchoolofMathematicalSciences"

    assert glued_word_rate(clean) <= MAX_GLUED_WORD_RATE
    assert glued_word_rate(glued) > MAX_GLUED_WORD_RATE


def test_empty_extraction_counts_as_fully_damaged():
    from src.services.paper_ingestion import glued_word_rate

    assert glued_word_rate("") == 100.0
