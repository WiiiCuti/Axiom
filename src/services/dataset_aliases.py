"""Axiom dataset aliases module."""

from __future__ import annotations

import logging
import re
from typing import Any

import httpx

from src.services.term_variants import spaced_form

logger = logging.getLogger(__name__)

OPENML_DATA_URL = "https://www.openml.org/api/v1/json/data/{id}"
MAX_DOMAIN_TERMS = 4

# Words that signal a provenance statement. Candidates are taken from a window
# of text around each trigger. "Strong" triggers name where the data is held or
# came from; "weak" triggers only suggest an origin (a project, "from the ...").
# Only strong (source-like) triggers, or link text, can make an alias; weak
# triggers add ranking evidence only.
_STRONG_TRIGGER = (
    r"sources?|databases?|repositor(?:y|ies)|archives?|(?:originally\s+)?hosted(?:\s+(?:by|at|in))?"
    r"|(?:collected|obtained|downloaded|retrieved)\s+(?:by|from)|originat(?:es|ed|e|ing)\s+from"
)
_WEAK_TRIGGER = r"projects?|from the|originat(?:es|ed|ing)"
_TRIGGERS = re.compile(rf"\b(?:(?P<strong>{_STRONG_TRIGGER})|(?P<weak>{_WEAK_TRIGGER}))\b", re.IGNORECASE)
_WINDOW_BEFORE = 40
_WINDOW_AFTER = 80
_URL = re.compile(r"\(?https?://[^\s)\]]+\)?|www\.[^\s)\]]+")
# Markdown link text ``[TEXT](url)`` and HTML anchors ``<a href=...>TEXT</a>``.
_LINK_TEXT = re.compile(
    r"\[(?P<md>[^\[\]\n]+)\]\(\s*(?:https?://|www\.)|<a\s[^>]*>(?P<html>[^<\n]+)</a>", re.IGNORECASE
)
_ACRONYM = re.compile(r"\b[A-Z][A-Z0-9]{2,}(?:-[A-Z0-9]+)*\b")
_PROPER = re.compile(r"\b[A-Z][a-z]{2,}(?:[A-Z][a-z]+)*\b")
_CAP_WORD = re.compile(r"[A-Z][\w'-]*")
_YEAR = re.compile(r"(?:19|20)\d\d")
# Calendar vocabulary (standard English month / weekday names and ordinals).
_MONTHS = {
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
    "jan",
    "feb",
    "mar",
    "apr",
    "jun",
    "jul",
    "aug",
    "sep",
    "sept",
    "oct",
    "nov",
    "dec",
}
_WEEKDAYS = {
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
    "mon",
    "tue",
    "tues",
    "wed",
    "thu",
    "thur",
    "thurs",
    "fri",
    "sat",
    "sun",
}
_ORDINAL_WORDS = {
    "first",
    "second",
    "third",
    "fourth",
    "fifth",
    "sixth",
    "seventh",
    "eighth",
    "ninth",
    "tenth",
    "eleventh",
    "twelfth",
    "thirteenth",
    "fourteenth",
    "fifteenth",
    "sixteenth",
    "seventeenth",
    "eighteenth",
    "nineteenth",
    "twentieth",
    "thirtieth",
}
_ORDINAL = re.compile(r"\d+(?:st|nd|rd|th)", re.IGNORECASE)
# Date expressions: "25th of June 2015", "June 25, 2015", "June 2015", "2015-06-25".
# A capitalised word preceded by a day number (optional "of"), or followed by
# a year (optionally after a day number), is treated as part of the date.
_DAY = r"(?:[0-3]?\d(?:st|nd|rd|th)?)"
_DATE_EXPR = re.compile(
    rf"\b{_DAY}\s+(?:of\s+)?[A-Z][a-z]+\.?(?:,?\s+(?:19|20)\d\d)?\b"
    rf"|\b[A-Z][a-z]+\.?\s+{_DAY},?\s+(?:19|20)\d\d\b"
    rf"|\b[A-Z][a-z]+\.?,?\s+(?:19|20)\d\d\b"
    r"|\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b"
)


def calendar_word(term: str) -> bool:
    t = term.strip().casefold().rstrip(".")
    return t in _MONTHS or t in _WEEKDAYS or t in _ORDINAL_WORDS or _ORDINAL.fullmatch(t) is not None


def alias_quality_ok(term: str) -> bool:
    """Minimum quality of a derived alias (dataset names are exempt).

    At least 3 characters with at least 3 letters; not a calendar word (month,
    weekday, ordinal); not mostly digits / a year; not generic vocabulary.
    """
    t = _norm(term)
    letters = sum(c.isalpha() for c in t)
    return (
        len(t) >= 3
        and letters >= 3
        and not calendar_word(t)
        and not _numeric_noise(t)
        and t not in _STOP
        and t not in _HOST_NAMES
    )


def _date_ranges(text: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in _DATE_EXPR.finditer(text)]


# A markdown / bold section header on its own line, e.g. "### Past Usage" or "**References**".
_HEADER = re.compile(r"^\s*(?:#{1,6}\s*(?P<h1>[^\n#*]+?)|\*\*(?P<h2>[^\n*]+?)\*\*\s*:?)\s*$")
# Sections that list bibliographic references. Capitalised words there are
# paper titles, author names and report numbers, not provenance.
_REFERENCE_SECTION = re.compile(
    r"^(?:past usage|references?|bibliography|relevant papers?|citations?|papers? (?:that )?cit\w*|"
    r"publications?|cited by|further reading)\b",
    re.IGNORECASE,
)
_TITLE_RUN_MIN = 3
# Generic English / metadata vocabulary that is capitalised for typographic
# reasons only. Not dataset-specific. Used in addition to the system wordlist.
_STOP = {
    "the",
    "this",
    "that",
    "these",
    "those",
    "source",
    "sources",
    "author",
    "authors",
    "project",
    "projects",
    "database",
    "databases",
    "repository",
    "repositories",
    "dataset",
    "datasets",
    "data",
    "from",
    "with",
    "and",
    "for",
    "description",
    "citation",
    "please",
    "cite",
    "paper",
    "papers",
    "information",
    "attribute",
    "attributes",
    "features",
    "feature",
    "class",
    "classes",
    "number",
    "instances",
    "original",
    "version",
    "used",
    "were",
    "was",
    "are",
    "is",
    "can",
    "has",
    "have",
    "all",
    "one",
    "two",
    "each",
    "which",
    "where",
    "when",
    "past",
    "usage",
    "relevant",
    "title",
    "creator",
    "creators",
    "contributor",
    "donor",
    "date",
    "collection",
    "notes",
    "note",
    "see",
    "also",
    "more",
    "available",
    "here",
    "there",
    "our",
    "their",
    "its",
    "university",
    "institute",
    "department",
    "laboratory",
    "research",
    "european",
    "national",
    "international",
    "journal",
    "proceedings",
    "conference",
    "abstract",
    "http",
    "https",
    "www",
    "html",
    "php",
    "pdf",
    "none",
    "unknown",
    "true",
    "false",
    "yes",
}
# The metadata host itself is not a provenance alias of the dataset.
_HOST_NAMES = {"openml"}
# Lowercase entries of a system wordlist are common words; capitalised entries
# (proper names) are ignored. Missing wordlist -> only ``_STOP`` is used.
_WORDLIST_PATHS = ("/usr/share/dict/words", "/usr/share/dict/american-english", "/usr/share/dict/british-english")
_COMMON_WORDS: frozenset[str] | None = None


def common_english_words() -> frozenset[str]:
    """Lowercase dictionary words from the first readable system wordlist (cached)."""
    global _COMMON_WORDS
    if _COMMON_WORDS is None:
        words: set[str] = set()
        for path in _WORDLIST_PATHS:
            try:
                with open(path, encoding="utf-8", errors="ignore") as fh:
                    words = {w.strip() for w in fh if w.strip() and w.strip().islower() and "'" not in w}
            except OSError:
                continue
            if words:
                break
        if not words:
            logger.info("No system wordlist found; alias extraction uses the built-in stopword list only")
        _COMMON_WORDS = frozenset(words)
    return _COMMON_WORDS


def _blank_urls(text: str) -> str:
    """Replace URLs by spaces of equal length so span offsets stay valid."""
    return _URL.sub(lambda m: " " * len(m.group(0)), text)


def _sentence_start(text: str, pos: int) -> bool:
    before = text[:pos].rstrip()
    return not before or before[-1] in ".!?:\n*#"


def _norm(term: str) -> str:
    return re.sub(r"\s+", " ", term).strip().lower()


def _reference_ranges(text: str) -> list[tuple[int, int]]:
    """Character ranges of bibliography-like sections (header line to next header)."""
    ranges: list[tuple[int, int]] = []
    open_at: int | None = None
    pos = 0
    for line in text.splitlines(keepends=True):
        m = _HEADER.match(line)
        if m:
            title = (m.group("h1") or m.group("h2") or "").strip()
            if open_at is not None:
                ranges.append((open_at, pos))
                open_at = None
            if _REFERENCE_SECTION.match(title):
                open_at = pos
        pos += len(line)
    if open_at is not None:
        ranges.append((open_at, len(text)))
    return ranges


def _link_ranges(raw: str) -> list[tuple[int, int]]:
    out = []
    for m in _LINK_TEXT.finditer(raw):
        group = "md" if m.group("md") is not None else "html"
        out.append((m.start(group), m.end(group)))
    return out


class _LinkTrigger:
    """Link-text span exposed with the small part of the ``re.Match`` API used below."""

    def __init__(self, raw: str, start: int, end: int):
        self._raw, self._start, self._end = raw, start, end

    def start(self) -> int:
        return self._start

    def end(self) -> int:
        return self._end

    def group(self, _name: int | str = 0) -> str:
        return "link text" if _name == 0 else ""


def _inside(ranges: list[tuple[int, int]], lo: int, hi: int) -> bool:
    return any(a <= lo and hi <= b for a, b in ranges)


def _title_case_run(text: str, start: int, end: int, line_lo: int, line_hi: int) -> int:
    """Number of consecutive capitalised words (same line) around ``text[start:end]``."""
    words = [(m.start(), m.end(), m.group(0)) for m in re.finditer(r"\S+", text[line_lo:line_hi])]
    words = [(a + line_lo, b + line_lo, w.strip("()[],;:\"'*")) for a, b, w in words]
    idx = next((i for i, (a, b, _) in enumerate(words) if a <= start and end <= b), None)
    if idx is None:
        return 1
    run = 1
    for step in (-1, 1):
        j = idx + step
        while 0 <= j < len(words) and _CAP_WORD.fullmatch(words[j][2] or "-") is not None:
            run += 1
            j += step
    return run


def _numeric_noise(token: str) -> bool:
    digits = sum(c.isdigit() for c in token)
    letters = sum(c.isalpha() for c in token)
    return digits >= letters or _YEAR.search(token) is not None


def extract_aliases(
    metadata: dict[str, Any],
    *,
    source_label: str = "metadata",
    common_words: frozenset[str] | set[str] | None = None,
) -> list[dict[str, Any]]:
    """Return candidate provenance aliases with the text span each came from.

    Aliases are extracted from ``name``, ``description`` and ``citation``;
    other metadata fields are kept by callers for audit only. Generic rules:

    * a candidate is an acronym or capitalised word on the same line as, and
      near, a provenance trigger (strong: source, database, repository,
      archive, hosted; weak: project, "from the", originates);
    * text inside bibliography sections (``### Past Usage``, ``References``,
      ``Relevant papers``...) is not mined;
    * a capitalised (non-acronym) word whose lowercase form is a common
      English word is rejected when it starts a sentence or sits in a run of
      >= 3 capitalised words (typographic title casing); acronyms are kept;
    * tokens that are mostly digits or contain a year are rejected.

    Output order: dataset name; then by evidence -- appears as link text,
    number of distinct strong triggers, number of weak triggers, acronym
    before proper noun, field, first appearance.
    """
    words = common_english_words() if common_words is None else frozenset(common_words)
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    name = str(metadata.get("name") or "").strip()
    if name:
        term = _norm(re.sub(r"[_]+", " ", name))
        if len(term) >= 3:
            out.append({"term": term, "kind": "dataset_name", "field": "name", "span": name, "source": source_label})
            seen.add(term)
            # Natural spaced spelling of a joined/CamelCase/hyphenated name, from the
            # name itself or from the description/citation text ("Credit card fraud").
            for field in ("name", "description", "citation"):
                text = _blank_urls(str(metadata.get(field) or ""))
                spaced = spaced_form(name if field == "name" else term, [name] if field == "name" else [text])
                if not spaced or spaced == term or spaced in seen:
                    continue
                pattern = r"[\s_-]*".join(re.escape(p) for p in spaced.split())
                hit = re.search(pattern, text if field != "name" else name, re.IGNORECASE)
                span = hit.group(0) if hit else spaced
                if field != "name" and hit:
                    lo = text.rfind("\n", 0, hit.start()) + 1
                    hi = text.find("\n", hit.end())
                    span = re.sub(r"\s+", " ", text[lo : hi if hi >= 0 else len(text)]).strip()[:160]
                out.append(
                    {
                        "term": spaced,
                        "kind": "spaced_form",
                        "field": field,
                        "span": span,
                        "source": source_label,
                        "variant_of": term,
                    }
                )
                seen.add(spaced)
                break
    found: dict[str, dict[str, Any]] = {}
    for field_rank, field in enumerate(("description", "citation")):
        raw = str(metadata.get(field) or "")
        if not raw:
            continue
        text = _blank_urls(raw)
        refs = _reference_ranges(raw)
        links = _link_ranges(raw)
        dates = _date_ranges(text)
        tokens = [(m, 0, "acronym") for m in _ACRONYM.finditer(text)]
        tokens += [(m, 1, "proper_noun") for m in _PROPER.finditer(text)]
        # Link text is itself source-like evidence: it is scanned as a trigger whose
        # window is the link text only.
        triggers = [(t, False) for t in _TRIGGERS.finditer(text)] + [(_LinkTrigger(raw, a, b), True) for a, b in links]
        for trig, is_link in triggers:
            if _inside(refs, trig.start(), trig.end()):
                continue
            strength = "strong" if is_link or trig.group("strong") else "weak"
            line_lo = text.rfind("\n", 0, trig.start()) + 1
            line_hi = text.find("\n", trig.end())
            line_hi = len(text) if line_hi < 0 else line_hi
            lo = trig.start() if is_link else max(line_lo, trig.start() - _WINDOW_BEFORE)
            hi = trig.end() if is_link else min(line_hi, trig.end() + _WINDOW_AFTER)
            for m, kind_rank, kind in tokens:
                if m.start() < lo or m.end() > hi:
                    continue
                term = _norm(m.group(0))
                if not alias_quality_ok(term) or _inside(dates, m.start(), m.end()):
                    continue
                if kind == "proper_noun":
                    if _sentence_start(text, m.start()):
                        continue
                    if term in words and (
                        _title_case_run(text, m.start(), m.end(), line_lo, line_hi) >= _TITLE_RUN_MIN
                    ):
                        continue
                in_link = _inside(links, m.start(), m.end())
                item = found.get(term)
                if item is None:
                    span_lo = min(m.start(), trig.start())
                    span_hi = max(m.end(), trig.end())
                    span_lo = max(line_lo, span_lo - 20)
                    span_hi = min(line_hi, span_hi + 20)
                    while span_lo > line_lo and not raw[span_lo - 1].isspace():
                        span_lo -= 1
                    while span_hi < line_hi and not raw[span_hi].isspace():
                        span_hi += 1
                    item = found[term] = {
                        "term": term,
                        "kind": kind,
                        "field": field,
                        "trigger": trig.group(0),
                        "span": re.sub(r"\s+", " ", raw[span_lo:span_hi]).strip(),
                        "source": source_label,
                        "support": 0,
                        "link_text": False,
                        "strong_support": 0,
                        "weak_support": 0,
                        "_triggers": {"strong": set(), "weak": set()},
                        "_rank": (kind_rank, field_rank, m.start()),
                    }
                if kind_rank == 0 and item["kind"] != "acronym":
                    item["kind"] = "acronym"
                    item["_rank"] = (0, *item["_rank"][1:])
                item["link_text"] = item["link_text"] or in_link
                item["_triggers"][strength].add((field_rank, trig.start()))
                item["strong_support"] = len(item["_triggers"]["strong"])
                item["weak_support"] = len(item["_triggers"]["weak"])
                item["support"] = item["strong_support"] + item["weak_support"]
    ranked = sorted(
        found.values(),
        key=lambda d: (
            not d["link_text"],
            -d["strong_support"],
            -d["weak_support"],
            d["_rank"][0],
            d["_rank"][1],
            d["_rank"][2],
        ),
    )
    for item in ranked:
        item.pop("_triggers")
        item.pop("_rank")
        if not (item["link_text"] or item["strong_support"]):
            continue  # weak-only evidence ("project", "from the") is not a source statement
        if item["term"] not in seen:
            seen.add(item["term"])
            out.append(item)
    return out


def openml_id_from_text(*texts: str | None) -> int | None:
    """Find an explicit OpenML dataset id in dataset name/provenance text."""
    for text in texts:
        m = re.search(
            r"openml[\s_:#-]*(?:data(?:set)?[\s_:#-]*)?(?:id[\s_:#-]*)?(\d{1,7})\b", text or "", re.IGNORECASE
        )
        if m:
            return int(m.group(1))
    return None


def fetch_openml_metadata(data_id: int, *, timeout: float = 15.0, client: httpx.Client | None = None) -> dict[str, Any]:
    """Fetch the public description of one OpenML dataset (one HTTP request)."""
    url = OPENML_DATA_URL.format(id=int(data_id))
    if client is None:
        with httpx.Client(timeout=timeout) as c:
            resp = c.get(url)
    else:
        resp = client.get(url)
    resp.raise_for_status()
    return resp.json()


def openml_aliases(data_id: int, *, fetch=fetch_openml_metadata) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    raw = fetch(data_id)
    desc = raw.get("data_set_description") or {}
    meta = {k: desc.get(k) for k in ("name", "description", "citation", "original_data_url", "collection_date")}
    return extract_aliases(meta, source_label=f"openml:{int(data_id)}"), raw


def merge_domain_terms(
    user_terms: list[str] | None, derived: list[dict[str, Any]], *, cap: int = MAX_DOMAIN_TERMS
) -> tuple[list[str], dict[str, str]]:
    """User terms first and never displaced; then dataset name, then aliases."""
    terms: list[str] = []
    provenance: dict[str, str] = {}
    for t in user_terms or []:
        key = _norm(t)
        if key and key not in {_norm(x) for x in terms}:
            terms.append(t)
            provenance[t] = "user"
    rank = {"dataset_name": 0, "spaced_form": 1}
    ordered = sorted(derived, key=lambda d: rank.get(d.get("kind"), 2))
    for d in ordered:
        if len(terms) >= cap:
            break
        if d["term"] in {_norm(x) for x in terms}:
            continue
        terms.append(d["term"])
        provenance[d["term"]] = f"{d.get('source', 'metadata')} {d.get('field')}: '{d.get('span')}'"
    return terms, provenance


def derive_literature_domain_terms(
    user_terms: list[str] | None,
    datasets: list[dict[str, Any]],
    *,
    fetch=fetch_openml_metadata,
    cap: int = MAX_DOMAIN_TERMS,
) -> tuple[list[str], dict[str, str]]:
    """Fail-soft: on any metadata error keep the user terms unchanged."""
    derived: list[dict[str, Any]] = []
    for ds in datasets:
        data_id = openml_id_from_text(ds.get("provenance"), ds.get("name"))
        if data_id is None:
            continue
        try:
            aliases, _ = openml_aliases(data_id, fetch=fetch)
        except Exception as exc:  # network, HTTP, JSON: never block literature review
            logger.warning("Dataset alias derivation failed for openml:%s: %s", data_id, exc)
            continue
        derived.extend(aliases)
    if not derived:
        terms = list(user_terms or [])
        return terms, {t: "user" for t in terms}
    return merge_domain_terms(user_terms, derived, cap=cap)
