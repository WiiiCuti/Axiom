"""Attribution and citation-support checks for advisor/LLM prose.

Topic-agnostic rules:

* unverified_attribution: an author-year mention ("Surname (2001)", "Surname et al. (2016)",
  "(Surname and Other, 2019; ...)", "Surname et al.") or a quoted paper title in prose that
  does not correspond to a retrieved paper (surname + year, or title, against the evidence
  references) is rewritten as an unattributed statement and listed.
* unsupported_citation: a literature id cited in a sentence must support it. The verdict comes from
  an LLM entailment check (src.research_programs.citation_support) whose quote must be verbatim in the
  paper's title or abstract excerpt; papers that do not support the sentence are dropped from the citation.
"""

import re
import unicodedata

# ---------------------------------------------------------------- shared text helpers

_UPPER = "A-ZÀ-ÖØ-ÞĀ-ŽƁ-Ɀ"
_SURNAME = (
    rf"(?:(?:van|von|de|der|den|del|della|da|di|du|dos|le|la|ter|bin|al)\s+)*[{_UPPER}](?:[\w\-]|['’](?=[{_UPPER}]))+"
)
_AUTHORS = rf"{_SURNAME}(?:\s+et\s+al\.?|\s+(?:and|&)\s+{_SURNAME}|(?:,\s*{_SURNAME})+,?\s+(?:and|&)\s+{_SURNAME})?"
_YEAR = r"(?:1[89]\d{2}|20\d{2})[a-z]?"

# Capitalised words that start a phrase but are never author surnames.
_NOT_SURNAME = frozenset(
    "the a an in on at as by for from of to and or but if since after before during while when where which this "
    "that these those its their our we it they table figure fig section equation eq appendix chapter version "
    "release model models dataset data result results theorem lemma corollary proposition definition example "
    "step phase cycle trial round year years study studies work paper papers prior previous earlier recent "
    "however moreover furthermore thus hence therefore also see e.g i.e cf note".split()
)

NARRATIVE_RE = re.compile(rf"(?P<authors>{_AUTHORS})(?P<poss>['’]s?)?\s*\(\s*(?P<year>{_YEAR})\s*\)")
PAREN_RE = re.compile(r"\(([^()]*?\b(?:1[89]\d{2}|20\d{2})[a-z]?[^()]*)\)")
PAREN_ITEM_RE = re.compile(
    rf"^\s*(?:(?:see|e\.g\.|cf\.|i\.e\.)\s*,?\s*)?(?P<authors>{_AUTHORS}),?\s+(?P<year>{_YEAR})\s*$"
)
ETAL_RE = re.compile(rf"(?P<authors>{_SURNAME}\s+et\s+al\.?)(?!\s*,?\s*\(?\s*{_YEAR})")
QUOTED_RE = re.compile(r"[\"“](?P<q>[^\"“”]{6,300})[\"”]|(?<![\w*])\*(?P<i>[^*\n]{6,300})\*(?![\w*])")
TITLE_CUE_RE = re.compile(r"\b(paper|article|work|study|book|report|preprint|titled|entitled|in)\s*,?\s*$", re.I)
REPLACEMENT = "prior work"


def _fold(text):
    text = unicodedata.normalize("NFKD", str(text or ""))
    return "".join(c for c in text if not unicodedata.combining(c)).casefold()


def _words(text):
    return re.findall(r"[a-z0-9]+", _fold(text))


def _surnames(authors_text):
    names = re.split(r"\s*(?:,|\band\b|&|\bet\s+al\.?)\s*", authors_text)
    out = []
    for n in names:
        n = n.strip()
        if n:
            out.append(_fold(n.split()[-1]).strip("'’"))
    return [s for s in out if s]


def _plausible_authors(authors_text):
    first = authors_text.split()[0].strip(",")
    return _fold(first) not in _NOT_SURNAME and not first.isupper()


def _ref_surnames(ref):
    out = set()
    for a in ref.get("authors") or []:
        name = a.get("name") if isinstance(a, dict) else a
        parts = [p for p in re.split(r"[\s,]+", str(name or "")) if p]
        if parts:
            # "Last, First" stores the surname first; "First Last" last.
            out.add(_fold(parts[0] if "," in str(name) else parts[-1]).strip(".'’"))
    return out


def _year_ok(year, ref_year):
    try:
        # Preprint and publication years commonly differ by one.
        return abs(int(str(year)[:4]) - int(ref_year)) <= 1
    except (TypeError, ValueError):
        return False


def match_author_year(surnames, year, references):
    """Ids of references with a matching surname (and year, when a year is given)."""
    hits = []
    for ref in references:
        names = _ref_surnames(ref)
        if names and any(s in names for s in surnames) and (year is None or _year_ok(year, ref.get("year"))):
            hits.append(ref.get("id"))
    return hits


def match_title(text, references):
    words = _words(text)
    if len(words) < 3:
        return []
    hits = []
    for ref in references:
        title = _words(ref.get("title"))
        if not title:
            continue
        joined, tjoined = " ".join(words), " ".join(title)
        overlap = len(set(words) & set(title)) / max(len(set(words)), 1)
        if joined in tjoined or tjoined in joined or overlap >= 0.8:
            hits.append(ref.get("id"))
    return hits


def _looks_like_title(span, prefix):
    words = span.split()
    if len(words) < 3:
        return False
    if TITLE_CUE_RE.search(prefix[-40:]):
        return True
    long_words = [w for w in words if len(w) > 3]
    caps = [w for w in long_words if w[:1].isupper()]
    return bool(long_words) and len(caps) / len(long_words) >= 0.6


# ---------------------------------------------------------------- unverified attributions


def _tidy(text, original):
    text = re.sub(rf"\b{REPLACEMENT}(?:\s*(?:,|and|&)\s*{REPLACEMENT})+", REPLACEMENT, text)
    text = re.sub(r"\(\s*\)", "", text)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r"\s{2,}", " ", text).strip()
    text = re.sub(r",\s*,", ",", text)
    if text and original[:1].isupper() and text[:1].islower():
        text = text[0].upper() + text[1:]
    return text


def sanitize_attributions(text, references, allowed_texts=()):
    """Rewrite unverified author-year / title mentions as unattributed; return (text, [mentions]).

    references: dicts with id, title, authors, year, abstract_excerpt (the evidence pack literature).
    allowed_texts: texts a quotation may legitimately reproduce (e.g. the mission objective).
    """
    text = original = str(text or "")
    if not text:
        return text, []
    refs = list(references or [])
    allowed = [" ".join(_words(t)) for t in allowed_texts or () if t]
    found = []

    def record(mention, kind, surnames=None, year=None):
        found.append({"mention": mention, "kind": kind, "surnames": surnames or [], "year": year})

    def paren(m):
        items = [i for i in m.group(1).split(";")]
        parsed = [PAREN_ITEM_RE.match(i) for i in items]
        if not all(parsed) or not all(_plausible_authors(p.group("authors")) for p in parsed):
            return m.group(0)
        keep = []
        for item, p in zip(items, parsed):
            names, year = _surnames(p.group("authors")), p.group("year")
            if match_author_year(names, year, refs):
                keep.append(item.strip())
            else:
                record(item.strip(), "author_year", names, year)
        return f"({'; '.join(keep)})" if keep else ""

    text = PAREN_RE.sub(paren, text)

    def narrative(m):
        if not _plausible_authors(m.group("authors")):
            return m.group(0)
        names, year = _surnames(m.group("authors")), m.group("year")
        if match_author_year(names, year, refs):
            return m.group(0)
        record(m.group(0), "author_year", names, year)
        if m.group("poss") or re.search(r"\bthe\s+$", m.string[: m.start()], re.I):
            return "known" if not m.group("poss") else "a known"
        return REPLACEMENT

    text = NARRATIVE_RE.sub(narrative, text)
    text = re.sub(r"\b(the|The)\s+a known\b", r"\1 known", text)

    def etal(m):
        if not _plausible_authors(m.group("authors")):
            return m.group(0)
        names = _surnames(m.group("authors"))
        if match_author_year(names, None, refs):
            return m.group(0)
        record(m.group(0), "author_et_al", names)
        return REPLACEMENT

    text = ETAL_RE.sub(etal, text)

    def quoted(m):
        span = m.group("q") or m.group("i")
        prefix = text_before[: m.start()]
        if not _looks_like_title(span, prefix):
            return m.group(0)
        folded = " ".join(_words(span))
        # A verbatim quote from a reference's abstract is a quotation, not a title.
        if any(folded and folded in " ".join(_words(r.get("abstract_excerpt"))) for r in refs):
            return m.group(0)
        if any(folded and folded in a for a in allowed):
            return m.group(0)
        if match_title(span, refs):
            return m.group(0)
        record(m.group(0), "title")
        return REPLACEMENT

    text_before = text
    text = QUOTED_RE.sub(quoted, text)
    # "the paper prior work" / "in the study titled prior work" -> "in prior work".
    text = re.sub(
        rf"\b(?:the\s+)?(?:paper|article|study|work|book|preprint)\s+(?:titled\s+|entitled\s+)?{REPLACEMENT}",
        REPLACEMENT,
        text,
        flags=re.I,
    )
    if not found:
        return text, []
    return _tidy(text, original), found


# ---------------------------------------------------------------- citation support

_STOP = frozenset(
    """a an the and or nor but yet so for of to in on at by with from into onto upon about across after before during
    through toward towards against between among within without under over above below than then when where whether
    because since until unless while whereas although though if as is are was were be been being am do does did done
    have has had having can could may might must shall should will would not no only even just very quite also too
    this that these those it its they them their there here such other others another many much more most less least
    both each every either neither all any some few several one two three first second same different own which who
    whom whose what how why our we us you your he she his her i me my via per etc""".split()
)
# Reporting verbs, connectives and report-self-reference words: never a paper's concept.
_FILLER = frozenset(
    """study studies studied paper papers work works research literature author authors et al prior previous earlier
    existing recent recently related report reports reported reporting show shows showed shown showing find finds
    found finding findings result results resulting indicate indicates indicated suggest suggests suggested
    demonstrate demonstrates demonstrated propose proposes proposed present presents presented provide provides
    provided discuss discusses discussed describe describes described examine examines examined investigate
    investigates investigated explore explores explored address addresses addressed consider considers considered
    focus focuses focused highlight highlights highlighted emphasize emphasizes emphasized argue argues argued note
    notes noted observe observes observed state states stated establish establishes established known well
    furthermore moreover however therefore thus hence additionally further notably overall generally typically
    commonly often usually particular particularly specific specifically various general key main important
    fundamental novel new approach approaches way ways aspect aspects context setting settings case cases issue issues
    problem problems question questions area field fields topic topics evidence analysis analyses use uses used using
    based like including include includes included make makes made give gives given take takes taken provide
    objective objectives premise premises original reframed reframe assessed assessment ill posed questionable
    sound current present instead remains remain remained regarding concerning respect terms term
    """.split()
)


def _inflections(words):
    out = set(words)
    for w in words:
        out.update({w + "ing", w + "ed", w + "s"})
        if w.endswith("e"):
            out.update({w[:-1] + "ing", w + "d"})
    return frozenset(out)


_FILLER = _inflections(_FILLER | {"prove", "proves", "proven", "manage", "help", "aim", "seek", "attempt", "try"})
# Function words and reporting/connective words: never a method or concept name.
NON_TERMS = _STOP | _FILLER

CITATION_GROUP_RE = re.compile(r"\[([^\[\]]+)\]")


def cited_papers(sentence, literature):
    """Literature ids cited in bracket groups of a sentence (in order, unique)."""
    cited = [c.strip() for g in CITATION_GROUP_RE.findall(sentence) for c in re.split(r"[;,]", g) if c.strip()]
    return [c for c in dict.fromkeys(cited) if c in literature]


def drop_unsupported_citations(sentence, literature, verdicts=None):
    """Apply per-citation support verdicts (src.research_programs.citation_support) to a sentence.

    verdicts: {paper_id: raw verdict} for this sentence; a missing verdict means "unchecked".
    A citation is kept when supported/partial with a verbatim quote, dropped when not_supported, when its
    quote is not in the paper's title/abstract, or when the paper has no abstract; kept and marked
    "unchecked" when no verdict exists (LLM error). Returns (sentence or None when every cited paper was
    dropped and no other citation remains, [one record per cited paper]).
    """
    from src.research_programs import citation_support

    papers = cited_papers(sentence, literature)
    if not papers:
        return sentence, []
    records = []
    for pid in papers:
        raw = (verdicts or {}).get(pid)
        decision, label, ok = citation_support.decide(raw, literature[pid])
        records.append(
            {
                "paper_id": pid,
                "decision": decision,
                "verdict": label,
                "llm_supports": (raw or {}).get("supports"),
                "quote": (raw or {}).get("quote") or "",
                "quote_verified": ok,
                "check_status": (raw or {}).get("status") or "unchecked",
                "error": (raw or {}).get("error") if raw else "no_verdict",
            }
        )
    dropped = {r["paper_id"] for r in records if r["decision"] == "dropped"}
    if not dropped:
        return sentence, records

    def regroup(m):
        ids = [c.strip() for c in re.split(r"[;,]", m.group(1)) if c.strip()]
        if not any(i in literature for i in ids):
            return m.group(0)
        keep = [i for i in ids if i not in dropped]
        return f"[{', '.join(keep)}]" if keep else ""

    out = CITATION_GROUP_RE.sub(regroup, sentence)
    out = re.sub(r"\s+([,.;:!?])", r"\1", re.sub(r"\s{2,}", " ", out)).strip()
    remaining = [c.strip() for g in CITATION_GROUP_RE.findall(out) for c in re.split(r"[;,]", g) if c.strip()]
    if not remaining:
        return None, records
    return out, records


PREMISE_TEXT_FIELDS = ("explanation", "suggested_reframe", "reframe_link")
RESULT_TEXT_FIELDS = ("statement", "implication_for_question")


def sanitize_premise(assessment, references, allowed_texts=()):
    """Sanitize the advisor's premise prose; return (assessment copy, [mentions with their field])."""
    if not assessment:
        return assessment, []
    out, found = dict(assessment), []
    for field in PREMISE_TEXT_FIELDS:
        if out.get(field):
            out[field], hits = sanitize_attributions(out[field], references, allowed_texts)
            found += [{**h, "field": field} for h in hits]
    results = []
    for i, r in enumerate(out.get("known_theoretical_results") or [], 1):
        r = dict(r)
        for field in RESULT_TEXT_FIELDS:
            if r.get(field):
                r[field], hits = sanitize_attributions(r[field], references, allowed_texts)
                found += [{**h, "field": f"known_theoretical_results[{i}].{field}"} for h in hits]
        results.append(r)
    if "known_theoretical_results" in out:
        out["known_theoretical_results"] = results
    return out, found
