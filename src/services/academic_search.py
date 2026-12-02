from __future__ import annotations

import asyncio
import logging
import math
import re
import unicodedata
from collections.abc import Iterable
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from time import monotonic
from typing import Any
from urllib.parse import quote_plus, urlparse
from xml.etree import ElementTree

import httpx
from langchain_core.messages import HumanMessage, SystemMessage

from src.agents.state import Paper
from src.config import get_settings
from src.services.llm import get_llm_provider
from src.services.safe_download import fetch_public_document, is_pdf_document, validate_public_http_url
from src.services.term_variants import collapse_variants, compact_key, natural_form, spaced_form, text_contains_term


class OpenAlexError(Exception):
    """OpenAlexError component."""

    pass


class OpenAlexRateLimitError(OpenAlexError):
    """OpenAlexRateLimitError component."""

    pass


class OpenAlexServerError(OpenAlexError):
    """OpenAlexServerError component."""

    pass


class OpenAlexClientError(OpenAlexError):
    """OpenAlexClientError component."""

    pass


_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9-]+", re.IGNORECASE)
_RANKING_STOPWORDS = frozenset(
    {
        "academic",
        "analysis",
        "approach",
        "biology",
        "empirical",
        "evolution",
        "evolutionary",
        "explanation",
        "latest",
        "overview",
        "perspective",
        "research",
        "review",
        "scientific",
        "study",
        "survey",
        "systematic",
    }
)
_OPENALEX_WORK_ID_RE = re.compile(r"^W\d+$")
# G1.5: arxiv ids carry a version suffix (2504.10916v2). Identity must be
_ARXIV_VERSION_RE = re.compile(r"v\d+$", re.IGNORECASE)
_MAX_SEARCH_QUERY_LENGTH = 500


def canonical_arxiv_id(raw_id: str) -> str:
    """Execute canonical arxiv id."""
    return _ARXIV_VERSION_RE.sub("", raw_id.strip())


def _sanitize_search_query(topic: str) -> str:
    """Normalize user/LLM search text before it is placed in an OpenAlex URL."""
    normalized = unicodedata.normalize("NFKC", topic)
    without_controls = "".join(
        character for character in normalized if not unicodedata.category(character).startswith("C")
    )
    query = " ".join(without_controls.split())[:_MAX_SEARCH_QUERY_LENGTH].strip()
    if not query:
        raise OpenAlexError("OpenAlex search query is empty after sanitization.")
    return query


_MIN_ABSTRACT_LENGTH = 200
_SEMANTIC_SCHOLAR_MIN_INTERVAL_SECONDS = 3.0
_SEMANTIC_SCHOLAR_MAX_RETRIES = 3
# Most pdf_url-bearing candidates turn out to be landing pages, not files
# (measured: 22/27 for one query) — over-fetch before verifying so a real
# max_results worth of confirmed-downloadable papers usually survives.
_DOWNLOAD_VERIFY_OVERFETCH = 4
_MAX_PROVIDER_PAGE_SIZE = 100
# OpenAlex rejects an `ids.openalex:W1|W2|…` filter with more than 50 OR values.
_OPENALEX_FILTER_OR_MAX = 50
_DOWNLOAD_VERIFY_CONCURRENCY = 8
_DOWNLOAD_VERIFY_TIMEOUT_SECONDS = 12.0
_CROSSREF_WORKS_URL = "https://api.crossref.org/works"
_CROSSREF_MAX_RESULTS = 20

logger = logging.getLogger(__name__)


async def _extract_search_keywords(topic: str) -> str:
    """Execute extract search keywords."""
    if topic.isascii():
        return topic
    try:
        response = await get_llm_provider().ainvoke_text(
            [
                SystemMessage(
                    content=(
                        "Rewrite the research question as an English academic search query. "
                        "Return only 6-12 keywords or short phrases, no explanation. Preserve "
                        "important models, methods, languages, datasets, and benchmarks."
                    )
                ),
                HumanMessage(content=topic),
            ],
            job_id="adhoc",
            node_name="academic_search_keywords",
        )
        content = getattr(response, "content", response)
        if isinstance(content, list):
            content = " ".join(str(part.get("text", "")) if isinstance(part, dict) else str(part) for part in content)
        query = " ".join(str(content).replace("\n", " ").split()).strip(" `\"'")
        return query[:500] or topic
    except Exception:
        return topic


COOCCURRENCE_MAX_PAIRS = 3
_OPENALEX_FILTER_UNSAFE = re.compile(r"[,|:!<>\"]+")


def cooccurrence_pairs(
    domain_terms: Iterable[str] | None,
    cap: int = COOCCURRENCE_MAX_PAIRS,
    focus_terms: Iterable[str] | None = None,
) -> list[tuple[str, str]]:
    """(dataset term, other term) pairs: the first domain term is the dataset name.

    ``focus_terms`` (the method terms of a mechanism question) are paired with the dataset first,
    before the remaining domain terms (aliases); the cap applies to the whole list.
    """
    terms: list[str] = []
    seen: set[str] = set()
    # Spelling variants of one term ("creditcard"/"credit card") are one term, in its spaced form.
    for term in collapse_variants(str(t) for t in domain_terms or ()):
        clean = " ".join(_OPENALEX_FILTER_UNSAFE.sub(" ", str(term)).split())
        key = compact_key(clean)
        if clean and key not in seen:
            seen.add(key)
            terms.append(clean)
    if not terms:
        return []
    others: list[str] = []
    for term in [*(str(t) for t in focus_terms or ()), *terms[1:]]:
        clean = " ".join(_OPENALEX_FILTER_UNSAFE.sub(" ", term).split())
        key = compact_key(clean)
        if clean and key != compact_key(terms[0]) and key not in {compact_key(o) for o in others}:
            others.append(clean)
    return [(terms[0], other) for other in others][: max(0, cap)]


def openalex_cooccurrence_filter(a: str, b: str) -> str:
    """OpenAlex filter requiring both terms in title or abstract (comma = AND)."""
    return f"title_and_abstract.search:{a},title_and_abstract.search:{b}"


_MIN_TITLE_KEY_LENGTH = 20
_LATEX_CMD_RE = re.compile(r"\\[A-Za-z]+")
_DOI_PREFIX_RE = re.compile(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", re.IGNORECASE)


def normalized_doi(value: Any) -> str:
    """Lowercase DOI without resolver prefix; empty string when absent."""
    doi = _DOI_PREFIX_RE.sub("", str(value or "").strip()).strip().rstrip(".").lower()
    return doi if doi.startswith("10.") else ""


def normalized_title_key(title: Any) -> str:
    """Order-preserving compact title: casefolded, LaTeX/punctuation/whitespace removed."""
    text = unicodedata.normalize("NFKC", str(title or ""))
    text = _LATEX_CMD_RE.sub(" ", text)
    return compact_key(text)


def paper_identity_key(paper: Paper) -> str:
    """Cross-provider identity used by deduplication (order-preserving title, else DOI)."""
    title_key = normalized_title_key(paper.get("title"))
    return f"title:{title_key}" if title_key else f"doi:{normalized_doi(paper.get('doi'))}"


def paper_work_keys(paper: Paper) -> list[str]:
    """All identity keys of one work: normalized DOI and normalized title (either may be absent)."""
    keys = []
    doi = normalized_doi(paper.get("doi"))
    if doi:
        keys.append(f"doi:{doi}")
    title = normalized_title_key(paper.get("title"))
    # Short generic titles ("Editorial", "Reply") identify nothing.
    if len(title) >= _MIN_TITLE_KEY_LENGTH:
        keys.append(f"title:{title}")
    return keys


# DOI prefixes of preprint servers: a preprint and its journal version share a title but never a DOI.
_PREPRINT_DOI_PREFIXES = ("10.48550/", "10.20944/preprints", "10.1101/", "10.21203/", "10.31219/", "10.36227/")
_SAME_WORK_MAX_YEAR_GAP = 2


def first_author_surname(paper: Paper) -> str:
    """Casefolded surname of the first author ("Ada Lovelace" / "Lovelace, Ada" -> "lovelace"); "" if unknown."""
    authors = paper.get("authors") or []
    first = str(authors[0] if authors else "").strip()
    if not first:
        return ""
    surname = first.split(",", 1)[0] if "," in first else first.split()[-1]
    return compact_key(surname)


def is_preprint_doi(doi: Any) -> bool:
    return normalized_doi(doi).startswith(_PREPRINT_DOI_PREFIXES)


def same_work_despite_doi(paper: Paper, other: Paper) -> bool:
    """LLM-free heuristic: two records with the same normalized title but different DOIs are one work
    (preprint + journal version, or the same article registered twice) when they share the first
    author's surname, OR their years differ by at most ``_SAME_WORK_MAX_YEAR_GAP``, OR either DOI is a
    preprint DOI. Otherwise (e.g. two unrelated papers with a generic title) they stay separate.
    """
    if is_preprint_doi(paper.get("doi")) or is_preprint_doi(other.get("doi")):
        return True
    surname = first_author_surname(paper)
    if surname and surname == first_author_surname(other):
        return True
    try:
        year_a, year_b = int(paper.get("year") or 0), int(other.get("year") or 0)
    except (TypeError, ValueError):
        return False
    return bool(year_a and year_b and abs(year_a - year_b) <= _SAME_WORK_MAX_YEAR_GAP)


def group_same_works(papers: Iterable[Paper]) -> list[list[Paper]]:
    """Group records of the same scholarly work (shared DOI or shared normalized title).

    Groups are transitive (A~B by DOI, B~C by title => one work) and keep the
    first-seen order. Records with neither a DOI nor a title stay singletons.
    A title match between records whose DOIs disagree joins them only under
    :func:`same_work_despite_doi` (every conflicting member must be compatible).
    """
    groups: list[list[Paper]] = []
    owner: dict[str, int] = {}
    for paper in papers:
        keys = paper_work_keys(paper)
        doi = normalized_doi(paper.get("doi"))
        hits = sorted(
            {
                owner[k]
                for k in keys
                if k in owner
                and not (
                    k.startswith("title:")
                    and doi
                    and any(
                        normalized_doi(m.get("doi")) not in ("", doi) and not same_work_despite_doi(paper, m)
                        for m in groups[owner[k]]
                    )
                )
            }
        )
        if not hits:
            groups.append([paper])
            target = len(groups) - 1
        else:
            target = hits[0]
            for other in hits[1:]:
                groups[target].extend(groups[other])
                for member in groups[other]:
                    for k in paper_work_keys(member):
                        owner[k] = target
                groups[other] = []
            groups[target].append(paper)
        for k in keys:
            owner[k] = target
    return [g for g in groups if g]


class RankedPaper(Paper):
    relevance_score: float
    rank: int


def _openalex_paper(item: dict, *, require_pdf: bool = True) -> Paper | None:
    """Normalize one OpenAlex work record; None when it fails pipeline gates."""
    paper_id = str(item.get("id", "")).rstrip("/").split("/")[-1]
    primary = item.get("primary_location") or {}
    best_oa = item.get("best_oa_location") or {}
    # Providers return "" as often as they omit the key. Keeping the empty
    # string would store a value the Paper contract calls a URL, which
    # only stayed harmless while ranking stripped the field entirely.
    pdf_url = best_oa.get("pdf_url") or primary.get("pdf_url") or None
    url = item.get("doi") or primary.get("landing_page_url") or item.get("id", "")
    abstract = _inverted_abstract(item.get("abstract_inverted_index"))
    title = " ".join((item.get("display_name") or "").split())
    authors = [
        authorship.get("author", {}).get("display_name", "")
        for authorship in item.get("authorships", [])
        if authorship.get("author", {}).get("display_name")
    ]
    if (
        not _OPENALEX_WORK_ID_RE.fullmatch(paper_id)
        or not title
        or not authors
        or not _valid_publication_url(url)
        or len(abstract) < _MIN_ABSTRACT_LENGTH
        # Full-text pipelines require a downloadable candidate. Metadata-only
        # counter-search deliberately does not: absence of an OA PDF is not
        # absence from the literature.
        or (require_pdf and not pdf_url)
    ):
        return None

    open_access = item.get("open_access") or {}
    publication_date = str(item.get("publication_date") or "") or None
    return {
        "paper_id": paper_id,
        "title": title,
        "authors": authors,
        "year": item.get("publication_year"),
        "doi": _clean_doi(item.get("doi")),
        "url": url,
        "abstract": abstract,
        "cited_by_count": int(item.get("cited_by_count") or 0),
        "is_open_access": bool(open_access.get("is_oa")),
        "pdf_url": pdf_url,
        "source": "openalex",
        # G1.2: carry the licence through so durable content rows
        # can record redistribution terms (licenseMetadata contract).
        "license": best_oa.get("license") or primary.get("license") or open_access.get("oa_status"),
        # G2.2: ISO publication date — the freshness window is months, and a
        # bare year cannot tell "January" from "December".
        "publication_date": publication_date,
    }


def _semantic_scholar_paper(item: dict, *, require_pdf: bool = True) -> Paper | None:
    """Normalize one Semantic Scholar paper record; None when gates fail."""
    abstract = " ".join((item.get("abstract") or "").split())
    title = " ".join((item.get("title") or "").split())
    authors = [a.get("name", "") for a in item.get("authors", []) if a.get("name")]
    paper_id = str(item.get("paperId") or "")
    pdf_url = (item.get("openAccessPdf") or {}).get("url") or None
    if (
        not paper_id
        or not title
        or not authors
        or len(abstract) < _MIN_ABSTRACT_LENGTH
        or (require_pdf and not pdf_url)
    ):
        return None
    ids = item.get("externalIds") or {}
    return {
        "paper_id": f"s2:{paper_id}",
        "title": title,
        "authors": authors,
        "year": item.get("year"),
        "doi": _clean_doi(ids.get("DOI")),
        "url": item.get("url") or f"https://www.semanticscholar.org/paper/{paper_id}",
        "abstract": abstract,
        "cited_by_count": int(item.get("citationCount") or 0),
        "is_open_access": bool(item.get("openAccessPdf")),
        "source": "semantic_scholar",
        "pdf_url": pdf_url,
        "publication_date": item.get("publicationDate") or None,
    }


def _tokens(text: str) -> set[str]:
    return {token.lower() for token in _TOKEN_RE.findall(text) if len(token) > 2}


def _valid_publication_url(value: str) -> bool:
    parsed = urlparse(value)
    return parsed.scheme == "https" and bool(parsed.netloc)


def _clean_doi(value: str | None) -> str | None:
    if not value:
        return None
    return re.sub(r"^https?://(dx\.)?doi\.org/", "", value.strip(), flags=re.I)


def _crossref_paper(item: dict[str, Any]) -> Paper | None:
    """Normalize Phase-E Crossref web metadata; never infer a downloadable URL."""
    doi = _clean_doi(item.get("DOI"))
    titles = item.get("title")
    title = " ".join(titles[0].split()) if isinstance(titles, list) and titles and isinstance(titles[0], str) else ""
    if not doi or not title:
        return None
    authors = [
        " ".join(part for part in (author.get("given"), author.get("family")) if part)
        for author in item.get("author") or []
        if isinstance(author, dict) and (author.get("given") or author.get("family"))
    ]
    date_parts = (item.get("published-print") or item.get("published-online") or item.get("issued") or {}).get(
        "date-parts"
    ) or []
    first_date = date_parts[0] if date_parts and isinstance(date_parts[0], list) else []
    first_date = [part for part in first_date[:3] if isinstance(part, int)]
    year = first_date[0] if first_date and isinstance(first_date[0], int) else None
    publication_date = "-".join(f"{part:02d}" if index else str(part) for index, part in enumerate(first_date))
    abstract = re.sub(r"<[^>]+>", " ", str(item.get("abstract") or ""))
    return {
        "paper_id": f"doi:{doi.casefold()}",
        "title": title,
        "authors": authors,
        "year": year,
        "doi": doi,
        "url": f"https://doi.org/{doi}",
        "abstract": " ".join(abstract.split()),
        "cited_by_count": int(item.get("is-referenced-by-count") or 0),
        "is_open_access": False,
        "source": "crossref_web_metadata",
        "publication_date": publication_date or None,
    }


def _inverted_abstract(index: dict[str, list[int]] | None) -> str:
    if not index:
        return ""
    positioned = [(position, word) for word, positions in index.items() for position in positions]
    return " ".join(word for _, word in sorted(positioned))


def _retry_after_seconds(value: str | None) -> float | None:
    """Execute retry after seconds."""
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        try:
            retry_at = parsedate_to_datetime(value)
        except (TypeError, ValueError):
            return None
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=UTC)
        return max(0.0, (retry_at - datetime.now(UTC)).total_seconds())


# arXiv's API terms: at most one request every 3 seconds over a single
# connection. Sub-queries run concurrently (asyncio.gather in axiom) and
# every one calls arXiv, so the gate below is process-wide: one request in
# flight at a time, and the next one starts >= 3s after the previous ENDED.
_ARXIV_API_URL = "https://export.arxiv.org/api/query"
_ARXIV_MIN_INTERVAL_SECONDS = 3.0
_ARXIV_MAX_ATTEMPTS = 3
_ARXIV_RETRY_BACKOFF_SECONDS = 5.0
_ARXIV_MAX_RETRY_AFTER_SECONDS = 60.0
_ARXIV_RETRYABLE_STATUS = frozenset({406, 429, 503})
# One _search_arxiv call (queue wait + retries + backoff) never exceeds this,
# so a slow arXiv cannot hold _search_all_sources (OpenAlex/S2 run alongside).
_ARXIV_CALL_DEADLINE_SECONDS = 60.0
# Circuit breaker: after this many consecutive failed arXiv requests, arXiv is
# skipped (raises immediately -> failed_sources) for the cooldown.
_ARXIV_BREAKER_FAILURE_THRESHOLD = 3
_ARXIV_BREAKER_COOLDOWN_SECONDS = 300.0
# Query strategy: arXiv treats space-separated terms as OR (1.2M hits for a
# Phoneme sub-query), so we AND the first N content terms. Measured on that
# sub-query: 3 ANDed terms -> 48 hits, 4 -> 0 hits. N=3 and no fallback
# request: one arXiv request per search call.
_ARXIV_MAX_QUERY_TERMS = 3
_ARXIV_QUERY_STOPWORDS = frozenset(
    {
        # connectors named in the query-builder contract
        "vs",
        "versus",
        "the",
        "of",
        "on",
        "and",
        "or",
        "a",
        "an",
        "in",
        "for",
        "with",
        "to",
        # other function words that only dilute an AND query
        "is",
        "are",
        "be",
        "by",
        "from",
        "at",
        "as",
        "it",
        "its",
        "this",
        "that",
        "we",
        "you",
        "how",
        "what",
        "which",
        "do",
        "does",
        "all",
        "between",
    }
)
_ARXIV_TOKEN_RE = re.compile(r"[^\W_]+(?:-[^\W_]+)*")


class ArxivUnavailableError(Exception):
    """arXiv was not queried or gave up: the provider must show as failed, never empty."""


class ArxivCircuitOpenError(ArxivUnavailableError):
    pass


class ArxivDeadlineError(ArxivUnavailableError):
    pass


class _ArxivThrottle:
    """Process-wide arXiv gate: single in-flight request, spacing, circuit breaker.

    * ``slot()`` holds an asyncio.Lock for the whole HTTP request, so at most one
      arXiv request is open per process; the next start is >= ``interval`` after
      the previous request ended (and ``defer()`` can push it further).
    * Consecutive failures >= ``failure_threshold`` open the breaker for
      ``cooldown`` seconds; ``call_deadline`` bounds one search call.

    The lock is created lazily and re-created when the running event loop
    changes, so tests (one loop per test) and production share one module
    instance safely. ``clock``/``sleep`` are injectable for tests.
    """

    def __init__(
        self,
        interval: float = _ARXIV_MIN_INTERVAL_SECONDS,
        *,
        clock=monotonic,
        sleep=None,
        failure_threshold: int = _ARXIV_BREAKER_FAILURE_THRESHOLD,
        cooldown: float = _ARXIV_BREAKER_COOLDOWN_SECONDS,
        call_deadline: float = _ARXIV_CALL_DEADLINE_SECONDS,
    ) -> None:
        self.interval = interval
        self.failure_threshold = failure_threshold
        self.cooldown = cooldown
        self.call_deadline = call_deadline
        self._clock = clock
        self._sleep = sleep
        self._lock: asyncio.Lock | None = None
        self._lock_loop: asyncio.AbstractEventLoop | None = None
        self._next_allowed_at: float | None = None
        self._consecutive_failures = 0
        self._open_until: float | None = None

    def now(self) -> float:
        return self._clock()

    def _get_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._lock is None or self._lock_loop is not loop:
            self._lock = asyncio.Lock()
            self._lock_loop = loop
        return self._lock

    def raise_if_open(self) -> None:
        if self._open_until is not None and self._clock() < self._open_until:
            raise ArxivCircuitOpenError(
                f"arXiv circuit open for another {self._open_until - self._clock():.0f}s "
                f"after {self.failure_threshold} consecutive failures"
            )

    def record_success(self) -> None:
        self._consecutive_failures = 0
        self._open_until = None

    def record_failure(self) -> None:
        self._consecutive_failures += 1
        if self._consecutive_failures >= self.failure_threshold:
            self._open_until = self._clock() + self.cooldown
            self._consecutive_failures = 0
            logger.warning("arXiv circuit opened for %.0fs after repeated failures.", self.cooldown)

    def defer(self, delay: float) -> None:
        """Push the next allowed start to at least ``now + delay`` (backoff / Retry-After)."""
        target = self._clock() + max(0.0, delay)
        if self._next_allowed_at is None or target > self._next_allowed_at:
            self._next_allowed_at = target

    @asynccontextmanager
    async def slot(self, deadline: float):
        """Exclusive request slot; yields the request start time. Raises before sending
        if the breaker is open or the slot cannot start before ``deadline``."""
        self.raise_if_open()
        remaining = deadline - self._clock()
        if remaining <= 0:
            raise ArxivDeadlineError("arXiv call deadline reached before queueing")
        lock = self._get_lock()
        try:
            await asyncio.wait_for(lock.acquire(), timeout=remaining)
        except TimeoutError:
            raise ArxivDeadlineError("arXiv call deadline reached while queued") from None
        sent = False
        try:
            self.raise_if_open()
            now = self._clock()
            wait = (self._next_allowed_at - now) if self._next_allowed_at is not None else 0.0
            if now + max(wait, 0.0) >= deadline:
                raise ArxivDeadlineError(f"arXiv slot (wait {wait:.1f}s) would start past the call deadline")
            if wait > 0:
                await (self._sleep or asyncio.sleep)(wait)
            sent = True
            yield self._clock()
        finally:
            if sent:
                ended = self._clock()
                target = ended + self.interval
                if self._next_allowed_at is None or target > self._next_allowed_at:
                    self._next_allowed_at = target
            lock.release()


_ARXIV_THROTTLE = _ArxivThrottle()


def _arxiv_query_terms(query: str) -> list[str]:
    """Content terms of ``query`` in order: lowercase, deduplicated, stopwords removed."""
    normalized = unicodedata.normalize("NFKC", query).lower()
    terms: list[str] = []
    for token in _ARXIV_TOKEN_RE.findall(normalized):
        if token in _ARXIV_QUERY_STOPWORDS or token in terms:
            continue
        terms.append(token)
    return terms


def _arxiv_term_words(term: str) -> set[str]:
    return set(term.replace("-", " ").split())


def _arxiv_search_query(
    query: str,
    max_terms: int = _ARXIV_MAX_QUERY_TERMS,
    anchor_terms: Iterable[str] | None = None,
) -> str:
    """Build an URL-encoded arXiv ``search_query`` value: ``all:t1 AND all:t2 ...``.

    Hyphenated terms ("nearest-centroid") become one quoted phrase
    (``all:"nearest centroid"``), matching arXiv's tokenisation of hyphens.

    ``anchor_terms`` (the caller's domain terms, in priority order) guarantee
    one domain clause survives the term cap: the first anchor the query
    already contains, else the first anchor. It is placed first; the remaining
    slots are filled with the query's other content terms in order. A
    multi-word anchor is one quoted-phrase clause.
    """
    terms = _arxiv_query_terms(query)
    anchor_list = [t for t in anchor_terms or () if isinstance(t, str)]
    # A joined anchor ("creditcard") is replaced by its spaced form when the
    # anchor list carries one; a query term matching any variant counts as present.
    anchor_list = collapse_variants(anchor_list)
    anchors = [words for term in anchor_list if (words := _arxiv_query_terms(term))]
    selected: list[str] = []
    if anchors and max_terms > 0:
        query_words = set().union(*(_arxiv_term_words(t) for t in terms)) if terms else set()
        chosen = next(
            (
                a
                for a in anchors
                if set().union(*(_arxiv_term_words(w) for w in a)) <= query_words
                or text_contains_term(list(terms), "".join(a))
            ),
            anchors[0],
        )
        if len(chosen) == 1 and (spaced := spaced_form(chosen[0], [" ".join(terms)])):
            chosen = spaced.split()  # the query already spells the joined anchor with spaces
        selected.append(" ".join(chosen))
        chosen_words = set().union(*(_arxiv_term_words(w) for w in chosen))
        chosen_key = compact_key(" ".join(chosen))
        terms = [t for t in terms if not _arxiv_term_words(t) <= chosen_words and compact_key(t) != chosen_key]
    selected.extend(terms[: max(0, max_terms - len(selected))])
    if not selected:
        raise ValueError(f"arXiv query has no content terms: {query!r}")
    clauses = [
        f'all:"{term.replace("-", " ")}"' if ("-" in term or " " in term) else f"all:{term}" for term in selected
    ]
    return quote_plus(" AND ".join(clauses), safe=":")


_ANCHOR_WORD_RE = re.compile(r"\w+")


def _anchor_words(text: str) -> set[str]:
    return set(_ANCHOR_WORD_RE.findall(text.casefold()))


def _anchor_search_query(query: str, anchor_terms: Iterable[str] | None) -> str:
    """Keep a domain anchor in the query actually sent to OpenAlex/S2.

    Same rule as ``literature_policy.anchor_queries``: unchanged when any anchor
    term's words all occur in the query, otherwise the first anchor is
    prefixed. Applied after ``_extract_search_keywords`` because that rewrite
    (non-ASCII questions) can drop the domain term.
    """
    anchors = [term.strip() for term in anchor_terms or () if _anchor_words(term)]
    if not anchors:
        return query
    words = _anchor_words(query)
    if any(_anchor_words(term) <= words or text_contains_term(query, term) for term in anchors):
        return query
    return f"{natural_form(anchors[0], anchors)} {query}"


def _parse_arxiv_feed(text: str) -> tuple[int, list[Paper]]:
    """Parse an arXiv Atom feed; return (raw entry count, normalized papers)."""
    root = ElementTree.fromstring(text)
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    entries = root.findall("atom:entry", ns)
    papers: list[Paper] = []
    for entry in entries:
        raw_id = entry.findtext("atom:id", default="", namespaces=ns).rstrip("/").rsplit("/", 1)[-1]
        # G1.5: identity is canonical (no version); the fetched version is
        # preserved in the URLs so full-text access stays pinned to exactly
        # what this record saw.
        arxiv_id = canonical_arxiv_id(raw_id)
        title = " ".join(entry.findtext("atom:title", default="", namespaces=ns).split())
        abstract = " ".join(entry.findtext("atom:summary", default="", namespaces=ns).split())
        authors = [n.text.strip() for n in entry.findall("atom:author/atom:name", ns) if n.text and n.text.strip()]
        if not arxiv_id or not title or not authors or len(abstract) < _MIN_ABSTRACT_LENGTH:
            continue
        published = entry.findtext("atom:published", default="", namespaces=ns)
        year = int(published[:4]) if published[:4].isdigit() else None
        papers.append(
            {
                "paper_id": f"arxiv:{arxiv_id}",
                "title": title,
                "authors": authors,
                "year": year,
                "doi": f"10.48550/arXiv.{arxiv_id}",
                "url": f"https://arxiv.org/abs/{raw_id}",
                "abstract": abstract,
                "cited_by_count": 0,
                "is_open_access": True,
                "source": "arxiv",
                "pdf_url": f"https://arxiv.org/pdf/{raw_id}.pdf",
                "publication_date": published[:10] or None,
            }
        )
    return len(entries), papers


class AcademicSearchService:
    """AcademicSearchService component."""

    _semantic_scholar_rate_lock = asyncio.Lock()
    _semantic_scholar_last_request_at: float | None = None

    def __init__(
        self,
        client: httpx.AsyncClient | None = None,
        *,
        download_url_validator=validate_public_http_url,
    ) -> None:
        settings = get_settings()
        self._owned_client = client is None
        self.client = client or httpx.AsyncClient(
            timeout=settings.academic_request_timeout,
            follow_redirects=False,
            trust_env=False,
            headers={"User-Agent": "AxiomAgent/0.1 (scholarly engine)"},
        )
        self.settings = settings
        self._download_url_validator = download_url_validator

    async def close(self) -> None:
        if self._owned_client:
            await self.client.aclose()

    async def search(self, topic: str, max_results: int) -> tuple[list[Paper], list[str]]:
        fetch_limit = min(max_results * _DOWNLOAD_VERIFY_OVERFETCH, _MAX_PROVIDER_PAGE_SIZE)
        papers = await self._search_openalex_with_retry(topic, fetch_limit)
        deduped = self._deduplicate(papers)
        verified = await self._verify_downloadable(deduped)
        return verified[:max_results], []

    async def search_all_sources(
        self, topic: str, max_results: int, *, anchor_terms: Iterable[str] | None = None
    ) -> tuple[list[Paper], list[str]]:
        """Return downloadable papers for the existing full-text pipeline.

        This public contract intentionally keeps its PDF gate. Counter-search
        uses :meth:`search_metadata_all_sources` so a paywalled or abstract-only
        paper can inform an absence claim without entering ingestion.
        """
        papers, warnings, _health = await self._search_all_sources(
            topic,
            max_results,
            require_downloadable=True,
            anchor_terms=anchor_terms,
        )
        return papers, warnings

    async def search_metadata_all_sources(
        self, topic: str, max_results: int, *, anchor_terms: Iterable[str] | None = None
    ) -> tuple[list[Paper], list[str], dict[str, Any]]:
        """Return scholarly metadata/abstracts without fetching document URLs.

        The health payload makes an absence conclusion reproducible: callers
        receive both the authored query and the query actually sent to each
        provider, plus provider-level success/failure information.
        """
        return await self._search_all_sources(topic, max_results, require_downloadable=False, anchor_terms=anchor_terms)

    async def search_downloadable_with_health(
        self, topic: str, max_results: int, *, anchor_terms: Iterable[str] | None = None
    ):
        """Keep the existing PDF gate and expose provider health to orchestration."""
        return await self._search_all_sources(topic, max_results, require_downloadable=True, anchor_terms=anchor_terms)

    async def _search_all_sources(
        self,
        topic: str,
        max_results: int,
        *,
        require_downloadable: bool,
        anchor_terms: Iterable[str] | None = None,
    ) -> tuple[list[Paper], list[str], dict[str, Any]]:
        from src.services.observability import log_external

        anchors = [term for term in anchor_terms or () if isinstance(term, str) and term.strip()]
        query = _anchor_search_query(await _extract_search_keywords(topic), anchors)
        fetch_limit = min(
            max_results * _DOWNLOAD_VERIFY_OVERFETCH if require_downloadable else max_results,
            _MAX_PROVIDER_PAGE_SIZE,
        )

        async def _timed(source: str, coro):
            started = monotonic()
            try:
                result = await coro
            except Exception as exc:
                log_external(
                    source,
                    "search",
                    status="error",
                    latency_ms=(monotonic() - started) * 1000,
                    error_type=type(exc).__name__,
                )
                raise
            log_external(
                source,
                "search",
                status="ok",
                latency_ms=(monotonic() - started) * 1000,
                results=len(result),
            )
            return result

        source_calls = [
            (
                "openalex",
                _timed(
                    "openalex", self._search_openalex_with_retry(query, fetch_limit, require_pdf=require_downloadable)
                ),
            ),
            (
                "semantic_scholar",
                _timed(
                    "semantic_scholar",
                    self._search_semantic_scholar(query, fetch_limit, require_pdf=require_downloadable),
                ),
            ),
            ("arxiv", _timed("arxiv", self._search_arxiv(query, fetch_limit, anchor_terms=anchors))),
        ]
        # Phase E is intentionally metadata-only and opt-in. It is not a
        # production ingestion path: no PDF/HTML request is possible here.
        if not require_downloadable and self.settings.web_discovery_metadata_enabled:
            source_calls.append(
                (
                    "crossref_web_metadata",
                    _timed("crossref_web_metadata", self._search_crossref_metadata(query, max_results)),
                )
            )
        results = await asyncio.gather(*(call for _source, call in source_calls), return_exceptions=True)
        papers: list[Paper] = []
        warnings: list[str] = []
        successful_sources: list[str] = []
        failed_sources: list[str] = []
        for (source, _call), result in zip(source_calls, results, strict=True):
            if isinstance(result, Exception):
                logger.warning("Academic source %s failed; continuing with remaining sources: %s", source, result)
                warnings.append(f"{source}: {result}")
                failed_sources.append(source)
            else:
                logger.info("academic_search_source_complete source=%s papers=%s", source, len(result))
                papers.extend(result)
                successful_sources.append(source)
        deduped = self._deduplicate(papers)
        result = await self._verify_downloadable(deduped) if require_downloadable else deduped
        limit = max_results * 3 if require_downloadable else max_results
        returned = result[:limit]
        health = {
            "requested_query": topic,
            "executed_query": query,
            "anchor_terms": anchors,
            "successful_sources": successful_sources,
            "failed_sources": failed_sources,
            "warnings": warnings,
            "result_count": len(returned),
        }
        return returned, warnings, health

    async def _search_crossref_metadata(self, query: str, max_results: int) -> list[Paper]:
        """Fetch only Crossref bibliographic metadata for opt-in Phase E discovery."""
        response = await self.client.get(
            _CROSSREF_WORKS_URL,
            params={"query.bibliographic": query, "rows": min(max_results, _CROSSREF_MAX_RESULTS)},
        )
        response.raise_for_status()
        items = response.json().get("message", {}).get("items", [])
        return [paper for item in items if isinstance(item, dict) and (paper := _crossref_paper(item)) is not None]

    async def verify_downloadable(self, papers: list[Paper]) -> list[Paper]:
        """Public wrapper over the production PDF check (metadata-first screening)."""
        return await self._verify_downloadable(papers)

    async def _verify_downloadable(self, papers: list[Paper]) -> list[Paper]:
        """Confirm each candidate's pdf_url actually serves a PDF, not a landing page.

        OpenAlex and Semantic Scholar both mark many publisher URLs as an "open
        access" PDF location that returns an HTML interstitial or paywall page
        when fetched directly instead of a file — measured on a real query: 22
        of 27 pdf_url-bearing candidates were HTML, not PDF. A present pdf_url
        field is not proof the paper is actually downloadable, only that a
        provider claims it might be — so this pipeline (built around full-text
        evidence) verifies with a real request before a paper reaches ranking.
        Only the first response chunk is read, so this never downloads a full
        PDF just to check it.
        """
        semaphore = asyncio.Semaphore(_DOWNLOAD_VERIFY_CONCURRENCY)

        async def check(paper: Paper) -> Paper | None:
            url = paper.get("pdf_url")
            if not isinstance(url, str) or not url:
                return None
            async with semaphore:
                try:
                    document = await fetch_public_document(
                        self.client,
                        url,
                        max_bytes=64 * 1024,
                        validator=self._download_url_validator,
                        first_chunk_only=True,
                    )
                    return paper if is_pdf_document(document.content, document.media_type) else None
                except (httpx.HTTPError, ValueError):
                    return None

        checked = await asyncio.gather(*(check(paper) for paper in papers))
        return [paper for paper in checked if paper is not None]

    async def _search_openalex_with_retry(
        self,
        topic: str,
        limit: int,
        *,
        require_pdf: bool = True,
        filter_value: str | None = None,
        stats: dict[str, Any] | None = None,
    ) -> list[Paper]:
        from src.services.observability import log_external

        max_retries = 2
        base_delay = 2.0

        for attempt in range(max_retries + 1):
            started = monotonic()
            try:
                papers = await self._search_openalex(
                    topic, limit, require_pdf=require_pdf, filter_value=filter_value, stats=stats
                )
                log_external(
                    "openalex",
                    "search",
                    status="ok",
                    latency_ms=(monotonic() - started) * 1000,
                    attempt=attempt + 1,
                    results=len(papers),
                )
                return papers
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                log_external(
                    "openalex",
                    "search",
                    status="retryable" if status in (429, *range(500, 600)) else "error",
                    latency_ms=(monotonic() - started) * 1000,
                    attempt=attempt + 1,
                    http_status=status,
                )
                if status == 429:
                    if attempt == max_retries:
                        raise OpenAlexRateLimitError(f"OpenAlex rate limit exceeded after {max_retries} retries.")
                    delay = base_delay * (2**attempt)
                    await asyncio.sleep(delay)
                elif status >= 500:
                    if attempt == max_retries:
                        raise OpenAlexServerError(f"OpenAlex server error ({status}) after {max_retries} retries.")
                    delay = base_delay * (2**attempt)
                    await asyncio.sleep(delay)
                else:
                    raise OpenAlexClientError(f"OpenAlex client error: {status}. Do not retry.")
            except (httpx.RequestError, httpx.TimeoutException) as exc:
                log_external(
                    "openalex",
                    "search",
                    status="retryable",
                    latency_ms=(monotonic() - started) * 1000,
                    attempt=attempt + 1,
                    error_type=type(exc).__name__,
                )
                if attempt == max_retries:
                    raise OpenAlexServerError(f"OpenAlex network error after {max_retries} retries: {exc}")
                delay = base_delay * (2**attempt)
                await asyncio.sleep(delay)
            except ValueError as exc:
                raise OpenAlexError(f"OpenAlex JSON parse error: {exc}")

    async def _search_openalex(
        self,
        topic: str,
        limit: int,
        *,
        require_pdf: bool = True,
        filter_value: str | None = None,
        stats: dict[str, Any] | None = None,
    ) -> list[Paper]:
        if filter_value:
            # Field-restricted filter query (no free-text ``search``).
            params: dict[str, str | int] = {"filter": filter_value, "per_page": limit}
        else:
            params = {"search": _sanitize_search_query(topic), "per_page": limit}
        openalex_email = self.settings.openalex_email.strip()
        if openalex_email and openalex_email.lower() != "your-email@example.com":
            params["mailto"] = openalex_email
        openalex_api_key = self.settings.openalex_api_key.strip()
        if openalex_api_key:
            params["api_key"] = openalex_api_key
        response = await self.client.get("https://api.openalex.org/works", params=params)
        response.raise_for_status()

        payload = response.json()
        results = payload.get("results", [])
        papers: list[Paper] = []
        for item in results:
            paper = _openalex_paper(item, require_pdf=require_pdf)
            if paper is not None:
                papers.append(paper)
        if stats is not None:
            stats["provider_total"] = (payload.get("meta") or {}).get("count")
            stats["returned"] = len(results)
            stats["kept"] = len(papers)
        return papers

    async def search_openalex_cooccurrence(
        self,
        pairs: Iterable[tuple[str, str]],
        limit: int,
        *,
        require_downloadable: bool,
    ) -> tuple[list[Paper], list[str], dict[str, Any]]:
        """Run one OpenAlex co-occurrence filter query per pair, sequentially.

        Uses the same retry/back-off as the normal OpenAlex search. A failed
        pair is recorded and does not stop the others. Every returned paper is
        tagged ``retrieval_strategy="cooccurrence"`` with the pair that found it.
        """
        papers: list[Paper] = []
        warnings: list[str] = []
        per_pair: list[dict[str, Any]] = []
        page = min(max(1, int(limit)), _MAX_PROVIDER_PAGE_SIZE)
        for a, b in pairs:
            filter_value = openalex_cooccurrence_filter(a, b)
            stats: dict[str, Any] = {}
            entry: dict[str, Any] = {"pair": [a, b], "filter": filter_value}
            try:
                found = await self._search_openalex_with_retry(
                    filter_value, page, require_pdf=require_downloadable, filter_value=filter_value, stats=stats
                )
            except Exception as exc:  # one failing pair must not hide the others
                logger.warning("OpenAlex co-occurrence query failed for %s: %s", filter_value, exc)
                warnings.append(f"openalex_cooccurrence {a} x {b}: {exc}")
                entry.update(status="error", error_type=type(exc).__name__, kept=0)
                per_pair.append(entry)
                continue
            if require_downloadable:
                found = await self._verify_downloadable(self._deduplicate(found))
            for paper in found:
                paper["retrieval_strategy"] = "cooccurrence"
                paper["cooccurrence_pair"] = [a, b]
            entry.update(status="ok", **stats, after_gate=len(found))
            per_pair.append(entry)
            papers.extend(found)
        deduped = self._deduplicate(papers)
        health = {
            "strategy": "cooccurrence",
            "requested_query": "; ".join(f"{e['pair'][0]} x {e['pair'][1]}" for e in per_pair),
            "executed_query": [e["filter"] for e in per_pair],
            "successful_sources": ["openalex"] if any(e["status"] == "ok" for e in per_pair) else [],
            "failed_sources": ["openalex"] if any(e["status"] == "error" for e in per_pair) else [],
            "warnings": warnings,
            "metadata_only": not require_downloadable,
            "pairs": per_pair,
            "result_count": len(deduped),
        }
        return deduped, warnings, health

    @classmethod
    async def _wait_for_semantic_scholar_slot(cls) -> None:
        async with cls._semantic_scholar_rate_lock:
            now = monotonic()
            if cls._semantic_scholar_last_request_at is not None:
                delay = _SEMANTIC_SCHOLAR_MIN_INTERVAL_SECONDS - (now - cls._semantic_scholar_last_request_at)
                if delay > 0:
                    await asyncio.sleep(delay)
            cls._semantic_scholar_last_request_at = monotonic()

    async def _search_semantic_scholar(self, query: str, limit: int, *, require_pdf: bool = True) -> list[Paper]:
        headers = {}
        if self.settings.semantic_scholar_api_key.strip():
            headers["x-api-key"] = self.settings.semantic_scholar_api_key.strip()
        response: httpx.Response
        for attempt in range(_SEMANTIC_SCHOLAR_MAX_RETRIES + 1):
            await self._wait_for_semantic_scholar_slot()
            response = await self.client.get(
                "https://api.semanticscholar.org/graph/v1/paper/search",
                params={
                    "query": query,
                    "limit": min(limit, 100),
                    "fields": "paperId,title,abstract,authors,year,externalIds,citationCount,openAccessPdf,url,publicationDate",
                },
                headers=headers,
            )
            if response.status_code != 429:
                response.raise_for_status()
                break

            retry_after = _retry_after_seconds(response.headers.get("Retry-After"))
            computed_delay = (
                retry_after if retry_after is not None else (_SEMANTIC_SCHOLAR_MIN_INTERVAL_SECONDS * (2**attempt))
            )
            delay = max(computed_delay, _SEMANTIC_SCHOLAR_MIN_INTERVAL_SECONDS)
            async with self._semantic_scholar_rate_lock:
                self._semantic_scholar_last_request_at = monotonic() + delay
            if attempt == _SEMANTIC_SCHOLAR_MAX_RETRIES:
                logger.warning(
                    "Semantic Scholar rate-limited request after %s retries; continuing with other sources.",
                    _SEMANTIC_SCHOLAR_MAX_RETRIES,
                )
                response.raise_for_status()
            logger.warning(
                "Semantic Scholar rate-limited request; retrying in %.2f seconds (attempt %s/%s).",
                delay,
                attempt + 1,
                _SEMANTIC_SCHOLAR_MAX_RETRIES,
            )
            await asyncio.sleep(delay)

        papers: list[Paper] = []
        for item in response.json().get("data", []):
            paper = _semantic_scholar_paper(item, require_pdf=require_pdf)
            if paper is not None:
                papers.append(paper)
        return papers

    async def _arxiv_get(self, search_query: str, limit: int, deadline: float) -> httpx.Response:
        """GET one arXiv feed through the process-wide gate, retrying transient failures.

        406/429/503 and httpx timeouts are retried up to ``_ARXIV_MAX_ATTEMPTS``
        times; Retry-After is honoured, otherwise exponential backoff. Every
        attempt takes an exclusive gate slot and is bounded by ``deadline``.
        The last failure is raised (never an empty result) so the provider
        lands in ``failed_sources``.
        """
        url = f"{_ARXIV_API_URL}?search_query={search_query}&start=0&max_results={min(limit, 50)}"
        gate = _ARXIV_THROTTLE
        last_error: Exception | None = None
        for attempt in range(1, _ARXIV_MAX_ATTEMPTS + 1):
            try:
                async with gate.slot(deadline):
                    retry_after: float | None = None
                    request_timeout = max(0.1, min(self.settings.academic_request_timeout, deadline - gate.now()))
                    try:
                        response = await self.client.get(
                            url,
                            headers={"Accept": "application/atom+xml, application/xml"},
                            timeout=request_timeout,
                        )
                    except httpx.TimeoutException as exc:
                        gate.record_failure()
                        if attempt == _ARXIV_MAX_ATTEMPTS:
                            raise
                        last_error = exc
                        reason = type(exc).__name__
                    except httpx.HTTPError:
                        gate.record_failure()
                        raise
                    else:
                        if response.status_code not in _ARXIV_RETRYABLE_STATUS:
                            if response.status_code >= 500:
                                gate.record_failure()
                            else:
                                gate.record_success()
                            response.raise_for_status()
                            return response
                        gate.record_failure()
                        if attempt == _ARXIV_MAX_ATTEMPTS:
                            response.raise_for_status()
                        reason = f"HTTP {response.status_code}"
                        retry_after = _retry_after_seconds(response.headers.get("Retry-After"))
                        last_error = httpx.HTTPStatusError(reason, request=response.request, response=response)
                    delay = (
                        min(retry_after, _ARXIV_MAX_RETRY_AFTER_SECONDS)
                        if retry_after is not None
                        else _ARXIV_RETRY_BACKOFF_SECONDS * (2 ** (attempt - 1))
                    )
                    # Deferring the shared gate makes concurrent callers back off too.
                    gate.defer(delay)
            except ArxivDeadlineError as exc:
                raise exc from last_error
            logger.warning(
                "arXiv request failed (%s); retrying in >= %.1fs (attempt %s/%s).",
                reason,
                delay,
                attempt,
                _ARXIV_MAX_ATTEMPTS,
            )
        raise AssertionError("unreachable")  # pragma: no cover

    async def _search_arxiv(self, query: str, limit: int, *, anchor_terms: Iterable[str] | None = None) -> list[Paper]:
        deadline = _ARXIV_THROTTLE.now() + _ARXIV_THROTTLE.call_deadline
        search_query = _arxiv_search_query(query, _ARXIV_MAX_QUERY_TERMS, anchor_terms=anchor_terms)
        response = await self._arxiv_get(search_query, limit, deadline)
        _entry_count, papers = _parse_arxiv_feed(response.text)
        return papers

    async def openalex_referenced_works(self, work_id: str) -> list[str]:
        """Backward snowball: the OpenAlex IDs a seed paper cites."""
        response = await self.client.get(
            f"https://api.openalex.org/works/{work_id}",
            params=self._openalex_base_params(),
        )
        response.raise_for_status()
        referenced = response.json().get("referenced_works") or []
        return [ref.rsplit("/", 1)[-1] for ref in referenced if str(ref).rsplit("/", 1)[-1]]

    async def openalex_works_by_ids(self, work_ids: list[str], limit: int) -> list[Paper]:
        """Fetch metadata for a batch of OpenAlex work IDs.

        The ``ids.openalex`` filter ORs values with ``|``, and OpenAlex rejects
        filters longer than 50 values (measured live: a 100-id request returns
        400), so the batch is requested in fixed-size chunks.
        """
        ids = [work_id for work_id in work_ids if _OPENALEX_WORK_ID_RE.fullmatch(work_id)][:limit]
        papers: list[Paper] = []
        for start in range(0, len(ids), _OPENALEX_FILTER_OR_MAX):
            chunk = ids[start : start + _OPENALEX_FILTER_OR_MAX]
            params = self._openalex_base_params()
            params["filter"] = f"ids.openalex:{'|'.join(chunk)}"
            params["per-page"] = len(chunk)
            response = await self.client.get("https://api.openalex.org/works", params=params)
            response.raise_for_status()
            for item in response.json().get("results", []):
                paper = _openalex_paper(item)
                if paper is not None:
                    papers.append(paper)
        return papers

    async def semantic_scholar_citations(self, paper_id: str, limit: int) -> list[Paper]:
        """Forward snowball: papers citing this S2 paper (raw S2 id, no prefix)."""
        headers = {}
        if self.settings.semantic_scholar_api_key.strip():
            headers["x-api-key"] = self.settings.semantic_scholar_api_key.strip()
        for attempt in range(_SEMANTIC_SCHOLAR_MAX_RETRIES + 1):
            await self._wait_for_semantic_scholar_slot()
            response = await self.client.get(
                f"https://api.semanticscholar.org/graph/v1/paper/{paper_id}/citations",
                params={
                    "limit": min(limit, 100),
                    "fields": "paperId,title,abstract,authors,year,externalIds,citationCount,openAccessPdf,url,publicationDate",
                },
                headers=headers,
            )
            if response.status_code != 429:
                break
            retry_after = _retry_after_seconds(response.headers.get("Retry-After"))
            computed_delay = (
                retry_after if retry_after is not None else (_SEMANTIC_SCHOLAR_MIN_INTERVAL_SECONDS * (2**attempt))
            )
            delay = max(computed_delay, _SEMANTIC_SCHOLAR_MIN_INTERVAL_SECONDS)
            async with self._semantic_scholar_rate_lock:
                self._semantic_scholar_last_request_at = monotonic() + delay
            if attempt == _SEMANTIC_SCHOLAR_MAX_RETRIES:
                logger.warning("Semantic Scholar citations rate-limited; continuing without forward edges.")
                return []
            await asyncio.sleep(delay)
        response.raise_for_status()
        papers: list[Paper] = []
        for row in response.json().get("data", []):
            paper = _semantic_scholar_paper(row.get("citingPaper") or {})
            if paper is not None:
                papers.append(paper)
        return papers

    def _openalex_base_params(self) -> dict[str, str | int]:
        params: dict[str, str | int] = {}
        openalex_email = self.settings.openalex_email.strip()
        if openalex_email and openalex_email.lower() != "your-email@example.com":
            params["mailto"] = openalex_email
        openalex_api_key = self.settings.openalex_api_key.strip()
        if openalex_api_key:
            params["api_key"] = openalex_api_key
        return params

    @staticmethod
    def _deduplicate(papers: Iterable[Paper]) -> list[Paper]:
        """Execute deduplicate."""
        titled = [paper for paper in papers if paper.get("title")]
        # Phase E metadata discovery may only know a title/DOI; such records
        # stay visible. Identity = shared normalized DOI OR shared
        # order-preserving normalized title (order matters: "Alpha improves
        # Beta" and "Beta improves Alpha" are different works).
        return [merge_paper_records(group) for group in group_same_works(titled)]


def merge_paper_records(group: list[Paper]) -> Paper:
    """One canonical record for duplicate records of a single work.

    The best-quality record (non-preprint, has DOI, richer abstract) is the
    base; the longest abstract and any missing DOI are filled from the other
    records, and every provider id is kept in ``merged_paper_ids``.
    """
    best = max(group, key=_paper_record_quality)
    if len(group) == 1:
        return best
    merged: Paper = dict(best)  # type: ignore[assignment]
    richest = max(group, key=lambda p: len(str(p.get("abstract") or "")))
    if len(str(richest.get("abstract") or "")) > len(str(merged.get("abstract") or "")):
        merged["abstract"] = richest["abstract"]
    if not merged.get("doi"):
        merged["doi"] = next((p["doi"] for p in group if p.get("doi")), merged.get("doi"))
    # Every distinct DOI of the work (preprint + journal version) stays visible.
    dois: list[str] = []
    for p in group:
        for d in [p.get("doi"), *(p.get("merged_dois") or [])]:
            if normalized_doi(d) and normalized_doi(d) not in [normalized_doi(x) for x in dois]:
                dois.append(str(d))
    if len(dois) > 1:
        merged["merged_dois"] = dois
    ids: list[str] = []
    for p in group:
        for pid in [p.get("paper_id"), *(p.get("merged_paper_ids") or [])]:
            if pid and str(pid) not in ids:
                ids.append(str(pid))
    merged["merged_paper_ids"] = ids
    merged["cited_by_count"] = max(int(p.get("cited_by_count") or 0) for p in group)
    return merged


def _paper_record_quality(paper: Paper) -> tuple[int, int, int, int]:
    """Execute paper record quality."""
    doi = str(paper.get("doi") or "").lower()
    url = str(paper.get("url") or "").lower()
    source = str(paper.get("source") or "").lower()
    is_preprint = (
        "preprints.org" in url
        or "arxiv.org" in url
        or doi.startswith("10.20944/preprints")
        or doi.startswith("10.48550/arxiv")
        or source == "arxiv"
    )
    return (
        int(not is_preprint),
        int(bool(doi)),
        len(str(paper.get("abstract") or "")),
        int(paper.get("cited_by_count") or 0),
    )


def rank_papers(
    papers: list[Paper],
    queries: str | list[str],
    limit: int,
    *,
    required_terms: list[str] | None = None,
    excluded_terms: list[str] | None = None,
) -> list[RankedPaper]:
    """Execute rank papers."""
    raw_queries = [queries] if isinstance(queries, str) else queries
    query_tokens: list[tuple[set[str], bool]] = []
    for query in raw_queries:
        tokens = _tokens(str(query))
        if not tokens:
            continue
        subject_tokens = tokens - _RANKING_STOPWORDS
        query_tokens.append((subject_tokens or tokens, bool(subject_tokens)))
    if not query_tokens:
        return []

    required_token_sets = [_tokens(term) for term in required_terms or []]
    required_token_sets = [tokens for tokens in required_token_sets if tokens]
    excluded_token_sets = [_tokens(term) for term in excluded_terms or []]
    excluded_token_sets = [tokens for tokens in excluded_token_sets if tokens]

    current_year = datetime.now().year
    scored: list[tuple[float, Paper]] = []
    for paper in papers:
        title_tokens = _tokens(paper.get("title") or "")
        abstract_tokens = _tokens(paper.get("abstract") or "")
        paper_tokens = title_tokens | abstract_tokens
        if required_token_sets and not any(tokens <= paper_tokens for tokens in required_token_sets):
            continue
        if any(tokens <= paper_tokens for tokens in excluded_token_sets):
            continue
        lexical_scores: list[float] = []
        for tokens, has_subject_tokens in query_tokens:
            overlap = tokens & paper_tokens
            required_overlap = min(2, len(tokens)) if has_subject_tokens else 1
            if has_subject_tokens and len(overlap) < required_overlap:
                continue
            title_overlap = len(tokens & title_tokens) / max(1, len(tokens))
            abstract_overlap = len(tokens & abstract_tokens) / max(1, len(tokens))
            lexical_scores.append(0.4 * title_overlap + 0.35 * abstract_overlap)
        if not lexical_scores:
            continue

        raw_year = paper.get("year")
        try:
            year_val = int(raw_year) if raw_year is not None else None
        except (ValueError, TypeError):
            year_val = None
        age = max(0, current_year - year_val) if year_val else 20
        recency = max(0.0, 1 - age / 20)

        raw_cites = paper.get("cited_by_count")
        try:
            cites_val = max(0, int(raw_cites)) if raw_cites is not None else 0
        except (ValueError, TypeError):
            cites_val = 0
        citations = min(1.0, math.log1p(cites_val) / math.log(1001))
        subquery_coverage = len(lexical_scores) / len(query_tokens)
        score = max(lexical_scores) + 0.05 * subquery_coverage + 0.1 * recency + 0.1 * citations
        scored.append((score, paper))

    def _sort_key(item: tuple[float, Paper]):
        s, p = item
        try:
            c = int(p.get("cited_by_count") or 0)
        except (ValueError, TypeError):
            c = 0
        try:
            y = int(p.get("year") or 0)
        except (ValueError, TypeError):
            y = 0
        return (-s, -c, -y)

    scored.sort(key=_sort_key)
    return [
        {**paper, "relevance_score": round(score, 4), "rank": index}
        for index, (score, paper) in enumerate(scored[:limit], start=1)
    ]
