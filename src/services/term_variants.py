"""Generic spelling variants of domain terms (no topic-specific lists).

A domain term such as a dataset name can be written joined ("creditcard"),
spaced ("credit card"), hyphenated ("credit-card"), with underscores
("credit_card") or in CamelCase ("CreditCard"). These helpers compare terms
and texts on a *compact key* (CamelCase split, case folded, separators
removed) so that every form matches every other form, and derive a natural
spaced form when one is available.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

# lower->Upper ("creditCard") and ACRONYM->Word ("XMLParser") boundaries.
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
# Letters/digits only: "_" and "-" are separators.
_TOKEN = re.compile(r"[^\W_]+")
# A joined term may be split over at most this many text tokens.
MAX_SPLIT_PARTS = 4


def split_camel(text: str) -> str:
    return _CAMEL.sub(" ", str(text or ""))


def term_tokens(text: str) -> list[str]:
    """Case-folded tokens with CamelCase split and ``-``/``_``/space as separators."""
    return [t.casefold() for t in _TOKEN.findall(split_camel(text))]


def compact_key(term: str) -> str:
    return "".join(term_tokens(term))


def _runs(tokens: list[str], max_len: int) -> Iterable[tuple[int, int, str]]:
    for i in range(len(tokens)):
        joined = ""
        for j in range(i, min(len(tokens), i + max_len)):
            joined += tokens[j]
            yield i, j + 1, joined


def text_contains_term(text: str | list[str], term: str) -> bool:
    """True when ``term`` occurs in ``text`` in any joined/spaced/hyphen/CamelCase form.

    Two rules, either suffices:
    * every token of the term occurs in the text (the original word-subset rule);
    * the term's compact key equals a run of 1..N consecutive text tokens joined,
      which covers "creditcard" vs "credit card" in both directions.
    """
    plain_term = set(re.findall(r"\w+", str(term).casefold()))
    if not plain_term:
        return False
    if isinstance(text, str) and plain_term <= set(re.findall(r"\w+", text.casefold())):
        return True
    tokens = text if isinstance(text, list) else term_tokens(text)
    parts = term_tokens(term)
    if not parts:
        return False
    if isinstance(text, list) and set(parts) <= set(tokens):
        return True
    key = "".join(parts)
    max_len = max(len(parts), MAX_SPLIT_PARTS)
    return any(joined == key for _, _, joined in _runs(tokens, max_len) if len(joined) <= len(key))


def spaced_form(term: str, texts: Iterable[str] = ()) -> str | None:
    """A natural multi-word spelling of ``term``, or None.

    Derived from the term itself (hyphen, underscore, space) or, for a
    joined single token, from a run of 2..N consecutive words in ``texts``
    whose concatenation equals it (e.g. "Credit card fraud" for "creditcard").
    """
    plain = _TOKEN.findall(str(term or "").casefold())
    if len(plain) >= 2:
        return " ".join(plain)
    if not plain:
        return None
    key = compact_key(term)
    for text in texts:
        tokens = term_tokens(text)
        for i, j, joined in _runs(tokens, MAX_SPLIT_PARTS):
            if j - i >= 2 and joined == key:
                return " ".join(tokens[i:j])
    return None


def natural_form(term: str, terms: Iterable[str] = ()) -> str:
    """Prefer a spaced spelling of ``term`` found among ``terms`` (or its hyphen/underscore split).

    CamelCase is matched but never rewritten here ("TabPFN" stays as given).
    """
    key = compact_key(term)
    for other in terms:
        plain = _TOKEN.findall(str(other).casefold())
        if compact_key(other) == key and len(plain) > 1:
            return " ".join(plain)
    derived = spaced_form(term)
    return derived or term.strip()


def collapse_variants(terms: Iterable[str]) -> list[str]:
    """One entry per compact key, in first-seen order, using the natural spaced form."""
    terms = [str(t) for t in terms or () if compact_key(str(t))]
    out: list[str] = []
    seen: set[str] = set()
    for term in terms:
        key = compact_key(term)
        if key in seen:
            continue
        seen.add(key)
        out.append(natural_form(term, terms))
    return out
