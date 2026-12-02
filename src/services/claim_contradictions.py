"""Contradiction detection between research claims (improvement plan G5.3).

Real reading behaviour #6: papers disagree, and a synthesis that silently
averages opposing findings is worse than one that names the disagreement.

This module pairs claims from the SAME corpus that take opposite stances on
a shared subject. It is deliberately lexicon-based and deterministic (the
improvement plan's anti-scope forbids free agents): every flagged pair cites
its own texts and supporting paper ids, so a reviewer can overrule it —
a missed nuance costs nothing, an invented contradiction would.

A pair is reported only when ALL hold:
- both claims are valid;
- they share at least one subject token (generic ML words never count);
- one carries positive-evidence language and the other negative-evidence
  language about that subject.
"""

from __future__ import annotations

import re

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9\-]{2,}")

_GENERIC = frozenset(
    {
        "the",
        "and",
        "with",
        "for",
        "from",
        "this",
        "that",
        "these",
        "those",
        "study",
        "studies",
        "analysis",
        "results",
        "result",
        "paper",
        "method",
        "methods",
        "approach",
        "model",
        "models",
        "dataset",
        "datasets",
        "performance",
        "experiment",
        "experiments",
        "shows",
        "showed",
        "shown",
        "authors",
        "report",
        "reported",
        "findings",
        "finding",
        "evidence",
        "when",
        "while",
        "however",
        "although",
        "compared",
        "using",
        "based",
        "their",
        "our",
        "its",
        "was",
        "were",
        "are",
        "than",
        "over",
        "into",
    }
)

#: Language asserting a positive finding about the subject.
POSITIVE_MARKERS = (
    "outperforms",
    "outperform",
    "improves",
    "improved",
    "improvement",
    "significantly better",
    "superior",
    "higher accuracy",
    "increases",
    "increased",
    "achieves higher",
    "surpasses",
    "gains",
    "effective",
)

#: Language asserting a null or negative finding about the subject. Phrases
#: are kept long ("no significant improvement") so scrubbing them before the
#: positive pass cannot leave a bare positive word behind.
NEGATIVE_MARKERS = (
    "no significant improvement",
    "no significant",
    "not significantly",
    "fails to",
    "failed to",
    "does not improve",
    "did not improve",
    "no improvement",
    "no clear",
    "underperforms",
    "lower accuracy",
    "decreases",
    "decreased",
    "worse",
    "comparable performance",
    "similar performance",
    "no advantage",
    "remains challenging",
    "struggles",
)


def _tokens(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall(str(text).casefold())}


def _subject_terms(text: str) -> set[str]:
    return _tokens(text) - _GENERIC


def _stance(text: str) -> str | None:
    lowered = str(text).casefold()
    has_negative = any(marker in lowered for marker in NEGATIVE_MARKERS)
    if has_negative:
        # Negated phrases contain positive words ("no significant IMPROVEMENT");
        # scrub the negations first so they cannot read as affirmative findings.
        scrubbed = lowered
        for marker in NEGATIVE_MARKERS:
            scrubbed = scrubbed.replace(marker, " ")
        has_positive = any(marker in scrubbed for marker in POSITIVE_MARKERS)
        return None if has_positive else "negative"
    has_positive = any(marker in lowered for marker in POSITIVE_MARKERS)
    return "positive" if has_positive else None


def find_contradictions(claims: list[dict], *, max_results: int = 10) -> list[dict[str, object]]:
    """Pair valid claims taking opposite stances on a shared subject.

    Args:
        claims: claim dictionaries; only ``validation_status == "valid"`` survive.
        max_results: hard ceiling on returned pairs.  The current contract is
            "up to N pairs", so early-exit is safe.  If a future caller needs
            ranking, remove the early-exit and sort before slicing.
    """
    valid = [c for c in claims if c.get("validation_status") == "valid" and str(c.get("text") or "").strip()]
    stanced = [(claim, stance) for claim in valid if (stance := _stance(claim["text"]))]
    contradictions: list[dict[str, object]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for index, (first, first_stance) in enumerate(stanced):
        # Early-exit: once we have enough, stop scanning.
        if len(contradictions) >= max_results:
            break
        for second, second_stance in stanced[index + 1 :]:
            if len(contradictions) >= max_results:
                break
            if first_stance == second_stance:
                continue
            shared = _subject_terms(first["text"]) & _subject_terms(second["text"])
            if not shared:
                continue
            pair_key = tuple(sorted([str(first.get("claim_id")), str(second.get("claim_id"))]))
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)
            contradictions.append(
                {
                    "subject_terms": sorted(shared)[:6],
                    "claim_a": {
                        "claim_id": first.get("claim_id"),
                        "text": first["text"],
                        "supporting_paper_ids": list(first.get("supporting_paper_ids") or []),
                        "stance": first_stance,
                    },
                    "claim_b": {
                        "claim_id": second.get("claim_id"),
                        "text": second["text"],
                        "supporting_paper_ids": list(second.get("supporting_paper_ids") or []),
                        "stance": second_stance,
                    },
                }
            )
    return contradictions
