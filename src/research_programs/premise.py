"""Premise check of a mission objective: known theoretical results, premise searches, claim flags.

Topic-agnostic by construction: queries are templates over the advisor's core concepts and
the claim check is a structured comparison against the results' incompatible concepts.
"""

import re

from src.research_programs import prose_attribution
from src.services.term_variants import term_tokens, text_contains_term

# Generic templates for searching theoretical results that constrain a question.
PREMISE_QUERY_TEMPLATES = (
    "{concepts} impossibility",
    "{concepts} incompatibility theorem",
    "{concepts} necessary conditions",
)
MAX_PREMISE_CONCEPTS = 3

# A claim "asserts the combination" when it names every incompatible concept together with
# a joint-attainment cue.
JOINT_CUE_RE = re.compile(
    r"\b(simultaneous(ly)?|jointly|joint|both|concurrent(ly)?|at the same time|together|all of|"
    r"as well as|while (also )?(satisfy\w*|achiev\w*|maintain\w*|preserv\w*|optimi[sz]\w*))\b",
    re.IGNORECASE,
)


MAX_PREMISE_ATTEMPTS = 2


def is_output_contract_error(exc):
    """True when the model answered but its assessment broke the output contract (parse/schema
    validation), as opposed to a provider, configuration or network failure."""
    from pydantic import ValidationError

    from src.services.structured_output import StructuredOutputError
    from src.services.structured_output.base import ModeUnavailableError

    if isinstance(exc, ModeUnavailableError):
        return False
    return isinstance(exc, (StructuredOutputError, ValidationError))


def degraded_assessment(error):
    """Questionable premise with an explanation, used when the check produced no valid assessment.

    No theoretical result and no reframe are invented: the objective is studied as posed.
    """
    return {
        "core_concepts": [],
        "known_theoretical_results": [],
        "premise_status": "questionable",
        "explanation": (
            f"The premise check did not return a valid assessment ({error}); no known result was stated, so "
            "the premise is recorded as questionable and the objective is studied as posed, without a reframe."
        ),
        "suggested_reframe": "",
        "reframe_link": "",
        "reframe_question_type": None,
        "assessment_degraded": True,
        "degraded_reason": str(error)[:200],
    }


def premise_queries(core_concepts):
    concepts = " ".join(
        " ".join(str(c).split()) for c in (core_concepts or [])[:MAX_PREMISE_CONCEPTS] if str(c).strip()
    )
    if not concepts:
        return []
    present = {w.casefold() for w in concepts.split()}
    out = []
    for template in PREMISE_QUERY_TEMPLATES:
        # A concept that already carries a template word must not yield "... impossibility impossibility".
        suffix = [w for w in template.replace("{concepts}", "").split() if w.casefold() not in present]
        out.append(" ".join([concepts, *suffix]))
    return list(dict.fromkeys(out))


def _mentions(text, concept):
    words = set(re.findall(r"\w+", text.casefold()))
    parts = set(re.findall(r"\w+", concept.casefold()))
    return bool(parts) and (parts <= words or text_contains_term(term_tokens(text), concept))


def flag_claim_conflicts(claims, assessment):
    """Flag (never delete) claims asserting a combination a stated result marks as incompatible."""
    if not assessment or assessment.get("premise_status") == "sound":
        return []
    flags = []
    for claim in claims or []:
        text = str(claim.get("text") or "")
        if not text or not JOINT_CUE_RE.search(text):
            continue
        for i, result in enumerate(assessment.get("known_theoretical_results") or [], 1):
            concepts = [c for c in result.get("incompatible_concepts") or [] if str(c).strip()]
            matched = [c for c in concepts if _mentions(text, c)]
            # Two or more of the incompatible concepts asserted jointly is enough to flag.
            if len(matched) >= 2:
                flags.append(
                    {
                        "claim_id": claim.get("claim_id"),
                        "claim_text": text,
                        "supporting_paper_ids": list(claim.get("supporting_paper_ids") or []),
                        "result_number": i,
                        "result_statement": result.get("statement"),
                        "incompatible_concepts": concepts,
                        "matched_concepts": matched,
                        "flag": "asserts_combination_marked_incompatible_by_premise_result",
                    }
                )
                break
    return flags


def premise_papers(evidence):
    """Retrieved premise-search papers whose abstract quote was validated as stating a theoretical result."""
    return [p for p in (evidence or {}).get("papers") or [] if p.get("relation") == "states_theoretical_result"]


def reference_papers(state):
    """Papers retrieved for this program that prose may name: assessed literature + validated premise papers."""
    from src.research_programs.manuscript import _literature, _premise_excerpt  # lazy: manuscript imports this module

    refs = _literature({"state": state})
    known = {r["id"] for r in refs}
    for p in premise_papers(state.get("premise_evidence")):
        if p.get("paper_id") and p["paper_id"] not in known:
            refs.append(
                {
                    "id": p["paper_id"],
                    "title": p.get("title"),
                    "authors": p.get("authors") or [],
                    "year": p.get("year"),
                    "abstract_excerpt": _premise_excerpt(p),
                }
            )
    return refs


def summary(state, objective=None):
    """Program-level premise record for the report; None when no assessment was made."""
    assessment = state.get("premise_assessment")
    if not assessment:
        return None
    evidence = state.get("premise_evidence") or {}
    found = premise_papers(evidence)
    flags = [f for c in state.get("cycles", []) for f in c.get("premise_claim_flags", []) or []]
    status = assessment.get("premise_status")
    # Advisor prose may name authors or papers from background knowledge; only retrieved papers may be named.
    raw = assessment
    assessment, unverified = prose_attribution.sanitize_premise(
        assessment, reference_papers(state), allowed_texts=[objective]
    )
    out = {
        **assessment,
        "unverified_attributions": unverified,
        "premise_queries": state.get("premise_queries", []),
        "premise_search_status": evidence.get("status", "not_run"),
        "retrieved_papers": found,
        "related_papers": [p for p in evidence.get("papers") or [] if p.get("relation") != "states_theoretical_result"],
        "theoretical_literature_found": bool(found),
        "result_confirmation": "confirmed_by_retrieved_literature"
        if found
        else "not_confirmed_by_retrieved_literature",
        "flagged_claims": flags,
    }
    if unverified:
        out["advisor_original"] = {
            k: raw.get(k) for k in ("explanation", "known_theoretical_results", "suggested_reframe", "reframe_link")
        }
    if status != "sound" and assessment.get("assessment_degraded"):
        out["user_statement"] = (
            f"The premise of the original objective could not be assessed reliably: {assessment.get('explanation')}"
        )
    elif status != "sound":
        cited = ", ".join(f"[{p['paper_id']}]" for p in found)
        literature = (
            f"Retrieved papers stating such a result: {cited}."
            if found
            else "The stated result is not confirmed by retrieved literature: no retrieved paper was validated as "
            "a theoretical paper stating it (advisor background knowledge only)."
        )
        results = " ".join(
            f"({i}) {r.get('statement')} Implication: {r.get('implication_for_question')}"
            for i, r in enumerate(assessment.get("known_theoretical_results") or [], 1)
        )
        out["user_statement"] = (
            f"The original objective was assessed as {status.replace('_', '-')}: {assessment.get('explanation')} "
            f"Known theoretical results: {results} {literature} "
            f"Reframed question: {assessment.get('suggested_reframe')} "
            f"Link to the stated result(s): {assessment.get('reframe_link')}"
        )
    return out
