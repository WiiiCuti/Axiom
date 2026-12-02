"""Bounded retrieval policy for program jobs with an explicit scientific domain.

This policy selects candidates for evaluation; it never certifies relevance or gaps.
Ordinary reviews, and older checkpoints without context, keep their existing policy.
"""

import re

from src.agents.prompts.relevance import normalise_quote_text as _normalise_quote_text
from src.services.academic_search import group_same_works, rank_papers
from src.services.term_variants import natural_form, term_tokens, text_contains_term

# System-wide defaults — restored to pre-pilot values.  Pilot programs override
# these through literature_context stored per-cycle in the program state.
DEFAULT_MIN_EMBEDDING_SCORE = 0.4
DEFAULT_REQUIRED_SUPPORTING = 2


_GENERIC_METHOD_TERMS = frozenset(
    {
        "kernel methods",
        "ensemble learning",
        "non-linear classification",
        "non-linear decision boundaries",
        "machine learning",
        "deep learning",
        "supervised learning",
        "classification algorithms",
        "feature selection",
    }
)


def words(text):
    return set(re.findall(r"\w+", text.casefold()))


def domain_terms(state):
    return [t.strip() for t in (state.get("literature_context") or {}).get("domain_terms", []) if words(t)]


def in_domain(text, terms):
    if isinstance(text, dict):
        text = f"{text.get('title') or ''} {text.get('abstract') or ''}"
    specific_terms = [t for t in terms if t.strip().casefold() not in _GENERIC_METHOD_TERMS]
    effective_terms = specific_terms or terms
    # Joined/spaced/hyphen/underscore/CamelCase forms all match (term_variants).
    text = str(text or "")
    tokens = term_tokens(text)
    return any(
        words(term) and (words(term) <= words(text) or text_contains_term(tokens, term)) for term in effective_terms
    )


def anchor_queries(queries, terms):
    """Prefix the first domain term to queries that lack every domain term.

    The prefix uses a natural spaced spelling of the first term when the term
    list carries one (e.g. "credit card" for "creditcard").
    """
    if not terms:
        return queries
    prefix = natural_form(terms[0], terms)
    return list(dict.fromkeys(q if in_domain(q, terms) else f"{prefix} {q}" for q in queries))


# A comparative question ("does A outperform B on D") is retrieved as before: every sub-query is
# anchored on the dataset/domain terms and the co-occurrence strategy pairs the dataset with its
# aliases. A mechanism question ("how does hyperparameter H of method M affect property P") is
# mostly answered by studies of M and P on any data, so its primary sub-queries target the method
# and the property WITHOUT the dataset term; dataset-anchored and co-occurrence queries still run
# as a secondary, smaller share. Purposes are recorded per sub-query for diagnostics.
RETRIEVAL_PURPOSES = ("method_property", "dataset_anchored", "cooccurrence", "premise")
MECHANISM_MIN_PRIMARY = 3
MECHANISM_MAX_SECONDARY = 2
MAX_FOCUS_TERMS = 4
_DATASET_NOUN = r"(?:dataset|data\s*set|benchmark|database|corpus|data|collection)"
_DATASET_LEAD = r"(?:(?:on|using|for|with|in|from|of|over|against)\s+)?(?:the\s+)?"


def _clean_terms(values):
    return list(dict.fromkeys(str(t).strip() for t in values or [] if words(str(t))))[:MAX_FOCUS_TERMS]


def question_focus(state):
    """Method and property terms of the question: {"method": [...], "property": [...]}.

    Planner output (state["question_focus"]) wins; otherwise the program context supplies method
    terms (literature_context.method_terms) and the premise core concepts stand in for both.
    """
    focus = state.get("question_focus") or {}
    ctx = state.get("literature_context") or {}
    method = _clean_terms(focus.get("method")) or _clean_terms(ctx.get("method_terms"))
    prop = _clean_terms(focus.get("property"))
    concepts = _clean_terms(ctx.get("premise_concepts"))
    if not method and concepts:
        method = concepts[:1]
    if not prop and concepts:
        prop = [c for c in concepts if c.casefold() not in {m.casefold() for m in method}]
    return {"method": method, "property": prop}


def dataset_terms(state):
    """Domain terms that identify the dataset: every domain term that is not a method focus term."""
    terms = domain_terms(state)
    methods = {m.casefold() for m in question_focus(state)["method"]}
    kept = [t for t in terms if t.casefold() not in methods]
    return kept or terms[:1]


def strip_dataset_terms(text, terms):
    """Remove dataset mentions ("on the <term> dataset") from a query; the text is left unchanged
    when nothing would remain."""
    out = str(text or "")
    for term in terms:
        forms = {term.strip(), natural_form(term, terms), term.replace(" ", "")}
        for form in sorted((f for f in forms if f), key=len, reverse=True):
            pattern = _DATASET_LEAD + r"\b" + re.escape(form) + r"(?:'s)?\b(?:\s+" + _DATASET_NOUN + r")?"
            out = re.sub(pattern, " ", out, flags=re.IGNORECASE)
    out = re.sub(r"\s+([?.,;:])", r"\1", " ".join(out.split())).strip(" ,;:")
    return out if words(out) else str(text or "")


def mechanism_ranking_query(question, state):
    """Embedding ranking text for a mechanism question: the question without its dataset mention,
    followed by the method and property terms."""
    focus = question_focus(state)
    base = strip_dataset_terms(question, dataset_terms(state))
    extra = [t for t in [*focus["method"], *focus["property"]] if not in_domain(base, [t])]
    return " ".join([base, *extra]).strip()


def _focus_anchor(query, focus):
    """A method_property query carries at least one focus term (prefix the first method term)."""
    terms = [*focus["method"], *focus["property"]]
    if not terms or in_domain(query, terms):
        return query
    return f"{(focus['method'] or focus['property'])[0]} {query}"


def retrieval_queries(queries, state, qtype):
    """[(query, purpose, anchor_terms)] for the main-corpus queries of a search attempt.

    comparative: every query is dataset-anchored (unchanged behaviour). mechanism: a query is
    dataset_anchored when it names the dataset (or was planned as such), else method_property —
    searched with the method terms as provider anchors instead of the dataset.
    """
    terms = domain_terms(state)
    if qtype != "mechanism":
        return [(q, "dataset_anchored", terms) for q in anchor_queries(list(queries), terms)]
    focus = question_focus(state)
    ds = dataset_terms(state)
    recorded = state.get("sub_query_purposes") or {}
    rows, seen = [], set()
    for q in queries:
        purpose = recorded.get(q)
        if purpose not in ("method_property", "dataset_anchored"):
            purpose = "dataset_anchored" if (ds and in_domain(q, ds)) else "method_property"
        if purpose == "dataset_anchored":
            text, anchors = anchor_queries([q], terms)[0], terms
        else:
            text, anchors = _focus_anchor(q, focus), focus["method"] or focus["property"]
        if text.casefold() not in seen:
            seen.add(text.casefold())
            rows.append((text, purpose, list(anchors)))
    return rows


def plan_retrieval(queries, normalized_question, state, qtype):
    """(sub_queries, purposes) of a search plan for the question type.

    mechanism: primary = planner queries without the dataset term (composed from the method ×
    property terms, or the planner queries with the dataset mention removed, when fewer than
    MECHANISM_MIN_PRIMARY); secondary = at most MECHANISM_MAX_SECONDARY dataset-anchored queries,
    always fewer than the primary ones. comparative: all queries dataset-anchored, as before.
    """
    queries = list(dict.fromkeys(str(q).strip() for q in queries if str(q).strip()))
    if qtype != "mechanism":
        anchored = anchor_queries(queries, domain_terms(state))
        return anchored, {q: "dataset_anchored" for q in anchored}
    focus = question_focus(state)
    ds = dataset_terms(state)
    primary = [q for q in queries if not (ds and in_domain(q, ds))]
    with_dataset = [q for q in queries if ds and in_domain(q, ds)]
    composed = [f"{m} {p}" for m in focus["method"][:2] for p in focus["property"][:3]]
    for q in [*composed, *(strip_dataset_terms(q, ds) for q in with_dataset)]:
        if len(primary) >= MECHANISM_MIN_PRIMARY:
            break
        if q.casefold() not in {p.casefold() for p in primary} and q.casefold() not in {
            w.casefold() for w in with_dataset
        }:
            primary.append(q)
    primary = [_focus_anchor(q, focus) for q in primary]
    primary = list(dict.fromkeys(primary))
    anchored = (
        anchor_queries([*with_dataset, normalized_question], domain_terms(state))
        if domain_terms(state)
        else with_dataset
    )
    secondary = [q for q in dict.fromkeys(anchored) if q.casefold() not in {p.casefold() for p in primary}]
    secondary = secondary[: min(MECHANISM_MAX_SECONDARY, max(0, len(primary) - 1))]
    plan = [*primary, *secondary]
    return plan, {**{q: "method_property" for q in primary}, **{q: "dataset_anchored" for q in secondary}}


QUESTION_TYPES = ("comparative", "mechanism")
# Explicit head-to-head cues: a question carrying one is comparative whatever a model said, so the
# strict target-dataset policy for comparisons can never be relaxed by a classification error.
_HEAD_TO_HEAD_CUE = re.compile(
    r"\b(outperform\w*|underperform\w*|versus|vs\.?|better than|worse than|superior to|inferior to|"
    r"head[- ]to[- ]head|match or (exceed|outperform)\w*)\b",
    re.IGNORECASE,
)
# Explanatory cues: a question asking WHY a (known) performance gap exists, or UNDER WHICH CONDITIONS it
# changes, asks for a mechanism even when it names the two compared methods; these cues take precedence
# over head-to-head wording ("Why does A underperform B ...", "... under which conditions does the gap narrow?").
_EXPLANATORY_CUE = re.compile(
    r"(^|\n)\s*why\b|\b(under|in) (which|what) (\w+ ){0,2}(conditions?|circumstances|regimes?|settings?)\b|"
    r"\bwhen (and why )?does the (performance )?(gap|difference|advantage) (narrow|shrink|close|widen|grow|vanish)\w*\b",
    re.IGNORECASE,
)
# "compared to/with": comparative unless the question asks how a factor affects a method, where a
# reference baseline is incidental to the mechanism asked about.
_REFERENCE_CUE = re.compile(
    r"\b(compar(e|es|ed|ing|ison)\s+(to|with|against)|in comparison (to|with))\b", re.IGNORECASE
)
_INFLUENCE_CUE = re.compile(
    r"\b(effects?|impacts?|influence|role|sensitivity|mechanisms?)\s+of\b|"
    r"\b(affect|affects|influence|influences|cause|causes|drive|drives|govern|governs|determine|determines)\b|"
    r"\bhyper-?parameters?\b",
    re.IGNORECASE,
)
_HOW_WHY = re.compile(r"(^|\n)\s*(how|why)\b", re.IGNORECASE)


def _forced_comparative(text):
    """True when the text is a comparison by its wording, whatever any model said.

    An explanatory why / under-which-conditions question is not forced comparative.
    """
    if _EXPLANATORY_CUE.search(text):
        return False
    return bool(_HEAD_TO_HEAD_CUE.search(text) or (_REFERENCE_CUE.search(text) and not _INFLUENCE_CUE.search(text)))


def classify_question_type(*texts):
    """Deterministic question type: 'comparative' (head-to-head on a target dataset) or 'mechanism'
    (how/why a method's hyperparameters, components or properties affect its behaviour).

    Each text is checked on its own: an explanatory cue (a why question, or under which conditions) makes
    the text not forced comparative; otherwise a head-to-head cue, or a comparison to a reference without
    an influence cue, in any text gives 'comparative'; otherwise an influence cue, a how/why question or
    an explanatory cue gives 'mechanism'; the default is 'comparative' (the strict policy).
    """
    parts = [str(t or "").strip() for t in texts if str(t or "").strip()]
    if not parts or any(_forced_comparative(t) for t in parts):
        return "comparative"
    return (
        "mechanism"
        if any(_INFLUENCE_CUE.search(t) or _HOW_WHY.search(t) or _EXPLANATORY_CUE.search(t) for t in parts)
        else "comparative"
    )


def question_type(state, *texts):
    """(question_type, source) for screening.

    literature_context.question_type (set by the program's structured scope advisor) is used unless a
    question text is a comparison by its wording; without it the deterministic classifier decides.
    """
    declared = (state.get("literature_context") or {}).get("question_type")
    if any(_forced_comparative(str(t or "")) for t in texts):
        return "comparative", "literature_context" if declared == "comparative" else "comparative_cue"
    if declared in QUESTION_TYPES:
        return declared, "literature_context"
    return classify_question_type(*texts), "deterministic_fallback"


def premise_queries(state):
    """Premise-search queries (purpose=premise) supplied by a research program; never domain-anchored."""
    ctx = state.get("literature_context") or {}
    return list(dict.fromkeys(str(q).strip() for q in ctx.get("premise_queries") or [] if str(q).strip()))


def main_queries(queries, state):
    """Queries that build and rank the main corpus: premise-search queries are excluded."""
    premise = set(premise_queries(state))
    return [q for q in queries if str(q).strip() not in premise]


def min_embedding_score(state):
    """Return the effective embedding pre-filter threshold for this job."""
    ctx = state.get("literature_context") or {}
    score = ctx.get("min_embedding_score")
    if score is not None and isinstance(score, (int, float)):
        return float(score)
    return DEFAULT_MIN_EMBEDDING_SCORE


SCREENING_MODES = {"threshold", "top_k", "relative", "strategy_aware"}
# relative: score >= max(RELATIVE_FLOOR, top_score - RELATIVE_MARGIN), at most RELATIVE_CAP.
RELATIVE_FLOOR, RELATIVE_MARGIN, RELATIVE_CAP = 0.2, 0.2, 20
# strategy_aware: co-occurrence papers skip the embedding threshold, at most COOCCURRENCE_BYPASS_CAP.
COOCCURRENCE_BYPASS_CAP = 15


def select_for_judge(ranked, mode, top_k, threshold, limit):
    """Pick judge candidates from ``ranked`` (sorted by relevance_score, descending).

    ``threshold`` (default) keeps the first ``limit`` ranks scoring >= threshold.
    """
    if mode == "top_k":
        return ranked[:top_k]
    if mode == "relative":
        if not ranked:
            return []
        cut = max(RELATIVE_FLOOR, ranked[0]["relevance_score"] - RELATIVE_MARGIN)
        return [p for p in ranked if p["relevance_score"] >= cut][:RELATIVE_CAP]
    above = [p for p in ranked[:limit] if p["relevance_score"] >= threshold]
    if mode == "strategy_aware":
        kept = {p["paper_id"] for p in above}
        bypass = [p for p in ranked if p.get("retrieval_strategy") == "cooccurrence" and p["paper_id"] not in kept]
        above = above + bypass[:COOCCURRENCE_BYPASS_CAP]
    return above


def judge_batch_size(state):
    """Max papers per relevance-judge call: literature_context.judge_batch_size, else the setting."""
    size = (state.get("literature_context") or {}).get("judge_batch_size")
    if type(size) is int and size >= 1:
        return size
    from src.config import get_settings

    return max(1, int(get_settings().literature_judge_batch_size))


def screening_policy(state):
    """Top-K is opt-in and bounded; unknown policies must not weaken screening."""
    ctx = state.get("literature_context") or {}
    mode = ctx.get("screening_mode", "threshold")
    k = ctx.get("screening_top_k")
    if mode not in SCREENING_MODES:
        raise ValueError("Unknown screening mode")
    if mode == "top_k" and (type(k) is not int or not 1 <= k <= 30):
        raise ValueError("top_k screening requires screening_top_k between 1 and 30")
    if mode != "top_k" and k is not None:
        raise ValueError("screening_top_k requires top_k mode")
    return mode, k


def required_supporting_papers(state):
    """Return the minimum supporting papers needed alongside 1 direct paper."""
    ctx = state.get("literature_context") or {}
    req = ctx.get("required_supporting")
    if req is not None and isinstance(req, int):
        return req
    return DEFAULT_REQUIRED_SUPPORTING


def evidence_basis_of(paper):
    """Return a paper's evidence basis; legacy papers are full text iff they carry a pdf_url.

    The PDF-gated search only ever emits papers whose pdf_url was verified, so a
    paper without an explicit basis is inferred from that field.
    """
    basis = paper.get("evidence_basis")
    if basis in {"full_text", "abstract_only"}:
        return basis
    return "full_text" if paper.get("pdf_url") else "abstract_only"


def normalise_quote_text(text):
    """Whitespace- and case-insensitive form used for the verbatim quote check."""
    return _normalise_quote_text(text)


def validate_direct_quote(paper, terms):
    """Decide whether a judge's ``direct`` label survives the evidence-quote rule.

    Owner policy 2026-10-02: every direct label needs ``evidence_quote`` to be a
    verbatim span of the paper's abstract (a fabricated quote is a judge error).
    An abstract-only paper additionally needs the quote to name the target
    dataset/task, i.e. contain at least one domain term. Returns (kept, reason).
    """
    quote = normalise_quote_text(paper.get("evidence_quote"))
    if not quote:
        return False, "missing_evidence_quote"
    if quote not in normalise_quote_text(paper.get("abstract")):
        return False, "quote_not_verbatim_in_abstract"
    if evidence_basis_of(paper) == "abstract_only":
        clean_terms = [t for t in terms or [] if words(t)]
        if not clean_terms:
            return False, "abstract_only_without_domain_terms"
        if not any(text_contains_term(quote, term) for term in clean_terms):
            return False, "quote_lacks_domain_term"
    return True, "verbatim_quote_ok"


def apply_direct_quote_rule(papers, terms):
    """Downgrade direct labels that fail :func:`validate_direct_quote` to supporting.

    Other labels are untouched. Each direct paper records the verdict in
    ``direct_validation`` so reports can show what was kept or downgraded and why.
    """
    validated = []
    for paper in papers:
        if paper.get("relevance_label") != "direct":
            validated.append(paper)
            continue
        kept, reason = validate_direct_quote(paper, terms)
        verdict = {"verdict": "kept" if kept else "downgraded", "reason": reason}
        if kept:
            validated.append({**paper, "direct_validation": verdict})
        else:
            validated.append(
                {
                    **paper,
                    "relevance_label": "supporting",
                    "direct_validation": {**verdict, "original_label": "direct"},
                }
            )
    return validated


def direct_evidence_counts(papers):
    """Split direct papers by evidence basis for reports; the gate counts both as direct."""
    direct = [p for p in papers if p.get("relevance_label") == "direct"]
    abstract_only = sum(evidence_basis_of(p) == "abstract_only" for p in direct)
    return {
        "direct_abstract_only_count": abstract_only,
        "direct_full_text_count": len(direct) - abstract_only,
    }


_LABEL_STRENGTH = {"direct": 3, "supporting": 2, "background": 1, "irrelevant": 0}


def unique_work_label_counts(papers):
    """(direct, supporting) counted over unique works, not provider records.

    Records sharing a normalized DOI or normalized title are one work; the
    strongest label among its records wins, so a paper returned by two
    providers can never count twice toward the coverage gate.
    """
    direct = supporting = 0
    for group in group_same_works(papers):
        best = max((p.get("relevance_label") for p in group), key=lambda lab: _LABEL_STRENGTH.get(lab, -1))
        direct += best == "direct"
        supporting += best == "supporting"
    return direct, supporting


def check_direct_coverage(state, direct_count, supporting_count, papers=None):
    """Check whether the judged corpus meets the coverage requirement.

    When ``papers`` is given, the counts are recomputed over unique works
    (defence against duplicate provider records) and the passed counts are
    ignored.

    Returns (coverage_ok: bool, warning_message: str).
    The warning message is only meaningful when coverage_ok is False.
    """
    if papers is not None:
        direct_count, supporting_count = unique_work_label_counts(papers)
    req_supporting = required_supporting_papers(state)
    coverage_ok = direct_count >= 2 or (direct_count >= 1 and supporting_count >= req_supporting)
    if req_supporting == 0:
        msg = "INSUFFICIENT_DIRECT_COVERAGE: Corpus needs at least 2 direct papers, or 1 direct paper."
    elif req_supporting == 1:
        msg = "INSUFFICIENT_DIRECT_COVERAGE: Corpus needs at least 2 direct papers, or 1 direct and 1 supporting paper."
    else:
        msg = (
            f"INSUFFICIENT_DIRECT_COVERAGE: Corpus needs at least 2 direct papers, "
            f"or 1 direct and {req_supporting} supporting papers."
        )
    return coverage_ok, msg


def method_terms(state):
    ctx = state.get("literature_context") or {}
    # Planner-derived method terms of a mechanism question (state["question_focus"]) scope the
    # lexical candidate pool like the program's method terms; absent for comparative questions.
    terms = [*(ctx.get("method_terms") or []), *((state.get("question_focus") or {}).get("method") or [])]
    return list(
        dict.fromkeys(t.strip() for t in terms if words(t) and t.strip().casefold() not in _GENERIC_METHOD_TERMS)
    )


def select_candidates(papers, state, queries, limit):
    terms = domain_terms(state)
    m_terms = method_terms(state)
    excluded = state.get("excluded_terms", [])
    if terms or m_terms:
        scoped = [
            p
            for p in papers
            if (in_domain(f"{p.get('title', '')} {p.get('abstract', '')}", terms) if terms else False)
            or (in_domain(f"{p.get('title', '')} {p.get('abstract', '')}", m_terms) if m_terms else False)
        ]
    else:
        scoped = papers
    req_terms = state.get("required_terms", [])
    effective_req = list(dict.fromkeys([*req_terms, *m_terms])) if (req_terms and m_terms) else req_terms
    candidates = rank_papers(scoped, queries, limit, required_terms=effective_req, excluded_terms=excluded)
    strict_count = len(candidates)
    if not candidates and terms:
        # Drop only LLM-generated required phrases. Preserve the program domain
        # and exclusions, then require the usual embedding and LLM checks.
        candidates = rank_papers(scoped, anchor_queries(queries, terms), limit, excluded_terms=excluded)
    return candidates, {
        "domain_candidates": len(scoped),
        "strict_lexical_candidates": strict_count,
        "lexical_candidates": len(candidates),
        "required_terms_relaxed": bool(candidates and not strict_count),
    }


def can_repair_screening(state):
    # 1. Base eligibility check: domain, error, screening quality failure reason, budget
    repair_count = state.get("screening_repair_count") or 0
    search_attempt = state.get("search_attempt") or 0
    max_search_attempts = state.get("max_search_attempts") or 1
    reason = (state.get("screening_diagnostics") or {}).get("reason")

    if not (
        domain_terms(state)
        and state.get("error")
        and reason in {"no_lexical_candidates", "below_embedding_threshold", "insufficient_direct_coverage"}
        and repair_count < 1
        and search_attempt < max_search_attempts
    ):
        return False

    # 2. Search health validation
    health = state.get("search_health")
    if not health:
        # Legacy mode: no search_health provided; preserve existing contract.
        return True

    cur_attempt = state.get("search_attempt")
    if cur_attempt is not None and cur_attempt > 0:
        latest = cur_attempt
    else:
        latest = max((h.get("attempt", 0) for h in health), default=0)

    latest_health = [h for h in health if h.get("attempt", 0) == latest]
    if not latest_health:
        # No health entry for current attempt; cannot certify data from older attempt.
        return False

    has_any_success = any(bool(h.get("successful_sources")) for h in latest_health)
    if not has_any_success:
        # Indeterminate health or total outage: no entry certifies any successful source.
        # (e.g. successful_sources=[], failed_sources=[], or total outage).
        return False

    has_failed = any(bool(h.get("failed_sources")) for h in latest_health)
    if has_failed:
        # Partial failure: must verify usable results were retrieved by an entry with successful sources.
        # Do not fall back to diagnostics.received (which is unanchored to attempt).
        # Do not count results from entries lacking proven successful sources.
        has_usable_results = any(
            bool(h.get("successful_sources")) and (h.get("result_count") or 0) > 0 for h in latest_health
        )
        if not has_usable_results:
            return False

    return True


def compute_screening_metrics(ledger: list[dict], execution_valid: bool = True) -> dict:
    """Compute retention, judge confusion matrix on judged subset, and full-pipeline metrics.

    Full-pipeline metrics treat any positive (direct or supporting) dropped before judge as False Negative (FN).
    Direct vs supporting confusion is tracked separately across all judged papers (even if unaccepted).
    Unknown/unverified reference labels are excluded from supervised confusion metrics.
    If execution_valid is False, full-pipeline and quality metrics are marked UNASSESSED.
    """
    total_received = len(ledger)
    lexical_passed = sum(1 for it in ledger if it.get("in_lexical"))
    sent_to_judge = sum(1 for it in ledger if it.get("sent_to_judge"))
    accepted = sum(1 for it in ledger if it.get("accepted"))

    retention = {
        "total_received": total_received,
        "lexical_passed": lexical_passed,
        "lexical_retention_rate": round(lexical_passed / total_received, 4) if total_received else 0.0,
        "judge_submitted": sent_to_judge,
        "top_k_retention_rate": round(sent_to_judge / total_received, 4) if total_received else 0.0,
        "accepted": accepted,
        "overall_acceptance_rate": round(accepted / total_received, 4) if total_received else 0.0,
    }

    labels = ["direct", "supporting", "background", "irrelevant"]
    judge_cm = {true_lbl: {pred_lbl: 0 for pred_lbl in labels} for true_lbl in labels}

    # Track direct/supporting confusion across ALL papers submitted to judge
    direct_supporting_confusion = {
        "true_direct_pred_supporting": sum(
            1
            for it in ledger
            if it.get("sent_to_judge")
            and it.get("reference_label") == "direct"
            and it.get("judge_label") == "supporting"
        ),
        "true_supporting_pred_direct": sum(
            1
            for it in ledger
            if it.get("sent_to_judge")
            and it.get("reference_label") == "supporting"
            and it.get("judge_label") == "direct"
        ),
    }

    if not execution_valid:
        return {
            "retention": retention,
            "judge_confusion_matrix": None,
            "full_pipeline_metrics": {
                "status": "UNASSESSED",
                "reason": "operational_error_or_service_failure",
                "scope": "entire_input_corpus",
                "TP": None,
                "FP": None,
                "FN": None,
                "TN": None,
                "precision": None,
                "recall": None,
                "f1_score": None,
                "direct_supporting_confusion": direct_supporting_confusion,
                "positives_dropped_before_judge": None,
                "unknown_reference_papers": sum(1 for it in ledger if it.get("reference_label") not in labels),
            },
        }

    for it in ledger:
        ref = it.get("reference_label")
        judge_l = it.get("judge_label")
        if it.get("sent_to_judge") and ref in judge_cm and judge_l in labels:
            judge_cm[ref][judge_l] += 1

    tp = 0
    fp = 0
    fn = 0
    tn = 0
    unknown_ref_count = 0

    known_positive = {"direct", "supporting"}
    known_negative = {"background", "irrelevant"}

    for it in ledger:
        ref = it.get("reference_label")
        is_pred_pos = bool(it.get("accepted"))

        if ref in known_positive:
            if is_pred_pos:
                tp += 1
            else:
                fn += 1
        elif ref in known_negative:
            if is_pred_pos:
                fp += 1
            else:
                tn += 1
        else:
            # Unknown / unverified label: do not corrupt supervised metrics
            unknown_ref_count += 1

    precision = round(tp / (tp + fp), 4) if (tp + fp) > 0 else None
    recall = round(tp / (tp + fn), 4) if (tp + fn) > 0 else None
    f1 = (
        round(2 * precision * recall / (precision + recall), 4)
        if (precision is not None and recall is not None and (precision + recall) > 0)
        else None
    )

    full_pipeline_metrics = {
        "status": "ASSESSED",
        "scope": "entire_input_corpus",
        "positive_definition": "direct | supporting",
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "direct_supporting_confusion": direct_supporting_confusion,
        "positives_dropped_before_judge": sum(
            1 for it in ledger if it.get("reference_label") in known_positive and not it.get("sent_to_judge")
        ),
        "unknown_reference_papers": unknown_ref_count,
    }

    return {
        "retention": retention,
        "judge_confusion_matrix": judge_cm,
        "full_pipeline_metrics": full_pipeline_metrics,
    }
