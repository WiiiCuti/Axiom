"""LLM entailment check: does a cited paper's title/abstract support the manuscript sentence citing it?

Topic-agnostic. One verdict per (sentence, cited paper):

* supported / partial with a quote found verbatim (whitespace/case normalised) in the paper's title
  or abstract excerpt -> the citation is kept;
* not_supported, or a quote that is not in the title/abstract (fabricated) -> the citation is dropped;
* LLM failure or missing verdict -> "unchecked": the citation is kept and marked, never reported as supported.

The only lexical shortcut is a pre-filter for papers with an obviously empty abstract excerpt
(nothing for the judge to read): their citations are dropped without an LLM call.
"""

import json
import logging
import re
import unicodedata

logger = logging.getLogger(__name__)

MODEL = "gemini-3.1-flash-lite"
BATCH_SIZE = 8
MIN_ABSTRACT_WORDS = 5
MIN_QUOTE_WORDS = 3
MAX_ABSTRACT_CHARS = 1200
KEEP = frozenset({"supported", "partial"})


def normalise(text):
    text = unicodedata.normalize("NFKC", str(text or ""))
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return " ".join(text.split()).casefold()


def item_key(sentence, paper_id):
    return f"{paper_id}␟{' '.join(str(sentence).split())}"


def abstract_empty(paper):
    return len(re.findall(r"\w+", str(paper.get("abstract_excerpt") or ""))) < MIN_ABSTRACT_WORDS


def quote_verified(quote, paper):
    q = normalise(quote).strip(" .,;:\"'")
    if len(q.split()) < MIN_QUOTE_WORDS:
        return False
    return q in normalise(paper.get("title")) or q in normalise(paper.get("abstract_excerpt"))


def decide(verdict, paper):
    """Final per-citation decision from a raw verdict: (decision, label, quote_ok).

    decision: kept | dropped | unchecked. label: supported | partial | not_supported | fabricated_quote |
    empty_abstract | unchecked.
    """
    if not verdict or verdict.get("status") == "unchecked":
        return "unchecked", "unchecked", False
    if verdict.get("status") == "prefiltered":
        return "dropped", "empty_abstract", False
    supports = verdict.get("supports")
    ok = quote_verified(verdict.get("quote"), paper)
    if supports in KEEP:
        return ("kept", supports, True) if ok else ("dropped", "fabricated_quote", False)
    return "dropped", "not_supported", ok


def _default_invoke(job_id=None):
    from src.agents.nodes.axiom import _StructuredLLMInvoker
    from src.agents.prompts.citation_support import CitationSupportResult, get_citation_support_prompt

    invoker = _StructuredLLMInvoker(
        get_citation_support_prompt(),
        CitationSupportResult,
        "citation support check",
        job_id=job_id,
        node_name="citation_support",
        model=MODEL,
    )
    return invoker.ainvoke


async def check_items(items, invoke=None, *, batch_size=BATCH_SIZE, job_id=None):
    """Judge items [{key, sentence, paper_id, title, abstract_excerpt}] -> {key: raw verdict}.

    invoke: async callable(inputs) -> object with .verdicts (CitationSupportResult); default is the LLM.
    Raw verdict: {"status": "checked"|"unchecked"|"prefiltered", "supports", "quote", "error"}.
    """
    out, pending = {}, []
    for it in items:
        if it["key"] in out or any(p["key"] == it["key"] for p in pending):
            continue
        if abstract_empty(it):
            out[it["key"]] = {"status": "prefiltered", "supports": "not_supported", "quote": "", "error": None}
        else:
            pending.append(it)
    if not pending:
        return out
    if invoke is None:
        try:
            invoke = _default_invoke(job_id)
        except Exception as exc:  # noqa: BLE001 - no judge: every pending citation is unchecked
            for it in pending:
                out[it["key"]] = {"status": "unchecked", "error": type(exc).__name__}
            return out
    for start in range(0, len(pending), batch_size):
        batch = pending[start : start + batch_size]
        ids = {f"c{start + i + 1}": it for i, it in enumerate(batch)}
        text = json.dumps(
            [
                {
                    "item_id": iid,
                    "sentence": it["sentence"],
                    "paper_id": it["paper_id"],
                    "title": it.get("title") or "",
                    "abstract": str(it.get("abstract_excerpt") or "")[:MAX_ABSTRACT_CHARS],
                }
                for iid, it in ids.items()
            ],
            ensure_ascii=False,
        )
        try:
            result = await invoke({"items_text": text})
            verdicts = list(getattr(result, "verdicts", None) or [])
        except Exception as exc:  # noqa: BLE001 - fail closed per citation: unchecked, never supported
            logger.warning("citation support check failed batch=%d error=%s", start // batch_size, type(exc).__name__)
            for it in batch:
                out[it["key"]] = {"status": "unchecked", "error": type(exc).__name__}
            continue
        seen = set()
        for v in verdicts:
            iid = str(getattr(v, "item_id", ""))
            if iid in ids and iid not in seen:
                seen.add(iid)
                out[ids[iid]["key"]] = {
                    "status": "checked",
                    "supports": v.supports,
                    "quote": v.quote or "",
                    "error": None,
                }
        for iid, it in ids.items():
            if iid not in seen:
                out[it["key"]] = {"status": "unchecked", "error": "no_verdict_returned"}
    return out
