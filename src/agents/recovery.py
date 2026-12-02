"""Evidence-based progress accounting and bounded recovery for autonomous runs.

These decisions control work, never the scientific quality threshold. Snapshots
are checkpointed with the round they assessed, so replay is idempotent.
"""

from __future__ import annotations

import hashlib
import json
import re
from copy import deepcopy
from typing import Any

from src.agents.critic import Remedy, Verdict


def normalized_text(value: str) -> str:
    return " ".join(re.findall(r"\w+", value.casefold()))


def _fingerprint(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _evidence_keys(state: dict) -> list[str]:
    keys = set()
    for gap in state.get("potential_gaps", []):
        for item in [
            *(gap.get("counter_evidence_candidates") or []),
            *(gap.get("internal_consistency_conflicts") or []),
        ]:
            # Stable source content, not retrieval time, random gap IDs, query
            # wording or the generator's renamed aspect.
            keys.add(_fingerprint(["source", item.get("paper_id"), item.get("abstract")]))
        for item in gap.get("counter_evidence_adjudications") or []:
            if item.get("quote_validated") and item.get("relation") in {
                "directly_addresses_gap",
                "related_but_not_decisive",
                "explicitly_excludes_gap",
            }:
                keys.add(
                    _fingerprint(
                        [
                            "adjudication",
                            item.get("paper_id"),
                            item["relation"],
                            normalized_text(item.get("evidence_quote") or ""),
                        ]
                    )
                )
    return sorted(keys)


def observe_progress(state: dict, verdict: Verdict) -> dict:
    history = list(state.get("research_progress") or [])
    round_number = state.get("remedy_rounds", 0)
    if history and history[-1]["round"] >= round_number:
        return {
            "research_progress": history,
            "consecutive_no_progress": history[-1]["consecutive_no_progress"],
        }
    signals = verdict.signals
    snapshot = {
        "round": round_number,
        "angle": state.get("angle_shift_count", 0),
        "question": state.get("active_research_question") or state.get("original_topic", ""),
        "remedy": (state.get("critic_verdict") or {}).get("next_remedy"),
        "papers": sorted(
            _fingerprint([p.get("paper_id"), p.get("title"), p.get("abstract")]) for p in state.get("papers", [])
        ),
        "evidence": _evidence_keys(state),
        "signals": dict(signals),
        "blocking": sorted(d.code for d in verdict.blocking),
        "improvements": [],
        "consecutive_no_progress": 0,
    }
    if history:
        previous = history[-1]
        known_evidence = {key for row in history for key in row["evidence"]}
        known_papers = {key for row in history for key in row["papers"]}
        improvements = snapshot["improvements"]
        if set(snapshot["evidence"]) - known_evidence:
            improvements.append("new_counterevidence_or_adjudication")
        # New corpus records matter to corpus/claim deficiencies. Merely
        # collecting more papers while the same gaps stay unresolved does not
        # count as progress toward a gap target.
        if set(previous["blocking"]) & {"INSUFFICIENT_CORPUS", "THIN_CLAIM_SET", "LOW_GROUNDING_RATE"}:
            if set(snapshot["papers"]) - known_papers:
                improvements.append("new_retained_sources")
        metrics = ["not_refuted_gaps"]
        if "THIN_CLAIM_SET" in previous["blocking"]:
            metrics.append("valid_claims")
        if "LOW_GROUNDING_RATE" in previous["blocking"]:
            metrics.append("grounding_rate")
        for metric in metrics:
            if signals.get(metric, 0) > max(row["signals"].get(metric, 0) for row in history):
                improvements.append(metric)
        # A pivot starts a new bounded attempt; evidence history is global so
        # cycling through an old angle cannot manufacture novelty.
        same_angle = previous["angle"] == snapshot["angle"]
        snapshot["consecutive_no_progress"] = (
            0 if improvements else (previous["consecutive_no_progress"] if same_angle else 0) + 1
        )
    return {
        "research_progress": [*history, snapshot],
        "consecutive_no_progress": snapshot["consecutive_no_progress"],
    }


def select_recovery(state: dict, verdict: Verdict, *, patience: int, max_angles: int) -> tuple[Remedy, str | None]:
    if verdict.passed:
        return "accept", None
    remedy = verdict.next_remedy
    if state.get("consecutive_no_progress", 0) >= patience:
        # Search/adjudication failure is uncertainty, never topic saturation.
        # Only an otherwise healthy review with exhausted gap hypotheses may
        # spend a pivot. Other stalls finish with their deficiencies intact.
        if {d.code for d in verdict.blocking} == {"NO_VERIFIED_GAPS"} and remedy in {
            "angle_shift",
            "analyze_research_gaps",
        }:
            remedy = "angle_shift"
        else:
            return "accept", "no_research_progress"
    if remedy == "angle_shift" and state.get("angle_shift_count", 0) >= max_angles:
        return "accept", "angle_shift_limit"
    return remedy, None


# A coherent result must be restored as a unit: no claims with references or
# coverage from another angle. Execution counters and histories stay global.
SNAPSHOT_FIELDS = (
    "active_research_question",
    "normalized_question",
    "search_query",
    "sub_queries",
    "required_terms",
    "excluded_terms",
    "papers",
    "selected_paper_ids",
    "claims",
    "claim_candidates",
    "rejected_claims",
    "evidence_rows",
    "themes",
    "potential_gaps",
    "references",
    "contradictions",
    "scope_disclaimer",
    "literature_review",
    "validation_warnings",
    "synthesis_completed",
    "gap_analysis_completed",
    "gap_verification_completed",
    "snowball_pairs",
)


def research_snapshot(state: dict, verdict: Verdict) -> dict:
    defaults = {key: [] for key in SNAPSHOT_FIELDS}
    defaults.update(
        {key: "" for key in ("active_research_question", "normalized_question", "search_query", "scope_disclaimer")}
    )
    defaults.update(
        {key: False for key in ("synthesis_completed", "gap_analysis_completed", "gap_verification_completed")}
    )
    defaults["literature_review"] = None
    return {
        **deepcopy({key: state.get(key, defaults[key]) for key in SNAPSHOT_FIELDS}),
        "active_research_question": state.get("active_research_question") or state.get("original_topic", ""),
        "critic_verdict": verdict.as_dict(),
    }


def best_snapshot(state: dict, verdict: Verdict) -> dict:
    # Full-text cache is needed when sealing a restored corpus, but it stays
    # in the checkpoint rather than the public angle-history report.
    candidate = {**research_snapshot(state, verdict), "_markdown_cache": deepcopy(state.get("_markdown_cache") or {})}
    previous = state.get("best_research_snapshot")
    # A later adjudication may invalidate an earlier attractive result. Never
    # resurrect an outdated verdict within the same research question.
    if previous and previous.get("active_research_question") == candidate["active_research_question"]:
        return candidate

    def quality(snapshot: dict) -> tuple:
        assessed = snapshot["critic_verdict"]
        signals = assessed.get("signals", {})
        return (
            bool(assessed.get("passed")),
            signals.get("not_refuted_gaps", 0),
            signals.get("grounding_rate", 0),
            signals.get("valid_claims", 0),
            signals.get("papers", 0),
        )

    # Prefer the latest on ties so new negative evidence is retained.
    return candidate if not previous or quality(candidate) >= quality(previous) else previous
