"""Quality critic for the research pipeline.

The pipeline already re-loops (``refine_query``, ``revise_claims``), but every
loop decision until now was a raw count: ``len(papers) < 10``,
``len(valid) == 0``.  A count cannot tell a thin review from a solid one, so
autonomous runs approved whatever came out of ``compose_literature_review``.

This module supplies the missing judgement.  Three properties are load-bearing:

1. **Reference-free.**  ``src/evaluation/research_gold.py`` grades against gold
   labels, which do not exist at runtime.  Every signal here is computed from
   the run's own state.
2. **Deficiency, not score.**  A score says "weak"; it does not say what to do.
   Each deficiency carries the remedy node that can actually fix it, so the
   router never has to guess.
3. **Outside the agent's reach.**  The agent may choose *what to do next*; it
   may never lower the bar that decides when it is finished.  Nothing in this
   module reads a model-produced field that the agent could inflate.

Remedies are restricted to re-entry points the graph really has.  Naming a node
the graph cannot route to would produce a verdict nobody can act on.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Protocol

# Graph re-entry points a deficiency may ask for.  Keep in sync with
# ``src/agents/graph.py``; ``accept`` means "no further work is warranted".
Remedy = Literal[
    "refine_query",
    "revise_claims",
    "synthesize_claims",
    "analyze_research_gaps",
    "verify_gaps",
    "angle_shift",
    "accept",
]

Severity = Literal["blocking", "advisory"]


@dataclass(frozen=True)
class Deficiency:
    """One concrete shortcoming plus the node that can repair it."""

    code: str
    severity: Severity
    remedy: Remedy
    detail: str
    # Raw numbers behind the judgement, logged so a verdict is auditable and
    # a threshold change can be replayed against past runs.
    measured: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Verdict:
    """Outcome of one assessment pass."""

    passed: bool
    deficiencies: tuple[Deficiency, ...]
    # Every signal computed this pass, including the ones that passed.  Kept
    # separate from deficiencies so calibration can look at the distribution,
    # not only at failures.
    signals: dict[str, Any]

    @property
    def blocking(self) -> tuple[Deficiency, ...]:
        return tuple(d for d in self.deficiencies if d.severity == "blocking")

    @property
    def next_remedy(self) -> Remedy:
        """The remedy for the most severe deficiency, or ``accept``.

        Ordering follows repair cost: corpus problems must be fixed before
        claim problems, because re-grounding a claim set drawn from too few
        papers reproduces the same weakness.
        """
        priority: tuple[Remedy, ...] = (
            "refine_query",
            "revise_claims",
            "synthesize_claims",
            "analyze_research_gaps",
            "verify_gaps",
            "angle_shift",
        )
        for remedy in priority:
            if any(d.remedy == remedy for d in self.blocking):
                return remedy
        return "accept"

    def as_dict(self) -> dict[str, Any]:
        """JSON-safe projection for the graph state and the durable log."""

        return {
            "passed": self.passed,
            "next_remedy": self.next_remedy,
            "signals": dict(self.signals),
            "deficiencies": [asdict(d) for d in self.deficiencies],
            "summary": self.summary(),
        }

    def summary(self) -> str:
        if self.passed:
            return "Critic: đạt."
        parts = [f"{d.code} ({d.severity}): {d.detail}" for d in self.deficiencies]
        return "Critic: chưa đạt — " + " | ".join(parts)


@dataclass(frozen=True)
class CriticThresholds:
    """Quality bar for one run.

    Defaults mirror the constants the pipeline already used implicitly: the
    ten-paper floor appears both in ``assess_sources_node`` and in the
    ``potential_gap`` grounding rule, so it is the corpus size the rest of the
    system is already built around.
    """

    min_papers: int = 10
    min_valid_claims: int = 3
    # Share of claims that survived grounding.  Below this the claim set is
    # unsound rather than merely incomplete.
    min_grounding_rate: float = 0.6
    # Share of valid claims resting on a single paper.  A review built mostly
    # from singletons reports individual findings, not a synthesis.
    max_singleton_share: float = 0.5
    # Publication-year span, in years, the corpus should cover.  A one-year
    # slice cannot support claims about how a field developed.
    min_year_span: int = 3
    # Minimum number of research gaps verified by counter-search (not refuted).
    min_verified_gaps: int = 0


class Critic(Protocol):
    """Judge whether a run is good enough to finish."""

    def assess(self, state: dict[str, Any]) -> Verdict: ...


def counter_evidence_is_cleared(gap: dict[str, Any]) -> bool:
    """Every retained candidate needs a grounded, non-decisive adjudication."""
    candidates = gap.get("counter_evidence_candidates") or []
    adjudications = gap.get("counter_evidence_adjudications") or []
    if not candidates or not adjudications or gap.get("counter_evidence_adjudication_error"):
        return False
    # Clearing retained candidates cannot establish absence when part of the
    # search protocol failed. Legacy rows without attempts remain readable.
    if any(a.get("failed_sources") or a.get("error") for a in gap.get("counter_search_attempts") or []):
        return False
    candidate_ids = {item.get("paper_id") for item in candidates}
    adjudicated_ids = [item.get("paper_id") for item in adjudications]
    return (
        None not in candidate_ids
        and set(adjudicated_ids) == candidate_ids
        and len(adjudicated_ids) == len(candidate_ids)
        and all(
            # Off-topic candidates (outside the program domain) cannot refute; the
            # rest need a grounded, non-decisive adjudication.
            item.get("relation") == "off_topic"
            or (
                item.get("relation") in {"related_but_not_decisive", "explicitly_excludes_gap"}
                and item.get("quote_validated") is True
            )
            for item in adjudications
        )
    )


class RuleBasedCritic:
    """Deterministic critic over signals the pipeline already produces.

    Deliberately model-free.  A judge that calls an LLM to decide whether the
    LLM's own output is acceptable adds cost, latency, and a second thing to
    calibrate; it also correlates its errors with the generator's.  Start with
    arithmetic on grounded facts, and add an LLM judge later only for the
    dimensions arithmetic genuinely cannot reach.
    """

    def __init__(self, thresholds: CriticThresholds | None = None) -> None:
        self._t = thresholds or CriticThresholds()

    def assess(self, state: dict[str, Any]) -> Verdict:
        papers: list[dict[str, Any]] = list(state.get("papers", []))
        claims: list[dict[str, Any]] = list(state.get("claims", []))
        rejected: list[dict[str, Any]] = list(state.get("rejected_claims", []))
        gaps: list[dict[str, Any]] = list(state.get("potential_gaps", []))
        warnings: list[str] = list(state.get("validation_warnings", []))

        valid = [c for c in claims if c.get("validation_status") == "valid"]
        graded = len(valid) + len(rejected)
        grounding_rate = (len(valid) / graded) if graded else 0.0

        singletons = [c for c in valid if len(c.get("supporting_paper_ids", [])) < 2]
        singleton_share = (len(singletons) / len(valid)) if valid else 0.0

        years = sorted(p["year"] for p in papers if isinstance(p.get("year"), int))
        year_span = (years[-1] - years[0]) if len(years) >= 2 else 0

        # Phase A: a lexical hit is only a candidate, while a provider-complete
        # absence result is explicitly protocol-bound rather than "verified".
        # Legacy contested verdicts require re-verification. Freshness is
        # activity metadata, not evidence that the research question is closed.
        # G3.2: under_sampled gaps are a corpus-sampling limitation recorded
        # for the dossier gate — they are neither verified nor actionable,
        # so they must not push the loop into another counter-search round
        # that cannot change the answer.
        settled = {
            "not_refuted_by_counter_search",
            "reviewed",
            "counter_evidence_candidate",
            "counter_evidence_confirmed_by_abstract",
            "internal_consistency_conflict",
            "contested",
            # Historical results remain settled for read compatibility; no new
            # Phase A path writes these overconfident legacy labels.
            "verified_by_counter_search",
            "refuted_by_counter_search",
        }

        def _is_not_refuted_gap(g: dict[str, Any]) -> bool:
            status = g.get("verification_status")
            if status == "contested":
                return False
            if status in {"not_refuted_by_counter_search", "reviewed"}:
                return True
            if status == "counter_evidence_candidate":
                return counter_evidence_is_cleared(g)
            return False

        not_refuted_gaps = [g for g in gaps if _is_not_refuted_gap(g)]
        evidence_candidate_gaps = [g for g in gaps if g.get("verification_status") == "counter_evidence_candidate"]
        abstract_confirmed_counterevidence_gaps = [
            g for g in gaps if g.get("verification_status") == "counter_evidence_confirmed_by_abstract"
        ]
        consistency_conflict_gaps = [g for g in gaps if g.get("verification_status") == "internal_consistency_conflict"]
        contested_gaps = [g for g in gaps if g.get("verification_status") == "contested"]
        under_sampled_gaps = [g for g in gaps if g.get("verification_status") == "under_sampled"]
        unverified_gaps = [g for g in gaps if g.get("verification_status") not in {*settled, "under_sampled"}]

        signals: dict[str, Any] = {
            "papers": len(papers),
            "valid_claims": len(valid),
            "rejected_claims": len(rejected),
            "grounding_rate": round(grounding_rate, 3),
            "singleton_share": round(singleton_share, 3),
            "year_span": year_span,
            "gaps": len(gaps),
            "not_refuted_gaps": len(not_refuted_gaps),
            "counter_evidence_candidate_gaps": len(evidence_candidate_gaps),
            "abstract_confirmed_counterevidence_gaps": len(abstract_confirmed_counterevidence_gaps),
            "internal_consistency_conflict_gaps": len(consistency_conflict_gaps),
            "contested_gaps": len(contested_gaps),
            "active_gaps": sum(bool(g.get("recent_activity_papers")) for g in gaps),
            "under_sampled_gaps": len(under_sampled_gaps),
            "unverified_gaps": len(unverified_gaps),
            # Surfaced rather than parsed.  ``validation_warnings`` are free
            # text produced for the report; matching on their wording would
            # break the moment someone rephrases one.
            "validation_warnings": len(warnings),
        }

        found: list[Deficiency] = []

        if len(papers) < self._t.min_papers:
            found.append(
                Deficiency(
                    code="INSUFFICIENT_CORPUS",
                    severity="blocking",
                    remedy="refine_query",
                    detail=f"Chỉ có {len(papers)} bài báo, cần tối thiểu {self._t.min_papers}.",
                    measured={"papers": len(papers), "required": self._t.min_papers},
                )
            )

        if graded and grounding_rate < self._t.min_grounding_rate:
            found.append(
                Deficiency(
                    code="LOW_GROUNDING_RATE",
                    severity="blocking",
                    remedy="revise_claims",
                    detail=(
                        f"Chỉ {len(valid)}/{graded} khẳng định qua được kiểm chứng "
                        f"({grounding_rate:.0%} < {self._t.min_grounding_rate:.0%})."
                    ),
                    measured={"valid": len(valid), "graded": graded, "rate": round(grounding_rate, 3)},
                )
            )

        if len(valid) < self._t.min_valid_claims:
            found.append(
                Deficiency(
                    code="THIN_CLAIM_SET",
                    severity="blocking",
                    # More papers, not more revision: revising an already-small
                    # valid set cannot manufacture claims that no source supports.
                    remedy="refine_query",
                    detail=f"Chỉ {len(valid)} khẳng định hợp lệ, cần tối thiểu {self._t.min_valid_claims}.",
                    measured={"valid_claims": len(valid), "required": self._t.min_valid_claims},
                )
            )

        if valid and singleton_share > self._t.max_singleton_share:
            found.append(
                Deficiency(
                    code="SINGLETON_EVIDENCE",
                    severity="advisory",
                    remedy="refine_query",
                    detail=(
                        f"{len(singletons)}/{len(valid)} khẳng định chỉ dựa trên một bài báo "
                        f"({singleton_share:.0%} > {self._t.max_singleton_share:.0%})."
                    ),
                    measured={"singletons": len(singletons), "valid": len(valid)},
                )
            )

        if len(years) >= 2 and year_span < self._t.min_year_span:
            found.append(
                Deficiency(
                    code="NARROW_YEAR_SPAN",
                    severity="advisory",
                    remedy="refine_query",
                    detail=f"Corpus chỉ trải {year_span} năm ({years[0]}–{years[-1]}).",
                    measured={"span": year_span, "first": years[0], "last": years[-1]},
                )
            )

        if under_sampled_gaps:
            found.append(
                Deficiency(
                    code="UNDER_SAMPLED_CORPUS",
                    severity="advisory",
                    remedy="refine_query",
                    detail=(
                        f"{len(under_sampled_gaps)} khoảng trống bị bỏ qua vì corpus chỉ được "
                        "search từ quá ít truy vấn riêng biệt để phát biểu thiếu vắng."
                    ),
                    measured={"under_sampled": len(under_sampled_gaps), "total": len(gaps)},
                )
            )

        if unverified_gaps:
            found.append(
                Deficiency(
                    code="UNVERIFIED_GAPS",
                    severity="advisory",
                    remedy="analyze_research_gaps",
                    detail=f"{len(unverified_gaps)} khoảng trống chưa qua counter-search.",
                    measured={"unverified": len(unverified_gaps), "total": len(gaps)},
                )
            )

        if self._t.min_verified_gaps > 0 and len(not_refuted_gaps) < self._t.min_verified_gaps:
            if consistency_conflict_gaps:
                gap_remedy: Remedy = "synthesize_claims"
            elif under_sampled_gaps:
                gap_remedy = "refine_query"
            elif (
                unverified_gaps
                or contested_gaps
                or any(not counter_evidence_is_cleared(g) for g in evidence_candidate_gaps)
            ):
                gap_remedy = "verify_gaps"
            elif not gaps:
                gap_remedy = "analyze_research_gaps" if not state.get("gap_analysis_completed") else "angle_shift"
            else:
                # The current hypotheses have been checked but do not meet the
                # target. More generic corpus search cannot undo counterevidence.
                gap_remedy = "angle_shift"
            found.append(
                Deficiency(
                    code="NO_VERIFIED_GAPS",
                    severity="blocking",
                    remedy=gap_remedy,
                    detail=(
                        f"Chưa đủ gap không bị bác bỏ trong phạm vi counter-search "
                        f"(cần tối thiểu {self._t.min_verified_gaps}, hiện có {len(not_refuted_gaps)}). "
                        "Khắc phục theo bằng chứng còn thiếu; đây không phải kết luận lĩnh vực đã bão hòa."
                    ),
                    measured={"verified_gaps": len(not_refuted_gaps), "required": self._t.min_verified_gaps},
                )
            )

        blocking = [d for d in found if d.severity == "blocking"]
        return Verdict(passed=not blocking, deficiencies=tuple(found), signals=signals)


def build_critic(settings: Any | None = None) -> Critic:
    """Construct the configured critic.

    Kept as a factory so a future LLM-judge or hybrid backend replaces one call
    site rather than every consumer.
    """

    if settings is None:
        return RuleBasedCritic()
    return RuleBasedCritic(
        CriticThresholds(
            min_papers=getattr(settings, "critic_min_papers", 10),
            min_valid_claims=getattr(settings, "critic_min_valid_claims", 3),
            min_grounding_rate=getattr(settings, "critic_min_grounding_rate", 0.6),
            max_singleton_share=getattr(settings, "critic_max_singleton_share", 0.5),
            min_year_span=getattr(settings, "critic_min_year_span", 3),
            min_verified_gaps=getattr(settings, "critic_min_verified_gaps", 0),
        )
    )
