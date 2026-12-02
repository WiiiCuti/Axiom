"""Attribution audit to detect suspected confounding and attribution hallucination."""

from __future__ import annotations

from typing import Any


def compute_attribution_audit(baseline_score: float | None, rounds: list[dict[str, Any]]) -> dict[str, Any]:
    """Audit whether score gains are suspected to be confounded across rounds.

    NOTE ON SCIENTIFIC RIGOR:
      - This audit is a heuristic consistency check across optimization rounds, NOT a formal proof of causality.
      - causation_verified is ALWAYS False because heuristic audits cannot substitute for ablation studies.
      - risk_level="no_spike_detected" indicates NO INTER-ROUND CONFOUNDING SPIKE was detected; it does NOT
        represent a comprehensive assessment of overall research validity or prove the core mechanism caused the gain.
      - It does NOT verify source-only adherence, single-mechanism purity within Round 1, or unprompted test-time tricks.

    Attribution Risk Condition (Suspected Confounding):
      - Round 1 implements the pure hypothesis in isolation.
      - If Round 1 shows no meaningful improvement over baseline (delta < 0.01),
        but a subsequent round (e.g. Round 2) introduces auxiliary techniques and achieves
        a gain (delta >= 0.01 over baseline), the gain cannot be attributed to the core hypothesis without ablation.
      - In this situation, risk_level is set to 'suspected_confounding', has_attribution_risk is set to True,
        and a cautionary warning is emitted.
    """
    valid_rounds = [r for r in rounds if r.get("status") == "valid" and r.get("metrics", {}).get("mean") is not None]
    if not rounds or not valid_rounds:
        return {
            "audit_status": "no_rounds" if not rounds else "inconclusive",
            "risk_level": "inconclusive",
            "has_attribution_risk": False,
            "causation_verified": False,
            "audit_scope": "inter_round_auxiliary_spike_only",
            "baseline_score": baseline_score,
            "round_1_score": None,
            "best_score": None,
            "round_1_gain": None,
            "best_gain": None,
            "best_round": None,
            "auxiliary_techniques": [],
            "warning": "Audit inconclusive: no valid evaluation rounds found."
            if rounds
            else "Audit inconclusive: no rounds recorded.",
        }

    auxiliary_techniques: list[str] = []
    for r in valid_rounds:
        for tech in r.get("auxiliary_techniques") or []:
            if tech and tech not in auxiliary_techniques:
                auxiliary_techniques.append(tech)

    best_round = max(valid_rounds, key=lambda r: r.get("metrics", {}).get("mean", float("-inf")))
    best_score = best_round.get("metrics", {}).get("mean")

    round_1 = next((r for r in valid_rounds if r.get("round") == 1), None)
    round_1_score = round_1.get("metrics", {}).get("mean") if round_1 else None

    if baseline_score is None:
        return {
            "audit_status": "inconclusive",
            "risk_level": "inconclusive",
            "has_attribution_risk": False,
            "causation_verified": False,
            "audit_scope": "inter_round_auxiliary_spike_only",
            "baseline_score": None,
            "round_1_score": round_1_score,
            "best_score": best_score,
            "round_1_gain": None,
            "best_gain": None,
            "best_round": best_round.get("round") if best_round else None,
            "auxiliary_techniques": auxiliary_techniques,
            "warning": "Audit inconclusive: baseline score is missing.",
        }

    best_gain = best_score - baseline_score if best_score is not None else None

    if round_1 is None or round_1_score is None:
        return {
            "audit_status": "inconclusive",
            "risk_level": "inconclusive",
            "has_attribution_risk": False,
            "causation_verified": False,
            "audit_scope": "inter_round_auxiliary_spike_only",
            "baseline_score": baseline_score,
            "round_1_score": None,
            "best_score": best_score,
            "round_1_gain": None,
            "best_gain": round(best_gain, 4) if best_gain is not None else None,
            "best_round": best_round.get("round") if best_round else None,
            "auxiliary_techniques": auxiliary_techniques,
            "warning": "Audit inconclusive: Round 1 (pure hypothesis isolation) is missing.",
        }

    round_1_gain = round_1_score - baseline_score

    has_risk = False
    risk_level = "no_spike_detected"
    warning = None

    # If Round 1 (pure hypothesis) had no meaningful gain (< 0.01)
    # but final best round exceeded baseline (>= 0.01)
    if round_1_gain < 0.01 and best_gain is not None and best_gain >= 0.01:
        has_risk = True
        risk_level = "suspected_confounding"
        if auxiliary_techniques:
            aux_desc = f" with declared auxiliary techniques ({', '.join(auxiliary_techniques)})"
        else:
            aux_desc = " without declared auxiliary techniques (untracked modifications suspected)"
        warning = (
            f"ATTRIBUTION RISK DETECTED: Suspected confounding. Round 1 (pure hypothesis) gained only {round_1_gain:+.4f} "
            f"over baseline ({baseline_score:.4f} -> {round_1_score:.4f}), but Round {best_round.get('round')} "
            f"achieved {best_score:.4f} ({best_gain:+.4f} gain){aux_desc}. "
            "Without formal ablation isolating later modifications from the core hypothesis, "
            "this gain cannot be claimed as evidence for the core hypothesis."
        )

    return {
        "audit_status": "evaluated",
        "risk_level": risk_level,
        "has_attribution_risk": has_risk,
        "causation_verified": False,
        "audit_scope": "inter_round_auxiliary_spike_only",
        "baseline_score": baseline_score,
        "round_1_score": round_1_score,
        "best_score": best_score,
        "round_1_gain": round(round_1_gain, 4),
        "best_gain": round(best_gain, 4) if best_gain is not None else None,
        "best_round": best_round.get("round"),
        "auxiliary_techniques": auxiliary_techniques,
        "warning": warning,
    }
