"""Verification tests for claim contradiction detection (improvement plan G5.3).

Reading behaviour #6: papers disagree. The synthesis must name the
disagreement instead of averaging it away. Deterministic lexicon pairing:

- opposite stances on a shared subject      -> flagged pair with provenance;
- same stance, or no shared subject         -> never flagged;
- mixed/neutral language                    -> never flagged (silence is cheap,
  a false contradiction is not);
- invalid claims are ignored.
"""

from __future__ import annotations

from src.services.claim_contradictions import find_contradictions


def _claim(cid: str, text: str, papers: list[str] | None = None) -> dict:
    return {
        "claim_id": cid,
        "text": text,
        "validation_status": "valid",
        "supporting_paper_ids": papers or [f"p_{cid}"],
    }


def test_opposite_stances_on_shared_subject_are_flagged():
    claims = [
        _claim("c1", "UNETR outperforms CNN baselines on abdominal CT segmentation accuracy."),
        _claim("c2", "UNETR shows no significant improvement over CNN baselines on CT volumes."),
    ]
    pairs = find_contradictions(claims)
    assert len(pairs) == 1
    pair = pairs[0]
    assert {pair["claim_a"]["stance"], pair["claim_b"]["stance"]} == {"positive", "negative"}
    assert pair["subject_terms"], "the shared subject must be named"
    assert {pair["claim_a"]["claim_id"], pair["claim_b"]["claim_id"]} == {"c1", "c2"}


def test_same_stance_is_never_flagged():
    claims = [
        _claim("c1", "Swin UNETR improves dice score over V-Net."),
        _claim("c2", "Swin UNETR outperforms V-Net on MRI segmentation."),
    ]
    assert find_contradictions(claims) == []


def test_no_shared_subject_is_never_flagged():
    claims = [
        _claim("c1", "Transformer A improves prostate segmentation accuracy."),
        _claim("c2", "Federated learning shows no significant gain for ultrasound."),
    ]
    assert find_contradictions(claims) == []


def test_mixed_or_neutral_language_is_not_flagged():
    claims = [
        _claim("c1", "The authors report higher throughput for UNETR on CT."),
        # "comparable performance" + "improves" in one text -> ambiguous, skip.
        _claim("c2", "UNETR achieves comparable performance while training improves speed."),
    ]
    assert find_contradictions(claims) == []


def test_invalid_claims_are_ignored():
    claims = [
        {**_claim("c1", "UNETR outperforms all baselines."), "validation_status": "rejected"},
        _claim("c2", "UNETR fails to improve upon simple U-Net."),
    ]
    assert find_contradictions(claims) == []


def test_max_results_limits_output_and_stops_early():
    claims = [
        _claim(
            f"c{i}",
            f"Method {i} outperforms baseline on task {i}."
            if i % 2 == 0
            else f"Method {i} shows no significant improvement on task {i}.",
        )
        for i in range(20)
    ]
    # 10 valid claims positive, 10 negative; many share generic subject tokens only.
    # Force shared subject by repeating a keyword.
    claims = [
        _claim("pos", "Transformer outperforms CNN on medical imaging."),
        _claim("neg", "Transformer shows no significant improvement on medical imaging."),
        _claim("pos2", "UNETR outperforms CNN on medical imaging."),
        _claim("neg2", "UNETR shows no significant improvement on medical imaging."),
        _claim("pos3", "Swin outperforms CNN on medical imaging."),
        _claim("neg3", "Swin shows no significant improvement on medical imaging."),
    ]
    assert len(find_contradictions(claims, max_results=2)) == 2
    assert len(find_contradictions(claims, max_results=5)) == 5


def test_benchmark_timing_is_acceptable_for_large_inputs():
    import time

    claims = [
        _claim(
            f"c{i}",
            f"Method {i} outperforms baseline on task {i % 5}."
            if i % 2 == 0
            else f"Method {i} shows no significant improvement on task {i % 5}.",
        )
        for i in range(500)
    ]
    start = time.perf_counter()
    result = find_contradictions(claims)
    elapsed = time.perf_counter() - start
    assert elapsed < 1.0, f"find_contradictions(500) took {elapsed:.3f}s, expected <1s"
    assert len(result) <= 10
