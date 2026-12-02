from src.services.jobs import _progress_payload


def test_progress_payload_summarizes_gap_verification_and_contradictions():
    progress = _progress_payload(
        {
            "potential_gaps": [
                {
                    "verification_status": "not_refuted_by_counter_search",
                    "gap_card": {"pairs": []},
                    "card_critique": {"verdict": "sound"},
                },
                {"verification_status": "counter_evidence_candidate"},
                {"verification_status": "counter_evidence_confirmed_by_abstract"},
                {"verification_status": "contested"},
                {"verification_status": "counter_search_failed"},
                {"verification_status": "under_sampled"},
            ],
            "contradictions": [{"claim_a": {}, "claim_b": {}}],
        }
    )

    assert progress["gap_summary"] == {
        "total": 6,
        "not_refuted": 1,
        "counter_evidence_candidates": 1,
        "counter_evidence_confirmed_by_abstract": 1,
        "internal_consistency_conflicts": 0,
        "contested": 1,
        "failed": 1,
        "incomplete": 0,
        "under_sampled": 1,
        "with_card": 1,
        "with_critique": 1,
    }
    assert progress["contradictions_count"] == 1
