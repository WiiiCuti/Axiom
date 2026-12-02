"""Phase C projections must preserve evidence without creating corpus members."""

from __future__ import annotations

from src.services.repositories.workspace import counter_search_evidence_entries


def test_counter_search_evidence_projection_is_version_snapshot_ready():
    candidate = {
        "paper_id": "W_external",
        "title": "Direct evaluation paper",
        "abstract": "We evaluate the method on volumetric imaging.",
        "authors": ["A. Author"],
        "year": 2025,
        "doi": "10.1000/example",
        "url": "https://example.org/paper",
        "source": "openalex",
        "found_by_query": "method volumetric imaging",
        "relevance_score": 0.62,
    }
    report = {
        "potential_gaps": [
            {
                "gap_id": "gap_1",
                "aspect": "Evaluation of the method on volumetric imaging",
                "scope_statement": "The corpus did not mention this evaluation.",
                "counter_search_query": "method volumetric imaging",
                "verification_status": "counter_evidence_confirmed_by_abstract",
                "counter_search_attempts": [
                    {
                        "requested_query": "method volumetric imaging",
                        "executed_query": "method volumetric imaging",
                        "successful_sources": ["openalex"],
                        "failed_sources": ["semantic_scholar"],
                        "warnings": ["semantic_scholar: rate limited"],
                        "result_count": 1,
                        "candidate_count": 1,
                        "internal_conflict_count": 0,
                        "error": None,
                    }
                ],
                "counter_evidence_candidates": [candidate],
                "internal_consistency_conflicts": [{**candidate, "paper_id": "W_corpus"}],
                "counter_evidence_adjudications": [
                    {
                        "paper_id": "W_external",
                        "relation": "directly_addresses_gap",
                        "evidence_quote": "We evaluate the method on volumetric imaging.",
                        "quote_validated": True,
                    }
                ],
            }
        ]
    }

    entries = counter_search_evidence_entries(report)

    assert [entry["entry_type"] for entry in entries] == [
        "counter_search_attempt",
        "counter_evidence_candidate",
        "internal_consistency_conflict",
        "abstract_adjudication",
    ]
    attempt, candidate_entry, conflict, adjudication = entries
    assert attempt["payload_json"]["failed_sources"] == ["semantic_scholar"]
    assert candidate_entry["paper_id"] == "W_external"
    assert candidate_entry["payload_json"]["candidate"] == candidate
    assert conflict["paper_id"] == "W_corpus"
    assert adjudication["relation"] == "directly_addresses_gap"
    assert adjudication["evidence_quote"] in candidate["abstract"]
    assert adjudication["quote_validated"] is True


def test_counter_search_evidence_projection_does_not_create_entries_without_evidence():
    assert (
        counter_search_evidence_entries(
            {"potential_gaps": [{"gap_id": "gap_empty", "verification_status": "not_refuted_by_counter_search"}]}
        )
        == []
    )
