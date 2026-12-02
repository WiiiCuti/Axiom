"""The ledger exists to make silent data loss loud.

Each test below encodes a failure that actually reached production and went
unnoticed because nothing aggregated the per-stage numbers.
"""

from __future__ import annotations

import logging

from src.services.pipeline_ledger import PipelineLedger, field_attrition, ledger_from_state


def test_field_attrition_names_a_key_dropped_by_an_intermediate_store():
    """Papers entered ranking with a PDF link and came back without one.

    Nothing raised: pdf_url is optional, so every paper simply fell back to its
    abstract and the whole full-text path stopped running.
    """
    before = [
        {"paper_id": "W1", "pdf_url": "https://example.test/W1.pdf", "source": "openalex"},
        {"paper_id": "W2", "pdf_url": "https://example.test/W2.pdf", "source": "arxiv"},
    ]
    after = [{"paper_id": "W1", "source": "openalex"}, {"paper_id": "W2", "source": "openalex"}]

    assert field_attrition(before, after, track=("pdf_url", "source")) == ["pdf_url"]


def test_field_attrition_ignores_keys_that_were_never_populated():
    before = [{"paper_id": "W1"}, {"paper_id": "W2"}]
    after = [{"paper_id": "W1"}, {"paper_id": "W2"}]

    assert field_attrition(before, after, track=("pdf_url",)) == []


def test_unexplained_counts_items_that_vanished_without_a_reason():
    ledger = PipelineLedger("job_1")

    entry = ledger.record("screen_papers", received=42, emitted=20, dropped={"judged_irrelevant": 7})

    assert entry.unexplained == 15


def test_fully_accounted_stage_reports_no_unexplained_loss():
    ledger = PipelineLedger("job_1")

    entry = ledger.record(
        "screen_papers",
        received=42,
        emitted=20,
        dropped={"below_embedding_threshold": 15, "judged_irrelevant": 7},
    )

    assert entry.unexplained == 0
    assert entry.as_dict()["dropped"] == {"below_embedding_threshold": 15, "judged_irrelevant": 7}


def test_a_lost_field_is_logged_loudly_enough_to_notice(caplog):
    ledger = PipelineLedger("job_1")

    with caplog.at_level(logging.WARNING, logger="src.services.pipeline_ledger"):
        ledger.record("screen_papers", received=42, emitted=20, fields_lost=["pdf_url"])

    assert "lost_fields=pdf_url" in caplog.text


def test_log_line_carries_every_number_on_one_greppable_line():
    ledger = PipelineLedger("job_7")

    entry = ledger.record(
        "ingest_full_text",
        received=20,
        emitted=0,
        dropped={"no_pdf_url": 20},
        backend="primary",
    )
    line = entry.as_log_line("job_7")

    assert line.startswith("LEDGER job=job_7 stage=ingest_full_text")
    assert "received=20" in line and "emitted=0" in line and "dropped=no_pdf_url:20" in line
    assert "backend=primary" in line


def test_concerns_describe_each_way_a_run_silently_degrades():
    ledger = PipelineLedger("job_1")
    ledger.record("screen_papers", received=42, emitted=20, fields_lost=["pdf_url"])
    ledger.record("ingest_full_text", received=20, emitted=0, dropped={"no_pdf_url": 20})
    ledger.record("extract_evidence", received=20, emitted=17)

    concerns = ledger.concerns()

    assert any("pdf_url" in item for item in concerns)
    assert any("không phát ra gì" in item for item in concerns)
    assert any("không rõ lý do" in item for item in concerns)


def test_ledger_survives_the_round_trip_through_agent_state():
    """Nodes hand state to each other as plain dicts, so records must rebuild."""
    ledger = PipelineLedger("job_1")
    ledger.record("search_academic_sources", received=60, emitted=42)

    resumed = ledger_from_state({"job_id": "job_1", "_ledger": ledger.as_list()})
    resumed.record("screen_papers", received=42, emitted=20)

    assert [entry.stage for entry in resumed.records] == ["search_academic_sources", "screen_papers"]
