from types import SimpleNamespace

from src.services.structured_output.base import StructuredOutputEvent
from src.services.structured_output.observability import make_structured_output_event_recorder


def test_shared_recorder_writes_one_row_per_provider_request(monkeypatch):
    rows = []

    class Recorder:
        def __init__(self, database_url):
            assert database_url == "sqlite:///test.db"

        def record(self, **kwargs):
            rows.append(kwargs)

    monkeypatch.setattr("src.config.get_settings", lambda: SimpleNamespace(database_url="sqlite:///test.db"))
    monkeypatch.setattr("src.services.budget.LLMUsageRecorder", Recorder)
    monkeypatch.setattr(
        "src.services.observability.current_context",
        lambda: {"job_id": "job-1", "request_id": "trace-1"},
    )
    callback = make_structured_output_event_recorder("research_planning")

    callback(
        StructuredOutputEvent(
            provider="openai",
            model="gpt-test",
            structured_output_mode="markdown_structured_output",
            parse_success=False,
            validation_success=False,
            retry_count=0,
            parse_error="bad markdown",
            tokens_prompt=10,
            tokens_completion=2,
        )
    )
    callback(
        StructuredOutputEvent(
            provider="openai",
            model="gpt-test",
            structured_output_mode="markdown_structured_output",
            parse_success=True,
            validation_success=True,
            retry_count=1,
            tokens_prompt=12,
            tokens_completion=3,
        )
    )

    assert [row["attempt"] for row in rows] == [1, 2]
    assert [(row["tokens_prompt"], row["tokens_completion"]) for row in rows] == [(10, 2), (12, 3)]
    assert [row["status"] for row in rows] == ["error", "success"]
    assert all(row["job_id"] == "job-1" and row["trace_id"] == "trace-1" for row in rows)


def test_shared_recorder_skips_local_mode_decisions(monkeypatch):
    class Recorder:
        def __init__(self, _database_url):
            raise AssertionError("local decision must not create a recorder")

    monkeypatch.setattr("src.services.budget.LLMUsageRecorder", Recorder)
    callback = make_structured_output_event_recorder("research_planning")

    callback(
        StructuredOutputEvent(
            provider="openai",
            model="gpt-test",
            structured_output_mode="json_mode",
            parse_success=False,
            validation_success=False,
            provider_request_made=False,
        )
    )
