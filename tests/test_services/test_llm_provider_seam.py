"""P2 seam tests: plain-text LLM calls go through one recorded symbol.

The seam contract (docs/design/REPLAN_AUTONOMOUS_AGENT.md §3.4): any caller
needing a one-shot text answer depends on ``get_llm_provider()``, and the
default implementation writes an ``ai_interaction_logs`` row for both the
success and the failure path — no text call may bypass budget accounting.
"""

from types import SimpleNamespace

import pytest

from src.services import llm as llm_module
from src.services.llm import RoutedLLMProvider, get_llm_provider


class _RecordingRecorder:
    def __init__(self, database_url: str) -> None:
        self.calls: list[dict] = []

    def record(self, **kwargs) -> None:
        self.calls.append(kwargs)


def _fake_candidate(monkeypatch, response=None, error=None) -> None:
    class _Client:
        async def ainvoke(self, messages):
            if error is not None:
                raise error
            return response

    candidate = SimpleNamespace(
        endpoint=SimpleNamespace(provider="google", model="gemini-test", key_id="seam-key"),
        client=_Client(),
    )
    monkeypatch.setattr(
        llm_module,
        "get_llm_candidates",
        lambda: [candidate],
    )


@pytest.fixture(autouse=True)
def _fresh_provider_cache():
    get_llm_provider.cache_clear()
    yield
    get_llm_provider.cache_clear()


def test_invoke_text_records_ok_usage(monkeypatch):
    response = SimpleNamespace(
        content="the answer",
        response_metadata={"usage_metadata": {"input_tokens": 120, "output_tokens": 30}},
    )
    _fake_candidate(monkeypatch, response=response)
    recorder = _RecordingRecorder("postgresql://unused")
    monkeypatch.setattr("src.services.budget.LLMUsageRecorder", lambda url: recorder)

    result = RoutedLLMProvider().invoke_text(
        [SimpleNamespace(content="hi")], job_id="job_seam", node_name="answer_message"
    )

    assert result is response
    assert len(recorder.calls) == 1
    call = recorder.calls[0]
    assert call["status"] == "ok"
    assert call["tokens_prompt"] == 120
    assert call["tokens_completion"] == 30
    assert call["provider"] == "google"
    assert call["model"] == "gemini-test"
    assert call["job_id"] == "job_seam"
    assert call["node_name"] == "answer_message"


def test_invoke_text_records_error_then_reraises(monkeypatch):
    _fake_candidate(monkeypatch, error=RuntimeError("provider down"))
    recorder = _RecordingRecorder("postgresql://unused")
    monkeypatch.setattr("src.services.budget.LLMUsageRecorder", lambda url: recorder)

    with pytest.raises(RuntimeError, match="provider down"):
        RoutedLLMProvider().invoke_text([], job_id="job_seam", node_name="answer_message")

    assert recorder.calls[0]["status"] == "error"
    assert recorder.calls[0]["error_type"] == "RuntimeError"


def test_usage_extraction_handles_missing_metadata(monkeypatch):
    response = SimpleNamespace(content="no metadata", response_metadata={})
    _fake_candidate(monkeypatch, response=response)
    recorder = _RecordingRecorder("postgresql://unused")
    monkeypatch.setattr("src.services.budget.LLMUsageRecorder", lambda url: recorder)

    RoutedLLMProvider().invoke_text([], job_id="adhoc", node_name="llm_text")

    assert recorder.calls[0]["tokens_prompt"] is None
    assert recorder.calls[0]["tokens_completion"] is None


def test_provider_is_swappable_through_one_symbol(monkeypatch):
    class _FakeProvider:
        def invoke_text(self, messages, *, job_id, node_name):
            return SimpleNamespace(content="swapped")

    monkeypatch.setattr(llm_module, "RoutedLLMProvider", _FakeProvider)
    provider = get_llm_provider()
    assert isinstance(provider, _FakeProvider)
    assert provider.invoke_text([], job_id="adhoc", node_name="t").content == "swapped"
