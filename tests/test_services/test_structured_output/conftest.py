"""Axiom conftest module."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Literal

from langchain_core.messages import HumanMessage
from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class MockPrompt:
    """Minimal ChatPromptTemplate stand-in: formats to one human message."""

    def __init__(self, template: str = "task") -> None:
        self.template = template

    def format_messages(self, **inputs) -> list:
        return [HumanMessage(content=f"{self.template} {inputs}")]

    def __or__(self, other):
        return other


class RawClient:
    """OpenAI-style raw client whose ainvoke returns queued contents."""

    def __init__(self, responses: list) -> None:
        self.responses = list(responses)
        self.calls: list[list] = []
        self.bound_kwargs: dict | None = None
        self.bind_error: Exception | None = None

    async def ainvoke(self, messages):
        self.calls.append(messages)
        if not self.responses:
            raise AssertionError("RawClient ran out of queued responses")
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return SimpleNamespace(content=item, usage_metadata={"input_tokens": 10, "output_tokens": 5})

    def bind(self, **kwargs):
        if self.bind_error is not None:
            raise self.bind_error
        self.bound_kwargs = dict(kwargs)
        return self


class NativeClient:
    """Client mock for with_structured_output paths."""

    def __init__(
        self,
        *,
        envelope: object = None,
        parsed: object = None,
        error: Exception | None = None,
        reject_include_raw: bool = False,
    ) -> None:
        self.envelope = envelope
        self.parsed = parsed
        self.error = error
        self.reject_include_raw = reject_include_raw
        self.structured_calls = 0
        self.include_raw_requested: list[bool] = []

    def with_structured_output(self, schema, include_raw=None, **kwargs):
        self.structured_calls += 1
        self.include_raw_requested.append(bool(include_raw))
        if include_raw and self.reject_include_raw:
            raise TypeError("with_structured_output() got an unexpected keyword argument 'include_raw'")
        client = self

        async def ainvoke(_inputs):
            if client.error is not None:
                raise client.error
            if client.envelope is not None:
                return client.envelope
            return client.parsed

        return SimpleNamespace(ainvoke=ainvoke)


class MockCandidate:
    """LLMClientCandidate stand-in carrying endpoint metadata."""

    def __init__(
        self,
        client,
        *,
        provider: str = "openai",
        model: str = "gpt-test",
        host: str = "https://api.test/v1",
        native_schema_supported: bool = True,
    ) -> None:
        self.client = client
        self.endpoint = SimpleNamespace(provider=provider, model=model, host=host, label=f"{provider}:{model}")
        self.native_schema_supported = native_schema_supported

    def with_structured_output(self, *args, **kwargs):
        return self.client.with_structured_output(*args, **kwargs)

    async def ainvoke(self, *args, **kwargs):
        return await self.client.ainvoke(*args, **kwargs)


class Attributes(StrictModel):
    metric_value: float
    unit: str | None = None


class Finding(StrictModel):
    text: str
    confidence: float
    is_primary: bool
    status: Literal["supported", "refuted", "uncertain"]
    tags: list[str] = Field(default_factory=list)
    attributes: Attributes | None = None


class Report(StrictModel):
    """Canary-shaped schema that fits the supported Markdown subset (depth <= 5)."""

    topic: str
    summary: str
    findings: list[Finding] = Field(default_factory=list)
    reviewers: list[str] = Field(default_factory=list)


REPORT_MARKDOWN = """\
# Report

## topic
RAG grounding

## summary
A short summary.

## findings[]

### Item

#### text
Finding one
spans two lines

#### confidence
0.87

#### is_primary
true

#### status
supported

#### tags[]
- rag
- grounding

#### attributes

##### metric_value
0.87

##### unit
null

## reviewers[]
- alice
- bob
"""

REPORT_EXPECTED = Report(
    topic="RAG grounding",
    summary="A short summary.",
    findings=[
        Finding(
            text="Finding one\nspans two lines",
            confidence=0.87,
            is_primary=True,
            status="supported",
            tags=["rag", "grounding"],
            attributes=Attributes(metric_value=0.87, unit=None),
        )
    ],
    reviewers=["alice", "bob"],
)
