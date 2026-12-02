"""SchemaValidator: schema-driven coercion, strict validation, error classification."""

from __future__ import annotations

import pytest
from pydantic import BaseModel, ConfigDict, model_validator

from src.services.structured_output.base import CrossReferenceError, SchemaValidationError
from src.services.structured_output.markdown_compatibility import MarkdownSchemaCompatibilityChecker
from src.services.structured_output.markdown_parser import MarkdownToJsonParser
from src.services.structured_output.validator import SchemaValidator

from .conftest import REPORT_EXPECTED, REPORT_MARKDOWN, Report

validator = SchemaValidator()
parser = MarkdownToJsonParser()
root = MarkdownSchemaCompatibilityChecker().check(Report).root


def test_markdown_pipeline_produces_the_domain_object():
    payload = parser.parse(REPORT_MARKDOWN, root)
    value = validator.validate_markdown(payload, Report, root)
    assert value == REPORT_EXPECTED
    assert isinstance(value, Report)


def test_coercion_is_schema_driven():
    payload = parser.parse(REPORT_MARKDOWN, root)
    finding = payload["findings"][0]
    coerced = validator.validate_markdown(payload, Report, root).findings[0]
    assert coerced.confidence == 0.87 and isinstance(coerced.confidence, float)
    assert coerced.is_primary is True and isinstance(coerced.is_primary, bool)
    assert coerced.attributes.metric_value == 0.87
    assert coerced.attributes.unit is None  # "null" literal → None on a nullable field
    assert finding["confidence"] == "0.87"  # the parser left it raw


def test_integer_coercion_rejects_floats_and_garbage():
    class Model(BaseModel):
        model_config = ConfigDict(extra="forbid")
        year: int

    result = MarkdownSchemaCompatibilityChecker().check(Model)
    assert result.supported

    payload = parser.parse("# Model\n\n## year\n2025\n", result.root)
    assert validator.validate_markdown(payload, Model, result.root).year == 2025

    payload = parser.parse("# Model\n\n## year\n2025.5\n", result.root)
    with pytest.raises(SchemaValidationError, match="must be an integer"):
        validator.validate_markdown(payload, Model, result.root)

    payload = parser.parse("# Model\n\n## year\nunknown\n", result.root)
    with pytest.raises(SchemaValidationError, match="must be an integer"):
        validator.validate_markdown(payload, Model, result.root)


def test_boolean_coercion_accepts_only_true_false():
    class Model(BaseModel):
        model_config = ConfigDict(extra="forbid")
        flag: bool

    result = MarkdownSchemaCompatibilityChecker().check(Model)

    payload = parser.parse("# Model\n\n## flag\ntrue\n", result.root)
    assert validator.validate_markdown(payload, Model, result.root).flag is True

    payload = parser.parse("# Model\n\n## flag\nyes\n", result.root)
    with pytest.raises(SchemaValidationError, match="must be 'true' or 'false'"):
        validator.validate_markdown(payload, Model, result.root)


def test_enum_violation_is_rejected():
    payload = parser.parse(REPORT_MARKDOWN.replace("#### status\nsupported", "#### status\nbogus"), root)
    with pytest.raises(SchemaValidationError, match="must be exactly one of"):
        validator.validate_markdown(payload, Report, root)


def test_null_on_non_nullable_scalar_is_rejected():
    payload = parser.parse(REPORT_MARKDOWN.replace("## topic\nRAG grounding", "## topic\nnull"), root)
    with pytest.raises(SchemaValidationError, match="not nullable"):
        validator.validate_markdown(payload, Report, root)


def test_validate_payload_rejects_extra_fields():
    with pytest.raises(SchemaValidationError, match="does not match the required schema"):
        validator.validate_payload({"topic": "t", "summary": "s", "unexpected": 1}, Report)


def test_validate_payload_strict_types():
    with pytest.raises(SchemaValidationError, match="does not match the required schema"):
        validator.validate_payload(
            {
                "topic": "t",
                "summary": "s",
                "findings": [{"text": "x", "confidence": "0.9", "is_primary": True, "status": "supported"}],
            },
            Report,
        )


class Mention(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mention_id: str


class Relation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_ref: str
    target_mention_id: str


class Extraction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mentions: list[Mention]
    relations: list[Relation]

    @model_validator(mode="after")
    def _references_known_mentions(self) -> Extraction:
        ids = {mention.mention_id for mention in self.mentions}
        for relation in self.relations:
            if relation.target_mention_id not in ids:
                raise ValueError("relation references an unknown mention")
        return self


def test_cross_reference_failure_is_classified():
    result = MarkdownSchemaCompatibilityChecker().check(Extraction)
    assert result.supported, result.reason

    content = (
        "# Extraction\n\n## mentions[]\n\n### Item\n\n#### mention_id\nm1\n\n"
        "## relations[]\n\n### Item\n\n#### source_ref\nCURRENT_PAPER\n#### target_mention_id\nm999\n"
    )
    payload = parser.parse(content, result.root)
    with pytest.raises(CrossReferenceError, match="references an unknown mention"):
        validator.validate_markdown(payload, Extraction, result.root)
