"""MarkdownTemplateGenerator: schema-derived template and rules."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from src.services.structured_output.markdown_compatibility import MarkdownSchemaCompatibilityChecker
from src.services.structured_output.markdown_template import MarkdownTemplateGenerator

checker = MarkdownSchemaCompatibilityChecker()
generator = MarkdownTemplateGenerator()


class Attributes(BaseModel):
    model_config = ConfigDict(extra="forbid")

    metric_value: float
    unit: str | None = None


class Finding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    status: Literal["supported", "refuted", "uncertain"]
    tags: list[str] = Field(default_factory=list)
    attributes: Attributes | None = None


class Report(BaseModel):
    model_config = ConfigDict(extra="forbid")

    topic: str
    findings: list[Finding] = Field(default_factory=list)


def test_template_structure_mirrors_the_schema():
    contract = generator.generate(checker.check(Report).root)

    assert contract.schema_name == "Report"
    assert contract.template == (
        "# Report\n"
        "\n"
        "## topic\n"
        "\n"
        "## findings[]\n"
        "\n"
        "### Item\n"
        "\n"
        "#### text\n"
        "\n"
        "#### status\n"
        "\n"
        "#### tags[]\n"
        "\n"
        "#### attributes\n"
        "\n"
        "##### metric_value\n"
        "\n"
        "##### unit\n"
    )


def test_rules_describe_contract_and_fields():
    contract = generator.generate(checker.check(Report).root)

    for rule in (
        "Headings ending with [] are arrays.",
        'For arrays of objects, create one "Item" heading for each object.',
        'Use only "true" or "false" for booleans.',
        "Do not output JSON.",
    ):
        assert rule in contract.rules

    # Field-specific rules: enums, nullability, optional headings, numbers.
    assert "Report.findings[].status must be exactly one of: supported | refuted | uncertain" in contract.rules
    assert "Report.findings[].attributes.unit may be null" in contract.rules
    assert "the Report.findings[].attributes.unit heading may be omitted entirely" in contract.rules
    assert "Report.findings[].attributes.metric_value must be a number" in contract.rules
    assert "each Report.findings[].tags[] item must be" in contract.rules  # primitive-array item rule
