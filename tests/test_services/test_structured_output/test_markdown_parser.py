"""MarkdownToJsonParser: strict parsing, structure rejections, verbatim text."""

from __future__ import annotations

import pytest

from src.services.structured_output.base import MarkdownStructureError, MarkdownSyntaxError
from src.services.structured_output.markdown_compatibility import MarkdownSchemaCompatibilityChecker
from src.services.structured_output.markdown_parser import MarkdownToJsonParser

from .conftest import REPORT_MARKDOWN, Report

parser = MarkdownToJsonParser()
root = MarkdownSchemaCompatibilityChecker().check(Report).root


def test_happy_path_builds_raw_tree():
    payload = parser.parse(REPORT_MARKDOWN, root)

    assert payload["topic"] == "RAG grounding"
    assert payload["summary"] == "A short summary."
    assert payload["reviewers"] == ["alice", "bob"]
    finding = payload["findings"][0]
    assert finding["text"] == "Finding one\nspans two lines"  # multiline verbatim
    assert finding["confidence"] == "0.87"  # raw strings; coercion is the validator's job
    assert finding["is_primary"] == "true"
    assert finding["status"] == "supported"
    assert finding["tags"] == ["rag", "grounding"]
    assert finding["attributes"]["metric_value"] == "0.87"
    assert finding["attributes"]["unit"] == "null"


def test_crlf_is_normalized():
    payload = parser.parse(REPORT_MARKDOWN.replace("\n", "\r\n"), root)
    assert payload["topic"] == "RAG grounding"


def test_unknown_heading_is_rejected():
    content = REPORT_MARKDOWN.replace("## summary", "## sumary")  # no fuzzy correction
    with pytest.raises(MarkdownStructureError, match="Unknown heading 'sumary'"):
        parser.parse(content, root)


def test_fuzzy_field_name_is_never_corrected():
    content = REPORT_MARKDOWN.replace("#### confidence", "#### confidense")
    with pytest.raises(MarkdownStructureError, match="Unknown heading 'confidense'"):
        parser.parse(content, root)


def test_missing_required_field_is_rejected():
    content = REPORT_MARKDOWN.replace("## topic\nRAG grounding\n", "")
    with pytest.raises(MarkdownStructureError, match="Missing required field 'Report.topic'"):
        parser.parse(content, root)


def test_missing_required_item_field_is_rejected():
    content = REPORT_MARKDOWN.replace("#### status\nsupported\n", "")
    with pytest.raises(MarkdownStructureError, match="Missing required field"):
        parser.parse(content, root)


def test_wrong_heading_level_is_rejected():
    content = REPORT_MARKDOWN.replace("#### confidence", "##### confidence")
    with pytest.raises(MarkdownStructureError, match="too deep"):
        parser.parse(content, root)


def test_item_heading_outside_object_array_is_rejected():
    content = REPORT_MARKDOWN.replace("## reviewers[]\n- alice\n- bob", "## reviewers[]\n\n### Item\n- alice")
    with pytest.raises(MarkdownStructureError):
        parser.parse(content, root)


def test_duplicate_heading_is_rejected():
    content = REPORT_MARKDOWN + "\n## topic\nagain\n"
    with pytest.raises(MarkdownStructureError, match="Duplicate heading 'topic'"):
        parser.parse(content, root)


def test_bullet_under_non_array_field_is_rejected():
    content = REPORT_MARKDOWN.replace("## summary\nA short summary.", "## summary\n- a bullet")
    with pytest.raises(MarkdownStructureError, match="non-array field 'Report.summary'"):
        parser.parse(content, root)


def test_bullet_under_object_array_is_rejected():
    content = REPORT_MARKDOWN.replace("## findings[]\n\n### Item", "## findings[]\n- not an item")
    with pytest.raises(MarkdownStructureError, match="array of objects"):
        parser.parse(content, root)


def test_text_after_bullets_is_rejected():
    content = REPORT_MARKDOWN.replace("## reviewers[]\n- alice\n- bob", "## reviewers[]\n- alice\ntrailing text")
    with pytest.raises(MarkdownStructureError, match="Text after bullet items"):
        parser.parse(content, root)


def test_text_under_object_field_is_rejected():
    content = REPORT_MARKDOWN.replace(
        "#### attributes\n\n##### metric_value", "#### attributes\n stray text\n\n##### metric_value"
    )
    with pytest.raises(MarkdownStructureError, match="Unexpected text under"):
        parser.parse(content, root)


def test_prose_before_root_heading_is_rejected():
    with pytest.raises(MarkdownStructureError, match="root heading"):
        parser.parse("Here you go:\n" + REPORT_MARKDOWN, root)


def test_whole_response_fence_is_rejected():
    with pytest.raises(MarkdownSyntaxError, match="code block"):
        parser.parse("```\n" + REPORT_MARKDOWN + "\n```", root)


def test_seven_level_heading_is_rejected():
    with pytest.raises(MarkdownSyntaxError, match="six heading levels"):
        parser.parse("# Report\n\n####### deep\n\n## topic\nx", root)


def test_heading_without_space_is_rejected():
    with pytest.raises(MarkdownSyntaxError, match="space after the hashes"):
        parser.parse("#Report\n\n## topic\nx", root)


def test_empty_response_is_rejected():
    with pytest.raises(MarkdownStructureError, match="empty"):
        parser.parse("   \n\n", root)


def test_wrong_root_heading_is_rejected():
    with pytest.raises(MarkdownStructureError, match="Root heading must be exactly '# Report'"):
        parser.parse(REPORT_MARKDOWN.replace("# Report", "# report"), root)


def test_content_after_root_object_is_rejected():
    with pytest.raises(MarkdownStructureError, match="outside the root object"):
        parser.parse(REPORT_MARKDOWN + "\n# Extra\n", root)


def test_empty_array_yields_empty_list():
    content = REPORT_MARKDOWN.replace("- alice\n- bob", "")
    payload = parser.parse(content, root)
    assert payload["reviewers"] == []


def test_empty_object_array_yields_empty_list():
    lines = ["# Report", "", "## topic", "t", "", "## summary", "s", "", "## findings[]", "", "## reviewers[]"]
    payload = parser.parse("\n".join(lines), root)
    assert payload["findings"] == []
    assert payload["reviewers"] == []


def test_optional_field_omission_and_empty_value():
    content = (
        "# Report\n\n## topic\nt\n\n## summary\ns\n\n"
        "## findings[]\n\n### Item\n\n#### text\nx\n\n#### confidence\n0.5\n"
        "#### is_primary\nfalse\n#### status\nuncertain\n\n## reviewers[]\n"
    )
    payload = parser.parse(content, root)
    finding = payload["findings"][0]
    assert "tags" not in finding  # optional, heading absent → omitted
    assert "attributes" not in finding


def test_null_on_non_nullable_object_is_rejected():
    from pydantic import BaseModel, ConfigDict

    class Inner(BaseModel):
        model_config = ConfigDict(extra="forbid")
        x: str

    class Model(BaseModel):
        model_config = ConfigDict(extra="forbid")
        inner: Inner

    result = MarkdownSchemaCompatibilityChecker().check(Model)
    assert result.supported
    with pytest.raises(MarkdownStructureError, match="not nullable"):
        parser.parse("# Model\n\n## inner\nnull\n", result.root)


def test_blank_separated_bullet_groups_are_merged():
    content = REPORT_MARKDOWN.replace("- rag\n- grounding", "- rag\n\n- grounding")
    payload = parser.parse(content, root)
    assert payload["findings"][0]["tags"] == ["rag", "grounding"]


def test_multiline_text_preserves_internal_blank_lines():
    content = REPORT_MARKDOWN.replace(
        "## summary\nA short summary.",
        "## summary\nFirst paragraph.\n\nSecond paragraph.",
    )
    payload = parser.parse(content, root)
    assert payload["summary"] == "First paragraph.\n\nSecond paragraph."
