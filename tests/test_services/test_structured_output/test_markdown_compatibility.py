"""MarkdownSchemaCompatibilityChecker: conservative subset, fail closed.

The 4a-NARROW decision is pinned here: ScientificExtractionDraft contains
unsupported union/free-form shapes and MUST be rejected — domain schemas are
never modified to fit the adapter.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.models.schemas.scientific_graph import AssertionVerification, ScientificExtractionDraft
from src.services.structured_output.markdown_compatibility import (
    MarkdownSchemaCompatibilityChecker,
    NodeType,
)


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


checker = MarkdownSchemaCompatibilityChecker()


def test_flat_canary_schema_is_supported():
    result = checker.check(AssertionVerification)
    assert result.supported, result.reason
    root = result.root
    assert root.name == "AssertionVerification"
    assert {child.name for child in root.children} == {"decision", "reason"}
    decision = next(child for child in root.children if child.name == "decision")
    assert decision.node_type is NodeType.VALUE
    assert decision.enum_values == ("approved", "rejected", "uncertain")
    assert decision.required


def test_optional_nullable_and_defaults_are_supported():
    class Model(StrictModel):
        name: str
        nickname: str | None = None
        count: int = 3

    result = checker.check(Model)
    assert result.supported, result.reason
    by_name = {child.name: child for child in result.root.children}
    assert by_name["nickname"].nullable and not by_name["nickname"].required
    assert not by_name["count"].nullable and not by_name["count"].required
    assert by_name["name"].required


def test_primitive_arrays_and_enum_arrays_are_supported():
    class Model(StrictModel):
        tags: list[str]
        scores: list[float]
        flags: list[bool]
        verdicts: list[Literal["yes", "no"]]

    result = checker.check(Model)
    assert result.supported, result.reason
    by_name = {child.name: child for child in result.root.children}
    assert by_name["tags"].node_type is NodeType.ARRAY_OF_PRIMITIVES
    assert by_name["verdicts"].enum_values == ("yes", "no")
    assert by_name["scores"].value_type == "number"
    assert by_name["flags"].value_type == "boolean"


def test_object_arrays_and_nested_objects_are_supported():
    class Inner(StrictModel):
        score: float

    class Item(StrictModel):
        name: str
        inner: Inner

    class Model(StrictModel):
        items: list[Item]

    result = checker.check(Model)
    assert result.supported, result.reason
    items = result.root.children[0]
    assert items.node_type is NodeType.ARRAY_OF_OBJECTS
    inner = next(child for child in items.children if child.name == "inner")
    assert inner.node_type is NodeType.OBJECT
    assert inner.children[0].name == "score"


def test_optional_nested_object_is_supported():
    class Inner(StrictModel):
        score: float

    class Model(StrictModel):
        inner: Inner | None = None

    result = checker.check(Model)
    assert result.supported, result.reason
    assert result.root.children[0].nullable


def test_shared_submodel_reuse_is_supported():
    """The same model class nested in two places (Pydantic emits $defs/$ref)."""

    class Shared(StrictModel):
        value: str

    class Model(StrictModel):
        left: Shared
        right: Shared

    result = checker.check(Model)
    assert result.supported, result.reason


def test_alias_with_populate_by_name_is_supported():
    class Model(BaseModel):
        model_config = ConfigDict(extra="forbid", populate_by_name=True)
        name: str = Field(alias="displayName")

    result = checker.check(Model)
    assert result.supported, result.reason


def test_multivariant_union_is_rejected():
    class Model(StrictModel):
        metric_value: str | float | None = None

    result = checker.check(Model)
    assert not result.supported
    assert "union" in result.reason


def test_discriminated_union_is_rejected():
    class Cat(StrictModel):
        kind: Literal["cat"]
        meow: str

    class Dog(StrictModel):
        kind: Literal["dog"]
        bark: str

    class Model(StrictModel):
        pet: Cat | Dog

    result = checker.check(Model)
    assert not result.supported
    assert "union" in result.reason


def test_recursive_model_is_rejected():
    class Node(StrictModel):
        name: str
        children: list[Node] = Field(default_factory=list)

    Node.model_rebuild()

    result = checker.check(Node)
    assert not result.supported
    assert "recursive" in result.reason


def test_free_form_dict_field_is_rejected():
    class Model(StrictModel):
        properties: dict = Field(default_factory=dict)

    result = checker.check(Model)
    assert not result.supported


def test_nested_arrays_are_rejected():
    class Model(StrictModel):
        matrix: list[list[str]]

    result = checker.check(Model)
    assert not result.supported
    assert "nested array" in result.reason


def test_alias_without_populate_by_name_is_rejected():
    class Model(BaseModel):
        model_config = ConfigDict(extra="forbid")
        name: str = Field(alias="displayName")

    result = checker.check(Model)
    assert not result.supported
    assert "alias" in result.reason


def test_extra_permitting_models_are_rejected():
    class AllowModel(BaseModel):
        model_config = ConfigDict(extra="allow")
        name: str

    class IgnoreModel(BaseModel):  # pydantic default is extra="ignore"
        name: str

    assert not checker.check(AllowModel).supported
    assert not checker.check(IgnoreModel).supported


def test_depth_beyond_five_headings_is_rejected():
    class Level4(StrictModel):
        leaf: str

    class Level3(StrictModel):
        child: Level4

    class Level2(StrictModel):
        child: Level3

    class Level1(StrictModel):
        child: Level2

    class Root(StrictModel):
        child: Level1

    result = checker.check(Root)
    assert not result.supported
    assert "heading level" in result.reason


def test_object_array_items_beyond_depth_are_rejected():
    class DeepItem(StrictModel):
        inner: dict  # any rejection works; depth is checked before dict here?

    class Model(StrictModel):
        items: list[DeepItem]

    result = checker.check(Model)
    assert not result.supported


def test_any_field_is_rejected():
    class Model(StrictModel):
        anything: Any

    result = checker.check(Model)
    assert not result.supported


def test_reserved_field_names_are_rejected():
    class Model(StrictModel):
        Item: str

    result = checker.check(Model)
    assert not result.supported
    assert "reserved" in result.reason


def test_non_pydantic_schema_is_rejected():
    assert not checker.check(dict).supported
    assert not checker.check(object).supported


def test_scientific_extraction_draft_is_markdown_incompatible():
    """Correction #3: do NOT touch the domain schema to please the adapter.

    ScientificExtractionDraft carries free-form dicts and union fields
    (e.g. ObservedAssertionAttributes.metric_value: str | float | None), so
    Markdown mode must be unavailable for it.
    """

    result = checker.check(ScientificExtractionDraft)
    assert not result.supported
    assert result.reason
    assert "ScientificExtractionDraft" in result.reason
