"""Axiom markdown compatibility module."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from types import UnionType
from typing import Literal, Union, get_args, get_origin

from pydantic import BaseModel, RootModel
from pydantic.fields import FieldInfo

# Root heading sits at level 1; the deepest allowed heading is 5, leaving one
# level of headroom below Markdown's hard 6-level limit.
MAX_HEADING_LEVEL = 5

RESERVED_FIELD_NAMES = ("Item",)
_RESERVED_SUFFIX = "[]"


class NodeType(str, Enum):
    OBJECT = "object"
    ARRAY_OF_OBJECTS = "array_of_objects"
    ARRAY_OF_PRIMITIVES = "array_of_primitives"
    VALUE = "value"


@dataclass(frozen=True)
class ContractNode:
    """One node of the Markdown contract tree, derived from the Pydantic schema."""

    name: str
    node_type: NodeType
    required: bool
    nullable: bool = False
    value_type: str | None = None  # "string" | "integer" | "number" | "boolean"
    enum_values: tuple[str, ...] | None = None
    children: tuple[ContractNode, ...] = ()  # OBJECT: fields; ARRAY_OF_OBJECTS: item fields


@dataclass(frozen=True)
class CompatibilityResult:
    supported: bool
    root: ContractNode | None
    reason: str | None


class _Incompatible(Exception):
    """Internal: raised by the walker on the first unsupported shape."""


_PRIMITIVE_VALUE_TYPES: dict[type, str] = {str: "string", int: "integer", float: "number", bool: "boolean"}


class MarkdownSchemaCompatibilityChecker:
    """Build the Markdown contract tree from a Pydantic model, or reject the schema."""

    def check(self, schema: type[BaseModel]) -> CompatibilityResult:
        try:
            if not (isinstance(schema, type) and issubclass(schema, BaseModel)):
                raise _Incompatible("schema must be a Pydantic BaseModel subclass")
            if issubclass(schema, RootModel):
                raise _Incompatible("RootModel schemas are not representable in the Markdown contract")
            root = ContractNode(
                name=schema.__name__,
                node_type=NodeType.OBJECT,
                required=True,
                nullable=False,
                children=self._fields(schema, heading_level=2, path=schema.__name__, seen=frozenset({schema})),
            )
        except _Incompatible as exc:
            return CompatibilityResult(supported=False, root=None, reason=str(exc))
        return CompatibilityResult(supported=True, root=root, reason=None)

    def _fields(
        self,
        model: type[BaseModel],
        *,
        heading_level: int,
        path: str,
        seen: frozenset[type],
    ) -> tuple[ContractNode, ...]:
        extra = model.model_config.get("extra")
        if extra != "forbid":
            raise _Incompatible(
                f"{path}: model '{model.__name__}' must configure extra='forbid' "
                f"(found {extra!r}); Markdown mode requires a closed field set"
            )

        populate_by_name = bool(model.model_config.get("populate_by_name"))
        nodes: list[ContractNode] = []
        for name, field_info in model.model_fields.items():
            nodes.append(
                self._field_node(
                    model,
                    name,
                    field_info,
                    heading_level=heading_level,
                    path=f"{path}.{name}",
                    seen=seen,
                    populate_by_name=populate_by_name,
                )
            )
        return tuple(nodes)

    def _field_node(
        self,
        model: type[BaseModel],
        name: str,
        field_info: FieldInfo,
        *,
        heading_level: int,
        path: str,
        seen: frozenset[type],
        populate_by_name: bool,
    ) -> ContractNode:
        if heading_level > MAX_HEADING_LEVEL:
            raise _Incompatible(
                f"{path}: required Markdown heading level {heading_level} exceeds the "
                f"supported maximum of {MAX_HEADING_LEVEL}"
            )
        if name in RESERVED_FIELD_NAMES or name.endswith(_RESERVED_SUFFIX):
            raise _Incompatible(f"{path}: field name is reserved by the Markdown contract")

        if field_info.alias and field_info.alias != name and not populate_by_name:
            raise _Incompatible(
                f"{path}: field has alias '{field_info.alias}' without populate_by_name; "
                "the Markdown contract only renders schema field names"
            )

        annotation, nullable = self._unwrap_optional(field_info.annotation, path)
        required = field_info.is_required()

        # Literal enums (strings only — int/bool literals would need re-coercion).
        if get_origin(annotation) is Literal:
            values = get_args(annotation)
            if not all(isinstance(value, str) for value in values) or not values:
                raise _Incompatible(f"{path}: only non-empty string Literal enums are supported")
            return ContractNode(
                name=name,
                node_type=NodeType.VALUE,
                required=required,
                nullable=nullable,
                enum_values=tuple(values),
            )

        # Primitive scalars.
        primitive = _PRIMITIVE_VALUE_TYPES.get(annotation) if isinstance(annotation, type) else None
        if primitive is not None:
            return ContractNode(
                name=name,
                node_type=NodeType.VALUE,
                required=required,
                nullable=nullable,
                value_type=primitive,
            )

        origin = get_origin(annotation)

        # Arrays.
        if origin is list:
            item_annotation, item_nullable = self._unwrap_optional(get_args(annotation)[0], path=f"{path}[]")
            if item_nullable:
                raise _Incompatible(f"{path}: Optional array items are not representable in the Markdown contract")
            item_node = self._item_node(item_annotation, heading_level=heading_level, path=path, seen=seen)
            if item_node.node_type is NodeType.OBJECT:
                return ContractNode(
                    name=name,
                    node_type=NodeType.ARRAY_OF_OBJECTS,
                    required=required,
                    nullable=nullable,
                    children=item_node.children,
                )
            return ContractNode(
                name=name,
                node_type=NodeType.ARRAY_OF_PRIMITIVES,
                required=required,
                nullable=nullable,
                value_type=item_node.value_type,
                enum_values=item_node.enum_values,
            )

        # Nested objects.
        if isinstance(annotation, type) and issubclass(annotation, BaseModel):
            if issubclass(annotation, RootModel):
                raise _Incompatible(f"{path}: RootModel fields are not representable in the Markdown contract")
            if annotation in seen:
                raise _Incompatible(f"{path}: recursive model '{annotation.__name__}' is not representable")
            return ContractNode(
                name=name,
                node_type=NodeType.OBJECT,
                required=required,
                nullable=nullable,
                children=self._fields(
                    annotation,
                    heading_level=heading_level + 1,
                    path=path,
                    seen=seen | {annotation},
                ),
            )

        raise _Incompatible(
            f"{path}: type '{getattr(annotation, '__name__', annotation)!s}' is not in the supported "
            "Markdown subset (unions, dicts, Any and nested arrays are rejected)"
        )

    def _item_node(
        self,
        item_annotation: object,
        *,
        heading_level: int,
        path: str,
        seen: frozenset[type],
    ) -> ContractNode:
        """Classify an array item: primitive/Literal bullet, or an object Item block."""

        if get_origin(item_annotation) is Literal:
            values = get_args(item_annotation)
            if not all(isinstance(value, str) for value in values) or not values:
                raise _Incompatible(f"{path}: only non-empty string Literal enums are supported as array items")
            return ContractNode(
                name=path.rsplit(".", 1)[-1],
                node_type=NodeType.VALUE,
                required=True,
                nullable=False,
                enum_values=tuple(values),
            )

        primitive = _PRIMITIVE_VALUE_TYPES.get(item_annotation) if isinstance(item_annotation, type) else None
        if primitive is not None:
            return ContractNode(
                name=path.rsplit(".", 1)[-1],
                node_type=NodeType.VALUE,
                required=True,
                nullable=False,
                value_type=primitive,
            )

        if get_origin(item_annotation) is list:
            raise _Incompatible(f"{path}: nested arrays are not representable in the Markdown contract")

        if isinstance(item_annotation, type) and issubclass(item_annotation, BaseModel):
            if issubclass(item_annotation, RootModel):
                raise _Incompatible(f"{path}: RootModel array items are not representable")
            if item_annotation in seen:
                raise _Incompatible(f"{path}: recursive model '{item_annotation.__name__}' is not representable")
            # field[] heading at heading_level; Item at heading_level+1; the
            # item's own fields at heading_level+2.
            item_field_level = heading_level + 2
            if item_field_level > MAX_HEADING_LEVEL:
                raise _Incompatible(
                    f"{path}: object-array items would need heading level {item_field_level}, "
                    f"beyond the supported maximum of {MAX_HEADING_LEVEL}"
                )
            return ContractNode(
                name=path.rsplit(".", 1)[-1],
                node_type=NodeType.OBJECT,
                required=True,
                nullable=False,
                children=self._fields(
                    item_annotation,
                    heading_level=item_field_level,
                    path=f"{path}[]",
                    seen=seen | {item_annotation},
                ),
            )

        raise _Incompatible(
            f"{path}: array item type '{getattr(item_annotation, '__name__', item_annotation)!s}' "
            "is not in the supported Markdown subset"
        )

    @staticmethod
    def _unwrap_optional(annotation: object, path: str) -> tuple[object, bool]:
        """Unwrap ``Optional[T]`` (one non-None variant). Multi-variant unions reject."""

        origin = get_origin(annotation)
        if origin is Union or origin is UnionType:
            args = get_args(annotation)
            non_none = [arg for arg in args if arg is not type(None)]
            if len(args) == 2 and len(non_none) == 1:
                return non_none[0], True
            raise _Incompatible(
                f"{path}: union types with more than one non-None variant are not representable "
                "in the Markdown contract"
            )
        return annotation, False
