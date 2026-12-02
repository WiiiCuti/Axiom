"""Schema-driven coercion and strict validation for the structured-output tiers.

Two entry points:

- ``validate_payload``: strict Pydantic validation of an already-typed payload
  (Prompted JSON / JSON Mode tiers). Message-compatible with
  ``_parse_prompted_json`` in src/agents/nodes/axiom.py.
- ``validate_markdown``: schema-driven type coercion of the parser's raw
  string tree (doc §11: the schema decides types, never the parser) followed
  by the same strict validation.

The LLM output is untrusted data: coercion is only applied where the schema
declares an unambiguous type, and unknown keys fail closed via
``extra="forbid"`` models.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ValidationError

from src.services.structured_output.base import CrossReferenceError, SchemaValidationError, StructuredOutputError
from src.services.structured_output.markdown_compatibility import ContractNode, NodeType

# Model-level validators in src/models/schemas/scientific_graph.py raise these
# fragments when a payload references identifiers that do not exist in the
# same payload; matching them classifies the failure as a reference error.
_REFERENCE_ERROR_MARKERS = (
    "references an unknown",
    "must be unique",
    "unknown task mention",
)

_VALIDATION_ERROR_PREFIX = "JSON does not match the required schema: "


class SchemaValidator:
    def validate_payload(self, payload: Any, schema: type[BaseModel]) -> BaseModel:
        """Strict validation of a JSON-derived payload (Prompted JSON / JSON Mode)."""

        try:
            return schema.model_validate(payload, strict=True, extra="forbid")
        except ValidationError as exc:
            raise self._wrap(exc) from exc

    def validate_markdown(self, payload: dict | None, schema: type[BaseModel], root: ContractNode) -> BaseModel:
        """Coerce the parser's raw string tree by contract, then validate strictly."""

        coerced = self._coerce_object(payload, root, path=root.name)
        return self.validate_payload(coerced, schema)

    def _coerce_object(self, raw: dict | None, node: ContractNode, *, path: str) -> dict | None:
        if raw is None:
            return None
        children_by_name = {child.name: child for child in node.children}
        result: dict[str, Any] = {}
        for key, value in raw.items():
            child = children_by_name[key]
            result[key] = self._coerce_value(value, child, path=f"{path}.{key}")
        return result

    def _coerce_value(self, raw: Any, node: ContractNode, *, path: str) -> Any:
        if raw is None:
            return None
        if node.node_type is NodeType.OBJECT:
            return self._coerce_object(raw, node, path=path)
        if node.node_type is NodeType.ARRAY_OF_OBJECTS:
            return [self._coerce_object(item, node, path=f"{path}[{index}]") for index, item in enumerate(raw)]
        if node.node_type is NodeType.ARRAY_OF_PRIMITIVES:
            return [self._coerce_primitive(item, node, path=f"{path}[{index}]") for index, item in enumerate(raw)]
        return self._coerce_primitive(raw, node, path=path)

    def _coerce_primitive(self, text: str, node: ContractNode, *, path: str) -> Any:
        if not isinstance(text, str):
            raise SchemaValidationError(f"'{path}' must be a single value, not a nested structure")

        if text == "null":
            if node.nullable:
                return None
            raise SchemaValidationError(f"'{path}' is not nullable; 'null' is not accepted")

        if node.enum_values is not None:
            if text not in node.enum_values:
                allowed = " | ".join(node.enum_values)
                raise SchemaValidationError(f"'{path}' must be exactly one of: {allowed}")
            return text

        if node.value_type == "string":
            return text
        if node.value_type == "integer":
            try:
                return int(text)
            except ValueError:
                raise SchemaValidationError(f"'{path}' must be an integer") from None
        if node.value_type == "number":
            try:
                return float(text)
            except ValueError:
                raise SchemaValidationError(f"'{path}' must be a number") from None
        if node.value_type == "boolean":
            if text == "true":
                return True
            if text == "false":
                return False
            raise SchemaValidationError(f"'{path}' must be 'true' or 'false'")
        raise SchemaValidationError(f"'{path}' has no declared type in the Markdown contract")  # pragma: no cover

    @staticmethod
    def _wrap(exc: ValidationError) -> StructuredOutputError:
        message = str(exc)
        if any(marker in message for marker in _REFERENCE_ERROR_MARKERS):
            return CrossReferenceError(_VALIDATION_ERROR_PREFIX + message)
        return SchemaValidationError(_VALIDATION_ERROR_PREFIX + message)
