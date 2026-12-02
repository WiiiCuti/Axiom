"""Generate the Markdown contract (template + rules) from a compatibility-checked tree.

The template is auto-derived from the Pydantic schema (the source of truth) —
no hand-written Markdown templates per schema. Headings mirror the heading
levels computed by MarkdownSchemaCompatibilityChecker, so the skeleton is
guaranteed to fit within Markdown's 6-level limit.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.services.structured_output.markdown_compatibility import (
    ContractNode,
    NodeType,
)

_ITEM_HEADING = "Item"

_BASE_RULES = """\
You must return data using the Markdown Structured Output format below.

Rules:
- Follow the exact heading names shown in the template.
- Do not add, rename, remove, or reorder headings.
- Headings ending with [] are arrays.
- For arrays of primitive values, use one Markdown bullet item ("- value") per element.
- For arrays of objects, create one "Item" heading for each object.
- Use "null" (exactly, lowercase) for nullable fields whose value is absent.
- Use only "true" or "false" for booleans.
- Do not output JSON.
- Do not wrap the entire response in a Markdown code block.
- Do not include explanations before or after the structured output.
- Do not use Markdown tables."""


@dataclass(frozen=True)
class MarkdownContract:
    schema_name: str
    template: str
    rules: str


class MarkdownTemplateGenerator:
    def generate(self, root: ContractNode) -> MarkdownContract:
        field_rules: list[str] = []
        template_lines = [f"# {root.name}", ""]
        template_lines.extend(self._render_fields(root.children, level=2, path=root.name, rules=field_rules))
        rules = _BASE_RULES
        if field_rules:
            rules = rules + "\n\nField rules:\n" + "\n".join(f"- {line}" for line in field_rules)
        return MarkdownContract(
            schema_name=root.name,
            template="\n".join(template_lines).rstrip("\n") + "\n",
            rules=rules,
        )

    def _render_fields(
        self,
        children: tuple[ContractNode, ...],
        *,
        level: int,
        path: str,
        rules: list[str],
    ) -> list[str]:
        lines: list[str] = []
        prefix = "#" * level
        for child in children:
            child_path = f"{path}.{child.name}"
            if child.node_type is NodeType.ARRAY_OF_OBJECTS:
                lines.append(f"{prefix} {child.name}[]")
                lines.append("")
                lines.append(f"{'#' * (level + 1)} {_ITEM_HEADING}")
                lines.append("")
                lines.extend(self._render_fields(child.children, level=level + 2, path=f"{child_path}[]", rules=rules))
                self._field_rule(child, child_path, rules, array_of="objects")
            elif child.node_type is NodeType.ARRAY_OF_PRIMITIVES:
                lines.append(f"{prefix} {child.name}[]")
                lines.append("")
                self._field_rule(child, child_path, rules, array_of="primitives")
            elif child.node_type is NodeType.OBJECT:
                lines.append(f"{prefix} {child.name}")
                lines.append("")
                lines.extend(self._render_fields(child.children, level=level + 1, path=child_path, rules=rules))
                self._field_rule(child, child_path, rules)
            else:
                lines.append(f"{prefix} {child.name}")
                lines.append("")
                self._field_rule(child, child_path, rules)
        return lines

    @staticmethod
    def _field_rule(
        node: ContractNode,
        path: str,
        rules: list[str],
        *,
        array_of: str | None = None,
    ) -> None:
        if node.enum_values is not None:
            allowed = " | ".join(node.enum_values)
            if array_of == "primitives":
                rules.append(f"each {path}[] item must be exactly one of: {allowed}")
            else:
                rules.append(f"{path} must be exactly one of: {allowed}")
        elif node.value_type == "string" and array_of == "primitives":
            rules.append(f"each {path}[] item must be a string")
        elif node.value_type == "integer" and array_of == "primitives":
            rules.append(f"each {path}[] item must be an integer")
        elif node.value_type == "number" and array_of == "primitives":
            rules.append(f"each {path}[] item must be a number")
        elif node.value_type == "boolean" and array_of == "primitives":
            rules.append(f"each {path}[] item must be true or false")
        elif node.value_type == "string":
            rules.append(f"{path} must be a string")
        elif node.value_type == "integer":
            rules.append(f"{path} must be an integer")
        elif node.value_type == "number":
            rules.append(f"{path} must be a number")
        elif node.value_type == "boolean":
            rules.append(f"{path} must be true or false")

        if node.nullable:
            rules.append(f"{path} may be null")
        if not node.required:
            rules.append(f"the {path} heading may be omitted entirely")
