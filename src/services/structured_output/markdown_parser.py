"""Strict Markdown → JSON parser for the Markdown Structured Output tier.

Pipeline (doc §24): normalize → tokenize → build tree → raw object. The raw
object is NOT trusted: SchemaValidator performs schema-driven coercion and
strict Pydantic validation afterwards.

Strict mode is the only mode for research pipeline data:

- unknown headings are rejected (never fuzzy-corrected)
- missing required fields are rejected
- wrong heading levels are rejected
- ``Item`` outside an object array is rejected
- bullets under non-array fields are rejected
- prose before the root heading or around the whole response is rejected

Multiline field content is preserved verbatim (leading/trailing blank lines
trimmed) so evidence quotes survive byte-for-byte.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.services.structured_output.base import MarkdownStructureError, MarkdownSyntaxError
from src.services.structured_output.markdown_compatibility import ContractNode, NodeType

_HEADING_PATTERN = re.compile(r"^(?P<level>#{1,6})[ \t]+(?P<name>.*?)[ \t]*$")
_BULLET_PATTERN = re.compile(r"^-[ \t]+(?P<value>.*)$")
_ITEM_HEADING = "Item"
_OMITTED = object()  # sentinel: optional field whose heading appeared but had no value


@dataclass(frozen=True)
class _Token:
    kind: str  # "heading" | "bullet" | "text"
    value: str
    level: int = 0


class MarkdownToJsonParser:
    def parse(self, content: str, root: ContractNode) -> dict:
        if not isinstance(content, str):
            raise MarkdownSyntaxError("Model response content must be text Markdown")

        tokens = self._tokenize(self._normalize(content))
        self._tokens = tokens
        self._pos = 0

        self._skip_blank_text()
        self._reject_wrapped_response()

        token = self._peek()
        if token is None:
            raise MarkdownStructureError("Response is empty; expected the root heading")
        if token.kind != "heading" or token.level != 1:
            raise MarkdownStructureError(
                f"Expected root heading '# {root.name}' as the first content; found {self._describe(token)}"
            )
        if token.value != root.name:
            raise MarkdownStructureError(f"Root heading must be exactly '# {root.name}'; found '# {token.value}'")
        self._pos += 1

        payload = self._parse_fields(root.children, level=2, path=root.name, top_level=True)
        if self._pos != len(self._tokens):
            raise MarkdownStructureError(
                f"Unexpected {self._describe(self._peek())} after the root object '{root.name}'"
            )
        return payload

    @staticmethod
    def _normalize(content: str) -> str:
        # Line-ending normalization only. Internal whitespace is preserved
        # verbatim — evidence quotes must survive byte-for-byte.
        return content.replace("\r\n", "\n").replace("\r", "\n").strip("\n")

    def _tokenize(self, content: str) -> list[_Token]:
        tokens: list[_Token] = []
        for line in content.split("\n"):
            if re.match(r"^#{7,}[ \t]?", line):
                raise MarkdownSyntaxError(f"Markdown supports at most six heading levels: {line[:40]!r}")
            if line.startswith("#"):
                match = _HEADING_PATTERN.match(line)
                if match is None:
                    raise MarkdownSyntaxError(f"Heading requires a space after the hashes: {line[:40]!r}")
                tokens.append(
                    _Token(kind="heading", level=len(match.group("level")), value=match.group("name").strip())
                )
            elif (bullet := _BULLET_PATTERN.match(line)) is not None:
                tokens.append(_Token(kind="bullet", value=bullet.group("value")))
            else:
                tokens.append(_Token(kind="text", value=line))
        return tokens

    def _skip_blank_text(self) -> None:
        while (token := self._peek()) is not None and token.kind == "text" and not token.value.strip():
            self._pos += 1

    def _reject_wrapped_response(self) -> None:
        token = self._peek()
        if token is not None and token.kind == "text" and token.value.lstrip().startswith("```"):
            raise MarkdownSyntaxError("Do not wrap the entire response in a code block")

    def _parse_fields(
        self,
        children: tuple[ContractNode, ...],
        *,
        level: int,
        path: str,
        top_level: bool = False,
    ) -> dict:
        # Array fields are rendered (and matched) with a "[]" suffix on their
        # heading; payload keys stay the schema field names.
        heading_names = {
            (
                child.name + "[]"
                if child.node_type in (NodeType.ARRAY_OF_OBJECTS, NodeType.ARRAY_OF_PRIMITIVES)
                else child.name
            ): child
            for child in children
        }
        result: dict = {}
        seen: set[str] = set()

        while True:
            token = self._peek()
            if token is None:
                break
            if token.kind == "text":
                if not token.value.strip():
                    self._pos += 1
                    continue
                raise MarkdownStructureError(f"Unexpected text outside a field heading under '{path}'")
            if token.kind == "bullet":
                raise MarkdownStructureError(
                    f"Bullet items are only allowed directly under a primitive-array field; "
                    f"found one outside an array under '{path}'"
                )
            # heading
            if token.level < level:
                if top_level:
                    raise MarkdownStructureError(f"Unexpected heading '{token.value}' outside the root object '{path}'")
                break
            if token.level > level:
                raise MarkdownStructureError(
                    f"Heading '{token.value}' at level {token.level} is too deep under '{path}' "
                    f"(expected level {level})"
                )
            if token.value not in heading_names:
                raise MarkdownStructureError(f"Unknown heading '{token.value}' under '{path}'")
            if token.value in seen:
                raise MarkdownStructureError(f"Duplicate heading '{token.value}' under '{path}'")
            seen.add(token.value)
            self._pos += 1
            child = heading_names[token.value]
            value = self._parse_field_content(child, level=level, path=f"{path}.{child.name}")
            if value is not _OMITTED:
                result[child.name] = value

        for child in children:
            if child.required and child.name not in result:
                raise MarkdownStructureError(f"Missing required field '{path}.{child.name}'")
        return result

    def _parse_field_content(self, child: ContractNode, *, level: int, path: str):
        if child.node_type is NodeType.VALUE:
            return self._parse_value(child, path=path)
        if child.node_type is NodeType.OBJECT:
            return self._parse_object(child, level=level, path=path)
        if child.node_type is NodeType.ARRAY_OF_PRIMITIVES:
            return self._parse_primitive_array(child, path=path)
        return self._parse_object_array(child, level=level, path=path)

    def _parse_value(self, child: ContractNode, *, path: str):
        lines: list[str] = []
        while (token := self._peek()) is not None and token.kind == "text":
            lines.append(token.value)
            self._pos += 1
        token = self._peek()
        if token is not None and token.kind == "bullet":
            raise MarkdownStructureError(f"Bullet items are not allowed under the non-array field '{path}'")
        text = "\n".join(lines).strip("\n")
        if not text.strip():
            if child.required:
                raise MarkdownStructureError(f"Required field '{path}' is missing a value")
            return _OMITTED
        return text

    def _parse_object(self, child: ContractNode, *, level: int, path: str):
        if self._collect_preamble(path=path, nullable=child.nullable, what="an object field") is None:
            return None
        return self._parse_fields(child.children, level=level + 1, path=path)

    def _parse_primitive_array(self, child: ContractNode, *, path: str):
        if self._collect_preamble(path=path, nullable=child.nullable, what="an array field") is None:
            return None
        items: list[str] = []
        while True:
            while (token := self._peek()) is not None and token.kind == "bullet":
                items.append(token.value)
                self._pos += 1
            self._skip_blank_text()
            token = self._peek()
            if token is not None and token.kind == "bullet":
                continue  # blank-separated bullet groups
            if token is not None and token.kind == "text" and token.value.strip():
                raise MarkdownStructureError(f"Text after bullet items is not allowed under '{path}[]'")
            break
        return items

    def _parse_object_array(self, child: ContractNode, *, level: int, path: str):
        if self._collect_preamble(path=path, nullable=child.nullable, what="an array field") is None:
            return None
        items: list[dict] = []
        while True:
            token = self._peek()
            if token is None or token.kind != "heading" or token.level != level + 1:
                break
            if token.value != _ITEM_HEADING:
                raise MarkdownStructureError(
                    f"Unknown heading '{token.value}' under '{path}[]'; only '{_ITEM_HEADING}' headings are allowed"
                )
            self._pos += 1
            items.append(self._parse_fields(child.children, level=level + 2, path=f"{path}[]"))
        token = self._peek()
        if token is not None and token.kind == "bullet":
            raise MarkdownStructureError(
                f"Bullet items are not allowed under '{path}[]' (an array of objects); use '{_ITEM_HEADING}' headings"
            )
        return items

    def _collect_preamble(self, *, path: str, nullable: bool, what: str) -> bool | None:
        """Consume text tokens before an object/array's child content.

        Blank-only preamble is fine; an explicit ``null`` (on a nullable field)
        means the whole value is null; anything else is a structure error.
        Returns False-ish ``True`` for "content follows" and ``None`` for null.
        """

        lines: list[str] = []
        while (token := self._peek()) is not None and token.kind == "text":
            lines.append(token.value)
            self._pos += 1
        text = "\n".join(lines).strip("\n")
        if not text.strip():
            return True
        if text.strip() == "null":
            if not nullable:
                raise MarkdownStructureError(f"'{path}' is not nullable; 'null' is not accepted here")
            return None
        raise MarkdownStructureError(f"Unexpected text under {what} '{path}': only child headings are allowed")

    def _peek(self) -> _Token | None:
        if self._pos < len(self._tokens):
            return self._tokens[self._pos]
        return None

    @staticmethod
    def _describe(token: _Token) -> str:
        if token.kind == "heading":
            return f"heading '{token.value}' (level {token.level})"
        if token.kind == "bullet":
            return f"bullet item '{token.value[:30]}'"
        return f"text '{token.value[:30]}'"
