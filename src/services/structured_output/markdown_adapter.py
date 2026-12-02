"""Markdown Structured Output tier: constrained Markdown instead of raw JSON.

Only selected for schemas that pass ``MarkdownSchemaCompatibilityChecker``
(fail closed — no partial conversion) and only when the Markdown feature flag
and the canary allowlist admit the schema. Incompatible schemas raise
``MarkdownSchemaIncompatibleError`` and the router stays on the earlier tiers.

Repair loop (doc §31-32): on a parse/validation failure the categorized errors
are fed back to the model with a repair prompt, bounded by
``structured_output_max_repair_retries`` (default 2). The repaired output goes
through the same strict parse → coerce → validate pipeline — repairs are never
trusted, they are re-validated.
"""

from __future__ import annotations

import time

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from src.services.structured_output.base import (
    AdapterAttempt,
    AdapterAttemptCallback,
    AdapterResult,
    MarkdownSchemaIncompatibleError,
    StructuredOutputAdapter,
    StructuredOutputError,
    StructuredOutputMode,
    StructuredOutputParseError,
    extract_token_usage,
)
from src.services.structured_output.markdown_compatibility import (
    CompatibilityResult,
    ContractNode,
    MarkdownSchemaCompatibilityChecker,
)
from src.services.structured_output.markdown_parser import MarkdownToJsonParser
from src.services.structured_output.markdown_template import MarkdownContract, MarkdownTemplateGenerator
from src.services.structured_output.validator import SchemaValidator

DEFAULT_MAX_REPAIR_RETRIES = 2

_REPAIR_PROMPT_TEMPLATE = """\
Your previous response does not satisfy the required Markdown schema.

Validation errors:

{errors}

Return the corrected Markdown only. Do not explain the errors."""


class MarkdownStructuredAdapter(StructuredOutputAdapter):
    mode = StructuredOutputMode.MARKDOWN

    def __init__(
        self,
        *,
        checker: MarkdownSchemaCompatibilityChecker | None = None,
        template_generator: MarkdownTemplateGenerator | None = None,
        parser: MarkdownToJsonParser | None = None,
        validator: SchemaValidator | None = None,
        max_repair_retries: int = DEFAULT_MAX_REPAIR_RETRIES,
    ) -> None:
        if max_repair_retries < 0:
            raise ValueError("max_repair_retries must be >= 0")
        self._checker = checker or MarkdownSchemaCompatibilityChecker()
        self._template_generator = template_generator or MarkdownTemplateGenerator()
        self._parser = parser or MarkdownToJsonParser()
        self._validator = validator or SchemaValidator()
        self._max_repair_retries = max_repair_retries

    async def call(
        self,
        candidate: object,
        prompt: object,
        schema: type,
        inputs: dict,
        *,
        on_attempt: AdapterAttemptCallback | None = None,
        max_repair_retries: int | None = None,
    ) -> AdapterResult:
        compatibility: CompatibilityResult = self._checker.check(schema)
        if not compatibility.supported:
            # Fail closed: unsupported schema shapes make Markdown mode
            # unavailable for this call — never a degraded conversion.
            raise MarkdownSchemaIncompatibleError(compatibility.reason)

        root: ContractNode = compatibility.root  # type: ignore[assignment]
        contract: MarkdownContract = self._template_generator.generate(root)
        messages = [
            SystemMessage(content=self._system_instruction(contract)),
            *prompt.format_messages(**inputs),
        ]

        raw_client = getattr(candidate, "client", candidate)
        repairs_used = 0
        repair_limit = self._max_repair_retries if max_repair_retries is None else max_repair_retries
        usage: dict[str, int] | None = None
        while True:
            started = time.perf_counter()
            try:
                response = await raw_client.ainvoke(messages)
            except Exception as exc:
                if on_attempt is not None:
                    on_attempt(
                        AdapterAttempt(
                            parse_success=False,
                            validation_success=False,
                            retry_count=repairs_used,
                            provider_error=str(exc),
                            latency_ms=int((time.perf_counter() - started) * 1000),
                        )
                    )
                raise
            usage = extract_token_usage(response)
            content = getattr(response, "content", response)
            try:
                payload = self._parser.parse(content, root)
                value = self._validator.validate_markdown(payload, schema, root)
                if on_attempt is not None:
                    on_attempt(
                        AdapterAttempt(
                            parse_success=True,
                            validation_success=True,
                            usage=usage,
                            retry_count=repairs_used,
                            latency_ms=int((time.perf_counter() - started) * 1000),
                        )
                    )
                return AdapterResult(payload=value, usage=usage, repair_count=repairs_used)
            except StructuredOutputError as exc:
                if on_attempt is not None:
                    is_parse_error = isinstance(exc, StructuredOutputParseError)
                    on_attempt(
                        AdapterAttempt(
                            parse_success=not is_parse_error,
                            validation_success=False,
                            usage=usage,
                            retry_count=repairs_used,
                            parse_error=str(exc) if is_parse_error else None,
                            schema_error=None if is_parse_error else str(exc),
                            latency_ms=int((time.perf_counter() - started) * 1000),
                        )
                    )
                if repairs_used >= repair_limit:
                    raise
                repairs_used += 1
                messages = [
                    *messages,
                    AIMessage(content=content if isinstance(content, str) else str(content)),
                    HumanMessage(content=_REPAIR_PROMPT_TEMPLATE.format(errors=str(exc))),
                ]

    @staticmethod
    def _system_instruction(contract: MarkdownContract) -> str:
        return f"{contract.rules}\n\nTemplate — follow this exact structure:\n\n{contract.template}"
