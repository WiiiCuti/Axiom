"""Structured-output tier system.

Router + four tier adapters (Native JSON Schema, API JSON Mode, Prompted JSON,
Markdown Structured Output), TTL capability registry, and the Markdown
contract machinery (compatibility checker, template generator, parser,
validator) and shared production-call observability.
"""

from src.services.structured_output.base import (
    MODE_PREFERENCE,
    AdapterAttempt,
    AdapterResult,
    CrossReferenceError,
    EndpointModeUnsupportedError,
    MarkdownSchemaIncompatibleError,
    MarkdownStructureError,
    MarkdownSyntaxError,
    ModeUnavailableError,
    SchemaValidationError,
    StructuredOutputAdapter,
    StructuredOutputError,
    StructuredOutputEvent,
    StructuredOutputMode,
    StructuredOutputParseError,
    StructuredOutputResult,
    StructuredOutputUnavailableError,
    candidate_endpoint,
    extract_token_usage,
    parse_json_payload,
)
from src.services.structured_output.capabilities import (
    CapabilityKey,
    CapabilityRegistry,
    CapabilityStatus,
    capability_key,
    get_capability_registry,
    is_schema_capability_error,
)
from src.services.structured_output.json_mode import JsonModeAdapter
from src.services.structured_output.markdown_adapter import MarkdownStructuredAdapter
from src.services.structured_output.markdown_compatibility import (
    CompatibilityResult,
    ContractNode,
    MarkdownSchemaCompatibilityChecker,
    NodeType,
)
from src.services.structured_output.markdown_parser import MarkdownToJsonParser
from src.services.structured_output.markdown_template import (
    MarkdownContract,
    MarkdownTemplateGenerator,
)
from src.services.structured_output.native_json_schema import NativeJsonSchemaAdapter
from src.services.structured_output.prompted_json import PromptedJsonAdapter
from src.services.structured_output.router import StructuredOutputRouter
from src.services.structured_output.validator import SchemaValidator

__all__ = [
    "AdapterAttempt",
    "AdapterResult",
    "CapabilityKey",
    "CapabilityRegistry",
    "CapabilityStatus",
    "CompatibilityResult",
    "ContractNode",
    "CrossReferenceError",
    "EndpointModeUnsupportedError",
    "JsonModeAdapter",
    "MarkdownContract",
    "MarkdownSchemaCompatibilityChecker",
    "MarkdownSchemaIncompatibleError",
    "MarkdownStructureError",
    "MarkdownStructuredAdapter",
    "MarkdownSyntaxError",
    "MarkdownTemplateGenerator",
    "MarkdownToJsonParser",
    "MODE_PREFERENCE",
    "ModeUnavailableError",
    "NativeJsonSchemaAdapter",
    "NodeType",
    "PromptedJsonAdapter",
    "SchemaValidationError",
    "SchemaValidator",
    "StructuredOutputAdapter",
    "StructuredOutputError",
    "StructuredOutputEvent",
    "StructuredOutputMode",
    "StructuredOutputParseError",
    "StructuredOutputResult",
    "StructuredOutputRouter",
    "StructuredOutputUnavailableError",
    "candidate_endpoint",
    "capability_key",
    "extract_token_usage",
    "get_capability_registry",
    "is_schema_capability_error",
    "parse_json_payload",
]
