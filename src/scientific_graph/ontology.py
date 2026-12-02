"""Closed ontology used by extraction and graph publication."""

from __future__ import annotations

ENTITY_TYPES = frozenset({"PAPER", "MODEL", "METHOD", "DATASET", "TASK", "FINDING", "LIMITATION", "METRIC"})
RELATION_ENDPOINTS = {
    "USES": ({"PAPER", "MODEL", "METHOD"}, {"METHOD", "DATASET", "MODEL"}),
    "EVALUATES_ON": ({"PAPER", "MODEL", "METHOD"}, {"DATASET", "TASK"}),
    "ADDRESSES": ({"PAPER", "MODEL", "METHOD"}, {"TASK"}),
    "REPORTS_FINDING": ({"PAPER", "MODEL", "METHOD"}, {"FINDING"}),
    "HAS_LIMITATION": ({"PAPER", "MODEL", "METHOD"}, {"LIMITATION"}),
    "MEASURED_BY": ({"FINDING", "MODEL", "METHOD"}, {"METRIC"}),
    "SUPPORTS_TASK": ({"DATASET", "METHOD", "MODEL"}, {"TASK"}),
    # Comparative relations: source outperforms or is evaluated against a baseline.
    "COMPARES_WITH": ({"PAPER", "MODEL", "METHOD"}, {"MODEL", "METHOD"}),
    "IMPROVES_OVER": ({"PAPER", "MODEL", "METHOD"}, {"MODEL", "METHOD"}),
    # G3.1b: deterministic bibliographic citation, written from provider
    # metadata (OpenAlex referenced_works) — never from text extraction.
    "CITES": ({"PAPER"}, {"PAPER"}),
}

# Some roles have an exclusive meaning.  The remaining experiment roles are
# does not define a narrower relation-role matrix, and an over-strict matrix
# would reject valid phrasing such as a method being tested.
RELATION_ROLES = {
    "result": frozenset({"REPORTS_FINDING", "MEASURED_BY"}),
    "limitation": frozenset({"HAS_LIMITATION"}),
    "task_definition": frozenset({"ADDRESSES", "SUPPORTS_TASK"}),
}


def validate_relation(source_type: str, relation_type: str, target_type: str) -> None:
    if source_type not in ENTITY_TYPES or target_type not in ENTITY_TYPES:
        raise ValueError("Unknown scientific entity type")
    endpoints = RELATION_ENDPOINTS.get(relation_type)
    if not endpoints:
        raise ValueError("Unknown scientific relation type")
    if source_type not in endpoints[0] or target_type not in endpoints[1]:
        raise ValueError(f"Relation {relation_type} cannot connect {source_type} to {target_type}")


def validate_relation_role(relation_type: str, relation_role: str) -> None:
    allowed_relation_types = RELATION_ROLES.get(relation_role)
    if allowed_relation_types is not None and relation_type not in allowed_relation_types:
        raise ValueError(f"Relation {relation_type} cannot use role {relation_role}")


def validate_dataset_role(
    relation_type: str,
    target_type: str,
    dataset_role: str | None,
) -> None:
    if dataset_role is not None and (relation_type != "EVALUATES_ON" or target_type != "DATASET"):
        raise ValueError("dataset_role requires an EVALUATES_ON relation to a DATASET")
