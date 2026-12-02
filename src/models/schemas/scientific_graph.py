from __future__ import annotations

import logging
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from src.extraction.evidence_validator import resolve_exact_evidence_quote
from src.scientific_graph.ontology import (
    validate_dataset_role,
    validate_relation,
    validate_relation_role,
)

logger = logging.getLogger(__name__)


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ExtractedEntityMention(_StrictModel):
    mention_id: str = Field(min_length=1, max_length=120)
    entity_type: Literal["MODEL", "METHOD", "DATASET", "TASK", "FINDING", "LIMITATION", "METRIC"]
    surface_form: str = Field(min_length=1, max_length=500)
    canonical_name_suggestion: str = Field(min_length=1, max_length=500)
    properties: dict = Field(default_factory=dict)


AssertionScope = Literal[
    "author_study",
    "baseline_evaluation",
    "related_work",
    "background",
    "negated",
    "uncertain",
]
RelationRole = Literal[
    "proposed_method",
    "component",
    "comparator",
    "ablation",
    "training",
    "validation",
    "test",
    "benchmark",
    "task_definition",
    "result",
    "limitation",
    "mention",
]
DatasetRole = Literal["training", "validation", "test", "benchmark", "external_evaluation", "unknown"]
Polarity = Literal[
    "improves",
    "degrades",
    "no_significant_difference",
    "mixed",
    "failure",
    "not_applicable",
    "unknown",
]
RelationType = Literal[
    "USES",
    "EVALUATES_ON",
    "ADDRESSES",
    "REPORTS_FINDING",
    "HAS_LIMITATION",
    "MEASURED_BY",
    "SUPPORTS_TASK",
    # Comparative: neutral side-by-side evaluation vs measurably better outcome.
    "COMPARES_WITH",
    "IMPROVES_OVER",
]


class ExtractedExperimentGroup(_StrictModel):
    experiment_local_id: str = Field(min_length=1, max_length=120)
    label: str | None = Field(default=None, max_length=500)
    task_mention_id: str | None = None
    setup: dict = Field(default_factory=dict)
    confidence: float = Field(ge=0, le=1)


class ObservedAssertionAttributes(_StrictModel):
    """Only source-observed values; omitted fields mean unknown rather than false."""

    metric_value: str | float | None = None
    metric_unit: str | None = Field(default=None, max_length=100)
    dataset_split: str | None = Field(default=None, max_length=200)
    language: str | None = Field(default=None, max_length=100)
    setting: str | None = Field(default=None, max_length=1_000)
    variance: float | None = None
    p_value: float | None = Field(default=None, ge=0, le=1)
    parameter_count: int | None = Field(default=None, ge=0)
    flops: float | None = Field(default=None, ge=0)
    latency_ms: float | None = Field(default=None, ge=0)
    vram_gb: float | None = Field(default=None, ge=0)
    code_available: bool | None = None
    weights_available: bool | None = None
    license: str | None = Field(default=None, max_length=200)
    failure_mode_tags: list[str] = Field(default_factory=list, max_length=20)
    trigger_condition: str | None = Field(default=None, max_length=1_000)


class ExtractedRelation(_StrictModel):
    relation_type: RelationType
    source_ref: str = Field(min_length=1, max_length=120)
    target_mention_id: str
    assertion_scope: AssertionScope
    relation_role: RelationRole
    dataset_role: DatasetRole | None = None
    experiment_local_id: str | None = Field(default=None, max_length=120)
    polarity: Polarity | None = None
    observed_attributes: ObservedAssertionAttributes = Field(default_factory=ObservedAssertionAttributes)
    chunk_id: str
    quote: str = Field(min_length=1)
    confidence: float = Field(ge=0, le=1)


class ExtractedRelationDraft(_StrictModel):
    """LLM-facing relation without storage-owned provenance fields.

    ``subject_ref`` and ``object_mention_id`` are local semantic references. The
    backend converts them to the persisted relation shape and attaches the chunk
    that supplied the evidence.
    """

    relation_type: RelationType
    subject_ref: str = Field(min_length=1, max_length=120)
    object_mention_id: str = Field(min_length=1, max_length=120)
    assertion_scope: AssertionScope
    relation_role: RelationRole
    dataset_role: DatasetRole | None = None
    experiment_local_id: str | None = Field(default=None, max_length=120)
    polarity: Polarity | None = None
    observed_attributes: ObservedAssertionAttributes = Field(default_factory=ObservedAssertionAttributes)
    quote: str = Field(min_length=1)
    confidence: float = Field(ge=0, le=1)


class ScientificExtraction(_StrictModel):
    mentions: list[ExtractedEntityMention] = Field(default_factory=list)
    experiment_groups: list[ExtractedExperimentGroup] = Field(default_factory=list)
    relations: list[ExtractedRelation] = Field(default_factory=list)

    @model_validator(mode="after")
    def references_known_mentions(self) -> ScientificExtraction:
        ids = {mention.mention_id for mention in self.mentions}
        mentions_by_id = {mention.mention_id: mention for mention in self.mentions}
        if len(ids) != len(self.mentions):
            raise ValueError("mention_id values must be unique")
        groups = {group.experiment_local_id for group in self.experiment_groups}
        if len(groups) != len(self.experiment_groups):
            raise ValueError("experiment_local_id values must be unique")
        for group in self.experiment_groups:
            if group.task_mention_id is not None and group.task_mention_id not in ids:
                raise ValueError("experiment group references an unknown task mention")
        for relation in self.relations:
            if relation.source_ref != "CURRENT_PAPER" and relation.source_ref not in ids:
                raise ValueError("relation references an unknown mention")
            if relation.target_mention_id not in ids:
                raise ValueError("relation references an unknown mention")
            if relation.experiment_local_id is not None and relation.experiment_local_id not in groups:
                raise ValueError("relation references an unknown experiment group")
            if relation.relation_role == "result" and relation.experiment_local_id is None:
                raise ValueError("result relation requires an experiment group")
            source_type = (
                "PAPER" if relation.source_ref == "CURRENT_PAPER" else mentions_by_id[relation.source_ref].entity_type
            )
            target_type = mentions_by_id[relation.target_mention_id].entity_type
            validate_relation(source_type, relation.relation_type, target_type)
            validate_relation_role(relation.relation_type, relation.relation_role)
            validate_dataset_role(relation.relation_type, target_type, relation.dataset_role)
        return self


# The closed vocabulary is advertised to the model through the JSON schema, but a
# provider is not bound by it — observed values include "ADDRESSES_TASK" for a
# relation_type and "finding" for a relation_role.
_DRAFT_RELATION_VOCABULARY: dict[str, frozenset[str]] = {
    "relation_type": frozenset(get_args(RelationType)),
    "assertion_scope": frozenset(get_args(AssertionScope)),
    "relation_role": frozenset(get_args(RelationRole)),
    "dataset_role": frozenset(get_args(DatasetRole)),
    "polarity": frozenset(get_args(Polarity)),
}
_DRAFT_MENTION_TYPES: frozenset[str] = frozenset(
    get_args(ExtractedEntityMention.model_fields["entity_type"].annotation)
)


def _labels_are_known(item: object, vocabulary: dict[str, frozenset[str]]) -> bool:
    if not isinstance(item, dict):
        # Already a model instance, or a shape error Pydantic should report itself.
        return True
    for field_name, allowed in vocabulary.items():
        value = item.get(field_name)
        if value is None:
            continue
        if not isinstance(value, str) or value not in allowed:
            return False
    return True


class ScientificExtractionDraft(_StrictModel):
    """Schema exposed to the model before provenance is materialized."""

    mentions: list[ExtractedEntityMention] = Field(default_factory=list)
    experiment_groups: list[ExtractedExperimentGroup] = Field(default_factory=list)
    relations: list[ExtractedRelationDraft] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _drop_items_outside_the_closed_vocabulary(cls, data: object) -> object:
        """Discard out-of-vocabulary items instead of failing the whole draft.

        ``materialize_scientific_extraction`` is designed to drop a bad edge in
        isolation, but strict enum validation here runs first: one unknown label
        anywhere in the response would reject every mention and relation in the
        chunk and, because a graph build gathers all chunks, fail the entire job.
        Relations left dangling by a dropped mention are discarded per relation
        during materialization.
        """
        if not isinstance(data, dict):
            return data
        cleaned = dict(data)
        for key, vocabulary in (
            ("mentions", {"entity_type": _DRAFT_MENTION_TYPES}),
            ("relations", _DRAFT_RELATION_VOCABULARY),
        ):
            items = cleaned.get(key)
            if not isinstance(items, list):
                continue
            kept = [item for item in items if _labels_are_known(item, vocabulary)]
            if len(kept) != len(items):
                logger.warning(
                    "Dropped %s/%s %s using labels outside the extraction ontology",
                    len(items) - len(kept),
                    len(items),
                    key,
                )
            cleaned[key] = kept
        return cleaned


def materialize_scientific_extraction(
    draft: ScientificExtractionDraft,
    *,
    evidence_chunk_id: str,
    source_chunk_text: str,
) -> tuple[ScientificExtraction, int]:
    """Attach immutable evidence provenance and discard malformed local edges.

    The model cannot choose a storage chunk ID. A bad edge is ignored in
    isolation, mirroring GraphRAG's orphan-relationship filtering, while the
    extracted mentions and any valid sibling relations remain usable.
    """

    # Validate the extraction topology before relation-by-relation filtering.
    base = ScientificExtraction(
        mentions=draft.mentions,
        experiment_groups=draft.experiment_groups,
        relations=[],
    )
    accepted: list[ExtractedRelation] = []
    discarded = 0

    for relation in draft.relations:
        # Quotes are evidence, not summaries. Do this before semantic validation
        # so an abbreviated/model-rewritten quote cannot reach the verifier or
        # persistence layer.
        resolved_quote = resolve_exact_evidence_quote(source_chunk_text, relation.quote)
        if resolved_quote is None:
            discarded += 1
            continue
        payload = relation.model_dump()
        payload.update(
            source_ref=relation.subject_ref,
            target_mention_id=relation.object_mention_id,
            chunk_id=evidence_chunk_id,
            quote=resolved_quote,
        )
        payload.pop("subject_ref")
        payload.pop("object_mention_id")
        try:
            validated = ScientificExtraction(
                mentions=base.mentions,
                experiment_groups=base.experiment_groups,
                relations=[payload],
            )
        except ValidationError:
            discarded += 1
            continue
        accepted.extend(validated.relations)

    return ScientificExtraction(
        mentions=base.mentions,
        experiment_groups=base.experiment_groups,
        relations=accepted,
    ), discarded


class AssertionVerification(_StrictModel):
    decision: Literal["approved", "rejected", "uncertain"]
    reason: str = Field(max_length=1000)


class GraphBuildRequest(_StrictModel):
    corpus_version_id: str = Field(min_length=1)
    require_review: bool = False
    extraction_schema_version: Literal["scientific_core"] = "scientific_core"


class GraphBuildReviewRequest(_StrictModel):
    approve: bool
    reason: str | None = Field(default=None, max_length=2_000)


class GraphQueryRequest(_StrictModel):
    question: str = Field(min_length=3, max_length=2000)
    graph_version_id: str
    shared_graph_version_id: str | None = None
    retrieval_scope: Literal["project_only", "project_plus_shared"] = "project_only"
    mode: Literal["local", "path", "hybrid"] = "hybrid"
    intent: Literal["auto", "author_actions", "mentions", "facts"] = "auto"
    max_hops: int = Field(default=2, ge=1, le=2)
    top_k_entities: int = Field(default=10, ge=1, le=20)
    top_k_evidence: int = Field(default=20, ge=1, le=50)

    @model_validator(mode="after")
    def shared_scope_is_pinned(self) -> GraphQueryRequest:
        if self.retrieval_scope == "project_plus_shared" and not self.shared_graph_version_id:
            raise ValueError("project_plus_shared requires shared_graph_version_id")
        return self


class GroundedSynthesis(_StrictModel):
    answer: str
    citation_context_ids: list[str] = Field(default_factory=list)


class EdgePromotionRequest(_StrictModel):
    review_notes: str | None = Field(default=None, max_length=2_000)


class PromotionReviewRequest(_StrictModel):
    decision: Literal["approve", "reject"] | None = None
    # Kept temporarily for the existing /promotion-proposals route.
    approve: bool | None = None
    reason: str | None = Field(default=None, max_length=2_000)

    @model_validator(mode="after")
    def has_one_decision(self) -> PromotionReviewRequest:
        if (self.decision is None) == (self.approve is None):
            raise ValueError("Provide exactly one of decision or approve")
        return self

    @property
    def approved(self) -> bool:
        return self.decision == "approve" if self.decision is not None else bool(self.approve)


class PromotionRevokeRequest(_StrictModel):
    reason: str = Field(min_length=3, max_length=2000)


class ContentPolicyPromoteRequest(_StrictModel):
    review_notes: str | None = Field(default=None, max_length=2_000)
