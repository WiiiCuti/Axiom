import pytest
from pydantic import ValidationError

from src.extraction.evidence_validator import resolve_exact_evidence_quote, validate_exact_evidence
from src.models.schemas.scientific_graph import (
    ScientificExtraction,
    ScientificExtractionDraft,
    materialize_scientific_extraction,
)
from src.scientific_graph.ontology import validate_relation


def test_ontology_rejects_invalid_relation_endpoints():
    validate_relation("METHOD", "EVALUATES_ON", "DATASET")
    with pytest.raises(ValueError, match="cannot connect"):
        validate_relation("DATASET", "EVALUATES_ON", "METHOD")


def test_evidence_requires_exact_chunk_span():
    chunk = "Method A improves accuracy on Dataset B."
    assert validate_exact_evidence(chunk, "improves accuracy", 9, 26)
    assert not validate_exact_evidence(chunk, "improves accuracy", 8, 25)


def test_quote_resolver_repairs_only_unique_source_whitespace_or_ellipsis():
    source = "We evaluated three methods: A, B, and C on Dataset B."

    assert (
        resolve_exact_evidence_quote(
            source,
            "We evaluated three methods: ... on Dataset B.",
        )
        == source
    )
    assert resolve_exact_evidence_quote("First line.\n\nSecond line.", "First line. Second line.") == (
        "First line.\n\nSecond line."
    )
    assert resolve_exact_evidence_quote(source, "We evaluated ... Dataset Z.") is None


def test_observed_assertion_attributes_are_closed_and_optional():
    extraction = ScientificExtraction.model_validate(
        {
            "mentions": [
                {
                    "mention_id": "finding",
                    "entity_type": "FINDING",
                    "surface_form": "Result",
                    "canonical_name_suggestion": "Result",
                },
                {"mention_id": "m", "entity_type": "METRIC", "surface_form": "F1", "canonical_name_suggestion": "F1"},
            ],
            "experiment_groups": [{"experiment_local_id": "experiment", "confidence": 0.9}],
            "relations": [
                {
                    "relation_type": "MEASURED_BY",
                    "source_ref": "finding",
                    "target_mention_id": "m",
                    "assertion_scope": "author_study",
                    "relation_role": "result",
                    "experiment_local_id": "experiment",
                    "chunk_id": "chunk",
                    "quote": "F1 is 0.91",
                    "confidence": 0.9,
                    "observed_attributes": {"metric_value": 0.91, "metric_unit": "F1"},
                }
            ],
        }
    )
    assert extraction.relations[0].observed_attributes.metric_value == 0.91
    with pytest.raises(ValidationError, match="extra"):
        ScientificExtraction.model_validate(
            {
                "mentions": [
                    {
                        "mention_id": "finding",
                        "entity_type": "FINDING",
                        "surface_form": "Result",
                        "canonical_name_suggestion": "Result",
                    },
                    {
                        "mention_id": "m",
                        "entity_type": "METRIC",
                        "surface_form": "F1",
                        "canonical_name_suggestion": "F1",
                    },
                ],
                "experiment_groups": [{"experiment_local_id": "experiment", "confidence": 0.9}],
                "relations": [
                    {
                        "relation_type": "MEASURED_BY",
                        "source_ref": "finding",
                        "target_mention_id": "m",
                        "assertion_scope": "author_study",
                        "relation_role": "result",
                        "experiment_local_id": "experiment",
                        "chunk_id": "chunk",
                        "quote": "F1 is 0.91",
                        "confidence": 0.9,
                        "observed_attributes": {"invented_field": "not allowed"},
                    }
                ],
            }
        )


def test_contract_rejects_incompatible_relation_role_or_ungrouped_result():
    payload = {
        "mentions": [
            {
                "mention_id": "m",
                "entity_type": "MODEL",
                "surface_form": "Model A",
                "canonical_name_suggestion": "Model A",
            }
        ],
        "relations": [
            {
                "relation_type": "USES",
                "source_ref": "CURRENT_PAPER",
                "target_mention_id": "m",
                "assertion_scope": "author_study",
                "relation_role": "result",
                "chunk_id": "chunk",
                "quote": "Model A",
                "confidence": 0.9,
            }
        ],
    }
    with pytest.raises(ValidationError, match="result relation requires an experiment group"):
        ScientificExtraction.model_validate(payload)

    payload["experiment_groups"] = [{"experiment_local_id": "experiment", "confidence": 0.9}]
    payload["relations"][0]["experiment_local_id"] = "experiment"
    with pytest.raises(ValidationError, match="cannot use role"):
        ScientificExtraction.model_validate(payload)


def test_materializer_owns_chunk_provenance_and_keeps_valid_sibling_relations():
    draft = ScientificExtractionDraft.model_validate(
        {
            "mentions": [
                {
                    "mention_id": "dataset",
                    "entity_type": "DATASET",
                    "surface_form": "Dataset B",
                    "canonical_name_suggestion": "Dataset B",
                },
                {
                    "mention_id": "task",
                    "entity_type": "TASK",
                    "surface_form": "classification",
                    "canonical_name_suggestion": "classification",
                },
            ],
            "relations": [
                {
                    "relation_type": "EVALUATES_ON",
                    "subject_ref": "CURRENT_PAPER",
                    "object_mention_id": "dataset",
                    "assertion_scope": "author_study",
                    "relation_role": "test",
                    "dataset_role": "test",
                    "quote": "evaluated on Dataset B",
                    "confidence": 0.9,
                },
                {
                    "relation_type": "ADDRESSES",
                    "subject_ref": "unknown_mention",
                    "object_mention_id": "task",
                    "assertion_scope": "author_study",
                    "relation_role": "task_definition",
                    "quote": "classification task",
                    "confidence": 0.7,
                },
            ],
        }
    )

    extraction, discarded = materialize_scientific_extraction(
        draft,
        evidence_chunk_id="chk_immutable",
        source_chunk_text="We evaluated on Dataset B during the classification task.",
    )

    assert discarded == 1
    assert len(extraction.relations) == 1
    relation = extraction.relations[0]
    assert relation.source_ref == "CURRENT_PAPER"
    assert relation.target_mention_id == "dataset"
    assert relation.chunk_id == "chk_immutable"


def test_materializer_never_treats_a_chunk_id_as_a_semantic_subject():
    draft = ScientificExtractionDraft.model_validate(
        {
            "mentions": [
                {
                    "mention_id": "task",
                    "entity_type": "TASK",
                    "surface_form": "classification",
                    "canonical_name_suggestion": "classification",
                }
            ],
            "relations": [
                {
                    "relation_type": "ADDRESSES",
                    "subject_ref": "chk_legacy",
                    "object_mention_id": "task",
                    "assertion_scope": "author_study",
                    "relation_role": "task_definition",
                    "quote": "classification task",
                    "confidence": 0.8,
                }
            ],
        }
    )

    extraction, discarded = materialize_scientific_extraction(
        draft,
        evidence_chunk_id="chk_legacy",
        source_chunk_text="classification task",
    )

    assert discarded == 1
    assert extraction.relations == []


def test_materializer_discards_unresolvable_non_verbatim_quote_before_persistence():
    draft = ScientificExtractionDraft.model_validate(
        {
            "mentions": [
                {
                    "mention_id": "method",
                    "entity_type": "METHOD",
                    "surface_form": "Method A",
                    "canonical_name_suggestion": "Method A",
                }
            ],
            "relations": [
                {
                    "relation_type": "USES",
                    "subject_ref": "CURRENT_PAPER",
                    "object_mention_id": "method",
                    "assertion_scope": "author_study",
                    "relation_role": "proposed_method",
                    "quote": "We use ... Method A",
                    "confidence": 0.9,
                }
            ],
        }
    )

    extraction, discarded = materialize_scientific_extraction(
        draft,
        evidence_chunk_id="chk_server_owned",
        source_chunk_text="We use Method A for classification.",
    )

    assert discarded == 1
    assert extraction.relations == []


def test_llm_draft_schema_does_not_expose_storage_chunk_id():
    schema = ScientificExtractionDraft.model_json_schema()
    relation_schema = schema["$defs"]["ExtractedRelationDraft"]["properties"]

    assert "chunk_id" not in relation_schema
    assert {"subject_ref", "object_mention_id"} <= set(relation_schema)


@pytest.mark.asyncio
async def test_extractor_materializes_llm_draft_without_exposing_chunk_id(monkeypatch):
    from src.extraction import scientific_extractor

    draft = ScientificExtractionDraft.model_validate(
        {
            "mentions": [
                {
                    "mention_id": "method",
                    "entity_type": "METHOD",
                    "surface_form": "Method A",
                    "canonical_name_suggestion": "Method A",
                }
            ],
            "relations": [
                {
                    "relation_type": "USES",
                    "subject_ref": "CURRENT_PAPER",
                    "object_mention_id": "method",
                    "assertion_scope": "author_study",
                    "relation_role": "proposed_method",
                    "quote": "We use Method A.",
                    "confidence": 0.9,
                }
            ],
        }
    )

    class MockStructuredLLM:
        async def ainvoke(self, *_args, **_kwargs):
            return draft

    class MockPrompt:
        def __or__(self, _other):
            return MockStructuredLLM()

    class MockLLM:
        def with_structured_output(self, schema, *, strict=None):
            assert schema is ScientificExtractionDraft
            assert strict is True
            return self

    monkeypatch.setattr(scientific_extractor, "_PROMPT", MockPrompt())
    monkeypatch.setattr(scientific_extractor, "get_llm_candidates", lambda: [MockLLM()])

    extraction = await scientific_extractor.ScientificExtractor().extract(
        chunk_id="chk_server_owned",
        title="Paper",
        chunk_text="We use Method A.",
        section_name="Methods",
    )

    assert extraction.relations[0].chunk_id == "chk_server_owned"
    assert extraction.relations[0].source_ref == "CURRENT_PAPER"


def test_out_of_ontology_labels_drop_the_item_not_the_whole_extraction():
    """A provider may answer outside the closed vocabulary despite strict mode.

    Both values below were observed from a live gateway. Rejecting the whole draft
    aborted the entire graph build, even though materialization is designed to
    discard bad edges one at a time.
    """
    draft = ScientificExtractionDraft.model_validate(
        {
            "mentions": [
                {
                    "mention_id": "m1",
                    "entity_type": "METHOD",
                    "surface_form": "FedProx",
                    "canonical_name_suggestion": "FedProx",
                    "properties": {},
                },
                {
                    "mention_id": "m2",
                    "entity_type": "DATASET",
                    "surface_form": "CIFAR-10",
                    "canonical_name_suggestion": "CIFAR-10",
                    "properties": {},
                },
                {
                    "mention_id": "m3",
                    "entity_type": "CONCEPT",
                    "surface_form": "heterogeneity",
                    "canonical_name_suggestion": "heterogeneity",
                    "properties": {},
                },
            ],
            "experiment_groups": [
                {"experiment_local_id": "e1", "label": "main", "setup": {}, "confidence": 0.9},
            ],
            "relations": [
                {
                    "relation_type": "EVALUATES_ON",
                    "subject_ref": "CURRENT_PAPER",
                    "object_mention_id": "m2",
                    "assertion_scope": "author_study",
                    "relation_role": "benchmark",
                    "experiment_local_id": "e1",
                    "quote": "FedProx is evaluated on CIFAR-10",
                    "confidence": 0.9,
                },
                {
                    "relation_type": "ADDRESSES_TASK",
                    "subject_ref": "CURRENT_PAPER",
                    "object_mention_id": "m1",
                    "assertion_scope": "author_study",
                    "relation_role": "proposed_method",
                    "quote": "FedProx addresses",
                    "confidence": 0.8,
                },
                {
                    "relation_type": "USES",
                    "subject_ref": "CURRENT_PAPER",
                    "object_mention_id": "m1",
                    "assertion_scope": "author_study",
                    "relation_role": "finding",
                    "quote": "FedProx is used",
                    "confidence": 0.8,
                },
            ],
        }
    )

    assert [mention.mention_id for mention in draft.mentions] == ["m1", "m2"]
    assert [relation.relation_type for relation in draft.relations] == ["EVALUATES_ON"]

    extraction, _discarded = materialize_scientific_extraction(
        draft,
        evidence_chunk_id="chk_1",
        source_chunk_text="FedProx is evaluated on CIFAR-10 and FedProx is used widely.",
    )
    assert len(extraction.relations) == 1
