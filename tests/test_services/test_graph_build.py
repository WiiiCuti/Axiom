from __future__ import annotations

import logging
import os

import pytest
from sqlalchemy import select

from src.db.graph_models import ScientificEdgeAssertion, ScientificEdgeEvidence
from src.db.session import session_scope
from src.models.schemas.scientific_graph import GraphQueryRequest, ScientificExtraction
from src.retrieval.graph_rag import GraphRAGService
from src.scientific_graph.repository import ScientificGraphRepository
from src.services.axiom_corpus_bridge import AxiomCorpusBridge
from src.services.graph_build import GraphBuildService
from src.services.llm import LLMClientCandidate, LLMClientLeasePool, LLMEndpoint
from src.services.repositories.research_corpus import ResearchContentRepository
from src.services.repositories.workspace import WorkspaceRepository


class FakeContentRepository:
    def __init__(self):
        self.statuses = []
        self.progress: dict = {}

    def create_workflow_job(self, **_kwargs):
        return {"job_id": "rjob_1"}

    def set_workflow_status(self, **kwargs):
        self.statuses.append(kwargs)

    def set_workflow_progress(self, **kwargs):
        self.progress = kwargs.get("progress", {})

    def corpus_chunks(self, **_kwargs):
        return [
            {
                "chunk_id": "chk_1",
                "title": "Paper",
                "chunk_text": "Method A uses Dataset B.",
                "paper_id": "W1",
                "content_id": "cnt_1",
                "section_name": "Experiments",
            }
        ]


class FakeGraphRepository:
    def __init__(self):
        self.edges = []
        self.groups = []
        self.group_links = []
        self.group_tasks: dict[str, str | None] = {}
        self.cleared_group_tasks: list[str] = []

    def create_version(self, **_kwargs):
        return {"graph_version_id": "graph_1"}

    def extracted_chunk_ids(self, **_kwargs):
        return set()

    def relink_chunk_edges(self, **_kwargs):
        return 0

    def resolve_entity(self, **kwargs):
        return {
            "entity_id": f"ent_{kwargs['canonical_name']}",
            "entity_type": kwargs["entity_type"],
            "canonical_name": kwargs["canonical_name"],
        }

    def resolve_paper_entity(self, **_kwargs):
        return {"entity_id": "paper_ent_W1", "entity_type": "PAPER"}

    def add_validated_edge(self, **kwargs):
        self.edges.append(kwargs)
        return {"edge_assertion_id": f"edge_{len(self.edges)}"}

    def create_experiment_group(self, **kwargs):
        self.groups.append(kwargs)
        group_id = f"experiment_{len(self.groups)}"
        self.group_tasks[group_id] = kwargs.get("task_entity_id")
        return {"experiment_group_id": group_id}

    def link_experiment_assertion(self, **kwargs):
        self.group_links.append(kwargs)
        return None

    def set_experiment_group_task(self, **kwargs):
        self.group_tasks[kwargs["experiment_group_id"]] = kwargs["task_entity_id"]
        return None

    def clear_experiment_group_task(self, **kwargs):
        self.group_tasks[kwargs["experiment_group_id"]] = None
        self.cleared_group_tasks.append(kwargs["experiment_group_id"])
        return {"experiment_group_id": kwargs["experiment_group_id"], "task_entity_id": None}

    def validate_experiment_group(self, **kwargs):
        # Mirror the repository invariant: a task claim needs a member assertion,
        # otherwise a permissive fake hides a failure that aborts real builds.
        group_id = kwargs["experiment_group_id"]
        task_entity_id = self.group_tasks.get(group_id)
        if task_entity_id is not None:
            linked = {link["edge_assertion_id"] for link in self.group_links if link["experiment_group_id"] == group_id}
            touched = {
                entity
                for index, edge in enumerate(self.edges, start=1)
                if f"edge_{index}" in linked
                for entity in (edge["source_entity_id"], edge["target_entity_id"])
            }
            if task_entity_id not in touched:
                raise ValueError("Experiment group task lacks an assertion in the group")
        return {"status": "validated"}

    def publish(self, **_kwargs):
        return {"graph_version_id": "graph_1", "graph_hash": "hash", "status": "published"}

    def mark_reviewing(self, **_kwargs):
        return {"graph_version_id": "graph_1", "edge_count": 1, "status": "reviewing"}

    def reject_review(self, **_kwargs):
        return {"graph_version_id": "graph_1", "status": "failed"}


class FakeExtractor:
    async def extract(self, **_kwargs):
        return ScientificExtraction.model_validate(
            {
                "mentions": [
                    {
                        "mention_id": "m1",
                        "entity_type": "METHOD",
                        "surface_form": "Method A",
                        "canonical_name_suggestion": "Method A",
                        "properties": {},
                    },
                    {
                        "mention_id": "m2",
                        "entity_type": "DATASET",
                        "surface_form": "Dataset B",
                        "canonical_name_suggestion": "Dataset B",
                        "properties": {},
                    },
                ],
                "experiment_groups": [{"experiment_local_id": "e1", "label": "main", "setup": {}, "confidence": 0.9}],
                "relations": [
                    {
                        "relation_type": "USES",
                        "source_ref": "CURRENT_PAPER",
                        "target_mention_id": "m1",
                        "assertion_scope": "author_study",
                        "relation_role": "proposed_method",
                        "experiment_local_id": "e1",
                        "chunk_id": "chk_1",
                        "quote": "Method A uses",
                        "confidence": 0.9,
                    }
                ],
            }
        )


class FakeVerifier:
    async def verify(self, **_kwargs):
        from src.models.schemas.scientific_graph import AssertionVerification

        return AssertionVerification(decision="approved", reason="direct evidence")


class FakeVectorStore:
    def __init__(self):
        self.calls = []

    async def index_corpus_chunks(self, **kwargs):
        self.calls.append(kwargs)
        return len(kwargs["chunks"])


@pytest.mark.parametrize(
    ("section_name", "expected_scope"),
    [
        ("Related Work", "related_work"),
        ("Prior Work", "related_work"),
        ("Previous Work", "related_work"),
        ("Literature Review", "related_work"),
        ("Related Background", "related_work"),
        ("Background", "background"),
    ],
)
def test_section_scope_blocks_common_prior_literature_sections(section_name, expected_scope):
    assert GraphBuildService._section_scope(section_name, "author_study") == expected_scope


@pytest.mark.asyncio
async def test_graph_build_warns_when_no_assertion_survives_an_experiment_definition(caplog):
    class RejectingVerifier:
        async def verify(self, **_kwargs):
            from src.models.schemas.scientific_graph import AssertionVerification

            return AssertionVerification(decision="rejected", reason="unsupported")

    service = object.__new__(GraphBuildService)
    service.content = FakeContentRepository()
    service.graphs = FakeGraphRepository()
    service.extractor = FakeExtractor()
    service.verifier = RejectingVerifier()

    with caplog.at_level(logging.WARNING, logger="src.services.graph_build"):
        await service.build(project_id="prj_1", corpus_version_id="corpus_1", actor_id="actor_1")

    assert "no assertion survived validation" in caplog.text


@pytest.mark.asyncio
async def test_graph_build_orchestrates_extract_validate_publish():
    service = object.__new__(GraphBuildService)
    service.content = FakeContentRepository()
    service.graphs = FakeGraphRepository()
    service.extractor = FakeExtractor()
    service.verifier = FakeVerifier()

    result = await service.build(project_id="prj_1", corpus_version_id="corpus_1", actor_id="actor_1")

    assert result["status"] == "published"
    assert service.graphs.edges[0]["quote_char_start"] == 0
    assert service.graphs.edges[0]["quote_char_end"] == len("Method A uses")
    assert service.graphs.edges[0]["source_entity_id"] == "paper_ent_W1"
    assert service.graphs.edges[0]["paper_id"] == "W1"
    assert service.graphs.edges[0]["content_id"] == "cnt_1"
    assert service.graphs.edges[0]["chunk_id"] == "chk_1"
    assert service.graphs.edges[0]["discovery_eligible"] is True
    assert service.graphs.edges[0]["observed_attributes"] == {}
    assert len(service.graphs.groups) == 1
    assert [item["status"] for item in service.content.statuses] == ["running", "completed"]


@pytest.mark.asyncio
async def test_graph_build_relinks_previously_extracted_chunks_without_calling_extractor():
    class IncrementalGraphs(FakeGraphRepository):
        def __init__(self):
            super().__init__()
            self.relinked = []

        def extracted_chunk_ids(self, **_kwargs):
            return {"chk_1"}

        def relink_chunk_edges(self, **kwargs):
            self.relinked.append(kwargs)
            return 1

    class FailingExtractor:
        async def extract(self, **_kwargs):
            raise AssertionError("existing chunk must not be extracted again")

    service = object.__new__(GraphBuildService)
    service.content = FakeContentRepository()
    service.graphs = IncrementalGraphs()
    service.extractor = FailingExtractor()
    service.verifier = FakeVerifier()

    result = await service.build(project_id="prj_1", corpus_version_id="corpus_2", actor_id="actor_1")

    assert result["status"] == "published"
    assert service.graphs.relinked == [
        {
            "graph_version_id": "graph_1",
            "project_id": "prj_1",
            "chunk_id": "chk_1",
            "corpus_version_id": "corpus_2",
        }
    ]


@pytest.mark.asyncio
async def test_graph_build_drops_one_failed_chunk_instead_of_the_whole_batch(caplog):
    """gather(return_exceptions=True): a slow/timed-out chunk loses its own
    relations, not the other chunks that already succeeded in the same batch.
    """

    class TwoChunkContent(FakeContentRepository):
        def corpus_chunks(self, **_kwargs):
            return [
                {
                    "chunk_id": "chk_ok",
                    "title": "Paper",
                    "chunk_text": "Method A uses Dataset B.",
                    "paper_id": "W1",
                    "content_id": "cnt_1",
                    "section_name": "Experiments",
                },
                {
                    "chunk_id": "chk_timeout",
                    "title": "Paper",
                    "chunk_text": "Method C uses Dataset D.",
                    "paper_id": "W1",
                    "content_id": "cnt_1",
                    "section_name": "Experiments",
                },
            ]

    class OneChunkTimesOut:
        async def extract(self, *, chunk_id, **_kwargs):
            if chunk_id == "chk_timeout":
                raise TimeoutError("Request timed out.")
            return ScientificExtraction.model_validate(
                {
                    "mentions": [
                        {
                            "mention_id": "m1",
                            "entity_type": "METHOD",
                            "surface_form": "Method A",
                            "canonical_name_suggestion": "Method A",
                            "properties": {},
                        }
                    ],
                    "experiment_groups": [],
                    "relations": [
                        {
                            "relation_type": "USES",
                            "source_ref": "CURRENT_PAPER",
                            "target_mention_id": "m1",
                            "assertion_scope": "author_study",
                            "relation_role": "proposed_method",
                            "chunk_id": chunk_id,
                            "quote": "Method A uses",
                            "confidence": 0.9,
                        }
                    ],
                }
            )

    service = object.__new__(GraphBuildService)
    service.content = TwoChunkContent()
    service.graphs = FakeGraphRepository()
    service.extractor = OneChunkTimesOut()
    service.verifier = FakeVerifier()

    with caplog.at_level(logging.WARNING, logger="src.services.graph_build"):
        result = await service.build(project_id="prj_1", corpus_version_id="corpus_1", actor_id="actor_1")

    assert result["status"] == "published"
    assert len(service.graphs.edges) == 1
    assert "chk_timeout" in caplog.text
    assert "extraction failed" in caplog.text


@pytest.mark.asyncio
async def test_graph_build_drops_one_failed_verification_instead_of_the_whole_batch(caplog):
    """Same rule as extraction, one layer downstream: a relation whose
    verification call itself fails is dropped, not fatal for its siblings.
    """

    class TwoRelationContent(FakeContentRepository):
        def corpus_chunks(self, **_kwargs):
            return [
                {
                    "chunk_id": "chk_1",
                    "title": "Paper",
                    "chunk_text": "Method A uses Dataset B.",
                    "paper_id": "W1",
                    "content_id": "cnt_1",
                    "section_name": "Experiments",
                }
            ]

    class TwoRelationExtractor:
        async def extract(self, **_kwargs):
            return ScientificExtraction.model_validate(
                {
                    "mentions": [
                        {
                            "mention_id": "m1",
                            "entity_type": "METHOD",
                            "surface_form": "Method A",
                            "canonical_name_suggestion": "Method A",
                            "properties": {},
                        },
                        {
                            "mention_id": "m2",
                            "entity_type": "DATASET",
                            "surface_form": "Dataset B",
                            "canonical_name_suggestion": "Dataset B",
                            "properties": {},
                        },
                    ],
                    "experiment_groups": [],
                    "relations": [
                        {
                            "relation_type": "USES",
                            "source_ref": "CURRENT_PAPER",
                            "target_mention_id": "m1",
                            "assertion_scope": "author_study",
                            "relation_role": "proposed_method",
                            "chunk_id": "chk_1",
                            "quote": "Method A uses",
                            "confidence": 0.9,
                        },
                        {
                            "relation_type": "EVALUATES_ON",
                            "source_ref": "CURRENT_PAPER",
                            "target_mention_id": "m2",
                            "assertion_scope": "author_study",
                            "relation_role": "proposed_method",
                            "chunk_id": "chk_1",
                            "quote": "uses Dataset B",
                            "confidence": 0.9,
                        },
                    ],
                }
            )

    class SecondRelationTimesOut:
        def __init__(self):
            self.calls = 0

        async def verify(self, **kwargs):
            from src.models.schemas.scientific_graph import AssertionVerification

            self.calls += 1
            if kwargs["relation"].relation_type == "EVALUATES_ON":
                raise TimeoutError("Request timed out.")
            return AssertionVerification(decision="approved", reason="direct evidence")

    service = object.__new__(GraphBuildService)
    service.content = TwoRelationContent()
    service.graphs = FakeGraphRepository()
    service.extractor = TwoRelationExtractor()
    service.verifier = SecondRelationTimesOut()

    with caplog.at_level(logging.WARNING, logger="src.services.graph_build"):
        result = await service.build(project_id="prj_1", corpus_version_id="corpus_1", actor_id="actor_1")

    assert result["status"] == "published"
    assert len(service.graphs.edges) == 1
    assert service.graphs.edges[0]["relation_type"] == "USES"
    assert "chk_1" in caplog.text
    assert "verification failed" in caplog.text


@pytest.mark.asyncio
async def test_graph_build_drops_a_mistyped_experiment_task_instead_of_failing(caplog):
    """The extractor sometimes points task_mention_id at a METHOD/DATASET mention.

    The repository rejects a non-TASK task on an experiment group, and that
    ValueError used to abort the entire build.
    """

    class TaskTypeEnforcingGraphs(FakeGraphRepository):
        def create_experiment_group(self, **kwargs):
            # Mirror the real repository invariant instead of accepting anything.
            task_entity_id = kwargs.get("task_entity_id")
            if task_entity_id is not None and not task_entity_id.startswith("ent_TASK"):
                raise ValueError("Experiment group task must be a TASK entity")
            return super().create_experiment_group(**kwargs)

        def resolve_entity(self, **kwargs):
            return {
                "entity_id": f"ent_{kwargs['entity_type']}_{kwargs['canonical_name']}",
                "entity_type": kwargs["entity_type"],
                "canonical_name": kwargs["canonical_name"],
            }

    class MistypedTaskExtractor:
        async def extract(self, **_kwargs):
            return ScientificExtraction.model_validate(
                {
                    "mentions": [
                        {
                            "mention_id": "m1",
                            "entity_type": "METHOD",
                            "surface_form": "Method A",
                            "canonical_name_suggestion": "Method A",
                            "properties": {},
                        },
                    ],
                    # task_mention_id points at a METHOD, not a TASK.
                    "experiment_groups": [
                        {
                            "experiment_local_id": "e1",
                            "label": "main",
                            "task_mention_id": "m1",
                            "setup": {},
                            "confidence": 0.9,
                        }
                    ],
                    "relations": [
                        {
                            "relation_type": "USES",
                            "source_ref": "CURRENT_PAPER",
                            "target_mention_id": "m1",
                            "assertion_scope": "author_study",
                            "relation_role": "proposed_method",
                            "experiment_local_id": "e1",
                            "chunk_id": "chk_1",
                            "quote": "Method A uses",
                            "confidence": 0.9,
                        }
                    ],
                }
            )

    service = object.__new__(GraphBuildService)
    service.content = FakeContentRepository()
    service.graphs = TaskTypeEnforcingGraphs()
    service.extractor = MistypedTaskExtractor()
    service.verifier = FakeVerifier()

    with caplog.at_level(logging.WARNING, logger="src.services.graph_build"):
        result = await service.build(project_id="prj_1", corpus_version_id="corpus_1", actor_id="actor_1")

    assert result["status"] == "published"
    assert len(service.graphs.edges) == 1
    assert "not TASK" in caplog.text
    assert service.content.progress["ledger"][-1]["detail"]["mistyped_task_claims"] == 1


@pytest.mark.asyncio
async def test_graph_build_indexes_the_pinned_corpus_before_publishing():
    service = object.__new__(GraphBuildService)
    service.content = FakeContentRepository()
    service.graphs = FakeGraphRepository()
    service.extractor = FakeExtractor()
    service.verifier = FakeVerifier()
    service.vector_enabled = True
    service.vector_store = FakeVectorStore()

    await service.build(project_id="prj_1", corpus_version_id="corpus_1", actor_id="actor_1")

    assert service.vector_store.calls == [
        {
            "project_id": "prj_1",
            "corpus_version_id": "corpus_1",
            "chunks": service.content.corpus_chunks(),
        }
    ]


@pytest.mark.asyncio
async def test_graph_build_can_pause_for_optional_reviewer_gate():
    service = object.__new__(GraphBuildService)
    service.content = FakeContentRepository()
    service.graphs = FakeGraphRepository()
    service.extractor = FakeExtractor()
    service.verifier = FakeVerifier()

    result = await service.run_job(
        job_id="rjob_1",
        project_id="prj_1",
        corpus_version_id="corpus_1",
        actor_id="actor_1",
        require_review=True,
    )

    assert result["status"] == "reviewing"
    assert [item["status"] for item in service.content.statuses] == ["running", "hitl_waiting"]


@pytest.mark.asyncio
async def test_graph_build_never_promotes_related_work_to_discovery_fact():
    class RelatedWorkContent(FakeContentRepository):
        def corpus_chunks(self, **_kwargs):
            return [
                {
                    "chunk_id": "chk_1",
                    "title": "Paper",
                    "paper_id": "W1",
                    "content_id": "cnt_1",
                    "section_name": "Related Work",
                    "chunk_text": "Prior work uses BERT.",
                }
            ]

    class RelatedWorkExtractor:
        async def extract(self, **_kwargs):
            return ScientificExtraction.model_validate(
                {
                    "mentions": [
                        {
                            "mention_id": "m1",
                            "entity_type": "MODEL",
                            "surface_form": "BERT",
                            "canonical_name_suggestion": "BERT",
                            "properties": {},
                        }
                    ],
                    "relations": [
                        {
                            "relation_type": "USES",
                            "source_ref": "CURRENT_PAPER",
                            "target_mention_id": "m1",
                            "assertion_scope": "author_study",
                            "relation_role": "proposed_method",
                            "chunk_id": "chk_1",
                            "quote": "uses BERT",
                            "confidence": 0.9,
                        }
                    ],
                }
            )

    service = object.__new__(GraphBuildService)
    service.content = RelatedWorkContent()
    service.graphs = FakeGraphRepository()
    service.extractor = RelatedWorkExtractor()
    service.verifier = FakeVerifier()

    await service.build(project_id="prj_1", corpus_version_id="corpus_1", actor_id="actor_1")

    assert service.graphs.edges[0]["assertion_scope"] == "related_work"
    assert service.graphs.edges[0]["discovery_eligible"] is False
    assert service.graphs.groups == []


@pytest.mark.asyncio
async def test_graph_build_reconciles_identically_labeled_groups_across_chunks():
    class TwoChunkContent(FakeContentRepository):
        def corpus_chunks(self, **_kwargs):
            return [
                {
                    "chunk_id": "chk_1",
                    "title": "Paper",
                    "paper_id": "W1",
                    "content_id": "cnt_1",
                    "section_name": "Methods",
                    "chunk_text": "Method A is evaluated.",
                },
                {
                    "chunk_id": "chk_2",
                    "title": "Paper",
                    "paper_id": "W1",
                    "content_id": "cnt_1",
                    "section_name": "Results",
                    "chunk_text": "Dataset B is the test set.",
                },
            ]

    class SplitExperimentExtractor:
        async def extract(self, *, chunk_id, **_kwargs):
            target = (
                (
                    {
                        "mention_id": "method",
                        "entity_type": "METHOD",
                        "surface_form": "Method A",
                        "canonical_name_suggestion": "Method A",
                        "properties": {},
                    },
                    "USES",
                    "method",
                    "Method A is evaluated",
                )
                if chunk_id == "chk_1"
                else (
                    {
                        "mention_id": "dataset",
                        "entity_type": "DATASET",
                        "surface_form": "Dataset B",
                        "canonical_name_suggestion": "Dataset B",
                        "properties": {},
                    },
                    "EVALUATES_ON",
                    "dataset",
                    "Dataset B is the test set",
                )
            )
            mention, relation_type, target_id, quote = target
            task = (
                []
                if chunk_id == "chk_1"
                else [
                    {
                        "mention_id": "task",
                        "entity_type": "TASK",
                        "surface_form": "Task T",
                        "canonical_name_suggestion": "Task T",
                        "properties": {},
                    }
                ]
            )
            return ScientificExtraction.model_validate(
                {
                    "mentions": [mention, *task],
                    "experiment_groups": [
                        {
                            "experiment_local_id": "local",
                            "label": "Main experiment",
                            "task_mention_id": "task" if task else None,
                            "setup": {},
                            "confidence": 0.9,
                        }
                    ],
                    "relations": [
                        {
                            "relation_type": relation_type,
                            "source_ref": "CURRENT_PAPER",
                            "target_mention_id": target_id,
                            "assertion_scope": "author_study",
                            "relation_role": "test",
                            "experiment_local_id": "local",
                            "chunk_id": chunk_id,
                            "quote": quote,
                            "confidence": 0.9,
                        }
                    ],
                }
            )

    service = object.__new__(GraphBuildService)
    service.content = TwoChunkContent()
    service.graphs = FakeGraphRepository()
    service.extractor = SplitExperimentExtractor()
    service.verifier = FakeVerifier()

    await service.build(project_id="prj_1", corpus_version_id="corpus_1", actor_id="actor_1")

    assert len(service.graphs.groups) == 1
    assert len(service.graphs.group_links) == 2
    assert {link["experiment_group_id"] for link in service.graphs.group_links} == {"experiment_1"}
    # The second chunk names a task but its assertion never touches that entity.
    # The claim is dropped so the group still validates instead of aborting the build.
    assert service.graphs.cleared_group_tasks == ["experiment_1"]
    assert service.graphs.group_tasks["experiment_1"] is None


@pytest.mark.asyncio
async def test_graph_build_forces_review_for_low_confidence_assertions():
    class LowConfidenceExtractor(FakeExtractor):
        async def extract(self, **kwargs):
            result = await super().extract(**kwargs)
            payload = result.model_dump()
            payload["relations"][0]["confidence"] = 0.4
            return ScientificExtraction.model_validate(payload)

    service = object.__new__(GraphBuildService)
    service.content = FakeContentRepository()
    service.graphs = FakeGraphRepository()
    service.extractor = LowConfidenceExtractor()
    service.verifier = FakeVerifier()
    service.review_confidence_threshold = 0.85

    result = await service.build(project_id="prj_1", corpus_version_id="corpus_1", actor_id="actor_1")

    assert result["status"] == "reviewing"
    assert [item["status"] for item in service.content.statuses] == ["running", "hitl_waiting"]


@pytest.mark.asyncio
async def test_graph_build_skips_retracted_source_before_extraction():
    class RetractionAwareContent(FakeContentRepository):
        def corpus_chunks(self, **_kwargs):
            return [
                {
                    "chunk_id": "retracted",
                    "title": "Retracted",
                    "paper_id": "W0",
                    "content_id": "cnt_0",
                    "section_name": "Experiments",
                    "chunk_text": "Retracted evidence.",
                    "publication_status": "retracted",
                },
                {
                    "chunk_id": "active",
                    "title": "Active",
                    "paper_id": "W1",
                    "content_id": "cnt_1",
                    "section_name": "Experiments",
                    "chunk_text": "Method A uses Dataset B.",
                },
            ]

    class CountingExtractor(FakeExtractor):
        def __init__(self):
            self.chunk_ids = []

        async def extract(self, *, chunk_id, **kwargs):
            self.chunk_ids.append(chunk_id)
            result = await super().extract(chunk_id=chunk_id, **kwargs)
            payload = result.model_dump()
            payload["relations"][0]["chunk_id"] = chunk_id
            return ScientificExtraction.model_validate(payload)

    service = object.__new__(GraphBuildService)
    service.content = RetractionAwareContent()
    service.graphs = FakeGraphRepository()
    service.extractor = CountingExtractor()
    service.verifier = FakeVerifier()

    await service.build(project_id="prj_1", corpus_version_id="corpus_1", actor_id="actor_1")

    assert service.extractor.chunk_ids == ["active"]


@pytest.mark.asyncio
async def test_graph_build_publishes_the_bridge_corpus_with_exact_evidence(postgres_test_url: str):
    """Exercise the durable bridge → queued job → published graph contract without an LLM."""

    class DeterministicExtractor:
        async def extract(self, *, chunk_id, chunk_text, **_kwargs):
            quote = "Method Alpha is evaluated on Dataset Beta."
            if quote not in chunk_text:
                return ScientificExtraction()
            return ScientificExtraction.model_validate(
                {
                    "mentions": [
                        {
                            "mention_id": "method",
                            "entity_type": "METHOD",
                            "surface_form": "Method Alpha",
                            "canonical_name_suggestion": "Method Alpha",
                            "properties": {},
                        },
                        {
                            "mention_id": "dataset",
                            "entity_type": "DATASET",
                            "surface_form": "Dataset Beta",
                            "canonical_name_suggestion": "Dataset Beta",
                            "properties": {},
                        },
                    ],
                    "experiment_groups": [
                        {"experiment_local_id": "main", "label": "main", "setup": {}, "confidence": 1}
                    ],
                    "relations": [
                        {
                            "relation_type": "EVALUATES_ON",
                            "source_ref": "method",
                            "target_mention_id": "dataset",
                            "assertion_scope": "author_study",
                            "relation_role": "test",
                            "dataset_role": "test",
                            "experiment_local_id": "main",
                            "chunk_id": chunk_id,
                            "quote": quote,
                            "confidence": 1,
                        }
                    ],
                }
            )

    actor_id = "graph_build_bridge_actor"
    projects = WorkspaceRepository(postgres_test_url)
    projects.upsert_actor(actor_id, display_name="Graph build bridge actor")
    project = projects.create_project(actor_id, "Bridge graph build", "integration")
    bridge = await AxiomCorpusBridge(postgres_test_url).seal_and_enqueue(
        project_id=project["project_id"],
        actor_id=actor_id,
        axiom_job_id="job_bridge_graph",
        papers=[
            {
                "paper_id": "W_bridge_graph",
                "title": "Evaluation paper",
                "authors": ["Researcher"],
                "year": 2026,
                "url": "https://example.test/W_bridge_graph",
                "is_open_access": True,
                "abstract": "Method Alpha is evaluated on Dataset Beta.",
            }
        ],
        markdown_by_paper_id={
            "W_bridge_graph": "# Experiments\nMethod Alpha is evaluated on Dataset Beta.",
        },
    )
    service = GraphBuildService(postgres_test_url, extractor=DeterministicExtractor(), verifier=FakeVerifier())
    service.vector_enabled = False

    result = await service.run_job(
        job_id=bridge["corpus_build_job_id"],
        project_id=project["project_id"],
        corpus_version_id=bridge["corpus_version_id"],
        actor_id=actor_id,
    )

    assert result["status"] == "published"
    graph = ScientificGraphRepository(postgres_test_url).latest_published_version(
        project_id=project["project_id"],
        corpus_version_id=bridge["corpus_version_id"],
    )
    assert graph is not None
    with session_scope(postgres_test_url) as session:
        edges = (
            session.execute(
                select(ScientificEdgeAssertion).where(
                    ScientificEdgeAssertion.extraction_run_id == bridge["corpus_build_job_id"]
                )
            )
            .scalars()
            .all()
        )
        evidence = (
            session.execute(
                select(ScientificEdgeEvidence).where(
                    ScientificEdgeEvidence.edge_assertion_id == edges[0].edge_assertion_id
                )
            )
            .scalars()
            .all()
        )
    assert len(edges) == 1
    assert edges[0].relation_type == "EVALUATES_ON"
    assert edges[0].assertion_scope == "author_study"
    assert len(evidence) == 1
    assert evidence[0].quote == "Method Alpha is evaluated on Dataset Beta."


@pytest.mark.asyncio
@pytest.mark.external
@pytest.mark.skipif(
    os.getenv("RUN_LIVE_LLM_TESTS") != "1",
    reason="Set RUN_LIVE_LLM_TESTS=1 to invoke the configured LLM provider.",
)
async def test_graph_build_live_llm_persists_only_exact_abstract_evidence(postgres_test_url: str):
    """Evaluate real extraction and verification without enabling any vector index."""

    actor_id = "live_graph_builder"
    projects = WorkspaceRepository(postgres_test_url)
    projects.upsert_actor(actor_id, display_name="Live Graph Builder")
    project = projects.create_project(actor_id, "Live graph build", "integration")
    report = projects.create_report_version(project["project_id"], {"papers": []}, actor_id, "live test")
    abstract = "We evaluate Method Alpha on Dataset Beta."
    corpus = ResearchContentRepository(postgres_test_url).import_exploratory_report(
        project_id=project["project_id"],
        actor_id=actor_id,
        report_version_id=report["report_version_id"],
        report={
            "papers": [
                {
                    "paper_id": "W_live_graph_build",
                    "title": "Evaluation of Method Alpha",
                    "authors": ["Researcher"],
                    "year": 2026,
                    "url": "https://example.test/W_live_graph_build",
                    "abstract": abstract,
                    "review_status": "valid",
                }
            ]
        },
    )

    service = GraphBuildService(postgres_test_url)
    result = await service.build(
        project_id=project["project_id"],
        corpus_version_id=corpus["corpus_version_id"],
        actor_id=actor_id,
        require_review=True,
    )

    assert result["status"] == "reviewing"
    with session_scope(postgres_test_url) as session:
        edges = (
            session.execute(
                select(ScientificEdgeAssertion).where(ScientificEdgeAssertion.extraction_run_id == result["job_id"])
            )
            .scalars()
            .all()
        )
        evidence = (
            session.execute(
                select(ScientificEdgeEvidence)
                .join(
                    ScientificEdgeAssertion,
                    ScientificEdgeAssertion.edge_assertion_id == ScientificEdgeEvidence.edge_assertion_id,
                )
                .where(ScientificEdgeAssertion.extraction_run_id == result["job_id"])
            )
            .scalars()
            .all()
        )

    assert edges and evidence
    assert all(item.exact_match_valid for item in evidence)
    assert all(item.quote in abstract for item in evidence)
    # Bootstrap imports have no named section. They remain uncertain until full text
    # provides section context, so author-action GraphRAG will not use them yet.
    assert all(item.assertion_scope == "uncertain" for item in edges)
    published = service.review(project_id=project["project_id"], job_id=result["job_id"], approve=True)
    query_result = await GraphRAGService(postgres_test_url).query(
        project_id=project["project_id"],
        request=GraphQueryRequest(
            question="Was Method Alpha evaluated on Dataset Beta?",
            graph_version_id=published["graph_version_id"],
            mode="local",
            # This test pins the author-action safety property: uncertain-scope
            # bootstrap edges must stay invisible to the narrow author_actions
            # path (the auto default is now the wide "facts" intent, which by
            # design does see them).
            intent="author_actions",
        ),
    )
    assert query_result["answer_status"] == "insufficient_evidence"
    assert query_result["citations"] == []
    print(
        {
            "input": {"content_scope": "abstract", "section_name": "unknown", "text": abstract},
            "stored_edges": [
                {
                    "relation_type": edge.relation_type,
                    "assertion_scope": edge.assertion_scope,
                    "relation_role": edge.relation_role,
                    "confidence": edge.confidence,
                    "status": edge.status,
                }
                for edge in edges
            ],
            "stored_evidence": [
                {"quote": item.quote, "exact_match_valid": item.exact_match_valid} for item in evidence
            ],
            "workflow_status": result["status"],
            "author_action_query_after_publish": query_result["answer_status"],
        }
    )


class _ManyChunksContentRepository(FakeContentRepository):
    def __init__(self, chunk_count: int):
        super().__init__()
        self.chunk_count = chunk_count

    def corpus_chunks(self, **_kwargs):
        return [
            {
                "chunk_id": f"chk_{index}",
                "title": "Paper",
                "chunk_text": "Method A uses Dataset B.",
                "paper_id": "W1",
                "content_id": "cnt_1",
                "section_name": "Experiments",
            }
            for index in range(self.chunk_count)
        ]


class _ConcurrencyProbe:
    """Record how many calls are in flight at the same time."""

    def __init__(self, delay: float = 0.05):
        self.delay = delay
        self.in_flight = 0
        self.peak = 0

    async def _work(self):
        import asyncio

        self.in_flight += 1
        self.peak = max(self.peak, self.in_flight)
        try:
            await asyncio.sleep(self.delay)
        finally:
            self.in_flight -= 1


class _ProbingExtractor(FakeExtractor):
    def __init__(self, probe: _ConcurrencyProbe):
        self.probe = probe
        self.candidate_keys = []

    async def extract(self, **kwargs):
        if candidate := kwargs.get("llm_candidate"):
            self.candidate_keys.append(candidate.endpoint.api_key)
        await self.probe._work()
        extraction = await super().extract(**kwargs)
        # Relations must name the chunk they came from.
        for relation in extraction.relations:
            relation.chunk_id = kwargs["chunk_id"]
        return extraction


class _ProbingVerifier(FakeVerifier):
    def __init__(self, probe: _ConcurrencyProbe):
        self.probe = probe
        self.candidate_keys = []

    async def verify(self, **kwargs):
        if candidate := kwargs.get("llm_candidate"):
            self.candidate_keys.append(candidate.endpoint.api_key)
        await self.probe._work()
        return await super().verify(**kwargs)


@pytest.mark.asyncio
async def test_graph_build_runs_llm_stages_concurrently_but_keeps_writes_ordered():
    """Extraction and verification are the two slow stages of a graph build.

    Running them one chunk at a time leaves every configured provider key idle,
    so this pins the concurrency down while asserting the database writes still
    arrive in chunk order.
    """
    chunk_count = 12
    extract_probe = _ConcurrencyProbe()
    verify_probe = _ConcurrencyProbe()
    graphs = FakeGraphRepository()
    service = GraphBuildService.__new__(GraphBuildService)
    service.content = _ManyChunksContentRepository(chunk_count)
    service.graphs = graphs
    service.extractor = _ProbingExtractor(extract_probe)
    service.verifier = _ProbingVerifier(verify_probe)
    service.vector_enabled = False
    service.llm_concurrency = 4
    service.llm_pool = LLMClientLeasePool(
        [
            LLMClientCandidate(
                endpoint=LLMEndpoint("xkiro", "model", f"key-{index}"),
                client=object(),
                native_schema_supported=True,
            )
            for index in range(4)
        ]
    )

    result = await service.run_job(
        job_id="rjob_1",
        project_id="project_1",
        corpus_version_id="corpus_1",
        actor_id="alice",
    )

    assert result["status"] == "published"
    assert extract_probe.peak > 1, "chunk extraction still runs one at a time"
    assert extract_probe.peak <= 4, "extraction ignored the configured concurrency ceiling"
    assert verify_probe.peak > 1, "assertion verification still runs one at a time"
    assert verify_probe.peak <= 4, "verification ignored the configured concurrency ceiling"
    assert set(service.extractor.candidate_keys) == {f"key-{index}" for index in range(4)}
    assert set(service.verifier.candidate_keys) == {f"key-{index}" for index in range(4)}
    assert [edge["chunk_id"] for edge in graphs.edges] == [f"chk_{index}" for index in range(chunk_count)]
