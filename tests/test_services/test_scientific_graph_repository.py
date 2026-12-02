from __future__ import annotations

import pytest
from sqlalchemy import select, update

from src.db.graph_models import ScientificEdgeAssertion, ScientificGraphEntitySnapshot
from src.db.research_models import ResearchCorpusPaper, ScientificPaper, ScientificPaperChunk
from src.db.session import session_scope
from src.scientific_graph.repository import ScientificGraphRepository
from src.services.repositories.research_corpus import ResearchContentRepository
from src.services.repositories.workspace import WorkspaceRepository


def test_graph_publication_requires_exact_evidence_and_seals_snapshots(postgres_test_url: str):
    actor_id = "graph_builder"
    product = WorkspaceRepository(postgres_test_url)
    product.upsert_actor(actor_id, display_name="Graph Builder")
    project = product.create_project(actor_id, "Graph project", "integration")
    report = product.create_report_version(project["project_id"], {"papers": []}, actor_id, "graph test")
    content = ResearchContentRepository(postgres_test_url)
    corpus = content.import_exploratory_report(
        project_id=project["project_id"],
        actor_id=actor_id,
        report_version_id=report["report_version_id"],
        report={
            "papers": [
                {
                    "paper_id": "W_graph",
                    "title": "Graph evidence",
                    "authors": ["A"],
                    "year": 2026,
                    "url": "https://openalex.org/W_graph",
                    "abstract": "Method Alpha is evaluated on Dataset Beta.",
                    "review_status": "valid",
                }
            ]
        },
    )
    job = content.create_workflow_job(
        project_id=project["project_id"],
        requested_by=actor_id,
        job_type="graph_build",
        dedupe_key=corpus["corpus_version_id"],
        input_json={"corpus_version_id": corpus["corpus_version_id"]},
        checkpoint_thread_id=f"graph:{corpus['corpus_version_id']}",
    )
    with session_scope(postgres_test_url) as session:
        member = session.execute(
            select(ResearchCorpusPaper).where(ResearchCorpusPaper.corpus_version_id == corpus["corpus_version_id"])
        ).scalar_one()
        chunk = session.execute(
            select(ScientificPaperChunk).where(ScientificPaperChunk.content_id == member.content_id)
        ).scalar_one()

    graphs = ScientificGraphRepository(postgres_test_url)
    graph = graphs.create_version(
        project_id=project["project_id"],
        corpus_version_id=corpus["corpus_version_id"],
        actor_id=actor_id,
        job_id=job["job_id"],
    )
    method = graphs.resolve_entity(
        project_id=project["project_id"], entity_type="METHOD", canonical_name="Method Alpha"
    )
    dataset = graphs.resolve_entity(
        project_id=project["project_id"], entity_type="DATASET", canonical_name="Dataset Beta"
    )
    edge = graphs.add_validated_edge(
        graph_version_id=graph["graph_version_id"],
        project_id=project["project_id"],
        source_entity_id=method["entity_id"],
        relation_type="EVALUATES_ON",
        target_entity_id=dataset["entity_id"],
        extraction_job_id=job["job_id"],
        confidence=0.9,
        corpus_version_id=corpus["corpus_version_id"],
        paper_id=member.paper_id,
        content_id=member.content_id,
        chunk_id=chunk.chunk_id,
        quote=chunk.chunk_text,
        quote_char_start=0,
        quote_char_end=len(chunk.chunk_text),
        observed_attributes={"metric_value": "0.91", "metric_unit": "F1"},
    )
    assert graphs.assertion_in_graph_version(
        project_id=project["project_id"],
        graph_version_id=graph["graph_version_id"],
        edge_assertion_id=edge["edge_assertion_id"],
    )
    assert not graphs.assertion_in_graph_version(
        project_id=project["project_id"],
        graph_version_id=graph["graph_version_id"],
        edge_assertion_id="edge_missing",
    )
    group = graphs.create_experiment_group(
        project_id=project["project_id"],
        paper_id=member.paper_id,
        corpus_version_id=corpus["corpus_version_id"],
        label="main",
        section_name="Experiments",
        task_entity_id=None,
        setup={},
        source_confidence=0.9,
        extraction_job_id=job["job_id"],
    )
    graphs.link_experiment_assertion(
        project_id=project["project_id"],
        experiment_group_id=group["experiment_group_id"],
        edge_assertion_id=edge["edge_assertion_id"],
        member_role="test",
    )
    graphs.validate_experiment_group(
        project_id=project["project_id"],
        experiment_group_id=group["experiment_group_id"],
    )
    graphs.mark_reviewing(project_id=project["project_id"], graph_version_id=graph["graph_version_id"])
    published = graphs.publish(project_id=project["project_id"], graph_version_id=graph["graph_version_id"])

    assert edge["status"] == "evidence_validated"
    assert published["status"] == "published"
    assert published["edge_count"] == 1
    with session_scope(postgres_test_url) as session:
        reviewed_edge = session.get(ScientificEdgeAssertion, edge["edge_assertion_id"])
        assert reviewed_edge is not None
        assert reviewed_edge.status == "reviewer_approved"
        assert reviewed_edge.sharing_eligible is True
    edge_snapshot = graphs.edge_snapshots(
        project_id=project["project_id"],
        graph_version_id=graph["graph_version_id"],
    )[0]
    assert edge_snapshot["snapshot_assertion_attributes_json"] == {"metric_value": "0.91", "metric_unit": "F1"}
    assert edge_snapshot["experiment_group_ids"] == [group["experiment_group_id"]]
    contexts = graphs.contexts_for_edges(
        project_id=project["project_id"],
        graph_version_id=graph["graph_version_id"],
        edge_assertion_ids=[edge["edge_assertion_id"]],
    )
    assert contexts[0]["section_name"] == "unknown"
    snapshots = graphs.experiment_group_snapshots(
        project_id=project["project_id"],
        graph_version_id=graph["graph_version_id"],
    )
    assert snapshots[0]["snapshot_status"] == "reviewer_approved"
    with pytest.raises(Exception, match="published graph snapshot is immutable"):
        with session_scope(postgres_test_url) as session:
            session.execute(
                update(ScientificGraphEntitySnapshot)
                .where(ScientificGraphEntitySnapshot.graph_version_id == graph["graph_version_id"])
                .values(snapshot_canonical_name="mutated")
            )

    ungrouped_graph = graphs.create_version(
        project_id=project["project_id"],
        corpus_version_id=corpus["corpus_version_id"],
        actor_id=actor_id,
        job_id=job["job_id"],
        extraction_schema_version="scientific_core",
    )
    ungrouped = graphs.add_validated_edge(
        graph_version_id=ungrouped_graph["graph_version_id"],
        project_id=project["project_id"],
        source_entity_id=method["entity_id"],
        relation_type="EVALUATES_ON",
        target_entity_id=dataset["entity_id"],
        extraction_job_id=job["job_id"],
        confidence=0.9,
        corpus_version_id=corpus["corpus_version_id"],
        paper_id=member.paper_id,
        content_id=member.content_id,
        chunk_id=chunk.chunk_id,
        quote=chunk.chunk_text,
        quote_char_start=0,
        quote_char_end=len(chunk.chunk_text),
        assertion_scope="author_study",
        relation_role="test",
        dataset_role="test",
        discovery_eligible=True,
    )
    with pytest.raises(ValueError, match="require a validated experiment group"):
        graphs.publish(project_id=project["project_id"], graph_version_id=ungrouped_graph["graph_version_id"])
    assert ungrouped["discovery_eligible"] is True

    with session_scope(postgres_test_url) as session:
        session.execute(
            update(ScientificPaper)
            .where(ScientificPaper.paper_id == member.paper_id)
            .values(publication_status="retracted")
        )
    assert (
        graphs.contexts_for_edges(
            project_id=project["project_id"],
            graph_version_id=graph["graph_version_id"],
            edge_assertion_ids=[edge["edge_assertion_id"]],
        )
        == []
    )

    second_report = product.create_report_version(project["project_id"], {"papers": []}, actor_id, "incremental graph")
    next_corpus = content.import_exploratory_report(
        project_id=project["project_id"],
        actor_id=actor_id,
        report_version_id=second_report["report_version_id"],
        report={
            "papers": [
                {
                    "paper_id": "W_graph",
                    "title": "Graph evidence",
                    "authors": ["A"],
                    "year": 2026,
                    "url": "https://openalex.org/W_graph",
                    "abstract": "Method Alpha is evaluated on Dataset Beta.",
                    "review_status": "valid",
                },
                {
                    "paper_id": "W_graph_new",
                    "title": "New graph evidence",
                    "authors": ["A"],
                    "year": 2026,
                    "url": "https://openalex.org/W_graph_new",
                    "abstract": "A new incremental paper.",
                    "review_status": "valid",
                },
            ]
        },
    )
    next_job = content.create_workflow_job(
        project_id=project["project_id"],
        requested_by=actor_id,
        job_type="graph_build",
        dedupe_key=next_corpus["corpus_version_id"],
        input_json={"corpus_version_id": next_corpus["corpus_version_id"]},
        checkpoint_thread_id=f"graph:{next_corpus['corpus_version_id']}",
    )
    next_graph = graphs.create_version(
        project_id=project["project_id"],
        corpus_version_id=next_corpus["corpus_version_id"],
        actor_id=actor_id,
        job_id=next_job["job_id"],
        extraction_schema_version="scientific_core",
    )
    assert (
        graphs.relink_chunk_edges(
            graph_version_id=next_graph["graph_version_id"],
            project_id=project["project_id"],
            chunk_id=chunk.chunk_id,
            corpus_version_id=next_corpus["corpus_version_id"],
        )
        == 1
    )
    with session_scope(postgres_test_url) as session:
        next_member = session.execute(
            select(ResearchCorpusPaper).where(
                ResearchCorpusPaper.corpus_version_id == next_corpus["corpus_version_id"],
                ResearchCorpusPaper.paper_id == "W_graph_new",
            )
        ).scalar_one()
        next_chunk = session.execute(
            select(ScientificPaperChunk).where(ScientificPaperChunk.content_id == next_member.content_id)
        ).scalar_one()
    next_dataset = graphs.resolve_entity(
        project_id=project["project_id"],
        entity_type="DATASET",
        canonical_name="Dataset Gamma",
    )
    graphs.add_validated_edge(
        graph_version_id=next_graph["graph_version_id"],
        project_id=project["project_id"],
        source_entity_id=method["entity_id"],
        relation_type="EVALUATES_ON",
        target_entity_id=next_dataset["entity_id"],
        extraction_job_id=next_job["job_id"],
        confidence=0.9,
        corpus_version_id=next_corpus["corpus_version_id"],
        paper_id=next_member.paper_id,
        content_id=next_member.content_id,
        chunk_id=next_chunk.chunk_id,
        quote=next_chunk.chunk_text,
        quote_char_start=0,
        quote_char_end=len(next_chunk.chunk_text),
    )
    assert (
        graphs.publish(project_id=project["project_id"], graph_version_id=next_graph["graph_version_id"])["status"]
        == "published"
    )
    latest = graphs.latest_published_for_project(project_id=project["project_id"])
    assert latest is not None
    assert latest["graph_version_id"] == next_graph["graph_version_id"]
    assert chunk.chunk_id in graphs.extracted_chunk_ids(project_id=project["project_id"])


def test_neighbor_scope_filter_excludes_related_work_edges():
    repository = object.__new__(ScientificGraphRepository)
    repository.version = lambda **_kwargs: {"status": "published", "queryable": True}
    repository.edge_snapshots = lambda **_kwargs: [
        {
            "edge_assertion_id": "author",
            "snapshot_source_entity_id": "paper",
            "snapshot_target_entity_id": "method",
            "snapshot_answer_eligible": True,
            "snapshot_assertion_scope": "author_study",
            "snapshot_asserted_by_paper_id": "W_live",
        },
        {
            "edge_assertion_id": "related",
            "snapshot_source_entity_id": "paper",
            "snapshot_target_entity_id": "baseline",
            "snapshot_answer_eligible": True,
            "snapshot_assertion_scope": "related_work",
            "snapshot_asserted_by_paper_id": "W_old",
        },
    ]
    repository.entity_snapshots = lambda **_kwargs: []
    repository.active_source_paper_ids = lambda *, paper_ids: {"W_live"} & paper_ids

    result = repository.neighbors(
        project_id="project",
        graph_version_id="graph",
        entity_id="paper",
        allowed_assertion_scopes={"author_study", "baseline_evaluation"},
    )

    assert [edge["edge_assertion_id"] for edge in result["edges"]] == ["author"]


def test_find_seed_entities_requires_a_live_answer_eligible_edge():
    repository = object.__new__(ScientificGraphRepository)
    repository.entity_snapshots = lambda **_kwargs: [
        {"entity_id": "retired", "snapshot_normalized_name": "retired model"},
        {"entity_id": "live", "snapshot_normalized_name": "live model"},
    ]
    repository.edge_snapshots = lambda **_kwargs: [
        {
            "snapshot_source_entity_id": "paper_old",
            "snapshot_target_entity_id": "retired",
            "snapshot_answer_eligible": False,
            "snapshot_asserted_by_paper_id": "W_old",
        },
        {
            "snapshot_source_entity_id": "paper_live",
            "snapshot_target_entity_id": "live",
            "snapshot_answer_eligible": True,
            "snapshot_asserted_by_paper_id": "W_live",
        },
    ]
    repository.active_source_paper_ids = lambda *, paper_ids: {"W_live"} & paper_ids

    seeds = repository.find_seed_entities(
        project_id="project",
        graph_version_id="graph",
        question="Retired Model and Live Model",
        limit=10,
    )

    assert [seed["entity_id"] for seed in seeds] == ["live"]


def test_retracted_paper_cannot_create_graph_assertions(postgres_test_url: str):
    actor_id = "retracted_graph_builder"
    projects = WorkspaceRepository(postgres_test_url)
    projects.upsert_actor(actor_id, display_name="Retracted Graph Builder")
    project = projects.create_project(actor_id, "Retracted graph", "integration")
    report = projects.create_report_version(project["project_id"], {"papers": []}, actor_id, "retracted")
    content = ResearchContentRepository(postgres_test_url)
    corpus = content.import_exploratory_report(
        project_id=project["project_id"],
        actor_id=actor_id,
        report_version_id=report["report_version_id"],
        report={
            "papers": [
                {
                    "paper_id": "W_retracted",
                    "title": "Retracted source",
                    "url": "https://example.test",
                    "abstract": "Method R evaluates Dataset R.",
                    "review_status": "valid",
                }
            ]
        },
    )
    job = content.create_workflow_job(
        project_id=project["project_id"],
        requested_by=actor_id,
        job_type="graph_build",
        dedupe_key="retracted",
        input_json={},
        checkpoint_thread_id="graph:retracted",
    )
    with session_scope(postgres_test_url) as session:
        member = session.execute(
            select(ResearchCorpusPaper).where(ResearchCorpusPaper.corpus_version_id == corpus["corpus_version_id"])
        ).scalar_one()
        chunk = session.execute(
            select(ScientificPaperChunk).where(ScientificPaperChunk.content_id == member.content_id)
        ).scalar_one()
        session.execute(
            update(ScientificPaper)
            .where(ScientificPaper.paper_id == member.paper_id)
            .values(publication_status="retracted")
        )
    graphs = ScientificGraphRepository(postgres_test_url)
    graph = graphs.create_version(
        project_id=project["project_id"],
        corpus_version_id=corpus["corpus_version_id"],
        actor_id=actor_id,
        job_id=job["job_id"],
        extraction_schema_version="scientific_core",
    )
    method = graphs.resolve_entity(
        project_id=project["project_id"],
        entity_type="METHOD",
        canonical_name="Method R",
    )
    dataset = graphs.resolve_entity(
        project_id=project["project_id"],
        entity_type="DATASET",
        canonical_name="Dataset R",
    )

    with pytest.raises(ValueError, match="Retracted or blocked"):
        graphs.add_validated_edge(
            graph_version_id=graph["graph_version_id"],
            project_id=project["project_id"],
            source_entity_id=method["entity_id"],
            relation_type="EVALUATES_ON",
            target_entity_id=dataset["entity_id"],
            extraction_job_id=job["job_id"],
            confidence=0.9,
            corpus_version_id=corpus["corpus_version_id"],
            paper_id=member.paper_id,
            content_id=member.content_id,
            chunk_id=chunk.chunk_id,
            quote=chunk.chunk_text,
            quote_char_start=0,
            quote_char_end=len(chunk.chunk_text),
        )
