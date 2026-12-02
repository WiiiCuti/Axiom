from __future__ import annotations

import pytest
from sqlalchemy import select, update

from src.db.graph_models import ScientificGraphVersion
from src.db.research_models import ResearchCorpusPaper, ResearchCorpusVersion, ScientificPaper, ScientificPaperChunk
from src.db.session import session_scope
from src.discovery.service import DiscoveryService
from src.scientific_graph.repository import ScientificGraphRepository
from src.services.repositories.research_corpus import ResearchContentRepository
from src.services.repositories.workspace import WorkspaceRepository


class NoMatchSearch:
    async def search(self, topic: str, max_results: int):
        del topic, max_results
        return [], []


class DirectMatchSearch:
    async def search(self, topic: str, max_results: int):
        del topic, max_results
        return (
            [
                {
                    "paper_id": "W_existing",
                    "title": "Model Alpha on Dataset Beta for Task Gamma",
                    "abstract": "Model Alpha uses Dataset Beta for Task Gamma.",
                }
            ],
            [],
        )


def test_experiment_facts_do_not_create_cartesian_product_between_groups():
    entities = [
        {
            "entity_id": "paper_1",
            "snapshot_entity_type": "PAPER",
            "snapshot_canonical_name": "P1",
            "snapshot_normalized_name": "p1",
            "snapshot_properties_json": {},
        },
        {
            "entity_id": "paper_2",
            "snapshot_entity_type": "PAPER",
            "snapshot_canonical_name": "P2",
            "snapshot_normalized_name": "p2",
            "snapshot_properties_json": {},
        },
        {
            "entity_id": "m1",
            "snapshot_entity_type": "MODEL",
            "snapshot_canonical_name": "M1",
            "snapshot_normalized_name": "m1",
            "snapshot_properties_json": {},
        },
        {
            "entity_id": "m2",
            "snapshot_entity_type": "MODEL",
            "snapshot_canonical_name": "M2",
            "snapshot_normalized_name": "m2",
            "snapshot_properties_json": {},
        },
        {
            "entity_id": "d1",
            "snapshot_entity_type": "DATASET",
            "snapshot_canonical_name": "D1",
            "snapshot_normalized_name": "d1",
            "snapshot_properties_json": {},
        },
        {
            "entity_id": "d2",
            "snapshot_entity_type": "DATASET",
            "snapshot_canonical_name": "D2",
            "snapshot_normalized_name": "d2",
            "snapshot_properties_json": {},
        },
        {
            "entity_id": "t",
            "snapshot_entity_type": "TASK",
            "snapshot_canonical_name": "T",
            "snapshot_normalized_name": "t",
            "snapshot_properties_json": {},
        },
    ]

    def edge(edge_id: str, source: str, target: str, paper_id: str):
        return {
            "edge_assertion_id": edge_id,
            "snapshot_source_entity_id": source,
            "snapshot_target_entity_id": target,
            "snapshot_discovery_eligible": True,
            "snapshot_assertion_scope": "author_study",
            "snapshot_asserted_by_paper_id": paper_id,
        }

    groups = [
        {
            "experiment_group_id": "e1",
            "paper_id": "P1",
            "task_entity_id": "t",
            "assertions": [
                {"edge_assertion_id": "e1m"},
                {"edge_assertion_id": "e1d"},
            ],
        },
        {
            "experiment_group_id": "e2",
            "paper_id": "P2",
            "task_entity_id": "t",
            "assertions": [
                {"edge_assertion_id": "e2m"},
                {"edge_assertion_id": "e2d"},
            ],
        },
    ]
    facts, _ = DiscoveryService._experiment_facts(
        entities,
        [
            edge("e1m", "paper_1", "m1", "P1"),
            edge("e1d", "paper_1", "d1", "P1"),
            edge("e2m", "paper_2", "m2", "P2"),
            edge("e2d", "paper_2", "d2", "P2"),
        ],
        groups,
        "project",
    )

    combinations = {
        (model["normalized"], dataset["normalized"], task["normalized"])
        for fact in facts
        for model in fact["models"]
        for dataset in fact["datasets"]
        for task in fact["tasks"]
    }
    assert combinations == {("m1", "d1", "t"), ("m2", "d2", "t")}


def _published_discovery_graph(
    database_url: str,
    *,
    complete_properties: bool = True,
    dataset_publication_status: str = "unknown",
    dataset_evidence_quality: str = "normal",
):
    actor_id = "discovery_reviewer"
    projects = WorkspaceRepository(database_url)
    projects.upsert_actor(actor_id, display_name="Discovery Reviewer")
    project = projects.create_project(actor_id, "Discovery project", "integration")
    report = projects.create_report_version(project["project_id"], {"papers": []}, actor_id, "discovery")
    content = ResearchContentRepository(database_url)
    corpus = content.import_exploratory_report(
        project_id=project["project_id"],
        actor_id=actor_id,
        report_version_id=report["report_version_id"],
        report={
            "papers": [
                {
                    "paper_id": "W_discovery_1",
                    "title": "Model and task",
                    "authors": ["A"],
                    "year": 2025,
                    "url": "https://openalex.org/W_discovery_1",
                    "abstract": "Paper one studies Model Alpha for Task Gamma.",
                    "review_status": "valid",
                },
                {
                    "paper_id": "W_discovery_2",
                    "title": "Dataset and task",
                    "authors": ["B"],
                    "year": 2024,
                    "url": "https://openalex.org/W_discovery_2",
                    "abstract": "Paper two evaluates Dataset Beta for Task Gamma.",
                    "review_status": "valid",
                    "publication_status": dataset_publication_status,
                    "evidence_quality": dataset_evidence_quality,
                },
            ]
        },
    )
    job = content.create_workflow_job(
        project_id=project["project_id"],
        requested_by=actor_id,
        job_type="graph_build",
        dedupe_key=corpus["corpus_version_id"],
        input_json={"corpus_version_id": corpus["corpus_version_id"]},
        checkpoint_thread_id=f"graph:discovery:{corpus['corpus_version_id']}",
    )
    with session_scope(database_url) as session:
        members = list(
            session.execute(
                select(ResearchCorpusPaper)
                .where(ResearchCorpusPaper.corpus_version_id == corpus["corpus_version_id"])
                .order_by(ResearchCorpusPaper.paper_id)
            ).scalars()
        )
        chunks = {
            member.paper_id: session.execute(
                select(ScientificPaperChunk).where(ScientificPaperChunk.content_id == member.content_id)
            ).scalar_one()
            for member in members
        }
    members_by_paper = {member.paper_id: member for member in members}
    graphs = ScientificGraphRepository(database_url)
    graph = graphs.create_version(
        project_id=project["project_id"],
        corpus_version_id=corpus["corpus_version_id"],
        actor_id=actor_id,
        job_id=job["job_id"],
        extraction_schema_version="scientific_core",
    )
    paper_1 = graphs.resolve_paper_entity(paper_id="W_discovery_1")
    paper_2 = graphs.resolve_paper_entity(paper_id="W_discovery_2")
    model = graphs.resolve_entity(
        project_id=project["project_id"],
        entity_type="MODEL",
        canonical_name="Model Alpha",
        properties={
            "code_available": True,
            "weights_available": True,
            "license": "Apache-2.0",
        },
    )
    task = graphs.resolve_entity(project_id=project["project_id"], entity_type="TASK", canonical_name="Task Gamma")
    properties = (
        {
            "domain": "medical",
            "input_format": "text",
            "output_format": "label",
            "language": "en",
            "license": "CC-BY-4.0",
            "dataset_size": 1000,
            "metrics": ["accuracy"],
            "known_limitations": [],
            "compatible": True,
        }
        if complete_properties
        else {}
    )
    dataset = graphs.resolve_entity(
        project_id=project["project_id"],
        entity_type="DATASET",
        canonical_name="Dataset Beta",
        properties=properties,
    )

    def add(source, relation, target, paper_id, role):
        member = members_by_paper[paper_id]
        chunk = chunks[paper_id]
        return graphs.add_validated_edge(
            graph_version_id=graph["graph_version_id"],
            project_id=project["project_id"],
            source_entity_id=source["entity_id"],
            relation_type=relation,
            target_entity_id=target["entity_id"],
            extraction_job_id=job["job_id"],
            confidence=1.0,
            corpus_version_id=corpus["corpus_version_id"],
            paper_id=paper_id,
            content_id=member.content_id,
            chunk_id=chunk.chunk_id,
            quote=chunk.chunk_text,
            quote_char_start=0,
            quote_char_end=len(chunk.chunk_text),
            assertion_scope="author_study",
            relation_role=role,
            discovery_eligible=True,
        )

    model_edge = add(paper_1, "USES", model, "W_discovery_1", "proposed_method")
    model_task_edge = add(paper_1, "ADDRESSES", task, "W_discovery_1", "task_definition")
    dataset_edge = add(paper_2, "EVALUATES_ON", dataset, "W_discovery_2", "benchmark")
    dataset_task_edge = add(paper_2, "ADDRESSES", task, "W_discovery_2", "task_definition")
    for paper_id, edges in {
        "W_discovery_1": [model_edge, model_task_edge],
        "W_discovery_2": [dataset_edge, dataset_task_edge],
    }.items():
        group = graphs.create_experiment_group(
            project_id=project["project_id"],
            paper_id=paper_id,
            corpus_version_id=corpus["corpus_version_id"],
            label="main",
            section_name="Experiments",
            task_entity_id=task["entity_id"],
            setup={},
            source_confidence=1.0,
            extraction_job_id=job["job_id"],
        )
        for edge in edges:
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
    published = graphs.publish(project_id=project["project_id"], graph_version_id=graph["graph_version_id"])
    return actor_id, project, published


@pytest.mark.asyncio
async def test_discovery_candidate_requires_gates_before_research_outputs(postgres_test_url: str):
    actor_id, project, graph = _published_discovery_graph(postgres_test_url)
    service = DiscoveryService(postgres_test_url, search_provider=NoMatchSearch())
    run = service.enqueue(
        project_id=project["project_id"],
        graph_version_id=graph["graph_version_id"],
        shared_graph_version_id=None,
        discovery_scope="project_only",
        actor_id=actor_id,
    )
    result = service.run(project_id=project["project_id"], run_id=run["discovery_run_id"])
    assert result["candidate_count"] == 1
    candidate = result["candidates"][0]
    assert candidate["status"] == "generated"
    assert candidate["components_json"]["observation"] == "not_observed_in_pinned_graphs"

    with pytest.raises(ValueError, match="Illegal candidate transition"):
        service.repository.transition(
            project_id=project["project_id"],
            candidate_id=candidate["candidate_id"],
            expected_from_status="generated",
            to_status="validated_candidate",
            reason="illegal skip",
        )
    validated = await service.validate_candidate(
        project_id=project["project_id"], candidate_id=candidate["candidate_id"]
    )
    assert validated["status"] == "validated_candidate"
    reviewed = service.review_candidate(
        project_id=project["project_id"],
        candidate_id=candidate["candidate_id"],
        approve=True,
        reason="Reviewer accepts the scoped candidate",
    )
    assert reviewed["status"] == "reviewer_approved"
    question = service.research_question(project_id=project["project_id"], candidate_id=candidate["candidate_id"])
    assert "global novelty is not claimed" in question["scope"]
    assert (
        service.experiment(project_id=project["project_id"], candidate_id=candidate["candidate_id"])["experiment"][
            "requires_human_protocol_review"
        ]
        is True
    )


@pytest.mark.asyncio
async def test_discovery_direct_match_and_unknown_compatibility_are_not_gaps(postgres_test_url: str):
    actor_id, project, graph = _published_discovery_graph(postgres_test_url, complete_properties=False)
    uncertain_service = DiscoveryService(postgres_test_url, search_provider=NoMatchSearch())
    run = uncertain_service.enqueue(
        project_id=project["project_id"],
        graph_version_id=graph["graph_version_id"],
        shared_graph_version_id=None,
        discovery_scope="project_only",
        actor_id=actor_id,
    )
    candidate = uncertain_service.run(project_id=project["project_id"], run_id=run["discovery_run_id"])["candidates"][0]
    uncertain = await uncertain_service.validate_candidate(
        project_id=project["project_id"], candidate_id=candidate["candidate_id"]
    )
    assert uncertain["status"] == "uncertain"
    assert "global novelty" in uncertain["uncertainty"]

    # A new version/run is unnecessary to verify direct-match handling: retrying
    # an uncertain candidate is explicitly permitted and starts novelty again.
    uncertain_service.search_provider = DirectMatchSearch()
    existing = await uncertain_service.validate_candidate(
        project_id=project["project_id"], candidate_id=candidate["candidate_id"]
    )
    assert existing["status"] == "existing_work_found"

    with session_scope(postgres_test_url) as session:
        session.execute(
            update(ScientificGraphVersion)
            .where(ScientificGraphVersion.graph_version_id == graph["graph_version_id"])
            .values(status="superseded", queryable=False)
        )
    stale = await uncertain_service.validate_candidate(
        project_id=project["project_id"], candidate_id=candidate["candidate_id"]
    )
    assert stale["status"] == "stale"


@pytest.mark.asyncio
async def test_preprint_evidence_requires_reviewer_after_all_validation_gates(postgres_test_url: str):
    actor_id, project, graph = _published_discovery_graph(
        postgres_test_url,
        dataset_publication_status="preprint",
    )
    service = DiscoveryService(postgres_test_url, search_provider=NoMatchSearch())
    run = service.enqueue(
        project_id=project["project_id"],
        graph_version_id=graph["graph_version_id"],
        shared_graph_version_id=None,
        discovery_scope="project_only",
        actor_id=actor_id,
    )
    candidate = service.run(project_id=project["project_id"], run_id=run["discovery_run_id"])["candidates"][0]

    validated = await service.validate_candidate(
        project_id=project["project_id"],
        candidate_id=candidate["candidate_id"],
    )

    assert validated["status"] == "uncertain"
    assert "preprint" in validated["components_json"]["source_quality"]["publication_statuses"]
    with pytest.raises(ValueError, match="validated candidate"):
        service.research_question(project_id=project["project_id"], candidate_id=candidate["candidate_id"])
    approved = service.review_candidate(
        project_id=project["project_id"],
        candidate_id=candidate["candidate_id"],
        approve=True,
        reason="Reviewer accepts the preprint-qualified candidate",
    )
    assert approved["status"] == "reviewer_approved"


@pytest.mark.asyncio
async def test_discovery_rechecks_live_source_quality_and_pinned_corpus(postgres_test_url: str):
    actor_id, project, graph = _published_discovery_graph(postgres_test_url)
    service = DiscoveryService(postgres_test_url, search_provider=NoMatchSearch())
    graph_row = service.graphs.version(
        project_id=project["project_id"],
        graph_version_id=graph["graph_version_id"],
    )
    assert graph_row is not None
    first_run = service.enqueue(
        project_id=project["project_id"],
        graph_version_id=graph["graph_version_id"],
        shared_graph_version_id=None,
        discovery_scope="project_only",
        actor_id=actor_id,
    )
    candidate = service.run(
        project_id=project["project_id"],
        run_id=first_run["discovery_run_id"],
    )["candidates"][0]
    with session_scope(postgres_test_url) as session:
        session.execute(
            update(ScientificPaper)
            .where(ScientificPaper.paper_id == "W_discovery_2")
            .values(publication_status="retracted")
        )

    stale = await service.validate_candidate(
        project_id=project["project_id"],
        candidate_id=candidate["candidate_id"],
    )
    assert stale["status"] == "stale"

    project_edges = service.graphs.edge_snapshots(
        project_id=project["project_id"],
        graph_version_id=graph["graph_version_id"],
    )
    assert {edge["snapshot_asserted_by_paper_id"] for edge in service._current_source_edges(project_edges)} == {
        "W_discovery_1"
    }
    repeated = service.enqueue(
        project_id=project["project_id"],
        graph_version_id=graph["graph_version_id"],
        shared_graph_version_id=None,
        discovery_scope="project_only",
        actor_id=actor_id,
    )
    assert repeated["discovery_run_id"] == first_run["discovery_run_id"]

    with session_scope(postgres_test_url) as session:
        session.execute(
            update(ResearchCorpusVersion)
            .where(ResearchCorpusVersion.corpus_version_id == graph_row["corpus_version_id"])
            .values(status="superseded", queryable=False)
        )
    with pytest.raises(ValueError, match="pinned queryable corpus"):
        service.enqueue(
            project_id=project["project_id"],
            graph_version_id=graph["graph_version_id"],
            shared_graph_version_id=None,
            discovery_scope="project_only",
            actor_id=actor_id,
        )


def test_discovery_can_retry_a_failed_run_with_the_same_graph_pin(postgres_test_url: str):
    actor_id, project, graph = _published_discovery_graph(postgres_test_url)
    service = DiscoveryService(postgres_test_url, search_provider=NoMatchSearch())
    first = service.enqueue(
        project_id=project["project_id"],
        graph_version_id=graph["graph_version_id"],
        shared_graph_version_id=None,
        discovery_scope="project_only",
        actor_id=actor_id,
    )
    service.repository.set_run_status(
        project_id=project["project_id"],
        run_id=first["discovery_run_id"],
        status="failed",
    )
    service.workflows.set_workflow_status(job_id=first["job_id"], status="failed", error_code="provider_error")

    retry = service.enqueue(
        project_id=project["project_id"],
        graph_version_id=graph["graph_version_id"],
        shared_graph_version_id=None,
        discovery_scope="project_only",
        actor_id=actor_id,
    )

    assert retry["status"] == "queued"
    assert retry["discovery_run_id"] != first["discovery_run_id"]
    assert retry["job_id"] != first["job_id"]


def test_publishing_a_replacement_graph_immediately_stales_its_candidates(postgres_test_url: str):
    actor_id, project, graph = _published_discovery_graph(postgres_test_url)
    service = DiscoveryService(postgres_test_url, search_provider=NoMatchSearch())
    run = service.enqueue(
        project_id=project["project_id"],
        graph_version_id=graph["graph_version_id"],
        shared_graph_version_id=None,
        discovery_scope="project_only",
        actor_id=actor_id,
    )
    candidate = service.run(project_id=project["project_id"], run_id=run["discovery_run_id"])["candidates"][0]

    graphs = ScientificGraphRepository(postgres_test_url)
    current = graphs.version(project_id=project["project_id"], graph_version_id=graph["graph_version_id"])
    assert current is not None
    replacement = graphs.create_version(
        project_id=project["project_id"],
        corpus_version_id=current["corpus_version_id"],
        actor_id=actor_id,
        job_id=current["created_by_job_id"],
    )
    snapshot = graphs.edge_snapshots(project_id=project["project_id"], graph_version_id=graph["graph_version_id"])[0]
    evidence = graphs.edge_evidence(project_id=project["project_id"], edge_assertion_id=snapshot["edge_assertion_id"])[
        0
    ]
    graphs.add_validated_edge(
        graph_version_id=replacement["graph_version_id"],
        project_id=project["project_id"],
        source_entity_id=snapshot["snapshot_source_entity_id"],
        relation_type=snapshot["snapshot_relation_type"],
        target_entity_id=snapshot["snapshot_target_entity_id"],
        extraction_job_id=current["created_by_job_id"],
        confidence=1.0,
        corpus_version_id=evidence["corpus_version_id"],
        paper_id=evidence["paper_id"],
        content_id=evidence["content_id"],
        chunk_id=evidence["chunk_id"],
        quote=evidence["quote"],
        quote_char_start=evidence["quote_char_start"],
        quote_char_end=evidence["quote_char_end"],
    )
    graphs.publish(project_id=project["project_id"], graph_version_id=replacement["graph_version_id"])

    updated = service.repository.candidate(project_id=project["project_id"], candidate_id=candidate["candidate_id"])
    assert updated is not None
    assert updated["status"] == "stale"
    assert updated["status_history"][-1]["transition_reason"] == "Pinned graph version was superseded"
