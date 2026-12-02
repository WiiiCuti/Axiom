from __future__ import annotations

from sqlalchemy import func, select, update

from src.db.research_models import (
    ResearchCorpusPaper,
    ResearchCorpusVersion,
    ScientificContentAccessGrant,
    ScientificPaper,
    ScientificPaperChunk,
    ScientificPaperContent,
)
from src.db.session import session_scope
from src.db.shared_models import (
    ScientificEdgePromotion,
    SharedGraphEdgeSnapshot,
    SharedGraphVersionRevocationEvent,
    SharedScientificGraphVersion,
)
from src.scientific_graph.repository import ScientificGraphRepository
from src.services.repositories.research_corpus import ResearchContentRepository, new_id
from src.services.repositories.workspace import WorkspaceRepository
from src.shared_knowledge.access_policy import ContentAccessPolicyService
from src.shared_knowledge.promotion_service import KnowledgePromotionService
from src.shared_knowledge.shared_graph_repository import SharedGraphRepository


def test_shared_promotion_is_reviewed_cumulative_and_revocable(postgres_test_url: str):
    actor_id = "shared_reviewer"
    projects = WorkspaceRepository(postgres_test_url)
    projects.upsert_actor(actor_id, display_name="Shared Reviewer", actor_type="reviewer")
    project = projects.create_project(actor_id, "Shared graph", "integration")
    content = ResearchContentRepository(postgres_test_url)
    saved = content.persist_public_content(
        project_id=project["project_id"],
        actor_id=actor_id,
        paper={"paper_id": "W_shared", "title": "Reusable graph paper", "url": "https://openalex.org/W_shared"},
        text="Method Alpha is evaluated on Dataset Beta.",
        source_url="https://example.test/shared.pdf",
        source_type="oa_pdf",
        license_metadata={"spdx_id": "CC-BY-4.0"},
    )
    shared_policy = ContentAccessPolicyService(postgres_test_url).promote_to_shared(
        content_policy_id=saved["content_policy_id"],
        reviewer_id=actor_id,
        project_id=project["project_id"],
        policy_snapshot={"review_decision": "approved"},
    )
    graph_job = content.create_workflow_job(
        project_id=project["project_id"],
        requested_by=actor_id,
        job_type="graph_build",
        dedupe_key="shared-corpus",
        input_json={"test": True},
        checkpoint_thread_id="graph:shared-corpus",
    )
    corpus_id = new_id("corpus")
    with session_scope(postgres_test_url) as session:
        chunk = session.execute(
            select(ScientificPaperChunk).where(ScientificPaperChunk.content_id == saved["content_id"])
        ).scalar_one()
        session.add(
            ResearchCorpusVersion(
                corpus_version_id=corpus_id,
                project_id=project["project_id"],
                version_number=1,
                origin="curated",
                content_scope="full_text",
                status="building",
                included_count=1,
                flow_counts_json={},
                created_by_job_id=graph_job["job_id"],
                created_by=actor_id,
            )
        )
        session.flush()
        session.add(
            ResearchCorpusPaper(
                corpus_version_id=corpus_id,
                paper_id=saved["paper_id"],
                content_id=saved["content_id"],
                content_policy_id=saved["content_policy_id"],
                review_status="valid",
                content_scope="full_text",
                content_hash=saved["content_hash"],
            )
        )
        session.flush()
        session.execute(
            update(ResearchCorpusVersion)
            .where(ResearchCorpusVersion.corpus_version_id == corpus_id)
            .values(corpus_hash="test-corpus-hash", status="ready", queryable=True)
        )

    graphs = ScientificGraphRepository(postgres_test_url)
    graph = graphs.create_version(
        project_id=project["project_id"],
        corpus_version_id=corpus_id,
        actor_id=actor_id,
        job_id=graph_job["job_id"],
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
        extraction_job_id=graph_job["job_id"],
        confidence=0.99,
        corpus_version_id=corpus_id,
        paper_id=saved["paper_id"],
        content_id=saved["content_id"],
        chunk_id=chunk.chunk_id,
        quote=chunk.chunk_text,
        quote_char_start=0,
        quote_char_end=len(chunk.chunk_text),
    )
    graphs.approve_edge(project_id=project["project_id"], edge_assertion_id=edge["edge_assertion_id"])
    graphs.publish(project_id=project["project_id"], graph_version_id=graph["graph_version_id"])

    # Publishing a replacement makes the previous immutable snapshot stale for
    # new discovery/query work while retaining it for audit history.
    replacement = graphs.create_version(
        project_id=project["project_id"],
        corpus_version_id=corpus_id,
        actor_id=actor_id,
        job_id=graph_job["job_id"],
    )
    replacement_edge = graphs.add_validated_edge(
        graph_version_id=replacement["graph_version_id"],
        project_id=project["project_id"],
        source_entity_id=method["entity_id"],
        relation_type="EVALUATES_ON",
        target_entity_id=dataset["entity_id"],
        extraction_job_id=graph_job["job_id"],
        confidence=0.99,
        corpus_version_id=corpus_id,
        paper_id=saved["paper_id"],
        content_id=saved["content_id"],
        chunk_id=chunk.chunk_id,
        quote=chunk.chunk_text,
        quote_char_start=0,
        quote_char_end=len(chunk.chunk_text),
    )
    graphs.publish(project_id=project["project_id"], graph_version_id=replacement["graph_version_id"])
    old_graph = graphs.version(project_id=project["project_id"], graph_version_id=graph["graph_version_id"])
    assert replacement_edge["edge_assertion_id"] != edge["edge_assertion_id"]
    assert old_graph["status"] == "superseded"
    assert old_graph["queryable"] is False

    promotions = KnowledgePromotionService(postgres_test_url)
    proposal_job = promotions.enqueue_edge_proposal(
        project_id=project["project_id"], edge_assertion_id=edge["edge_assertion_id"], requested_by=actor_id
    )
    claimed = promotions.workflows.claim_queued_workflows(
        worker_id="promotion-worker", job_types={"knowledge_promotion"}
    )
    assert [item["job_id"] for item in claimed] == [proposal_job["job_id"]]
    proposal = promotions.resume_job(project_id=project["project_id"], job_id=proposal_job["job_id"])
    assert proposal["status"] == "reviewer_review"
    published = promotions.review_proposal(
        project_id=project["project_id"], promotion_id=proposal["promotion_id"], reviewer_id=actor_id, approve=True
    )
    assert published["promotion_count"] == 1
    shared_contexts = SharedGraphRepository(postgres_test_url).contexts_for_promotions(
        shared_graph_version_id=published["shared_graph_version_id"],
        promotion_ids=[proposal["promotion_id"]],
    )
    assert shared_contexts[0]["source_quality"]["publication_status"] == "unknown"
    with session_scope(postgres_test_url) as session:
        session.execute(
            update(ScientificPaper)
            .where(ScientificPaper.paper_id == saved["paper_id"])
            .values(publication_status="retracted")
        )
    assert (
        SharedGraphRepository(postgres_test_url).contexts_for_promotions(
            shared_graph_version_id=published["shared_graph_version_id"],
            promotion_ids=[proposal["promotion_id"]],
        )
        == []
    )

    revoke_job = promotions.enqueue_revocation(
        project_id=project["project_id"],
        promotion_id=proposal["promotion_id"],
        reviewer_id=actor_id,
        reason="Source owner withdrew reusable graph permission",
    )
    claimed = promotions.workflows.claim_queued_workflows(
        worker_id="promotion-worker", job_types={"knowledge_promotion"}
    )
    assert [item["job_id"] for item in claimed] == [revoke_job["job_id"]]
    revoked = promotions.resume_job(project_id=project["project_id"], job_id=revoke_job["job_id"])
    assert revoked["promotion_count"] == 0
    with session_scope(postgres_test_url) as session:
        versions = list(
            session.execute(
                select(SharedScientificGraphVersion).order_by(SharedScientificGraphVersion.version_number)
            ).scalars()
        )
        assert len(versions) == 2
        assert versions[0].status == "superseded"
        assert versions[0].contains_revoked_promotion is True
        assert versions[0].queryable is False
        assert versions[1].status == "published"
        assert versions[1].queryable is True
        assert session.execute(select(func.count()).select_from(SharedGraphEdgeSnapshot)).scalar_one() == 1
        assert session.execute(select(func.count()).select_from(SharedGraphVersionRevocationEvent)).scalar_one() == 1
        assert session.get(ScientificEdgePromotion, proposal["promotion_id"]).status == "revoked"
        assert session.execute(select(func.count()).select_from(ScientificPaperContent)).scalar_one() == 1
        assert shared_policy["content_id"] == saved["content_id"]

        # A project reuse grant is independently revocable. Its dependent
        # corpus/graph can no longer be used for retrieval after revocation.
        grant = ScientificContentAccessGrant(
            content_access_grant_id=new_id("grant"),
            content_policy_id=saved["content_policy_id"],
            grantee_project_id=project["project_id"],
            grant_type="reuse",
            granted_by=actor_id,
            policy_snapshot_json={"test": True},
        )
        session.add(grant)
        session.flush()
        grant_id = grant.content_access_grant_id
    revoked_grant = ContentAccessPolicyService(postgres_test_url).revoke_grant(
        content_access_grant_id=grant_id,
        revoked_by=actor_id,
        reason="Destination reuse withdrawn",
    )
    assert revoked_grant == {"corpus_versions_invalidated": 1, "graph_versions_invalidated": 1}
    revoked_policy = ContentAccessPolicyService(postgres_test_url).revoke_policy(
        content_policy_id=saved["content_policy_id"],
        revoked_by=actor_id,
        reason="Source policy withdrawn",
    )
    assert revoked_policy["corpus_versions_invalidated"] == 0
    assert not ContentAccessPolicyService(postgres_test_url).authorize(
        content_policy_id=saved["content_policy_id"],
        actor_id=actor_id,
        project_id=project["project_id"],
        grant_type="read",
    )
