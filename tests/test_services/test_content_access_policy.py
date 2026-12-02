from __future__ import annotations

import pytest
from sqlalchemy import func, select

from src.db.research_models import ScientificPaperContent
from src.db.session import session_scope
from src.services.repositories.research_corpus import ResearchContentRepository
from src.services.repositories.workspace import WorkspaceRepository
from src.shared_knowledge.access_policy import ContentAccessPolicyService


def test_shared_promotion_reuses_artifact_without_copying_text(postgres_test_url: str):
    actor_id = "policy_reviewer"
    projects = WorkspaceRepository(postgres_test_url)
    projects.upsert_actor(actor_id, display_name="Policy Reviewer", actor_type="reviewer")
    project = projects.create_project(actor_id, "Policy project", "test")
    content_repo = ResearchContentRepository(postgres_test_url)
    saved = content_repo.persist_public_content(
        project_id=project["project_id"],
        actor_id=actor_id,
        paper={"paper_id": "W_policy", "title": "Reusable paper", "url": "https://openalex.org/W_policy"},
        text="Licensed reusable evidence.",
        source_url="https://example.test/paper.pdf",
        source_type="oa_pdf",
        license_metadata={"spdx_id": "CC-BY-4.0"},
    )
    policy = ContentAccessPolicyService(postgres_test_url)
    with session_scope(postgres_test_url) as session:
        before = session.execute(select(func.count()).select_from(ScientificPaperContent)).scalar_one()

    shared = policy.promote_to_shared(
        content_policy_id=saved["content_policy_id"],
        reviewer_id=actor_id,
        project_id=project["project_id"],
        policy_snapshot={"review_decision": "approved"},
    )

    with session_scope(postgres_test_url) as session:
        after = session.execute(select(func.count()).select_from(ScientificPaperContent)).scalar_one()
    assert before == after == 1
    assert shared["content_id"] == saved["content_id"]
    assert shared["knowledge_scope"] == "shared"
    assert policy.authorize(
        content_policy_id=shared["content_policy_id"],
        actor_id=actor_id,
        project_id=project["project_id"],
        grant_type="reuse",
    )


def test_unknown_license_cannot_be_promoted(postgres_test_url: str):
    actor_id = "license_reviewer"
    projects = WorkspaceRepository(postgres_test_url)
    projects.upsert_actor(actor_id, actor_type="reviewer")
    project = projects.create_project(actor_id, "Unknown license", "test")
    saved = ResearchContentRepository(postgres_test_url).persist_public_content(
        project_id=project["project_id"],
        actor_id=actor_id,
        paper={"paper_id": "W_unknown_license", "title": "Unknown", "url": "https://openalex.org/W_unknown_license"},
        text="Unknown licensed content.",
        source_url="https://example.test",
        source_type="oa_html",
    )
    with pytest.raises(ValueError, match="license"):
        ContentAccessPolicyService(postgres_test_url).promote_to_shared(
            content_policy_id=saved["content_policy_id"],
            reviewer_id=actor_id,
            project_id=project["project_id"],
            policy_snapshot={},
        )
