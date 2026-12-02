"""Durable, version-pinned reader artifact contracts."""

from __future__ import annotations

import logging

import pytest

from src.services.report_artifacts import ReportArtifactService
from src.services.repositories.research_corpus import ResearchContentRepository
from src.services.repositories.workspace import WorkspaceRepository


def _version(postgres_test_url: str) -> tuple[WorkspaceRepository, dict, dict]:
    repository = WorkspaceRepository(postgres_test_url)
    actor = repository.upsert_actor("act_artifact", display_name="Artifact Author")
    project = repository.create_project(actor["actor_id"], "Artifact project", "test")
    version = repository.create_report_version(
        project["project_id"],
        {
            "original_topic": "grounded topic",
            "papers": [{"paper_id": "p1", "title": "Paper", "url": "https://example.test/p1"}],
            "claims": [],
            "references": [],
            "potential_gaps": [{"gap_id": "gap_1", "aspect": "A"}],
        },
        actor["actor_id"],
        "test",
    )
    return repository, actor, {"project": project, "version": version}


def test_artifact_enqueue_is_idempotent_for_one_immutable_version(postgres_test_url, caplog):
    caplog.set_level(logging.INFO, logger="axiom.trace")
    _, actor, values = _version(postgres_test_url)
    service = ReportArtifactService(postgres_test_url)
    project_id = values["project"]["project_id"]
    version_id = values["version"]["report_version_id"]

    first = service.enqueue(
        project_id=project_id,
        report_version_id=version_id,
        requested_by=actor["actor_id"],
        artifact_type="quick_overview",
    )
    second = service.enqueue(
        project_id=project_id,
        report_version_id=version_id,
        requested_by=actor["actor_id"],
        artifact_type="quick_overview",
    )

    assert first["artifact_id"] == second["artifact_id"]
    assert first["workflow_job_id"] == second["workflow_job_id"]
    assert first["status"] == "queued"
    assert len(service.list_for_version(project_id=project_id, report_version_id=version_id)) == 1
    events = [record.message for record in caplog.records]
    assert any("operation=report_artifact event=request_queued" in event for event in events)
    assert any("operation=report_artifact event=request_reused" in event for event in events)


def test_gap_artifact_requires_known_target_and_does_not_accept_unknown_gap_type(postgres_test_url):
    _, actor, values = _version(postgres_test_url)
    service = ReportArtifactService(postgres_test_url)
    project_id = values["project"]["project_id"]
    version_id = values["version"]["report_version_id"]

    with pytest.raises(ValueError, match="requires a gap target"):
        service.enqueue(
            project_id=project_id,
            report_version_id=version_id,
            requested_by=actor["actor_id"],
            artifact_type="gap_positioning",
        )
    with pytest.raises(ValueError, match="not part of the pinned report"):
        service.enqueue(
            project_id=project_id,
            report_version_id=version_id,
            requested_by=actor["actor_id"],
            artifact_type="gap_positioning",
            target_id="missing_gap",
        )
    with pytest.raises(ValueError, match="Unsupported"):
        service.enqueue(
            project_id=project_id,
            report_version_id=version_id,
            requested_by=actor["actor_id"],
            artifact_type="not_real",  # type: ignore[arg-type]
        )


@pytest.mark.asyncio
async def test_artifact_worker_writes_derivative_payload_without_mutating_report(
    postgres_test_url, monkeypatch, caplog
):
    caplog.set_level(logging.INFO, logger="axiom.trace")
    repository, actor, values = _version(postgres_test_url)
    service = ReportArtifactService(postgres_test_url)
    project_id = values["project"]["project_id"]
    version_id = values["version"]["report_version_id"]
    original_report = values["version"]["report"]
    artifact = service.enqueue(
        project_id=project_id,
        report_version_id=version_id,
        requested_by=actor["actor_id"],
        artifact_type="quick_overview",
    )

    async def fake_quick_overview(state):
        assert state["original_topic"] == "grounded topic"
        return {"quick_overview": {"text": "Reader-only summary", "citations": ["p1"]}}

    from src.agents.nodes import axiom

    monkeypatch.setattr(axiom, "quick_overview_node", fake_quick_overview)
    await service.run_job(job_id=artifact["workflow_job_id"], project_id=project_id)

    completed = service.get(project_id=project_id, artifact_id=artifact["artifact_id"])
    assert completed is not None
    assert completed["status"] == "ready"
    assert completed["payload"]["quick_overview"]["text"] == "Reader-only summary"
    assert repository.get_report_version(project_id, version_id)["report"] == original_report
    workflow = ResearchContentRepository(postgres_test_url).workflow_job(
        project_id=project_id, job_id=artifact["workflow_job_id"]
    )
    assert workflow is not None
    assert workflow["status"] == "completed"
    events = [record.message for record in caplog.records]
    assert any("operation=report_artifact event=started status=running" in event for event in events)
    assert any("operation=report_artifact event=completed status=ok" in event for event in events)


@pytest.mark.asyncio
async def test_artifact_failure_traces_retry_without_logging_payload(postgres_test_url, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="axiom.trace")
    _, actor, values = _version(postgres_test_url)
    service = ReportArtifactService(postgres_test_url)
    project_id = values["project"]["project_id"]
    artifact = service.enqueue(
        project_id=project_id,
        report_version_id=values["version"]["report_version_id"],
        requested_by=actor["actor_id"],
        artifact_type="quick_overview",
    )

    async def failing_quick_overview(state):
        raise RuntimeError("private prompt content must not reach trace logs")

    from src.agents.nodes import axiom

    monkeypatch.setattr(axiom, "quick_overview_node", failing_quick_overview)
    with pytest.raises(RuntimeError, match="private prompt"):
        await service.run_job(job_id=artifact["workflow_job_id"], project_id=project_id)

    stored = service.get(project_id=project_id, artifact_id=artifact["artifact_id"])
    assert stored is not None
    assert stored["status"] == "queued"
    assert stored["error_code"] == "RuntimeError"
    events = [record.message for record in caplog.records]
    assert any("operation=report_artifact event=requeued status=retrying" in event for event in events)
    assert all("private prompt content" not in event for event in events)


@pytest.mark.asyncio
async def test_theme_artifact_keeps_only_exact_grounded_evidence(postgres_test_url, monkeypatch):
    from src.agents.nodes import axiom
    from src.agents.prompts.theme_artifact import (
        ThemeArtifactEvidence,
        ThemeArtifactItem,
        ThemeArtifactResult,
    )

    result = ThemeArtifactResult(
        themes=[
            ThemeArtifactItem(
                title="Grounded theme",
                summary="A cautious synthesis",
                supporting_paper_ids=["p1", "p2"],
                evidence=[
                    ThemeArtifactEvidence(paper_id="p1", quote="Exact evidence one."),
                    ThemeArtifactEvidence(paper_id="p2", quote="Exact evidence two."),
                ],
            ),
            ThemeArtifactItem(
                title="Hallucinated theme",
                summary="Must be omitted",
                supporting_paper_ids=["p1", "p2"],
                evidence=[
                    ThemeArtifactEvidence(paper_id="p1", quote="Invented evidence."),
                    ThemeArtifactEvidence(paper_id="p2", quote="Exact evidence two."),
                ],
            ),
        ]
    )

    class FakeInvoker:
        def __init__(self, *args, **kwargs):
            pass

        async def ainvoke(self, inputs):
            return result

    monkeypatch.setattr(axiom, "_StructuredLLMInvoker", FakeInvoker)
    themes = await ReportArtifactService(postgres_test_url)._generate_themes(
        {
            "original_topic": "grounded topic",
            "papers": [{"paper_id": "p1"}, {"paper_id": "p2"}],
            "claims": [
                {
                    "claim_id": "c1",
                    "claim_type": "contribution",
                    "text": "Claim one",
                    "validation_status": "valid",
                    "evidence": [{"paper_id": "p1", "quote": "Exact evidence one."}],
                },
                {
                    "claim_id": "c2",
                    "claim_type": "contribution",
                    "text": "Claim two",
                    "validation_status": "valid",
                    "evidence": [{"paper_id": "p2", "quote": "Exact evidence two."}],
                },
            ],
        }
    )

    assert [theme["title"] for theme in themes] == ["Grounded theme"]
    assert {item["quote"] for item in themes[0]["evidence"]} == {"Exact evidence one.", "Exact evidence two."}
