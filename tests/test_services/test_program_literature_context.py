"""Context survives dispatch/replay and screening feedback reaches the advisor."""

import pytest

from src.research_programs.adapters import LiteratureAdapter
from src.research_programs.datasets.gas_sensor_drift import mission
from src.research_programs.schemas import ProgramRequest
from tests.test_services.test_research_campaign import setup_campaign
from tests.test_services.test_research_literature_recovery import FailedLiterature
from tests.test_services.test_research_programs import setup_program


def test_context_is_durable_and_submission_replay_rejects_changed_domain(postgres_test_url):
    _, program, _, _, _, _ = setup_program(postgres_test_url)
    adapter = LiteratureAdapter(postgres_test_url)
    cycle = {
        "review_job_id": "job_context_fixture",
        "question": "Which mechanisms cause gas sensor drift?",
        "literature_context": {"domain_terms": ["gas sensor", "electronic nose"]},
    }
    adapter.submit(program, cycle)
    adapter.submit(program, cycle)
    assert adapter.jobs.get_status(cycle["review_job_id"])["literature_context"] == cycle["literature_context"]
    claimed = adapter.jobs.claim_queued_jobs(worker_id="context-worker")
    state = next(state for job_id, state in claimed if job_id == cycle["review_job_id"])
    assert state["literature_context"] == cycle["literature_context"]
    with pytest.raises(ValueError, match="context conflicts"):
        adapter.submit(program, cycle | {"literature_context": {"domain_terms": ["computer vision"]}})


async def test_mission_domain_and_failure_diagnostics_survive_program_ticks(postgres_test_url, monkeypatch):
    repo, program, spec, _, _, worker, _, _ = setup_campaign(
        postgres_test_url, monkeypatch, literature_domain_terms=["gas sensor"]
    )
    diagnostics = {"reason": "no_lexical_candidates", "received": 99, "lexical_candidates": 0}

    class Literature(FailedLiterature):
        def result(self, program, cycle):
            return super().result(program, cycle) | {"diagnostics": diagnostics}

    worker.service.literature = Literature(postgres_test_url, spec.report_version_id, "unproductive")
    for _ in range(3):
        await worker.run_once()
    saved = repo.get(program["project_id"], program["program_id"])
    cycle = saved["state"]["cycles"][0]
    assert cycle["literature_context"]["domain_terms"] == ["gas sensor"]
    assert cycle["literature_outcome"]["diagnostics"] == diagnostics
    packet = worker.service.packet(saved)
    assert packet["cycles"][0]["literature_outcome"]["diagnostics"]["received"] == 99
    assert saved["state"]["usage"]["experiments"] == 0


def test_gas_literature_domain_does_not_replace_experiment_protocol():
    request = mission()
    assert request.literature_domain_terms == ["gas sensor", "gas sensors", "electronic nose"]
    assert "batches 1-3 only" in request.scope
    assert "batches 8-10 for one final confirmation" in request.scope


def test_new_optional_field_preserves_old_mission_idempotency(postgres_test_url):
    repo, program, _, _, _, actor = setup_program(postgres_test_url)
    assert "literature_domain_terms" not in program["mission"]
    request = ProgramRequest(**program["mission"])
    replay = repo.create(program["project_id"], actor["actor_id"], request, "program-test")
    assert replay["program_id"] == program["program_id"]
    changed = request.model_copy(update={"literature_domain_terms": ["gas sensor"]})
    with pytest.raises(ValueError, match="another mission"):
        repo.create(program["project_id"], actor["actor_id"], changed, "program-test")


def test_policy_fields_survive_dispatch_and_replay_rejects_different_policy(postgres_test_url):
    """Policy (min_embedding_score, required_supporting) survives mission -> cycle -> review job."""
    adapter = LiteratureAdapter(postgres_test_url)
    _, program, _, _, _, _ = setup_program(postgres_test_url)
    cycle = {
        "review_job_id": "job_policy_durability",
        "question": "Which methods compensate gas sensor drift?",
        "literature_context": {
            "domain_terms": ["gas sensor"],
            "min_embedding_score": 0.28,
            "required_supporting": 1,
        },
    }
    adapter.submit(program, cycle)
    # Context survives in job status
    status = adapter.jobs.get_status(cycle["review_job_id"])
    assert status["literature_context"]["min_embedding_score"] == 0.28
    assert status["literature_context"]["required_supporting"] == 1
    # Worker claim preserves context
    claimed = adapter.jobs.claim_queued_jobs(worker_id="policy-worker")
    state = next(state for job_id, state in claimed if job_id == cycle["review_job_id"])
    assert state["literature_context"]["min_embedding_score"] == 0.28
    assert state["literature_context"]["required_supporting"] == 1
    # Replay with same context succeeds (idempotent)
    adapter.submit(program, cycle)
    # Replay with different policy is rejected
    changed_cycle = cycle | {"literature_context": {"domain_terms": ["gas sensor"], "min_embedding_score": 0.4}}
    with pytest.raises(ValueError, match="context conflicts"):
        adapter.submit(program, changed_cycle)


def test_policy_zero_values_are_preserved_in_mission_hash(postgres_test_url):
    """0.0 and 0 are valid policy values that produce a different hash from None."""
    repo, program, _, _, _, actor = setup_program(postgres_test_url)
    base = ProgramRequest(**program["mission"])
    # Create with zero values
    with_zeros = base.model_copy(
        update={
            "literature_min_embedding_score": 0.0,
            "literature_required_supporting": 0,
        }
    )
    # This must use a different key since the mission hash will differ
    zero_program = repo.create(program["project_id"], actor["actor_id"], with_zeros, "policy-zero-test")
    assert zero_program["mission"]["literature_min_embedding_score"] == 0.0
    assert zero_program["mission"]["literature_required_supporting"] == 0
    # Replay with same zeros and same key succeeds
    replay = repo.create(program["project_id"], actor["actor_id"], with_zeros, "policy-zero-test")
    assert replay["program_id"] == zero_program["program_id"]
    # Replay with None (different hash) and same key fails
    with pytest.raises(ValueError, match="another mission"):
        repo.create(program["project_id"], actor["actor_id"], base, "policy-zero-test")


def test_screening_mode_and_top_k_survive_dispatch_and_worker_claim_and_replay(postgres_test_url):
    """Top-K policy fields survive cycle submission -> job status -> worker claim, and enforce idempotency."""
    adapter = LiteratureAdapter(postgres_test_url)
    _, program, _, _, _, _ = setup_program(postgres_test_url)
    cycle = {
        "review_job_id": "job_top_k_durability",
        "question": "Which acoustic features improve phoneme classification?",
        "literature_context": {
            "domain_terms": ["acoustic", "phoneme"],
            "screening_mode": "top_k",
            "screening_top_k": 10,
        },
    }
    adapter.submit(program, cycle)
    # 1. Context survives in job status
    status = adapter.jobs.get_status(cycle["review_job_id"])
    assert status["literature_context"]["screening_mode"] == "top_k"
    assert status["literature_context"]["screening_top_k"] == 10
    # 2. Worker claim preserves context
    claimed = adapter.jobs.claim_queued_jobs(worker_id="topk-worker")
    state = next(state for job_id, state in claimed if job_id == cycle["review_job_id"])
    assert state["literature_context"]["screening_mode"] == "top_k"
    assert state["literature_context"]["screening_top_k"] == 10
    # 3. Idempotent replay with same context succeeds
    adapter.submit(program, cycle)
    # 4. Replay with conflicting top-K is rejected
    conflicting_k = cycle | {
        "literature_context": {"domain_terms": ["acoustic", "phoneme"], "screening_mode": "top_k", "screening_top_k": 5}
    }
    with pytest.raises(ValueError, match="context conflicts"):
        adapter.submit(program, conflicting_k)
    # 5. Replay with conflicting mode is rejected
    conflicting_mode = cycle | {
        "literature_context": {"domain_terms": ["acoustic", "phoneme"], "screening_mode": "threshold"}
    }
    with pytest.raises(ValueError, match="context conflicts"):
        adapter.submit(program, conflicting_mode)


def test_screening_policy_default_fields_preserve_legacy_mission_idempotency(postgres_test_url):
    """Missions saved without literature_screening_mode/top_k produce the exact same input_hash as modern requests with defaults."""
    from sqlalchemy import select

    from src.research_programs.models import ResearchProgram
    from src.research_programs.repository import canonical_json, session_scope, sha256

    repo, program, _, _, _, actor = setup_program(postgres_test_url)
    # Verify the created mission does not have default screening fields in its persisted payload
    assert "literature_screening_mode" not in program["mission"]
    assert "literature_screening_top_k" not in program["mission"]

    # Retrieve persisted input_hash directly from the database row
    with session_scope(repo.database_url) as session:
        row = session.execute(
            select(ResearchProgram).where(ResearchProgram.program_id == program["program_id"])
        ).scalar_one()
        persisted_hash = row.input_hash

    # Replay with an explicitly defaulted modern ProgramRequest
    modern_request = ProgramRequest(
        **program["mission"],
        literature_screening_mode="threshold",
        literature_screening_top_k=None,
    )
    replay = repo.create(program["project_id"], actor["actor_id"], modern_request, "program-test")
    assert replay["program_id"] == program["program_id"]

    # Calculate what the canonical hash would have been before screening fields existed
    legacy_payload = {
        k: v
        for k, v in modern_request.model_dump(mode="json").items()
        if k not in ("literature_screening_mode", "literature_screening_top_k")
    }
    if not legacy_payload.get("literature_domain_terms"):
        legacy_payload.pop("literature_domain_terms", None)
    if not legacy_payload.get("literature_method_terms"):
        legacy_payload.pop("literature_method_terms", None)
    for key_name in ("literature_min_embedding_score", "literature_required_supporting"):
        if legacy_payload.get(key_name) is None:
            legacy_payload.pop(key_name, None)
    if not legacy_payload.get("allow_exploratory"):
        legacy_payload.pop("allow_exploratory", None)
    if not legacy_payload.get("exploration_only"):
        legacy_payload.pop("exploration_only", None)
    if legacy_payload.get("min_supporting_for_exploratory") == 2:
        legacy_payload.pop("min_supporting_for_exploratory", None)
    if legacy_payload.get("baseline_dataset_id") is None:
        legacy_payload.pop("baseline_dataset_id", None)
    for key_name, default in (
        ("baseline_dataset_ids", []),
        ("rigor_min_datasets", 1),
        ("compare_families", []),
        ("max_tuning_trials_per_family", 3),
        ("enable_rotation_probe", False),
    ):
        if legacy_payload.get(key_name) == default:
            legacy_payload.pop(key_name, None)
    legacy_hash = sha256(canonical_json(legacy_payload))

    assert persisted_hash == legacy_hash

    # Replay with non-default top-K policy produces a distinct hash and is rejected for the same idempotency key
    top_k_request = modern_request.model_copy(
        update={
            "literature_screening_mode": "top_k",
            "literature_screening_top_k": 10,
        }
    )
    with pytest.raises(ValueError, match="another mission"):
        repo.create(program["project_id"], actor["actor_id"], top_k_request, "program-test")


async def test_mission_screening_policy_dispatches_to_cycle_literature_context(postgres_test_url, monkeypatch):
    """ResearchProgramService.tick propagates literature_screening_mode and literature_screening_top_k to cycle literature_context."""
    repo, program, spec, _, _, worker, _, _ = setup_campaign(
        postgres_test_url,
        monkeypatch,
        literature_screening_mode="top_k",
        literature_screening_top_k=10,
    )
    # Run through scope -> proposal -> literature_dispatch
    for _ in range(3):
        await worker.run_once()
    saved = repo.get(program["project_id"], program["program_id"])
    assert len(saved["state"]["cycles"]) >= 1
    cycle = saved["state"]["cycles"][0]
    assert cycle["literature_context"]["screening_mode"] == "top_k"
    assert cycle["literature_context"]["screening_top_k"] == 10
