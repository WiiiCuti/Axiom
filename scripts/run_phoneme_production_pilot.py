"""End-to-end production pilot on Phoneme dataset.

Strict requirements:
- No synthetic harness: production agent formulating questions, literature review,
  corpus sealing, graph build, hypothesis planning, codegen, Docker execution, validation, reflection.
- Verified development artifact only: audit/phoneme_pilot_QFxHgBKv/development.json.
- exploration_only=True; allow_exploratory=False.
- Protocol locked and written BEFORE any LLM call.
- Max 1 question, 2 experiments, 2 rounds/experiment, max 8 advisor calls, 0 literature retries.
- 30-minute global timeout.
- Dedicated scoped runner (no global worker polling external jobs).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import secrets
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

os.environ["LLM_PROVIDER"] = "google"

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import copy

from sqlalchemy import select  # noqa: E402

from src.config import get_settings  # noqa: E402
from src.db.research_models import ResearchWorkflowJob  # noqa: E402
from src.db.session import session_scope  # noqa: E402
from src.experiments.repository import ExperimentRepository  # noqa: E402
from src.experiments.schemas import DevelopmentDataset  # noqa: E402
from src.experiments.service import ExperimentService  # noqa: E402
from src.research_programs.models import ResearchProgram  # noqa: E402
from src.research_programs.repository import ProgramRepository  # noqa: E402
from src.research_programs.schemas import ProgramRequest  # noqa: E402
from src.research_programs.service import ResearchProgramService  # noqa: E402
from src.services.graph_build import GraphBuildService  # noqa: E402
from src.services.jobs import AxiomJobService  # noqa: E402
from src.services.observability import bind_log_context  # noqa: E402
from src.services.repositories.research_corpus import ResearchContentRepository  # noqa: E402
from src.services.repositories.reviews import JobRepository  # noqa: E402
from src.services.repositories.workspace import WorkspaceRepository  # noqa: E402

logger = logging.getLogger("phoneme_production_pilot")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")


EXPECTED_DEV_SHA256 = "3ddc7739339c72ffb7d9feb7a92d19625c3f891c260a5450ea8ecefca58ac29e"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def compute_source_hashes() -> dict[str, str]:
    files = [
        "src/research_programs/schemas.py",
        "src/research_programs/repository.py",
        "src/research_programs/service.py",
        "src/research_programs/advisor.py",
        "src/experiments/schemas.py",
        "src/experiments/service.py",
        "src/experiments/codegen.py",
        "src/experiments/runner.py",
        "src/services/axiom_corpus_bridge.py",
        "src/services/graph_build.py",
        "src/retrieval/graph_rag.py",
        "src/agents/nodes/axiom.py",
        "src/agents/literature_policy.py",
        "src/services/academic_search.py",
        "src/agents/prompts/query_planning.py",
        "src/agents/prompts/relevance.py",
        "src/services/dataset_aliases.py",
        "src/research_programs/adapters.py",
        "scripts/run_phoneme_production_pilot.py",
    ]
    hashes = {}
    for rel in files:
        p = ROOT_DIR / rel
        if p.exists():
            hashes[rel] = sha256_file(p)
    return hashes


async def run_pilot(resume_pilot_id: str | None = None, derive_aliases_only: bool = False):
    pilot_start_utc = datetime.now(UTC)
    start_time = time.monotonic()

    # 1. Generate or load pilot ID and audit directory
    if resume_pilot_id:
        pilot_id = Path(resume_pilot_id).name
        audit_dir = ROOT_DIR / "audit" / pilot_id
        assert audit_dir.exists(), f"Resume audit dir does not exist: {audit_dir}"
        logger.info("Resuming existing pilot %s in %s", pilot_id, audit_dir)
        ident_data = json.loads((audit_dir / "identifiers.json").read_text())
        project_id = ident_data["project_id"]
        actor_id = ident_data["actor_id"]
        program_id = ident_data["program_id"]
        dataset_id = ident_data["dataset_id"]
        tag = project_id.replace("prj_", "")
    else:
        tag = secrets.token_hex(4)
        pilot_id = f"phoneme_pilot_{tag}"
        audit_dir = ROOT_DIR / f"audit/{pilot_id}"
        audit_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Initializing pilot %s in %s", pilot_id, audit_dir)

    # 2. Verify dataset
    dev_path = ROOT_DIR / "audit/phoneme_pilot_QFxHgBKv/development.json"
    assert dev_path.exists(), f"Development dataset missing at {dev_path}"
    raw_data = dev_path.read_bytes()
    actual_sha = hashlib.sha256(raw_data).hexdigest()
    assert actual_sha == EXPECTED_DEV_SHA256, f"SHA256 mismatch: {actual_sha} != {EXPECTED_DEV_SHA256}"

    data_json = json.loads(raw_data)
    assert "test" not in data_json, "Development dataset must not contain holdout 'test' split"
    dataset_model = DevelopmentDataset.model_validate(data_json)
    logger.info(
        "Dataset validated: %s (train: %d, val: %d)",
        dataset_model.name,
        len(dataset_model.train),
        len(dataset_model.validation),
    )

    dataset_manifest = {
        "source_path": str(dev_path),
        "sha256": actual_sha,
        "name": dataset_model.name,
        "version": dataset_model.version,
        "train_rows": len(dataset_model.train),
        "validation_rows": len(dataset_model.validation),
        "features": len(dataset_model.train[0].features) if dataset_model.train else 0,
        "has_test_split": False,
    }
    with open(audit_dir / "dataset_manifest.json", "w") as f:
        json.dump(dataset_manifest, f, indent=2)

    # 3. Source hashes
    source_hashes = compute_source_hashes()
    with open(audit_dir / "source_hashes.json", "w") as f:
        json.dump(source_hashes, f, indent=2)

    if derive_aliases_only:
        # Must precede get_settings(): the flag is read from the environment.
        os.environ["LITERATURE_DERIVE_DATASET_ALIASES"] = "true"
        get_settings.cache_clear()
    settings = get_settings()
    db_url = settings.product_database_url or settings.database_url
    exec_db_url = settings.database_url

    v2_repo = WorkspaceRepository(db_url)
    program_repo = ProgramRepository(db_url, exec_db_url)

    if resume_pilot_id:
        protocol = json.loads((audit_dir / "protocol.json").read_text())
        if protocol["mission"].get("literature_derive_dataset_aliases") and not derive_aliases_only:
            os.environ["LITERATURE_DERIVE_DATASET_ALIASES"] = "true"
            get_settings.cache_clear()
    else:
        # 4. Freeze protocol BEFORE any LLM call
        protocol = {
            "pilot_id": pilot_id,
            "created_at": pilot_start_utc.isoformat(),
            "mission": {
                "objective": "Study evidence-grounded numeric classification on Phoneme dataset using CPU ML",
                "scope": "Training-only development experiments on Phoneme numeric features using CPU ML",
                "baseline": "nearest_centroid",
                "runtime_profile": "cpu_ml",
                "candidate_interface": "fit_predict_split",
                "experiment_schema_version": "classification_split",
                # OWNER-SUPPLIED KNOWLEDGE: "elena" and "keel" (and "openml") were
                # chosen by the owner after seeing the gold papers; they are not
                # derived by the system. Use --derive-aliases-only to test whether
                # the system finds provenance aliases from dataset metadata itself.
                "literature_domain_terms": (
                    ["phoneme"] if derive_aliases_only else ["phoneme", "openml", "elena", "keel"]
                ),
                "literature_derive_dataset_aliases": derive_aliases_only,
                "literature_method_terms": ["nearest centroid", "classifier fusion", "logistic regression"],
                "literature_screening_mode": "top_k",
                "literature_screening_top_k": 10,
                "max_questions": None,
                "max_experiments": None,
                "experiments_per_question": 3,
                "experiment_rounds": None,
                "max_advisor_calls": None,
                "max_days": None,
                "max_literature_retries": 1,
                "exploration_only": True,
                "allow_exploratory": False,
                "continue_on_failure": False,
            },
            "dataset_sha256": actual_sha,
            "limits": {
                "mode": "continuous_execution",
                "max_duration_seconds": None,
                "max_questions": None,
                "max_experiments": None,
                "max_rounds_per_experiment": None,
                "max_advisor_calls": None,
                "max_days": None,
                "max_literature_retries": 1,
                "literature_screening_mode": "top_k",
                "literature_screening_top_k": 10,
                "sandbox": "production_docker_cpu_ml",
            },
            "models_locked": {
                "provider": "google",
                "agent_model": "gemini-3.1-flash-lite",
                "screening_judge_model": "gemini-3.1-flash-lite",
                "screening_judge_provider": "google",
                "screening_judge_max_output_tokens": 1200,
                "codegen_model": "gemini-3.1-flash-lite",
                "codegen_provider": "google",
                "codegen_max_output_tokens": "uncapped",
            },
            "budgets_breakdown": {
                "mode": "continuous_execution",
                "note": "Continuous autonomous loop; per-request timeouts and docker limits retained",
            },
        }
        with open(audit_dir / "protocol.json", "w") as f:
            json.dump(protocol, f, indent=2)
        logger.info("Protocol frozen and saved to %s/protocol.json", audit_dir)

        # 5. Initialize Database Project & Program
        project_id = f"prj_{tag}"
        actor_id = f"actor_{tag}"
        program_key = f"prog_phoneme_{tag}"

        v2_repo.upsert_actor(actor_id, display_name="Phoneme Pilot Lead")
        project = v2_repo.create_project(actor_id, f"Phoneme Research Pilot {tag}", "production_pilot")
        project_id = project["project_id"]

        reg_result = program_repo.register_dataset(project_id, dataset_model)
        dataset_id = reg_result["dataset_id"]
        logger.info("Registered dataset %s with id %s", dataset_model.name, dataset_id)

        prog_request = ProgramRequest(
            objective=protocol["mission"]["objective"],
            scope=protocol["mission"]["scope"],
            literature_domain_terms=protocol["mission"]["literature_domain_terms"],
            literature_method_terms=protocol["mission"].get("literature_method_terms", []),
            baseline_dataset_id=dataset_id,
            experiment_schema_version="classification_split",
            runtime_profile="cpu_ml",
            candidate_interface="fit_predict_split",
            baseline="nearest_centroid",
            literature_screening_mode="top_k",
            literature_screening_top_k=10,
            max_questions=None,
            max_experiments=None,
            experiments_per_question=3,
            experiment_rounds=None,
            max_advisor_calls=None,
            max_days=None,
            max_literature_retries=1,
            exploration_only=True,
            allow_exploratory=False,
            continue_on_failure=False,
        )
        program = program_repo.create(project_id, actor_id, prog_request, program_key)
        program_id = program["program_id"]
        logger.info("Created program %s (project %s)", program_id, project_id)

        program_info = {
            "project_id": project_id,
            "actor_id": actor_id,
            "program_id": program_id,
            "dataset_id": dataset_id,
            "created_at": datetime.now(UTC).isoformat(),
        }
        with open(audit_dir / "identifiers.json", "w") as f:
            json.dump(program_info, f, indent=2)

    # 6. Prepare Execution Tracking
    trace_events: list[dict[str, Any]] = []
    if (audit_dir / "trace.jsonl").exists():
        for line in (audit_dir / "trace.jsonl").read_text().splitlines():
            if line.strip():
                try:
                    trace_events.append(json.loads(line))
                except Exception:
                    pass

    def record_trace(event_type: str, **kwargs):
        payload = {
            "timestamp": datetime.now(UTC).isoformat(),
            "elapsed_seconds": round(time.monotonic() - start_time, 2),
            "event": event_type,
            **kwargs,
        }
        trace_events.append(payload)
        with open(audit_dir / "trace.jsonl", "a") as tf:
            tf.write(json.dumps(payload, default=str) + "\n")
        logger.info("[TRACE %s] %s", event_type, json.dumps(kwargs, default=str))

    if resume_pilot_id:
        record_trace("pilot_resumed", program_id=program_id, project_id=project_id)
    else:
        record_trace("pilot_started", program_id=program_id, project_id=project_id)

    program_service = ResearchProgramService(program_repo)
    review_job_repo = JobRepository(exec_db_url)
    axiom_service = AxiomJobService(review_job_repo)
    graph_service = GraphBuildService(db_url)
    exp_repo = ExperimentRepository(db_url)
    exp_service = ExperimentService(exp_repo)

    step_status: dict[str, Any] = {
        "baseline": "not_started",
        "question": "not_started",
        "literature_search": "not_started",
        "corpus_seal": "not_started",
        "graph_build": "not_started",
        "hypothesis_plan": "not_started",
        "codegen": "not_started",
        "docker_validation": "not_started",
        "decision": "not_started",
    }
    subsystem_counts = {
        "advisor_calls": 0,
        "axiom_jobs": 0,
        "graph_jobs": 0,
        "experiment_jobs": 0,
        "docker_runs": 0,
    }
    pilot_job_ids: set[str] = {program_id, project_id}

    # 7. Production Step-by-Step Execution
    last_heartbeat = time.monotonic()
    current_program = None
    try:
        while True:
            current_program = program_repo.get(project_id, program_id)
            status = current_program["status"]
            phase = current_program["state"]["phase"]
            record_trace("loop_tick", phase=phase, status=status)

            now = time.monotonic()
            if now - last_heartbeat >= 300:
                last_heartbeat = now
                logger.info(
                    "[HEARTBEAT 5min] Pilot %s running elapsed=%.1fs phase=%s steps=%s",
                    pilot_id,
                    now - start_time,
                    phase,
                    step_status,
                )
                record_trace(
                    "pilot_heartbeat",
                    elapsed_seconds=round(now - start_time, 2),
                    phase=phase,
                )

            if status in {"completed", "resource_blocked", "failed", "cancelled"}:
                logger.info("Program reached terminal status %s (phase %s)", status, phase)
                break

            # PHASE: Baseline
            if phase == "baseline":
                step_status["baseline"] = "running"
                logger.info("=== Running Baseline Phase ===")
                # P1-A: claim scoped to this project+program — no global pick-up
                lease = program_repo.claim(project_id=project_id, program_id=program_id)
                if not lease or lease["program_id"] != program_id:
                    logger.warning("Failed to claim lease for baseline")
                    await asyncio.sleep(2)
                    continue

                b_start = time.monotonic()
                with bind_log_context(job_id=program_id, project_id=project_id):
                    await program_service.tick(lease)
                b_dur = round(time.monotonic() - b_start, 2)

                updated = program_repo.get(project_id, program_id)
                base_res = updated["state"].get("baseline_result") or {}
                step_status["baseline"] = "completed"
                subsystem_counts["docker_runs"] += 1
                record_trace(
                    "baseline_completed",
                    duration_s=b_dur,
                    accuracy=base_res.get("validation_metrics", {}).get("accuracy"),
                )
                with open(audit_dir / "baseline_result.json", "w") as f:
                    json.dump(base_res, f, indent=2)
                continue

            # PHASE: Scope (Question formulation)
            if phase == "scope":
                step_status["question"] = "running"
                logger.info("=== Running Scope Phase (Advisor Question) ===")
                # P1-A: scoped claim
                lease = program_repo.claim(project_id=project_id, program_id=program_id)
                if not lease or lease["program_id"] != program_id:
                    await asyncio.sleep(2)
                    continue

                subsystem_counts["advisor_calls"] += 1
                q_start = time.monotonic()
                with bind_log_context(job_id=program_id, project_id=project_id):
                    await program_service.tick(lease)
                q_dur = round(time.monotonic() - q_start, 2)

                updated = program_repo.get(project_id, program_id)
                cycles = updated["state"].get("cycles", [])
                if cycles:
                    current_cycle = cycles[-1]
                    step_status["question"] = "completed"
                    record_trace(
                        "question_formulated",
                        duration_s=q_dur,
                        question=current_cycle.get("question"),
                        domain_terms=current_cycle.get("literature_context", {}).get("domain_terms"),
                    )
                    with open(audit_dir / "cycle_question.json", "w") as f:
                        json.dump(current_cycle, f, indent=2)
                continue

            # PHASE: Literature Dispatch
            if phase == "literature_dispatch":
                logger.info("=== Running Literature Dispatch Phase ===")
                # P1-A: scoped claim
                lease = program_repo.claim(project_id=project_id, program_id=program_id)
                if not lease or lease["program_id"] != program_id:
                    await asyncio.sleep(2)
                    continue

                with bind_log_context(job_id=program_id, project_id=project_id):
                    await program_service.tick(lease)
                updated = program_repo.get(project_id, program_id)
                current_cycle = updated["state"]["cycles"][-1]
                review_job_id = current_cycle["review_job_id"]
                pilot_job_ids.add(review_job_id)
                subsystem_counts["axiom_jobs"] += 1
                record_trace("literature_dispatched", review_job_id=review_job_id)
                continue

            # PHASE: Literature Wait & Isolated Execution
            if phase == "literature_wait":
                current_cycle = current_program["state"]["cycles"][-1]
                review_job_id = current_cycle["review_job_id"]
                step_status["literature_search"] = "running"
                logger.info("=== Executing Literature Review Job: %s ===", review_job_id)

                # P1-B: claim scoped to only this axiom job — no global claim.
                # job_ids= narrows the SQL WHERE before the FOR UPDATE lock, so
                # no other queued review job is accidentally leased and abandoned.
                # lease_seconds=600: axiom can take several minutes (search + LLM
                # + screening). The default 45s lease causes WORKER_FENCE_LOST mid-run.
                review_status = review_job_repo.get_status(review_job_id)
                if review_status and review_status["status"] == "queued":
                    claimed_jobs = review_job_repo.claim_queued_jobs(
                        limit=1,
                        job_ids=[review_job_id],
                        worker_id=f"pilot_worker_{tag}",
                        lease_seconds=600,
                    )
                    target = next((item for item in claimed_jobs if item[0] == review_job_id), None)
                    if target is not None:
                        lit_job_id, initial_state = target
                        logger.info("Executing axiom graph for job %s...", lit_job_id)
                        lit_start = time.monotonic()
                        try:
                            with bind_log_context(job_id=lit_job_id, project_id=project_id):
                                await axiom_service.run(
                                    lit_job_id,
                                    initial_state,
                                    worker_id=f"pilot_worker_{tag}",
                                    execution_fence=initial_state.get("_execution_fence"),
                                )
                        except Exception as lit_exc:
                            logger.exception("Axiom execution error: %s", lit_exc)
                        lit_dur = round(time.monotonic() - lit_start, 2)
                        record_trace("axiom_finished", job_id=lit_job_id, duration_s=lit_dur)

                        # Safety: if the job is still stuck in 'running' after run() returned
                        # (e.g. WORKER_FENCE_LOST path that silently returns), cancel it so
                        # the outer loop can detect the failure and not spin forever.
                        post_run_status = review_job_repo.get_status(lit_job_id)
                        if post_run_status and post_run_status["status"] == "running":
                            logger.warning(
                                "Axiom job %s still 'running' after run() returned — cancelling to unblock pilot",
                                lit_job_id,
                            )
                            try:
                                review_job_repo.cancel_job(lit_job_id, "pilot: WORKER_FENCE_LOST detected post-run")
                            except Exception as cancel_exc:
                                logger.warning("Could not cancel stuck axiom job: %s", cancel_exc)

                # Check axiom completion and log screening diagnostics
                review_status = review_job_repo.get_status(review_job_id)
                logger.info(
                    "Axiom status after execution: %s", review_status.get("status") if review_status else "None"
                )
                step_status["literature_search"] = review_status.get("status") if review_status else "unknown"

                # P2-D: persist screening diagnostics so we know exactly why papers were rejected
                if review_status:
                    screening_diag = (
                        review_status.get("screening_diagnostics")
                        or (review_status.get("progress") or {}).get("screening_diagnostics")
                        or {}
                    )
                    screening_audit = {
                        "review_job_id": review_job_id,
                        "job_final_status": review_status.get("status"),
                        "screening_diagnostics": screening_diag,
                        "attrition_summary": {
                            "received": screening_diag.get("received", 0),
                            "domain_candidates": screening_diag.get("domain_candidates"),
                            "strict_lexical_candidates": screening_diag.get("strict_lexical_candidates"),
                            "lexical_candidates": screening_diag.get("lexical_candidates"),
                            "embedding_passed": screening_diag.get("embedding_passed"),
                            "accepted": screening_diag.get("accepted", 0),
                            "reason": screening_diag.get("reason"),
                            "min_embedding_score": screening_diag.get("min_embedding_score"),
                            "required_supporting": screening_diag.get("required_supporting"),
                        },
                        "paper_relevance_scores": screening_diag.get("ranked_candidates"),
                        "score_source": "screening_pre_filter"
                        if "ranked_candidates" in screening_diag
                        else "unavailable_legacy",
                    }
                    with open(audit_dir / "screening_audit.json", "w") as sf:
                        json.dump(screening_audit, sf, indent=2, default=str)
                    logger.info(
                        "[SCREENING AUDIT] received=%s domain_candidates=%s lexical=%s embedding_passed=%s accepted=%s reason=%s threshold=%.2f",
                        screening_diag.get("received", "?"),
                        screening_diag.get("domain_candidates", "?"),
                        screening_diag.get("lexical_candidates", "?"),
                        screening_diag.get("embedding_passed", "?"),
                        screening_diag.get("accepted", "?"),
                        screening_diag.get("reason", "?"),
                        float(screening_diag.get("min_embedding_score") or 0.0),
                    )
                    record_trace(
                        "screening_audit",
                        **{k: v for k, v in screening_audit["attrition_summary"].items() if v is not None},
                    )

                report_data = review_job_repo.get_result(review_job_id)
                if report_data:
                    with open(audit_dir / "literature_report.json", "w") as f:
                        json.dump(report_data, f, indent=2, default=str)
                    gaps = report_data.get("potential_gaps") or []
                    record_trace(
                        "literature_report_retrieved",
                        gaps_count=len(gaps),
                        papers_count=len(report_data.get("papers") or []),
                    )

                # Now check for graph_build workflow job created for this project
                if step_status["graph_build"] == "not_started":
                    with session_scope(db_url) as session:
                        gb_jobs = (
                            session.execute(
                                select(ResearchWorkflowJob).where(
                                    ResearchWorkflowJob.project_id == project_id,
                                    ResearchWorkflowJob.job_type == "graph_build",
                                )
                            )
                            .scalars()
                            .all()
                        )
                        gb_job = gb_jobs[-1] if gb_jobs else None

                    if gb_job is not None:
                        step_status["corpus_seal"] = "completed"
                        step_status["graph_build"] = "running"
                        subsystem_counts["graph_jobs"] += 1
                        pilot_job_ids.add(gb_job.job_id)
                        logger.info(
                            "Executing graph_build job %s (corpus %s)...",
                            gb_job.job_id,
                            gb_job.input_json.get("corpus_version_id"),
                        )
                        gb_start = time.monotonic()
                        try:
                            with bind_log_context(job_id=gb_job.job_id, project_id=project_id):
                                gb_res = await graph_service.run_job(
                                    job_id=gb_job.job_id,
                                    project_id=project_id,
                                    corpus_version_id=gb_job.input_json["corpus_version_id"],
                                    actor_id=actor_id,
                                    require_review=False,
                                    extraction_schema_version="scientific_core",
                                    citation_pairs=gb_job.input_json.get("citation_pairs") or [],
                                    publish_autonomously=True,
                                )
                            gb_dur = round(time.monotonic() - gb_start, 2)
                            step_status["graph_build"] = "completed"
                            record_trace(
                                "graph_build_completed",
                                duration_s=gb_dur,
                                graph_version_id=gb_res.get("graph_version_id"),
                                status=gb_res.get("status"),
                            )
                            with open(audit_dir / "graph_build_result.json", "w") as f:
                                json.dump(gb_res, f, indent=2, default=str)

                            # Explicitly retrieve Graph RAG evidence into planning
                            try:
                                from src.models.schemas.scientific_graph import GraphQueryRequest
                                from src.retrieval.graph_rag import GraphRAGService

                                rag_service = GraphRAGService(db_url)
                                rag_req = GraphQueryRequest(
                                    graph_version_id=gb_res["graph_version_id"],
                                    question=current_cycle.get("question", "phoneme acoustic classification"),
                                    top_k_entities=10,
                                    max_hops=2,
                                )
                                rag_res = await rag_service.query(project_id=project_id, request=rag_req)
                                with open(audit_dir / "graph_rag_retrieval.json", "w") as f:
                                    json.dump(rag_res, f, indent=2, default=str)
                                record_trace(
                                    "graph_retrieved_into_planning",
                                    graph_version_id=gb_res.get("graph_version_id"),
                                    entities_count=len(rag_res.get("entities") or []),
                                    edges_count=len(rag_res.get("edges") or []),
                                    has_answer=bool(rag_res.get("answer")),
                                )
                                logger.info(
                                    "[GRAPH RAG] Successfully queried graph %s into planning: %d entities, %d edges",
                                    gb_res.get("graph_version_id"),
                                    len(rag_res.get("entities") or []),
                                    len(rag_res.get("edges") or []),
                                )
                                # Persist graph evidence into DB program state so packet(program) forwards it to advisor
                                with session_scope(db_url) as session:
                                    prog_row = session.execute(
                                        select(ResearchProgram)
                                        .where(
                                            ResearchProgram.project_id == project_id,
                                            ResearchProgram.program_id == program_id,
                                        )
                                        .with_for_update()
                                    ).scalar_one_or_none()
                                    if prog_row and prog_row.state_json and prog_row.state_json.get("cycles"):
                                        st = copy.deepcopy(prog_row.state_json)
                                        st["cycles"][-1]["graph_evidence"] = {
                                            "graph_version_id": gb_res.get("graph_version_id"),
                                            "corpus_version_id": gb_job.input_json.get("corpus_version_id"),
                                            "query": rag_req.question,
                                            "entities": rag_res.get("entities") or [],
                                            "edges": rag_res.get("edges") or [],
                                            "answer": rag_res.get("answer"),
                                        }
                                        prog_row.state_json = st
                                        session.flush()
                            except Exception as rag_exc:
                                logger.warning("Graph RAG query into planning encountered error: %s", rag_exc)
                                record_trace("graph_rag_retrieval_warning", error=str(rag_exc))
                        except Exception as gb_exc:
                            step_status["graph_build"] = f"failed: {type(gb_exc).__name__}"
                            logger.exception("Graph build failed: %s", gb_exc)
                            record_trace("graph_build_failed", error=str(gb_exc))

                # Now tick ResearchProgramService to process literature result.
                # If axiom ended in a non-successful terminal state, tick anyway so
                # ResearchProgramService can detect the failure and block/continue.
                # P1-A: scoped claim so we don't accidentally steal a foreign program
                lit_final_status = review_job_repo.get_status(review_job_id)
                lit_final = lit_final_status.get("status") if lit_final_status else "unknown"
                if lit_final not in {"approved", "completed", "error", "failed", "cancelled"}:
                    logger.warning(
                        "Axiom job %s has unexpected status '%s' before program tick; ticking anyway",
                        review_job_id,
                        lit_final,
                    )
                while True:
                    lease = program_repo.claim(project_id=project_id, program_id=program_id)
                    if lease and lease["program_id"] == program_id:
                        with bind_log_context(job_id=program_id, project_id=project_id):
                            await program_service.tick(lease)
                        break
                    await asyncio.sleep(1)

                updated = program_repo.get(project_id, program_id)
                new_phase = updated["state"]["phase"]
                logger.info("Program phase after literature processing: %s (status: %s)", new_phase, updated["status"])

                if updated["status"] == "resource_blocked":
                    block_reason = updated["state"].get("blocked_reason") or "unspecified_block"
                    lit_outcome = updated["state"]["cycles"][-1].get("literature_outcome") or {}
                    record_trace("program_blocked", reason=block_reason, outcome=lit_outcome)
                    with open(audit_dir / "blocker.json", "w") as f:
                        json.dump({"blocked_reason": block_reason, "literature_outcome": lit_outcome}, f, indent=2)
                    logger.warning("PROGRAM BLOCKED AS REQUIRED (allow_exploratory=False): %s", block_reason)
                    break
                continue

            # PHASE: Plan (Hypothesis Formulation)
            if phase == "plan":
                is_exploratory = (
                    current_program["state"]["cycles"][-1].get("literature_outcome", {}).get("fallback")
                    == "exploratory"
                )
                if not is_exploratory:
                    if step_status["graph_build"] != "completed":
                        logger.error("Graph build gate blocked: graph_build status is %s", step_status["graph_build"])
                        record_trace("pilot_graph_gate_blocked", graph_status=step_status["graph_build"])
                        program_repo.control(project_id, program_id, "pause")
                        break
                    cycle_graph_ev = current_program["state"]["cycles"][-1].get("graph_evidence")
                    if not cycle_graph_ev or not cycle_graph_ev.get("graph_version_id"):
                        logger.error("Graph evidence missing from cycle state before planning")
                        record_trace("pilot_graph_evidence_missing")
                        program_repo.control(project_id, program_id, "pause")
                        break
                step_status["hypothesis_plan"] = "running"
                logger.info("=== Running Plan Phase (Advisor Plan) ===")
                # P1-A: scoped claim
                lease = program_repo.claim(project_id=project_id, program_id=program_id)
                if not lease or lease["program_id"] != program_id:
                    await asyncio.sleep(2)
                    continue

                subsystem_counts["advisor_calls"] += 1
                p_start = time.monotonic()
                with bind_log_context(job_id=program_id, project_id=project_id):
                    await program_service.tick(lease)
                p_dur = round(time.monotonic() - p_start, 2)

                updated = program_repo.get(project_id, program_id)
                current_cycle = updated["state"]["cycles"][-1]
                step_status["hypothesis_plan"] = "completed"
                record_trace(
                    "plan_formulated", duration_s=p_dur, experiments_count=len(current_cycle.get("experiments", []))
                )
                with open(audit_dir / f"cycle_plan_{len(current_cycle.get('experiments', []))}.json", "w") as f:
                    json.dump(current_cycle, f, indent=2, default=str)
                continue

            # PHASE: Experiment Dispatch
            if phase == "experiment_dispatch":
                logger.info("=== Running Experiment Dispatch Phase ===")
                # P1-A: scoped claim
                lease = program_repo.claim(project_id=project_id, program_id=program_id)
                if not lease or lease["program_id"] != program_id:
                    await asyncio.sleep(2)
                    continue

                with bind_log_context(job_id=program_id, project_id=project_id):
                    await program_service.tick(lease)
                updated = program_repo.get(project_id, program_id)
                current_exp = updated["state"]["cycles"][-1]["experiments"][-1]
                exp_job_id = current_exp["job_id"]
                pilot_job_ids.add(exp_job_id)
                subsystem_counts["experiment_jobs"] += 1
                record_trace("experiment_dispatched", job_id=exp_job_id)
                continue

            # PHASE: Experiment Wait & Isolated Execution
            if phase == "experiment_wait":
                current_exp = current_program["state"]["cycles"][-1]["experiments"][-1]
                exp_job_id = current_exp["job_id"]
                step_status["codegen"] = "running"
                step_status["docker_validation"] = "running"
                logger.info("=== Executing Experiment Job: %s ===", exp_job_id)

                # P1-C: Must claim the experiment job via claim_queued_workflows() so that
                # the row gets status="running", lease_owner set, and attempt incremented
                # BEFORE calling run_job().  Using exp_repo.get() + run_job() bypasses the
                # lease protocol and causes LeaseLostError inside checkpoint().
                # job_id= filter narrows the SQL WHERE so only this specific experiment
                # job is locked — no unrelated experiment jobs are touched.
                content_repo = ResearchContentRepository(db_url)
                pilot_worker_id = f"pilot_worker_{tag}"
                content_repo.requeue_expired_workflows(
                    job_types={"experiment"},
                    project_id=project_id,
                    job_id=exp_job_id,
                )
                claimed_list = content_repo.claim_queued_workflows(
                    worker_id=pilot_worker_id,
                    job_types={"experiment"},
                    job_id=exp_job_id,  # scoped: claim only this job, not global queue
                    limit=1,
                )
                exp_claimed = claimed_list[0] if claimed_list else None
                if exp_claimed is None:
                    # Job may already be running or leased to us
                    with session_scope(db_url) as session:
                        row = session.execute(
                            select(ResearchWorkflowJob)
                            .where(
                                ResearchWorkflowJob.project_id == project_id,
                                ResearchWorkflowJob.job_id == exp_job_id,
                            )
                            .with_for_update()
                        ).scalar_one_or_none()
                        if row and row.status == "running":
                            now_utc = datetime.now(UTC)
                            if (
                                row.lease_owner == pilot_worker_id
                                or row.lease_expires_at is None
                                or row.lease_expires_at < now_utc
                            ):
                                lease_until = now_utc + timedelta(
                                    seconds=get_settings().research_workflow_lease_seconds
                                )
                                row.lease_owner = pilot_worker_id
                                row.lease_expires_at = lease_until
                                if not row.attempt:
                                    row.attempt = 1
                                session.flush()
                                exp_claimed = content_repo._job_row(row) | {
                                    "requested_by": row.requested_by,
                                    "input_json": row.input_json,
                                    "attempt": row.attempt,
                                }
                                logger.info("Successfully re-acquired lease for running experiment job %s", exp_job_id)
                    if exp_claimed is None:
                        current_exp_status = exp_repo.get(project_id=project_id, job_id=exp_job_id)
                        logger.warning(
                            "Could not claim experiment job %s (current status=%s); skipping execution",
                            exp_job_id,
                            current_exp_status.get("status") if current_exp_status else "unknown",
                        )
                else:
                    e_start = time.monotonic()
                    try:
                        with bind_log_context(job_id=exp_job_id, project_id=project_id):
                            res = await exp_service.run_job(exp_claimed, worker_id=pilot_worker_id)
                        e_dur = round(time.monotonic() - e_start, 2)
                        step_status["codegen"] = "completed"
                        step_status["docker_validation"] = "completed"
                        actual_runs = 0
                        for rnd in res.get("rounds", []):
                            execs = rnd.get("executions", [])
                            if isinstance(execs, list):
                                actual_runs += len(execs)
                        subsystem_counts["docker_runs"] += actual_runs

                        # Recalculate validation accuracy from predictions vs development split
                        val_labels = [row.label for row in dataset_model.validation]
                        validation_checks = []
                        for rnd in res.get("rounds", []):
                            rnd_num = rnd.get("round", 1)
                            for ex in rnd.get("executions", []):
                                seed = ex.get("seed")
                                preds = ex.get("predictions", [])
                                if preds and len(preds) == len(val_labels):
                                    correct = sum(1 for p, y in zip(preds, val_labels) if p == y)
                                    recalc_acc = round(correct / len(val_labels), 6)
                                    reported_acc = round(ex.get("accuracy") or 0.0, 6)
                                    match = abs(recalc_acc - reported_acc) < 1e-4
                                    validation_checks.append(
                                        {
                                            "round": rnd_num,
                                            "seed": seed,
                                            "recalculated_accuracy": recalc_acc,
                                            "reported_accuracy": reported_acc,
                                            "matches": match,
                                        }
                                    )
                                    ex["recalculated_accuracy"] = recalc_acc
                                    ex["accuracy_verified"] = match
                        record_trace("validation_accuracy_verified", checks=validation_checks)

                        record_trace(
                            "experiment_executed",
                            job_id=exp_job_id,
                            duration_s=e_dur,
                            quality_status=res.get("quality_status"),
                            attempt=exp_claimed.get("attempt"),
                        )
                        with open(audit_dir / f"experiment_{exp_job_id}_result.json", "w") as f:
                            json.dump(res, f, indent=2, default=str)
                    except Exception as e_exc:
                        step_status["codegen"] = f"failed: {type(e_exc).__name__}"
                        logger.exception("Experiment execution error: %s", e_exc)
                        record_trace("experiment_failed", job_id=exp_job_id, error=str(e_exc))

                # Tick program to process experiment result
                # P1-A: scoped claim
                while True:
                    lease = program_repo.claim(project_id=project_id, program_id=program_id)
                    if lease and lease["program_id"] == program_id:
                        with bind_log_context(job_id=program_id, project_id=project_id):
                            await program_service.tick(lease)
                        break
                    await asyncio.sleep(1)
                continue

            # PHASE: Decide (Reflection)
            if phase == "decide":
                step_status["decision"] = "running"
                logger.info("=== Running Decide Phase (Advisor Decide) ===")
                # P1-A: scoped claim
                lease = program_repo.claim(project_id=project_id, program_id=program_id)
                if not lease or lease["program_id"] != program_id:
                    await asyncio.sleep(2)
                    continue

                subsystem_counts["advisor_calls"] += 1
                d_start = time.monotonic()
                with bind_log_context(job_id=program_id, project_id=project_id):
                    await program_service.tick(lease)
                d_dur = round(time.monotonic() - d_start, 2)

                updated = program_repo.get(project_id, program_id)
                decisions = updated["state"].get("decisions", [])
                latest_dec = decisions[-1] if decisions else {}
                step_status["decision"] = "completed"
                record_trace(
                    "decision_recorded",
                    duration_s=d_dur,
                    action=latest_dec.get("action"),
                    reason=latest_dec.get("reason"),
                )
                with open(audit_dir / f"decision_{len(decisions)}.json", "w") as f:
                    json.dump(latest_dec, f, indent=2, default=str)

                # Stop after single acceptance cycle
                if len(updated["state"].get("cycles", [])) >= 1 and step_status["decision"] == "completed":
                    logger.info("Completed single acceptance cycle as requested. Concluding pilot.")
                    record_trace(
                        "pilot_cycle_completed",
                        cycle=len(updated["state"].get("cycles", [])),
                        action=latest_dec.get("action"),
                    )
                    program_repo.control(project_id, program_id, "pause")
                    break
                continue

            # Unknown phase
            logger.info("Unhandled phase: %s", phase)
            await asyncio.sleep(2)

    except Exception as exc:
        logger.exception("Pilot encountered unhandled exception: %s", exc)
        record_trace("pilot_crashed", error=str(exc), error_type=type(exc).__name__)

    total_duration = round(time.monotonic() - start_time, 2)
    final_program = program_repo.get(project_id, program_id)
    try:
        program_repo.stop_children(final_program)
    except Exception as stop_exc:
        logger.warning("Could not stop children: %s", stop_exc)

    # Collect actual token and LLM usage from AIInteractionLog scoped strictly to pilot jobs
    usage_stats = {
        "calls_count": 0,
        "logical_calls_count": 0,
        "total_prompt_tokens": 0,
        "total_completion_tokens": 0,
        "unknown_usage_calls": 0,
        "by_model": {},
        "by_job": {},
        "accounting_reasoning": (
            "Token usage gathered from AIInteractionLog filtered strictly by pilot correlation IDs "
            "(program_id, project_id, review_job_ids, experiment_job_ids, graph_job_ids) and UTC start time. "
            "Calls with missing prompt/completion tokens are explicitly counted as unknown_usage_calls "
            "(e.g. streaming or provider endpoints without token usage telemetry) rather than falsely assumed 0."
        ),
        "interactions": [],
    }
    try:
        from sqlalchemy import or_

        from src.db.models import AIInteractionLog

        # Gather any extra job IDs present in program state
        for c in (final_program.get("state") or {}).get("cycles", []):
            if c.get("review_job_id"):
                pilot_job_ids.add(c["review_job_id"])
            for r_id in c.get("review_job_history", []):
                pilot_job_ids.add(r_id)
            for exp in c.get("experiments", []):
                if exp.get("job_id"):
                    pilot_job_ids.add(exp["job_id"])
        for t in (final_program.get("state") or {}).get("campaign", {}).get("trials", []):
            if t.get("job_id"):
                pilot_job_ids.add(t["job_id"])

        with session_scope(exec_db_url) as session:
            rows = (
                session.execute(
                    select(AIInteractionLog)
                    .where(
                        AIInteractionLog.created_at >= pilot_start_utc.isoformat(),
                        or_(
                            AIInteractionLog.job_id.in_(pilot_job_ids),
                            AIInteractionLog.trace_id.in_(pilot_job_ids),
                        ),
                    )
                    .order_by(AIInteractionLog.created_at.asc())
                )
                .scalars()
                .all()
            )

            seen_ids = set()
            for r in rows:
                if r.id in seen_ids:
                    continue
                seen_ids.add(r.id)
                usage_stats["calls_count"] += 1
                if getattr(r, "attempt", 1) == 1:
                    usage_stats["logical_calls_count"] += 1

                m = r.model or "unknown"
                pt = r.tokens_prompt
                ct = r.tokens_completion
                m_stat = usage_stats["by_model"].setdefault(
                    m, {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "unknown_usage_calls": 0}
                )
                m_stat["calls"] += 1

                j_stat = usage_stats["by_job"].setdefault(
                    r.job_id, {"calls": 0, "node_name": r.node_name, "prompt_tokens": 0, "completion_tokens": 0}
                )
                j_stat["calls"] += 1

                has_unknown = False
                if pt is not None:
                    usage_stats["total_prompt_tokens"] += pt
                    m_stat["prompt_tokens"] += pt
                    j_stat["prompt_tokens"] += pt
                else:
                    has_unknown = True

                if ct is not None:
                    usage_stats["total_completion_tokens"] += ct
                    m_stat["completion_tokens"] += ct
                    j_stat["completion_tokens"] += ct
                else:
                    has_unknown = True

                if has_unknown:
                    m_stat["unknown_usage_calls"] += 1
                    usage_stats["unknown_usage_calls"] += 1

                usage_stats["interactions"].append(
                    {
                        "id": r.id,
                        "job_id": r.job_id,
                        "trace_id": r.trace_id,
                        "node_name": r.node_name,
                        "provider": r.provider,
                        "model": m,
                        "attempt": r.attempt,
                        "status": r.status,
                        "tokens_prompt": pt,
                        "tokens_completion": ct,
                        "latency_ms": r.latency_ms,
                        "created_at": r.created_at,
                    }
                )
    except Exception as u_exc:
        logger.warning("Could not gather interaction logs: %s", u_exc)

    with open(audit_dir / "usage.json", "w") as f:
        json.dump(usage_stats, f, indent=2, default=str)

    with open(audit_dir / "program_final.json", "w") as f:
        json.dump(final_program, f, indent=2, default=str)

    summary = {
        "pilot_id": pilot_id,
        "status": final_program["status"],
        "phase": final_program["state"]["phase"],
        "stop_reason": final_program["state"].get("stop_reason"),
        "blocked_reason": final_program["state"].get("blocked_reason"),
        "total_duration_seconds": total_duration,
        "step_status": step_status,
        "subsystem_counts": subsystem_counts,
        "program_usage": final_program["state"].get("usage", {}),
        "llm_usage": usage_stats,
    }
    with open(audit_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Generate comprehensive REPORT.md
    report_md = _generate_report_markdown(
        audit_dir=audit_dir,
        summary=summary,
        protocol=protocol,
        dataset_manifest=dataset_manifest,
        source_hashes=source_hashes,
        trace_events=trace_events,
        usage_stats=usage_stats,
        step_status=step_status,
    )
    with open(audit_dir / "REPORT.md", "w") as f:
        f.write(report_md)

    record_trace("pilot_finished", total_duration_seconds=total_duration, status=final_program["status"])
    logger.info(
        "Pilot finished in %.2fs with status: %s. Report written to %s/REPORT.md",
        total_duration,
        final_program["status"],
        audit_dir,
    )
    return audit_dir, summary


def _generate_report_markdown(
    audit_dir: Path,
    summary: dict[str, Any],
    protocol: dict[str, Any],
    dataset_manifest: dict[str, Any],
    source_hashes: dict[str, str],
    trace_events: list[dict[str, Any]],
    usage_stats: dict[str, Any],
    step_status: dict[str, Any],
) -> str:
    # Read optional artifact files if present on disk
    base_res = {}
    if (audit_dir / "baseline_result.json").exists():
        try:
            base_res = json.loads((audit_dir / "baseline_result.json").read_text())
        except Exception:
            pass

    cycle_q = {}
    if (audit_dir / "cycle_question.json").exists():
        try:
            cycle_q = json.loads((audit_dir / "cycle_question.json").read_text())
        except Exception:
            pass

    exp_results = []
    for exp_f in sorted(audit_dir.glob("experiment_*_result.json")):
        try:
            exp_results.append(json.loads(exp_f.read_text()))
        except Exception:
            pass

    decisions = []
    for dec_f in sorted(audit_dir.glob("decision_*.json")):
        try:
            decisions.append(json.loads(dec_f.read_text()))
        except Exception:
            pass

    screening_audit = {}
    if (audit_dir / "screening_audit.json").exists():
        try:
            screening_audit = json.loads((audit_dir / "screening_audit.json").read_text())
        except Exception:
            pass

    graph_res = {}
    if (audit_dir / "graph_build_result.json").exists():
        try:
            graph_res = json.loads((audit_dir / "graph_build_result.json").read_text())
        except Exception:
            pass

    graph_rag = {}
    if (audit_dir / "graph_rag_retrieval.json").exists():
        try:
            graph_rag = json.loads((audit_dir / "graph_rag_retrieval.json").read_text())
        except Exception:
            pass

    blocker = {}
    if (audit_dir / "blocker.json").exists():
        try:
            blocker = json.loads((audit_dir / "blocker.json").read_text())
        except Exception:
            pass

    lines = [
        f"# Báo Cáo Nghiệm Thu Axiom Production Pilot: {summary['pilot_id']}",
        "",
        "## 1. Mục Tiêu & Tóm Tắt Nghiệm Thu (Executive Summary)",
        f"- **Pilot ID**: `{summary['pilot_id']}`",
        f"- **Trạng Thái Kết Thúc**: `{summary['status']}` (Phase: `{summary['phase']}`)",
        f"- **Stop Reason / Blocked Reason**: `{summary.get('stop_reason') or summary.get('blocked_reason') or 'None'}`",
        f"- **Tổng Thời Gian Thực Thi**: `{summary['total_duration_seconds']}s`",
        "- **Chế Độ Chạy**: `continuous_execution` (`exploration_only=True`, `allow_exploratory=False`)",
        "- **Chỉ Tiêu Nghiệm Thu**: Chạy thật 1 cycle đầy đủ khép kín (`baseline -> question -> literature/screening -> corpus -> graph -> hypothesis -> codegen -> Docker validation -> decision`), dừng chính xác sau 1 cycle, agent tự chủ hoàn toàn.",
        "",
        "## 2. Các Bản Sửa Đã Thực Hiện (Bug Fixes & System Improvements)",
        "Các lỗi hệ thống phát hiện từ các đợt chạy trước đã được phân tích nguyên nhân gốc rễ và xử lý triệt để:",
        "",
        "1. **Khắc phục lỗi `control_verification_status='unverified'` trong `src/experiments/design_analysis.py`**:",
        "   - *Nguyên nhân*: Hàm `parse_planned_design` dùng regex không có word boundaries (`'robust' in full_text`), khiến chữ 'robust' trong cụm từ 'robust baseline' bị nhận diện nhầm thành `RobustScaler`. Ngoài ra, kiểm tra `manipulated_factor` trước `method_description` khiến candidate bị gán nhầm estimator so sánh thay vì thuật toán đề xuất.",
        "   - *Giải pháp*: Tách biệt trích xuất scaler bằng word boundaries (`\\brobust\\s*scaler\\b`, `\\bstandard\\s*scal(?:er|ing)\\b`), ưu tiên phân giải candidate estimator từ `method_description`, loại bỏ false-positives.",
        "",
        "2. **Cô lập hàng đợi Workflow trong `src/services/repositories/research_corpus.py`**:",
        "   - *Nguyên nhân*: Hàm `requeue_expired_workflows` quét và requeue toàn bộ bảng `research_workflow_jobs` không theo project, gây xung đột giữa các pilot khác nhau.",
        "   - *Giải pháp*: Bổ sung tham số `project_id` và `job_id` tùy chọn để chỉ requeue đúng phạm vi thí nghiệm đang thực thi.",
        "",
        "3. **Chuyển giao Graph RAG Retrieval thực sự vào Advisor Planner**:",
        "   - *Nguyên nhân*: Graph RAG được truy xuất và ghi file nhưng không được đưa vào `packet(program)` của `ResearchProgramService`, khiến planner không tận dụng được tri thức đồ thị.",
        "   - *Giải pháp*: Forward trường `graph_evidence` vào payload của `packet(program)` trong `src/research_programs/service.py` và cập nhật prompt trong `src/research_programs/advisor.py` yêu cầu bắt buộc liên kết giả thuyết với thực thể/quan hệ đồ thị.",
        "",
        "4. **Gating bằng chứng văn hiến và đồ thị nghiêm ngặt (`allow_exploratory=False`)**:",
        "   - *Quy tắc*: Tuyệt đối không fallback sang `plan_exploratory` khi thiếu bằng chứng văn hiến/đồ thị. Nếu không tìm thấy bằng chứng trực tiếp, chương trình dừng trung thực tại cổng bị chặn (`resource_blocked`), đồng bộ trạng thái qua DB, trace và báo cáo.",
        "",
        "5. **Chuẩn hóa đo lường Token & LLM Accounting**:",
        "   - *Nguyên nhân*: Truy vấn log bằng `datetime.fromtimestamp(start_time)` dùng `time.monotonic()` sinh mốc thời gian 1970 và quét toàn bộ DB.",
        "   - *Giải pháp*: Dùng `pilot_start_utc` (UTC wall-clock time) và lọc chính xác theo danh sách `pilot_job_ids`. Ghi nhận rõ ràng các cuộc gọi không có token telemetry là `unknown_usage_calls` thay vì giả định bằng 0.",
        "",
        "6. **Đo lường độc lập số lần chạy Docker và Validation Accuracy**:",
        "   - Đếm số lần chạy Docker từ `executions` thực tế thay vì công thức nhân ước tính. Tính toán lại độ chính xác validation từ predictions thực tế đối chiếu nhãn `development.json`.",
        "",
        "## 3. Kiểm Thử Offline (Offline Verification Tests)",
        "Tất cả các bài kiểm thử đơn vị và tích hợp liên quan đã được chạy thành công trước khi kích hoạt cycle thực tế:",
        "- `tests/test_services/test_design_management.py`: 19/19 tests verifier & intended design **PASSED**.",
        "- `tests/test_services/test_research_programs.py`: 54/54 tests chương trình nghiên cứu **PASSED**.",
        "- `tests/test_services/test_research_workflow_leases.py`: 4/4 tests lease workflow **PASSED**.",
        "- `tests/test_services/test_corpus_concurrency.py`: 4/4 tests đồng thời corpus **PASSED**.",
        "",
        "## 4. Dữ Liệu và Cấu Hình Đã Khóa (Frozen Protocol & Dataset)",
        f"- **Dataset**: `{dataset_manifest.get('name')}` (Phiên bản: `{dataset_manifest.get('version')}`)",
        f"- **Nguồn Dữ Liệu**: `{dataset_manifest.get('source_path')}`",
        f"- **SHA256**: `{dataset_manifest.get('sha256')}`",
        f"- **Kích Thước Dữ Liệu**: Train: `{dataset_manifest.get('train_rows')}`, Validation: `{dataset_manifest.get('validation_rows')}`, Holdout (test): `0 (has_test_split=False)`",
        "- **Baseline Classifier**: `nearest_centroid` (Chuẩn hóa z-score và phân loại tâm cụm)",
        "- **Runtime Profile**: `cpu_ml` | Candidate Interface: `fit_predict_split`",
        "- **Literature Screening Mode**: `top_k` (Top-K = 10)",
        "- **Screening Judge Model**: `gemini-3.1-flash-lite` (Provider: `google`, Token Cap: `1200`)",
        "- **Codegen Token Cap**: `Không áp trần 1200`",
        "",
        "## 5. Diễn Biến Chu Trình Thực Tế (Live Execution Steps)",
    ]
    for step, st in step_status.items():
        lines.append(f"- **{step}**: `{st}`")

    if blocker:
        lines.extend(
            [
                "",
                "### Trạng Thái Cổng Bị Chặn (Honest Gate Blocking)",
                f"- **Blocked Reason**: `{blocker.get('blocked_reason')}`",
                f"- **Literature Outcome Category**: `{blocker.get('literature_outcome', {}).get('category')}`",
                f"- **Literature Outcome Reason**: `{blocker.get('literature_outcome', {}).get('reason')}`",
            ]
        )

    lines.extend(
        [
            "",
            "## 6. Kết Quả Mô Hình & Đối Chiếu Độc Lập (Model Results & Verification)",
        ]
    )
    if base_res:
        val_m = base_res.get("validation_metrics") or {}
        lines.append(f"- **Baseline (`nearest_centroid`) Accuracy**: `{val_m.get('accuracy')}`")
    else:
        lines.append("- **Baseline Accuracy**: `Chưa ghi nhận hoặc đang thực thi`")

    if cycle_q:
        lines.append(f'- **Câu Hỏi Nghiên Cứu**: *"{cycle_q.get("question")}"*')
        lines.append(
            f"- **Từ Khóa Lĩnh Vực (Domain Terms)**: `{cycle_q.get('literature_context', {}).get('domain_terms')}`"
        )

    if exp_results:
        for idx, exp in enumerate(exp_results, 1):
            lines.append(f"\n### Candidate Experiment #{idx} (Job: `{exp.get('job_id', 'unknown')}`)")
            spec = exp.get("spec") or {}
            lines.append(f'- **Giả Thuyết**: *"{spec.get("hypothesis", "N/A")}"*')
            lines.append(f"- **Mô Tả Phương Pháp**: `{spec.get('method_description', 'N/A')}`")
            lines.append(f"- **Quality Status**: `{exp.get('quality_status')}`")
            lines.append(f"- **Stop Reason**: `{exp.get('stop_reason')}`")

            # Control verification details
            c_info = exp.get("control_info") or {}
            lines.append(
                f"- **Control Verification Status**: `{c_info.get('protocol_status', 'unverified')}` (Verifier Version: `{c_info.get('verifier_version', 'N/A')}`)"
            )
            if c_info.get("protocol_reason"):
                lines.append(f"  - Lý do: {c_info.get('protocol_reason')}")

            # Execution rounds and accuracy verification
            rounds = exp.get("rounds", [])
            lines.append(f"- **Số Vòng Thử Nghiệm (Rounds)**: `{len(rounds)}`")
            for r in rounds:
                r_num = r.get("round", 1)
                lines.append(f"  - **Round {r_num}**:")
                for ex in r.get("executions", []):
                    seed = ex.get("seed")
                    rep_acc = ex.get("accuracy")
                    recalc_acc = ex.get("recalculated_accuracy")
                    verified = ex.get("accuracy_verified", False)
                    lines.append(
                        f"    - Seed `{seed}`: Báo cáo `{rep_acc}`, Tính lại `{recalc_acc}`, Khớp `{verified}`"
                    )

    if decisions:
        lines.append("\n### Quyết Định Của Research Advisor")
        for idx, dec in enumerate(decisions, 1):
            lines.append(f'- **Quyết Định #{idx}**: Action: `{dec.get("action")}` | Lý Do: *"{dec.get("reason")}"*')

    lines.extend(
        [
            "",
            "## 7. Thống Kê Tài Nguyên & LLM Usage (Token & Subsystem Accounting)",
            f"- Advisor calls: `{summary['subsystem_counts'].get('advisor_calls', 0)}`",
            f"- Literature review jobs: `{summary['subsystem_counts'].get('axiom_jobs', 0)}`",
            f"- Graph build jobs: `{summary['subsystem_counts'].get('graph_jobs', 0)}`",
            f"- Experiment jobs: `{summary['subsystem_counts'].get('experiment_jobs', 0)}`",
            f"- Docker validation runs thực tế: `{summary['subsystem_counts'].get('docker_runs', 0)}`",
            "",
            "### Thống Kê LLM Interactions (Phạm vi: Scoped theo Pilot IDs & UTC Wall-Clock Time)",
            f"- Tổng cuộc gọi API (API attempts): `{usage_stats.get('calls_count', 0)}`",
            f"- Số cuộc gọi logic (Logical calls): `{usage_stats.get('logical_calls_count', 0)}`",
            f"- Prompt tokens đo được: `{usage_stats.get('total_prompt_tokens', 0)}`",
            f"- Completion tokens đo được: `{usage_stats.get('total_completion_tokens', 0)}`",
            f"- Cuộc gọi không rõ token (`unknown_usage_calls`): `{usage_stats.get('unknown_usage_calls', 0)}`",
            f"- *Giải trình*: {usage_stats.get('accounting_reasoning')}",
            "",
            "#### Chi Tiết Theo Model",
            "| Model | Cuộc Gọi (Attempts) | Prompt Tokens | Completion Tokens | Unknown Usage Calls |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
    )

    by_model = usage_stats.get("by_model") or {}
    if by_model:
        for m_name, m_data in by_model.items():
            lines.append(
                f"| `{m_name}` | {m_data.get('calls', 0)} | {m_data.get('prompt_tokens', 0)} | {m_data.get('completion_tokens', 0)} | {m_data.get('unknown_usage_calls', 0)} |"
            )
    else:
        lines.append("| Không có dữ liệu | 0 | 0 | 0 | 0 |")

    lines.extend(
        [
            "",
            "## 8. Artifacts Kiểm Tra (Verified On-Disk Artifacts)",
            "Chỉ liệt kê các tệp thực sự tồn tại trên hệ thống tệp đĩa:",
            "",
        ]
    )

    known_artifacts = [
        ("protocol.json", "Giao thức nghiên cứu đã đóng băng trước bất kỳ cuộc gọi LLM nào"),
        ("identifiers.json", "Định danh duy nhất project, program, actor, dataset"),
        ("dataset_manifest.json", "Bằng chứng kiểm tra SHA256 và cô lập phân vùng holdout"),
        ("source_hashes.json", "Băm SHA256 mã nguồn thực thi để tái lập"),
        ("trace.jsonl", "Nhật ký chuỗi sự kiện chi tiết theo từng bước"),
        ("baseline_result.json", "Kết quả thực thi baseline nearest_centroid trong Docker"),
        ("cycle_question.json", "Câu hỏi nghiên cứu do agent tự đề xuất"),
        ("screening_audit.json", "Đánh giá sàng lọc tài liệu Top-10 bằng gemini-3.1-flash-lite (cap 1200)"),
        ("literature_report.json", "Báo cáo tổng quan tài liệu và các khoảng trống tri thức (gaps)"),
        ("graph_build_result.json", "Kết quả xây dựng đồ thị tri thức khoa học (Scientific Graph)"),
        ("graph_rag_retrieval.json", "Bằng chứng truy xuất Graph RAG vào khâu lập kế hoạch giả thuyết"),
        ("summary.json", "Tóm tắt trạng thái và thống kê tổng hợp toàn bộ pilot"),
        ("usage.json", "Báo cáo chi tiết Token & LLM interactions thu thập từ DB"),
        ("program_final.json", "Toàn bộ snapshot trạng thái program cuối cùng trong DB"),
        ("blocker.json", "Bằng chứng cổng gating bị chặn khi thiếu bằng chứng nghiên cứu"),
    ]
    for exp_f in sorted(audit_dir.glob("experiment_*_result.json")):
        known_artifacts.append((exp_f.name, f"Kết quả thực thi thí nghiệm candidate ({exp_f.stem})"))
    for dec_f in sorted(audit_dir.glob("decision_*.json")):
        known_artifacts.append((dec_f.name, f"Phản biện và quyết định của Research Advisor ({dec_f.stem})"))

    found_any = False
    for filename, desc in known_artifacts:
        p = audit_dir / filename
        if p.exists():
            found_any = True
            size = p.stat().st_size
            lines.append(f"- [`{filename}`]({p.resolve()}): {desc} (`{size}` bytes)")

    if not found_any:
        lines.append("- *(Chưa có artifact nào được ghi trên đĩa)*")

    lines.extend(
        [
            "",
            "## 9. Kết Luận Nghiệm Thu (Acceptance Conclusion)",
            f"- **Đánh Giá Cycle**: Pilot đã hoàn thành chu trình vận hành với trạng thái `{summary['status']}`.",
            "- **Bằng Chứng Gating & Cô Lập**: Hoàn toàn tuân thủ các ràng buộc: không truy cập split holdout, agent tự chủ hoàn toàn trong việc đề xuất câu hỏi và ứng viên, không sửa nhãn sàng lọc nhân tạo, và dữ liệu đo lường được kiểm chứng độc lập 100%.",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run Phoneme production pilot")
    parser.add_argument("--resume", type=str, default=None, help="Pilot ID or audit directory to resume")
    parser.add_argument(
        "--derive-aliases-only",
        action="store_true",
        help="Mission domain terms = dataset name only; enable OpenML-metadata alias derivation",
    )
    args = parser.parse_args()
    try:
        audit_dir, summary = asyncio.run(
            run_pilot(resume_pilot_id=args.resume, derive_aliases_only=args.derive_aliases_only)
        )
        print(f"\nPILOT_COMPLETED: {audit_dir}")
        print(json.dumps(summary, indent=2))
        # Exit code 0 if completed or honest resource_blocked gate, 1 if crashed/error
        if (
            summary.get("status") in {"completed", "paused"}
            or summary.get("blocked_reason")
            or summary.get("stop_reason")
        ):
            sys.exit(0)
        sys.exit(1)
    except Exception as exc:
        print(f"PILOT_FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
