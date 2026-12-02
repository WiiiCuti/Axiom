"""Atomic enqueue and lease-fenced experiment checkpoints."""

import copy
import json
from datetime import UTC, datetime, timedelta

from sqlalchemy import select, text

from src.db.models import WorkspaceReportVersion
from src.db.research_models import ResearchWorkflowJob
from src.db.session import session_scope
from src.experiments.models import ExperimentRun
from src.experiments.schemas import ExperimentRequest
from src.services.repositories.research_corpus import canonical_json, new_id, sha256


class LeaseLostError(RuntimeError):
    pass


class ExperimentRepository:
    def __init__(self, database_url: str):
        self.database_url = database_url

    @staticmethod
    def _source(session, project_id: str, report_version_id: str, gap_id: str) -> dict:
        version = session.execute(
            select(WorkspaceReportVersion).where(
                WorkspaceReportVersion.project_id == project_id,
                WorkspaceReportVersion.report_version_id == report_version_id,
            )
        ).scalar_one_or_none()
        if version is None:
            raise ValueError("Report version does not belong to this project")
        report = json.loads(version.report_json)
        gap = next((g for g in report.get("potential_gaps", []) if g.get("gap_id") == gap_id), None)
        if not gap or gap.get("verification_status") != "not_refuted_by_counter_search":
            raise ValueError("Experiment requires a not-refuted gap in the pinned report")
        return {"source_kind": "gap_backed", "gap": gap, "report_hash": sha256(version.report_json)}

    @staticmethod
    def _exploratory_source(
        session, project_id: str, program_id: str, plan_identity: str, spec: ExperimentRequest
    ) -> dict:
        from src.research_programs.models import ResearchProgram

        program = session.execute(
            select(ResearchProgram)
            .where(
                ResearchProgram.project_id == project_id,
                ResearchProgram.program_id == program_id,
            )
            .with_for_update(read=True, key_share=True)
        ).scalar_one_or_none()
        if program is None:
            raise ValueError("Program does not belong to this project")
        if program.status != "running":
            raise ValueError(f"Cannot enqueue experiment for program with status '{program.status}'")
        state = program.state_json or {}
        candidates = [
            exp
            for cycle in state.get("cycles", [])
            for exp in cycle.get("experiments", [])
            if exp.get("identity") == plan_identity
        ]
        if not candidates:
            raise ValueError("Exploratory experiment must reference a recorded plan in the program")
        matched_exp = candidates[0]
        spec_dev = spec.dataset.model_dump(mode="json")
        spec_dev.pop("test", None)
        if len(candidates) > 1:
            # One design evaluated on several datasets shares a plan identity (plan.dataset_ids):
            # the recorded experiment is the sibling whose catalog development data is this request's.
            from src.research_programs.models import ResearchDataset

            for exp in candidates:
                row = session.execute(
                    select(ResearchDataset).where(
                        ResearchDataset.project_id == project_id,
                        ResearchDataset.dataset_id == exp.get("dataset_id"),
                    )
                ).scalar_one_or_none()
                if row is not None and {k: v for k, v in row.data_json.items() if k != "test"} == spec_dev:
                    matched_exp = exp
                    break

        # Verify spec matches the locked plan — reject tampered requests.
        stored_spec = matched_exp.get("spec", {})
        for field in (
            "hypothesis",
            "method_description",
            "metric",
            "baseline",
            "min_improvement",
            "seeds",
            "timeout_seconds",
        ):
            if field in stored_spec and getattr(spec, field, None) != stored_spec[field]:
                raise ValueError(f"Experiment {field} does not match the recorded plan")
        for field in (
            "schema_version",
            "runtime_profile",
            "candidate_interface",
            "fit_timeout_seconds",
            "predict_timeout_seconds",
            "probe_timeout_seconds",
        ):
            expected = stored_spec.get(field, ExperimentRequest.model_fields[field].default)
            if getattr(spec, field) != expected:
                raise ValueError(f"Experiment {field} does not match the recorded plan")
        stored_max_rounds = stored_spec.get("max_rounds", 1)
        if spec.mode == "explore" and spec.max_rounds != stored_max_rounds:
            raise ValueError("Experiment max_rounds does not match the recorded plan")

        stored_dataset_id = matched_exp.get("dataset_id")
        if not stored_dataset_id:
            raise ValueError("Exploratory experiment must reference a recorded dataset in the plan")

        # The plan records a dataset_id; verify the request dataset belongs to the project catalog.
        from src.research_programs.models import ResearchDataset

        catalog_row = session.execute(
            select(ResearchDataset).where(
                ResearchDataset.project_id == project_id,
                ResearchDataset.dataset_id == stored_dataset_id,
            )
        ).scalar_one_or_none()
        if catalog_row is None:
            raise ValueError("Experiment dataset is not in the project catalog")

        # Verify development data in spec.dataset strictly matches the catalog data.
        catalog_dev = copy.deepcopy(catalog_row.data_json)
        catalog_dev.pop("test", None)
        if spec_dev != catalog_dev:
            raise ValueError("Experiment dataset development data does not match the project catalog")

        # For confirmation mode, verify holdout reservation and policy constraints.
        if spec.mode == "confirm":
            if program.mission_json.get("exploration_only", False):
                raise ValueError("Program is in exploration_only mode; confirmation is not permitted")
            if catalog_row.holdout_used_by != program_id:
                raise ValueError("Confirmation holdout has not been reserved for this program")
            if spec.dataset.model_dump(mode="json").get("test") != catalog_row.data_json.get("test"):
                raise ValueError("Confirmation holdout dataset does not match the project catalog")

        if spec.mode == "explore":
            # Concurrency guard: serialize concurrent exploratory requests for the same plan.
            session.execute(
                text("SELECT pg_advisory_xact_lock(hashtext(:scope))"),
                {"scope": f"exploration_plan:{program_id}:{plan_identity}"},
            )
            # Prevent duplicate exploration runs for the same plan via a different key.
            existing_runs = (
                session.execute(
                    select(ExperimentRun).where(
                        ExperimentRun.program_id == program_id,
                        ExperimentRun.plan_identity == plan_identity,
                    )
                )
                .scalars()
                .all()
            )
            # Per dataset: siblings of a multi-dataset design share the plan identity but not the data.
            dataset_hash = sha256(canonical_json(spec.dataset.model_dump(mode="json")))
            if any(
                r.spec_json.get("mode") == "explore"
                and (r.state_json or {}).get("dataset_hash", dataset_hash) == dataset_hash
                for r in existing_runs
            ):
                raise ValueError("An experiment for this plan already exists; reuse its idempotency key")
        elif spec.mode == "confirm":
            if not spec.confirmation_of:
                raise ValueError("Confirmation experiment requires confirmation_of")

        return {
            "source_kind": "exploratory",
            "program_id": program_id,
            "plan_identity": plan_identity,
            "hypothesis": spec.hypothesis,
            "method": spec.method_description,
            "novelty_status": "unverified",
        }

    def source(self, *, project_id: str, report_version_id: str, gap_id: str) -> dict:
        with session_scope(self.database_url) as session:
            return self._source(session, project_id, report_version_id, gap_id)

    def enqueue(self, *, project_id: str, actor_id: str, spec: ExperimentRequest, idempotency_key: str) -> dict:
        key = idempotency_key.strip()
        if not key or len(key) > 200:
            raise ValueError("Idempotency key must contain 1-200 characters")
        values = spec.model_dump(mode="json")
        input_hash = sha256(canonical_json(values))
        compatible_hashes = {input_hash}
        legacy_sources = {"source_kind", "program_id", "plan_identity", "novelty_status"}
        compatible_hashes.add(sha256(canonical_json({k: v for k, v in values.items() if k not in legacy_sources})))
        if values.get("cv_folds") is None:
            # Requests persisted before the optional cv_folds field existed.
            pre_cv = {k: v for k, v in values.items() if k != "cv_folds"}
            compatible_hashes.add(sha256(canonical_json(pre_cv)))
            compatible_hashes.add(sha256(canonical_json({k: v for k, v in pre_cv.items() if k not in legacy_sources})))
        runtime_defaults = {
            "runtime_profile": "cpu_stdlib",
            "candidate_interface": "predict_single",
            "fit_timeout_seconds": 60,
            "predict_timeout_seconds": 30,
            "probe_timeout_seconds": 15,
        }
        if not spec.is_split_runner and all(values[k] == v for k, v in runtime_defaults.items()):
            old_values = {k: v for k, v in values.items() if k not in runtime_defaults}
            compatible_hashes.add(sha256(canonical_json(old_values)))
            compatible_hashes.add(
                sha256(canonical_json({k: v for k, v in old_values.items() if k not in legacy_sources}))
            )
        with session_scope(self.database_url) as session:
            session.execute(text("SELECT pg_advisory_xact_lock(hashtext(:scope))"), {"scope": f"{project_id}:{key}"})
            if spec.source_kind == "exploratory" and spec.mode == "explore" and spec.program_id and spec.plan_identity:
                session.execute(
                    text("SELECT pg_advisory_xact_lock(hashtext(:scope))"),
                    {"scope": f"exploration_plan:{spec.program_id}:{spec.plan_identity}"},
                )
            existing = session.execute(
                select(ResearchWorkflowJob).where(
                    ResearchWorkflowJob.project_id == project_id,
                    ResearchWorkflowJob.idempotency_key == key,
                )
            ).scalar_one_or_none()
            if existing:
                if existing.job_type != "experiment":
                    raise ValueError("Idempotency key was already used for a different request")
                if existing.input_hash not in compatible_hashes:
                    raise ValueError("Idempotency key was already used for a different request")
                return {"job_id": existing.job_id, "status": existing.status}

            if spec.program_id:
                from src.research_programs.models import ResearchProgram

                prog = session.execute(
                    select(ResearchProgram)
                    .where(
                        ResearchProgram.project_id == project_id,
                        ResearchProgram.program_id == spec.program_id,
                    )
                    .with_for_update(read=True, key_share=True)
                ).scalar_one_or_none()
                if prog is None:
                    raise ValueError("Program does not belong to this project")
                if prog.status != "running":
                    raise ValueError(f"Cannot enqueue experiment for program with status '{prog.status}'")
            if spec.source_kind == "exploratory":
                source = self._exploratory_source(session, project_id, spec.program_id, spec.plan_identity, spec)
            else:
                source = self._source(session, project_id, spec.report_version_id, spec.gap_id)
            initial_state = {
                "rounds": [],
                "phase": "validation",
                "dataset_hash": sha256(canonical_json(values["dataset"])),
            }
            if spec.mode == "confirm":
                session.execute(
                    text("SELECT pg_advisory_xact_lock(hashtext(:scope))"),
                    {"scope": f"confirmation:{project_id}:{spec.confirmation_of}"},
                )
                if session.execute(
                    select(ExperimentRun.job_id).where(
                        ExperimentRun.project_id == project_id,
                        ExperimentRun.spec_json["confirmation_of"].astext == spec.confirmation_of,
                    )
                ).first():
                    raise ValueError("This exploration already has a confirmation; reuse its idempotency key")
                original = session.execute(
                    select(ExperimentRun, ResearchWorkflowJob)
                    .join(ResearchWorkflowJob, ResearchWorkflowJob.job_id == ExperimentRun.job_id)
                    .where(ExperimentRun.project_id == project_id, ExperimentRun.job_id == spec.confirmation_of)
                ).one_or_none()
                if original is None or original[1].status != "completed":
                    raise ValueError("Confirmation requires a completed exploration")
                previous, _ = original
                prior_spec = ExperimentRequest.model_validate(previous.spec_json)
                development = values["dataset"].copy()
                development.pop("test", None)
                if (
                    prior_spec.mode != "explore"
                    or previous.state_json.get("quality_status") != "valid_exploration"
                    or development != prior_spec.dataset.model_dump(mode="json")
                    or any(
                        values[k] != previous.spec_json[k]
                        for k in (
                            "report_version_id",
                            "gap_id",
                            "hypothesis",
                            "method_description",
                            "seeds",
                            "metric",
                            "baseline",
                            "min_improvement",
                            "timeout_seconds",
                        )
                    )
                    or any(
                        getattr(spec, field) != getattr(prior_spec, field)
                        for field in (
                            "schema_version",
                            "runtime_profile",
                            "candidate_interface",
                            "fit_timeout_seconds",
                            "predict_timeout_seconds",
                            "probe_timeout_seconds",
                        )
                    )
                    or values.get("source_kind", "gap_backed") != previous.spec_json.get("source_kind", "gap_backed")
                    or values.get("program_id") != previous.spec_json.get("program_id")
                    or values.get("plan_identity") != previous.spec_json.get("plan_identity")
                ):
                    raise ValueError("Confirmation must preserve the exploration protocol and training data")

                prog_id = values.get("program_id") or previous.spec_json.get("program_id")
                if prog_id:
                    from src.research_programs.models import ResearchDataset, ResearchProgram

                    prog = session.execute(
                        select(ResearchProgram)
                        .where(
                            ResearchProgram.project_id == project_id,
                            ResearchProgram.program_id == prog_id,
                        )
                        .with_for_update(read=True, key_share=True)
                    ).scalar_one_or_none()
                    if prog is None:
                        raise ValueError("Program does not belong to this project")
                    if prog.status != "running":
                        raise ValueError(f"Cannot enqueue confirmation for program with status '{prog.status}'")
                    if prog.mission_json.get("exploration_only", False):
                        raise ValueError("Program is in exploration_only mode; confirmation is not permitted")

                    plan_ident = values.get("plan_identity") or previous.spec_json.get("plan_identity")
                    matched_exp = None
                    if plan_ident:
                        for cyc in (prog.state_json or {}).get("cycles", []):
                            for exp in cyc.get("experiments", []):
                                if exp.get("identity") == plan_ident:
                                    matched_exp = exp
                                    break
                            if matched_exp:
                                break

                    target_dataset_id = matched_exp.get("dataset_id") if matched_exp else None
                    if target_dataset_id:
                        catalog_row = session.execute(
                            select(ResearchDataset).where(
                                ResearchDataset.project_id == project_id,
                                ResearchDataset.dataset_id == target_dataset_id,
                            )
                        ).scalar_one_or_none()
                        if catalog_row is None:
                            raise ValueError("Experiment dataset is not in the project catalog")
                        if catalog_row.holdout_used_by != prog_id:
                            raise ValueError("Confirmation holdout has not been reserved for this program")
                        if spec.dataset.model_dump(mode="json").get("test") != catalog_row.data_json.get("test"):
                            raise ValueError("Confirmation holdout dataset does not match the project catalog")
                        spec_dev = spec.dataset.model_dump(mode="json")
                        spec_dev.pop("test", None)
                        catalog_dev = copy.deepcopy(catalog_row.data_json)
                        catalog_dev.pop("test", None)
                        if spec_dev != catalog_dev:
                            raise ValueError("Experiment dataset development data does not match the project catalog")
                    else:
                        has_reservation = session.execute(
                            select(ResearchDataset.dataset_id).where(
                                ResearchDataset.project_id == project_id,
                                ResearchDataset.holdout_used_by == prog_id,
                            )
                        ).first()
                        if not has_reservation:
                            raise ValueError("Confirmation holdout has not been reserved for this program")
                best = next(
                    (
                        r
                        for r in previous.state_json["rounds"]
                        if r["round"] == previous.state_json.get("best_round") and r["status"] == "valid"
                    ),
                    None,
                )
                if best is None:
                    raise ValueError("Exploration has no valid code to confirm")
                initial_state.update(
                    phase="confirm_pending",
                    rounds=[copy.deepcopy(best)],
                    image_id=previous.state_json["image_id"],
                    best_round=best["round"],
                    confirmation_of=spec.confirmation_of,
                )
            job_id = new_id("rjob")
            session.add(
                ResearchWorkflowJob(
                    job_id=job_id,
                    project_id=project_id,
                    requested_by=actor_id,
                    job_type="experiment",
                    dedupe_key=input_hash,
                    input_hash=input_hash,
                    input_json={
                        "source_kind": spec.source_kind,
                        "report_version_id": spec.report_version_id,
                        "gap_id": spec.gap_id,
                        "program_id": spec.program_id,
                        "plan_identity": spec.plan_identity,
                    },
                    status="queued",
                    checkpoint_thread_id=f"experiment:{job_id}",
                    idempotency_key=key,
                    max_attempts=2,
                )
            )
            session.flush()
            session.add(
                ExperimentRun(
                    job_id=job_id,
                    project_id=project_id,
                    report_version_id=spec.report_version_id,
                    gap_id=spec.gap_id,
                    source_kind=spec.source_kind,
                    program_id=spec.program_id,
                    plan_identity=spec.plan_identity,
                    novelty_status=spec.novelty_status,
                    spec_json=values,
                    source_json=source,
                    state_json=initial_state,
                )
            )
        return {"job_id": job_id, "status": "queued"}

    def get(self, project_id: str | None = None, job_id: str | None = None, **kwargs) -> dict | None:
        p_id = project_id or kwargs.get("project_id")
        j_id = job_id or kwargs.get("job_id")
        if not p_id or not j_id:
            return None
        with session_scope(self.database_url) as session:
            pair = session.execute(
                select(ExperimentRun, ResearchWorkflowJob)
                .join(ResearchWorkflowJob, ResearchWorkflowJob.job_id == ExperimentRun.job_id)
                .where(ExperimentRun.project_id == p_id, ExperimentRun.job_id == j_id)
            ).one_or_none()
            if pair is None:
                return None
            run, job = pair
            return {
                "job_id": j_id,
                "project_id": p_id,
                "status": job.status,
                "error_code": job.error_code,
                "spec": copy.deepcopy(run.spec_json),
                "source": copy.deepcopy(run.source_json),
                "state": copy.deepcopy(run.state_json),
            }

    def checkpoint(
        self,
        *,
        job: dict,
        worker_id: str,
        state: dict | None = None,
        lease_seconds: int = 900,
        completed: bool = False,
        error: str | None = None,
    ) -> None:
        now = datetime.now(UTC)
        with session_scope(self.database_url) as session:
            row = session.execute(
                select(ResearchWorkflowJob)
                .where(
                    ResearchWorkflowJob.job_id == job["job_id"],
                    ResearchWorkflowJob.project_id == job["project_id"],
                    ResearchWorkflowJob.job_type == "experiment",
                )
                .with_for_update()
            ).scalar_one_or_none()
            if (
                row is None
                or row.status != "running"
                or row.lease_owner != worker_id
                or row.attempt != job["attempt"]
                or row.lease_expires_at is None
                or row.lease_expires_at <= now
            ):
                raise LeaseLostError("Experiment worker no longer owns the lease")
            row.lease_expires_at = now + timedelta(seconds=lease_seconds)
            if state is not None:
                run = session.get(ExperimentRun, job["job_id"])
                run.state_json = copy.deepcopy(state)
                row.progress_json = {"phase": state["phase"], "rounds": len(state["rounds"])}
            if completed:
                row.status = "completed"
                row.completed_at = now
                row.result_resource_type = "experiment"
                row.result_resource_id = row.job_id
                row.error_code = None
                row.error_detail = None
                row.lease_owner = None
                row.lease_expires_at = None
            if error is not None:
                row.status = "failed" if row.attempt >= row.max_attempts else "queued"
                row.error_code = "EXPERIMENT_WORKER_ERROR"
                row.error_detail = error
                row.lease_owner = None
                row.lease_expires_at = None
                if row.status == "failed":
                    row.completed_at = now

    def metrics(self, project_id: str | None = None) -> dict:
        with session_scope(self.database_url) as session:
            stmt = select(ExperimentRun, ResearchWorkflowJob).join(
                ResearchWorkflowJob, ResearchWorkflowJob.job_id == ExperimentRun.job_id
            )
            if project_id:
                stmt = stmt.where(ExperimentRun.project_id == project_id)
            runs = session.execute(stmt).all()

            total_runs = len(runs)
            status_counts = {"queued": 0, "running": 0, "completed": 0, "failed": 0}
            target_met_count = 0
            stop_reasons: dict[str, int] = {}
            total_rounds = 0
            completed_count = 0

            for run, job in runs:
                status = job.status
                status_counts[status] = status_counts.get(status, 0) + 1
                state = run.state_json or {}
                if status == "completed":
                    completed_count += 1
                    rounds_list = state.get("rounds") or []
                    total_rounds += len(rounds_list)
                    reason = state.get("stop_reason") or "unknown"
                    stop_reasons[reason] = stop_reasons.get(reason, 0) + 1
                    final_test = state.get("final_test") or {}
                    if final_test.get("target_met"):
                        target_met_count += 1

            avg_rounds = round(total_rounds / completed_count, 2) if completed_count > 0 else 0.0

            return {
                "total_runs": total_runs,
                "status_counts": status_counts,
                "completed_runs": completed_count,
                "target_met_count": target_met_count,
                "target_met_rate": round(target_met_count / completed_count, 4) if completed_count > 0 else 0.0,
                "avg_rounds": avg_rounds,
                "stop_reasons": stop_reasons,
            }
