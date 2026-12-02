"""Short transactions, durable budgets and fenced program ticks."""

import copy
from datetime import UTC, datetime, timedelta
from uuid import uuid4

from sqlalchemy import or_, select, text

from src.db.session import session_scope
from src.research_programs.models import ResearchDataset, ResearchProgram
from src.research_programs.schemas import ProgramRequest
from src.services.repositories.research_corpus import canonical_json, new_id, sha256


class ProgramLeaseError(RuntimeError):
    pass


def row_keys(rows):
    return {sha256(canonical_json(r["features"])) for r in rows}


class ProgramRepository:
    def __init__(self, database_url, execution_database_url=None):
        self.database_url = database_url
        self.execution_database_url = execution_database_url or database_url

    @staticmethod
    def snapshot(row):
        return {
            "program_id": row.program_id,
            "project_id": row.project_id,
            "requested_by": row.requested_by,
            "mission": copy.deepcopy(row.mission_json),
            "state": copy.deepcopy(row.state_json),
            "status": row.status,
            "deadline": row.deadline.isoformat(),
            "revision": row.revision,
            "lease_token": row.lease_token,
        }

    def create(self, project_id, actor_id, request: ProgramRequest, key):
        key = key.strip()
        if not key.strip() or len(key) > 200:
            raise ValueError("An idempotency key of 1-200 characters is required")
        for dataset_id in dict.fromkeys(
            [*request.baseline_dataset_ids, *([request.baseline_dataset_id] if request.baseline_dataset_id else [])]
        ):
            self.dataset(project_id, dataset_id)
        mission = request.model_dump(mode="json")
        if mission.get("literature_screening_mode") == "threshold":
            mission.pop("literature_screening_mode", None)
        if mission.get("literature_screening_top_k") is None:
            mission.pop("literature_screening_top_k", None)
        # Adding optional fields must not break replay of requests persisted
        # before the field existed.  Pop list fields when empty; pop scalar
        # policy fields only when None — 0 and 0.0 are valid policy values.
        if not mission.get("literature_domain_terms"):
            mission.pop("literature_domain_terms", None)
        if not mission.get("literature_method_terms"):
            mission.pop("literature_method_terms", None)
        for key_name in ("literature_min_embedding_score", "literature_required_supporting"):
            if mission.get(key_name) is None:
                mission.pop(key_name, None)
        # Pop boolean fields at their default values so that missions created
        # before the field existed produce the same canonical hash on replay.
        if not mission.get("allow_exploratory"):
            mission.pop("allow_exploratory", None)
        if not mission.get("exploration_only"):
            mission.pop("exploration_only", None)
        if mission.get("min_supporting_for_exploratory") == 2:
            mission.pop("min_supporting_for_exploratory", None)
        if mission.get("baseline_dataset_id") is None:
            mission.pop("baseline_dataset_id", None)
        for name, default in (
            ("baseline_dataset_ids", []),
            ("rigor_min_datasets", 1),
            ("compare_families", []),
            ("max_tuning_trials_per_family", 3),
            ("enable_rotation_probe", False),
        ):
            if mission.get(name) == default:
                mission.pop(name, None)
        digest = sha256(canonical_json(mission))
        now = datetime.now(UTC)
        initial_phase = "baseline" if request.baseline_dataset_id or request.baseline_dataset_ids else "scope"
        with session_scope(self.database_url) as session:
            session.execute(
                text("SELECT pg_advisory_xact_lock(hashtext(:key))"), {"key": f"program:{project_id}:{key}"}
            )
            existing = session.execute(
                select(ResearchProgram).where(
                    ResearchProgram.project_id == project_id, ResearchProgram.idempotency_key == key
                )
            ).scalar_one_or_none()
            if existing:
                if existing.input_hash != digest:
                    raise ValueError("Idempotency key was already used for another mission")
                return self.snapshot(existing)
            row = ResearchProgram(
                program_id=new_id("program"),
                project_id=project_id,
                requested_by=actor_id,
                idempotency_key=key,
                input_hash=digest,
                mission_json=mission,
                status="running",
                next_tick=now,
                deadline=now + timedelta(days=request.max_days if request.max_days is not None else 36500),
                revision=0,
                state_json={
                    "phase": initial_phase,
                    "cycles": [],
                    "decisions": [],
                    "usage": {"questions": 0, "experiments": 0, "advisor_calls": 0},
                    "errors": [],
                },
            )
            session.add(row)
            session.flush()
            return self.snapshot(row)

    def get(self, project_id, program_id):
        with session_scope(self.database_url) as session:
            row = session.execute(
                select(ResearchProgram).where(
                    ResearchProgram.project_id == project_id, ResearchProgram.program_id == program_id
                )
            ).scalar_one_or_none()
            return self.snapshot(row) if row else None

    def claim(self, *, project_id: str | None = None, program_id: str | None = None):
        """Claim the next eligible program lease.

        When *project_id* and/or *program_id* are supplied the WHERE clause
        is narrowed in SQL **before** the row is locked and updated.  This
        prevents the pilot runner from accidentally claiming – and leasing –
        programs that belong to unrelated projects or pilots.

        Callers that omit both optional arguments retain the original
        global-claim behaviour, so existing workers are unaffected.
        """
        now = datetime.now(UTC)
        with session_scope(self.database_url) as session:
            stmt = select(ResearchProgram).where(
                ResearchProgram.status == "running",
                ResearchProgram.next_tick <= now,
                or_(ResearchProgram.lease_until.is_(None), ResearchProgram.lease_until < now),
            )
            if project_id is not None:
                stmt = stmt.where(ResearchProgram.project_id == project_id)
            if program_id is not None:
                stmt = stmt.where(ResearchProgram.program_id == program_id)
            row = session.execute(
                stmt.order_by(ResearchProgram.next_tick).with_for_update(skip_locked=True).limit(1)
            ).scalar_one_or_none()
            if row is None:
                return None
            row.lease_token = uuid4().hex
            row.lease_until = now + timedelta(seconds=300)
            return self.snapshot(row)

    def _owned(self, session, program, *, for_update=True):
        stmt = select(ResearchProgram).where(ResearchProgram.program_id == program["program_id"])
        if for_update:
            stmt = stmt.with_for_update()
        else:
            stmt = stmt.with_for_update(read=True, key_share=True)
        row = session.execute(stmt).scalar_one_or_none()
        if (
            row is None
            or row.status != "running"
            or row.lease_token != program["lease_token"]
            or row.lease_until is None
            or row.lease_until <= datetime.now(UTC)
        ):
            raise ProgramLeaseError("Research program lease is no longer owned")
        return row

    def save(self, program, *, status="running", release=False, delay=0):
        with session_scope(self.database_url) as session:
            row = self._owned(session, program)
            row.state_json = copy.deepcopy(program["state"])
            row.status = status
            row.revision += 1
            row.next_tick = datetime.now(UTC) + timedelta(seconds=delay)
            if release or status != "running":
                row.lease_until = None
                row.lease_token = None

    def dispatch(self, program, callback):
        # Keep the parent row locked only during local, idempotent DB enqueue.
        # Pause/cancel cannot slip between the ownership check and dispatch.
        # key_share=True ensures child enqueue FK checks against research_programs don't deadlock.
        with session_scope(self.database_url) as session:
            self._owned(session, program, for_update=False)
            return callback()

    def control(self, project_id, program_id, action):
        with session_scope(self.database_url) as session:
            row = session.execute(
                select(ResearchProgram)
                .where(ResearchProgram.project_id == project_id, ResearchProgram.program_id == program_id)
                .with_for_update()
            ).scalar_one_or_none()
            if row is None:
                raise KeyError(program_id)
            if row.status in {"completed", "cancelled"}:
                raise ValueError("A terminal program cannot be resumed or changed")
            if action == "resume" and row.deadline <= datetime.now(UTC):
                raise ValueError("Program deadline has expired; resume cannot reset it")
            row.status = {"pause": "paused", "resume": "running", "cancel": "cancelled"}[action]
            row.lease_token = None
            row.lease_until = None
            row.next_tick = datetime.now(UTC)
            row.revision += 1
            if action == "resume":
                state = copy.deepcopy(row.state_json or {})
                state.pop("blocked_reason", None)
                state.pop("step_failure", None)
                row.state_json = state
            if action == "cancel":
                self._stop_children(session, self.snapshot(row))
            return self.snapshot(row)

    def _stop_children(self, session, program):
        from src.db.research_models import ResearchWorkflowJob
        from src.services.repositories.reviews import JobRepository
        from src.services.repositories.workspace import WorkspaceRepository

        # Prefix lookup also finds a child enqueued just before a parent crash.
        jobs = session.execute(
            select(ResearchWorkflowJob)
            .where(
                ResearchWorkflowJob.project_id == program["project_id"],
                ResearchWorkflowJob.job_type == "experiment",
                or_(
                    ResearchWorkflowJob.idempotency_key.startswith(program["program_id"] + ":", autoescape=True),
                    ResearchWorkflowJob.input_json["program_id"].astext == program["program_id"],
                ),
                ResearchWorkflowJob.status.in_(["queued", "running"]),
            )
            .with_for_update()
        ).scalars()
        for job in jobs:
            job.status = "cancelled"
            job.lease_owner = None
            job.lease_expires_at = None
            job.completed_at = datetime.now(UTC)
        reviews = JobRepository(self.execution_database_url)
        projects = WorkspaceRepository(self.database_url)
        for cycle in program["state"]["cycles"]:
            job_id = cycle["review_job_id"]
            status = reviews.get_status(job_id)
            if status and status["status"] not in {"approved", "completed", "failed", "error", "cancelled"}:
                reviews.cancel_job(job_id, "Research program stopped")
                projects.update_review_status(job_id, "cancelled")

    def stop_children(self, program):
        with session_scope(self.database_url) as session:
            self._owned(session, program)
            self._stop_children(session, program)

    def register_dataset(self, project_id, dataset):
        values = dataset.model_dump(mode="json")
        digest = sha256(canonical_json(values))
        # Development-only identities must not collide with real holdout hashes.
        holdout = (
            sha256(canonical_json(sorted(row_keys(values["test"])))) if "test" in values else f"development:{digest}"
        )
        with session_scope(self.database_url) as session:
            session.execute(text("SELECT pg_advisory_xact_lock(hashtext(:key))"), {"key": f"catalog:{project_id}"})
            existing = session.execute(
                select(ResearchDataset).where(
                    ResearchDataset.project_id == project_id, ResearchDataset.holdout_hash == holdout
                )
            ).scalar_one_or_none()
            if existing:
                if existing.data_hash != digest:
                    raise ValueError("This holdout is already registered with another dataset definition")
                return {"dataset_id": existing.dataset_id}
            row = ResearchDataset(
                dataset_id=new_id("dataset"),
                project_id=project_id,
                data_json=values,
                data_hash=digest,
                holdout_hash=holdout,
            )
            session.add(row)
            session.flush()
            return {"dataset_id": row.dataset_id}

    def catalog(self, project_id):
        with session_scope(self.database_url) as session:
            rows = session.execute(select(ResearchDataset).where(ResearchDataset.project_id == project_id)).scalars()
            return [
                {
                    "dataset_id": r.dataset_id,
                    "name": r.data_json["name"],
                    "version": r.data_json["version"],
                    "provenance": r.data_json["provenance"],
                    "train_rows": len(r.data_json["train"]),
                    "validation_rows": len(r.data_json.get("validation") or []),
                    "features": len(r.data_json["train"][0]["features"]),
                    "holdout_available": bool(r.data_json.get("test")) and r.holdout_used_by is None,
                }
                for r in rows
            ]

    def dataset(self, project_id, dataset_id, *, program_id=None):
        with session_scope(self.database_url) as session:
            session.execute(text("SELECT pg_advisory_xact_lock(hashtext(:key))"), {"key": f"catalog:{project_id}"})
            row = session.execute(
                select(ResearchDataset).where(
                    ResearchDataset.project_id == project_id, ResearchDataset.dataset_id == dataset_id
                )
            ).scalar_one_or_none()
            if row is None:
                raise ValueError("Dataset is not in the project catalog")
            values = copy.deepcopy(row.data_json)
            if program_id is None:
                exposed = row_keys(values["train"] + values["validation"])
                reserved = session.execute(
                    select(ResearchDataset).where(
                        ResearchDataset.project_id == project_id, ResearchDataset.holdout_used_by.is_not(None)
                    )
                ).scalars()
                if any(row_keys(other.data_json["test"]) & exposed for other in reserved):
                    raise ValueError("Development data overlaps a reserved confirmation holdout")
                values.pop("test", None)
                row.development_exposed = True
            elif not values.get("test"):
                raise ValueError("Development-only dataset has no confirmation holdout")
            elif row.holdout_used_by != program_id:
                raise ValueError("Confirmation holdout has not been reserved for this program")
            return values

    def reserve_holdout(self, program, dataset_id):
        with session_scope(self.database_url) as session:
            self._owned(session, program)
            session.execute(
                text("SELECT pg_advisory_xact_lock(hashtext(:key))"), {"key": f"catalog:{program['project_id']}"}
            )
            rows = list(
                session.execute(
                    select(ResearchDataset).where(ResearchDataset.project_id == program["project_id"]).with_for_update()
                ).scalars()
            )
            target = next((r for r in rows if r.dataset_id == dataset_id), None)
            if target is None:
                raise ValueError("Dataset is not in this project")
            if not target.data_json.get("test"):
                raise ValueError("Development-only dataset has no confirmation holdout")
            if target.holdout_used_by == program["program_id"]:
                return  # replay of the same confirmation dispatch
            if target.holdout_used_by is not None:
                raise ValueError("Holdout already used by another research program")
            keys = row_keys(target.data_json["test"])
            if any(r.holdout_used_by and row_keys(r.data_json["test"]) & keys for r in rows):
                raise ValueError("Holdout overlaps previously consumed confirmation data")
            if any(
                r.development_exposed and row_keys(r.data_json["train"] + r.data_json["validation"]) & keys
                for r in rows
            ):
                raise ValueError("Holdout overlaps previously exposed development data")
            target.holdout_used_by = program["program_id"]

    def metrics(self, project_id: str | None = None) -> dict:
        with session_scope(self.database_url) as session:
            query = select(ResearchProgram)
            if project_id:
                query = query.where(ResearchProgram.project_id == project_id)
            rows = list(session.execute(query).scalars())
            total = len(rows)
            status_counts = {"running": 0, "completed": 0, "resource_blocked": 0, "paused": 0, "cancelled": 0}
            stop_reasons: dict[str, int] = {}
            total_cycles = 0
            total_experiments = 0
            confirmed_count = 0
            completed_count = 0

            for r in rows:
                status_counts[r.status] = status_counts.get(r.status, 0) + 1
                state = r.state_json or {}
                cycles = state.get("cycles") or []
                total_cycles += len(cycles)
                total_experiments += (state.get("usage") or {}).get("experiments", 0)
                reason = state.get("stop_reason")
                if reason:
                    stop_reasons[reason] = stop_reasons.get(reason, 0) + 1
                if r.status == "completed":
                    completed_count += 1
                    if reason == "confirmation_completed":
                        confirmed_count += 1

            return {
                "total_programs": total,
                "status_counts": status_counts,
                "completed_programs": completed_count,
                "confirmed_count": confirmed_count,
                "confirmation_rate": round(confirmed_count / completed_count, 4) if completed_count > 0 else 0.0,
                "avg_cycles": round(total_cycles / total, 2) if total > 0 else 0.0,
                "avg_experiments": round(total_experiments / total, 2) if total > 0 else 0.0,
                "total_experiments": total_experiments,
                "stop_reasons": stop_reasons,
            }
