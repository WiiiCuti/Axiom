"""One durable step of an autonomous research program; never holds a child worker."""

import asyncio
import copy
import logging
from datetime import UTC, datetime
from time import monotonic

from src.agents.literature_policy import classify_question_type
from src.experiments.evaluation import get_baseline_specification
from src.experiments.repository import ExperimentRepository
from src.experiments.schemas import ExperimentRequest
from src.research_programs import campaign, manuscript, premise, requirements, rigor
from src.research_programs.adapters import LiteratureAdapter
from src.research_programs.advisor import ResearchAdvisor
from src.research_programs.attribution import compute_attribution_audit
from src.research_programs.literature_outcome import (
    EXPLORATORY_LABEL,
    classify_literature_category,
    exploratory_label_for,
    screening_evidence,
)
from src.research_programs.repository import ProgramRepository
from src.research_programs.schemas import QuestionProposal, ResearchPlan
from src.services.observability import bind_log_context, log_trace
from src.services.repositories.research_corpus import canonical_json, sha256

logger = logging.getLogger(__name__)


class ProgramBudgetError(RuntimeError):
    pass


def signature(text):
    return " ".join(text.lower().split())


def resolve_trial_baseline(trial: dict, state: dict | None = None) -> float | None:
    """Resolve the baseline score strictly from the trial's own evaluated baseline.

    Scientific Principle:
      - Causal attribution and gain calculation MUST be evaluated on the identical dataset,
        split, sample count, and evaluation protocol as the candidate rounds.
      - The experiment execution pipeline computes each experiment's own baseline validation
        score on its specific evaluation data and stores it in trial['result']['baseline_validation'].
      - Therefore, audit strictly uses trial['result']['baseline_validation'] (including 0.0).
      - If missing, return None (leading to audit_status='inconclusive'). Never fallback to
        program-level baseline. Program-level baseline is passed to the advisor separately in
        the decision packet for general reference, but must not be borrowed to compute trial gains.
    """
    result = trial.get("result") if isinstance(trial.get("result"), dict) else {}
    trial_base = result.get("baseline_validation")
    if trial_base is not None:
        try:
            return float(trial_base)
        except (ValueError, TypeError):
            return None
    return None


def _safe_properties(dataset):
    """Train-only dataset properties; failures are recorded, never raised."""
    try:
        from src.research_programs.dataset_properties import describe_dataset

        return describe_dataset(dataset)
    except Exception as exc:  # noqa: BLE001 - optional analysis (e.g. host library unavailable)
        return {"status": "unavailable", "reason": f"{type(exc).__name__}: {str(exc)[:200]}"}


def get_current_incumbent(state: dict, dataset_id=None) -> dict:
    """Retrieve the current best-performing model or baseline benchmark for comparison."""
    if dataset_id and state.get("per_dataset_incumbents"):
        incumbent = state.get("incumbents", {}).get(dataset_id)
        if incumbent:
            return incumbent
        base = state["baseline_results"].get(dataset_id, {})
        return {"job_id": "baseline", "score": base.get("validation_metrics", {}).get("accuracy")}
    incumbent = state.get("incumbent_model")
    if incumbent and incumbent.get("score") is not None:
        return incumbent
    base_metrics = (state.get("baseline_result") or {}).get("validation_metrics", {})
    base_acc = base_metrics.get("accuracy") if isinstance(base_metrics, dict) else None
    if base_acc is None:
        base_acc = (state.get("baseline_result") or {}).get("accuracy")
    return {
        "job_id": state.get("incumbent_job_id", "baseline"),
        "score": state.get("incumbent_score", base_acc),
        "description": "Registered baseline"
        if state.get("incumbent_job_id", "baseline") == "baseline"
        else "Incumbent model",
        "hypothesis": "Baseline classification without drift adaptation",
        "method_description": "Registered baseline classifier fit on training split",
    }


class ResearchProgramService:
    @classmethod
    def evaluate_hypothesis(
        cls,
        *,
        hypothesis: str,
        planned_method: str | None = None,
        observed_design: dict | None = None,
        candidate_score: float | None = None,
        baseline_score: float | None = None,
        is_valid: bool = True,
        min_improvement: float = 0.01,
        executed_round: dict | None = None,
    ) -> dict[str, str]:
        """Evaluate hypothesis independently of candidate model selection.

        Returns dict with 'status' (supported, falsified, inconclusive, not_tested) and 'reason'.
        """
        if executed_round is not None:
            round_status = executed_round.get("status")
            if round_status is None:
                round_status = "valid" if executed_round.get("metrics") else "unknown"
            if candidate_score is None:
                candidate_score = executed_round.get("metrics", {}).get("mean") if round_status == "valid" else None
            if observed_design is None:
                observed_design = executed_round.get("observed_design") or executed_round.get("design_fingerprint")
            is_valid = round_status == "valid"

        if not observed_design:
            return {
                "status": "inconclusive",
                "reason": "Missing observed design analysis; cannot verify hypothesis",
            }

        obs_design = copy.deepcopy(observed_design)
        design_status = obs_design.get("design_status") or (
            "known"
            if (obs_design.get("transformers") or obs_design.get("estimators") or obs_design.get("scalers"))
            else "unknown"
        )

        if planned_method and obs_design and design_status not in ("diverged", "unknown"):
            from src.experiments.design_analysis import match_planned_vs_observed, parse_planned_design

            planned = parse_planned_design({"method_description": planned_method})
            m_status, diffs = match_planned_vs_observed(planned, obs_design)
            if m_status == "diverged":
                design_status = "diverged"
                obs_design["divergence_reasons"] = diffs
            elif m_status == "unknown":
                design_status = "unknown"

        if not is_valid or candidate_score is None:
            return {"status": "inconclusive", "reason": "Execution was invalid or inconclusive"}

        if design_status == "diverged":
            diffs = obs_design.get("divergence_reasons", [])
            return {
                "status": "not_tested",
                "reason": f"Method drift detected: design diverged from registered hypothesis: {'; '.join(diffs)}",
            }

        if design_status == "unknown":
            return {"status": "inconclusive", "reason": "Design structure is outside static verification scope"}

        if baseline_score is not None:
            delta_base = candidate_score - baseline_score
            min_imp = float(min_improvement or 0.01)
            if abs(delta_base) < 1e-4:
                return {
                    "status": "inconclusive",
                    "reason": f"Candidate score equal to baseline ({candidate_score:.4f})",
                }
            elif delta_base >= min_imp:
                return {
                    "status": "supported",
                    "reason": f"Hypothesis supported: score={candidate_score:.4f} exceeds baseline={baseline_score:.4f} by {delta_base:+.4f} (>= min_improvement {min_imp})",
                }
            elif candidate_score <= baseline_score:
                return {
                    "status": "falsified",
                    "reason": f"Hypothesis falsified: score={candidate_score:.4f} is lower than baseline={baseline_score:.4f}",
                }
            else:
                return {
                    "status": "inconclusive",
                    "reason": f"Improvement over baseline ({delta_base:+.4f}) is below min_improvement ({min_imp})",
                }

        return {"status": "inconclusive", "reason": "Baseline score not provided"}

    def __init__(self, repository: ProgramRepository, *, literature=None, advisor=None, experiments=None):
        self.repository = repository
        self.literature = literature or LiteratureAdapter(repository.database_url, repository.execution_database_url)
        self.advisor = advisor or ResearchAdvisor()
        self.experiments = experiments or ExperimentRepository(repository.database_url)

    VALID_TRIAL_QUALITIES = frozenset({"valid", "valid_exploration"})

    def _has_confirmation_holdout(self, program):
        """True unless every dataset touched by the program is known to lack a confirmation holdout."""
        dataset_ids = {t.get("dataset_id") for t in campaign.trials(program) if t.get("dataset_id")}
        if program["mission"].get("baseline_dataset_id"):
            dataset_ids.add(program["mission"]["baseline_dataset_id"])
        try:
            rows = self.repository.catalog(program["project_id"])
        except Exception:  # unknown -> conservative: assume a holdout exists
            return True
        known = {r["dataset_id"]: r for r in rows}
        if not dataset_ids or any(d not in known for d in dataset_ids):
            return True
        # holdout_available is False both for development-only and already-reserved holdouts;
        # a holdout reserved by this program still counts as existing.
        reserved_here = program["state"].get("confirmation_trial_job_id") is not None
        return reserved_here or any(known[d].get("holdout_available") for d in dataset_ids)

    def conclusion_allowed(self, program):
        """Campaign: honour an advisor conclusion only when no confirmation can follow, evidence exists
        and the mission's rigor floor is met (or rigor refusals have hit their cap)."""
        if not self._base_conclusion_allowed(program):
            return False
        return self._rigor_satisfied_or_exhausted(program)

    def _rigor_satisfied_or_exhausted(self, program):
        """Outstanding mission work blocks a conclusion while the program can still plan it; an item whose
        requirement-driven attempts are exhausted is reported as unmet instead. Without requirement-driven
        planning (e.g. classification_single), refusals are bounded by max_stagnant_proposals as before."""
        if not campaign.enabled(program):
            return True
        if not [i for i in requirements.outstanding_work(program) if not i.exhausted]:
            return True
        if self._requirement_planning_enabled(program):
            cycle = program["state"]["cycles"][-1] if program["state"].get("cycles") else None
            if cycle is not None and self._requirement_plan(program, cycle, room=self._fresh_room(program)) is not None:
                return False
        cap = program["mission"].get("max_stagnant_proposals", 5)
        return program["state"].get("rigor_refusals", 0) >= cap

    def _refuse_conclusion(self, program, proposed, fallback_effective, fallback_reason):
        """Route a refused conclusion: plan the missing rigor trial type when that is the blocker."""
        state = program["state"]
        if self._base_conclusion_allowed(program):
            missing = rigor.status(program)["missing"]
            state["rigor_refusals"] = state.get("rigor_refusals", 0) + 1
            state["rigor_feedback"] = missing
            state["phase"] = "plan"
            if self._requirement_planning_enabled(program):
                state["requirement_plan_due"] = "conclusion_refused"
            self.policy_event(
                program,
                proposed,
                "plan_missing_rigor_trial",
                "Rigor floor not met; plan the missing trial type",
                missing=missing,
                refusals=state["rigor_refusals"],
            )
            return
        state["phase"] = "scope" if fallback_effective == "pivot_question" else "plan"
        self.policy_event(program, proposed, fallback_effective, fallback_reason)

    def _base_conclusion_allowed(self, program):
        if not campaign.enabled(program):
            return True
        has_valid = any(
            t.get("result", {}).get("quality_status") in self.VALID_TRIAL_QUALITIES for t in campaign.trials(program)
        )
        if not has_valid:
            return False
        return bool(program["mission"].get("exploration_only", False)) or not self._has_confirmation_holdout(program)

    def finish(self, program, reason):
        self.repository.stop_children(program)
        state = program["state"]
        state.update(phase="finished", stop_reason=reason)
        state["report"] = self._build_report(program, reason, terminal_status="completed")
        self._terminal_save(program, "completed", lambda: self._log_finished(program, reason))

    def _terminal_save(self, program, status, after):
        """Inside tick() the terminal save is deferred until the manuscript is synthesised."""
        if program.get("_defer_terminal"):
            program["_pending_terminal"] = (status, after)
            return
        self._attach_manuscript_sync(program)
        self.repository.save(program, status=status, release=True)
        after()

    def _report_catalog(self, program):
        try:
            return self.repository.catalog(program["project_id"])
        except Exception:
            return []

    def _store_manuscript(self, program, out):
        report = program["state"].get("report")
        if report is None:
            return
        report["manuscript"] = out["manuscript"]
        report["validation"] = out["validation"]
        report["evidence_pack"] = out["evidence_pack"]

    def _attach_manuscript_sync(self, program):
        report = program["state"].get("report")
        if report is None:
            return
        try:
            pack = manuscript.build_evidence_pack(program, report, self._report_catalog(program))
            self._store_manuscript(program, manuscript.compose(pack))
        except Exception as exc:
            report["validation"] = {"error": type(exc).__name__}

    async def _attach_manuscript(self, program):
        report = program["state"].get("report")
        if report is None:
            return
        writer = getattr(self.advisor, "write_report", None)
        try:
            out = await asyncio.wait_for(
                manuscript.synthesize(program, report, self._report_catalog(program), writer), 420
            )
        except Exception as exc:
            logger.warning("Manuscript synthesis failed program=%s error=%s", program["program_id"], type(exc).__name__)
            self._attach_manuscript_sync(program)
            report.setdefault("validation", {})["writer_error"] = type(exc).__name__
            return
        self._store_manuscript(program, out)

    def _build_report(self, program, reason, *, terminal_status, blocked_reason=None):
        state = program["state"]
        experiments_attempted = sum(len(c["experiments"]) for c in state["cycles"])
        experiments_valid = sum(
            1
            for c in state["cycles"]
            for e in c["experiments"]
            if e.get("result", {}).get("quality_status") in {"valid_exploration", "valid_result"}
        )
        exploratory_cycles = [
            c
            for c in state["cycles"]
            if c.get("literature_outcome", {}).get("fallback") == "exploratory"
            or any(e.get("spec", {}).get("source_kind") == "exploratory" for e in c.get("experiments", []))
        ]
        if terminal_status == "blocked":
            conclusion = (
                f"Program blocked ({blocked_reason}) before completion; this partial report states no conclusion."
            )
            if blocked_reason == "no_dataset_for_reframed_question":
                conclusion = (
                    "The reframed question could not be studied empirically: its assessed literature allowed an "
                    f"exploratory study, but no registered dataset is available for it. {conclusion}"
                )
        else:
            conclusion = "See evidence and decisions; completion does not establish a novel contribution."
        exploratory_study = None
        if exploratory_cycles:
            supporting = list(
                dict.fromkeys(
                    pid
                    for c in exploratory_cycles
                    for pid in c.get("literature_outcome", {}).get("supporting_paper_ids", [])
                )
            )
            direct = list(
                dict.fromkeys(
                    pid
                    for c in exploratory_cycles
                    for pid in c.get("literature_outcome", {}).get("direct_paper_ids", [])
                )
            )
            label, disclaimer = exploratory_label_for(len(direct))
            exploratory_study = {
                "is_exploratory": True,
                "label": label,
                "cycles": [c["number"] for c in exploratory_cycles],
                "supporting_paper_ids": supporting,
                "direct_paper_ids": direct,
                "statement": disclaimer,
            }
            direct_note = f"Direct papers: {', '.join(direct)}. " if direct else ""
            conclusion = (
                f"{label}. {disclaimer} {direct_note}"
                f"Supporting papers used: {', '.join(supporting) or 'none recorded'}. {conclusion}"
            )
        lit_scope = manuscript.literature_scope(manuscript._literature(program))
        if lit_scope["no_target_dataset_paper"]:
            conclusion = (
                f"{conclusion} No assessed paper reported results on the target dataset; the supporting papers "
                f"({', '.join(lit_scope['other_dataset_paper_ids'])}) study the same method or property on other datasets."
            )
        rigor_status = rigor.status(program)
        if rigor_status["enforced"] and rigor_status["missing"]:
            conclusion = f"{conclusion} Unmet rigor items: {' '.join(rigor_status['missing'])}"
        premise_summary = premise.summary(state, objective=program["mission"].get("objective"))
        if premise_summary and premise_summary.get("user_statement"):
            # Never swallowed: a questionable/ill-posed objective leads the conclusion.
            conclusion = f"Premise assessment: {premise_summary['user_statement']} {conclusion}"
        return {
            "rigor": rigor_status,
            "rigor_unmet": rigor_status["missing"],
            "outstanding_work": rigor_status.get("outstanding_work", []),
            "final_test_performed": False
            if program["mission"].get("exploration_only")
            else bool(state.get("confirmation")),
            "objective": program["mission"]["objective"],
            "terminal_status": terminal_status,
            "blocked_reason": blocked_reason,
            "stop_reason": reason,
            "cycles": state["cycles"],
            "decisions": state["decisions"],
            "usage": state["usage"],
            "confirmation": state.get("confirmation"),
            "exploration_stop_reason": state.get("exploration_stop_reason"),
            "policy_events": state.get("policy_events", []),
            "conclusion": conclusion,
            "premise_assessment": premise_summary,
            "literature_scope": lit_scope,
            "is_exploratory": exploratory_study is not None,
            "exploratory_study": exploratory_study,
            "research_outcome": {
                "experiments_attempted": experiments_attempted,
                "experiments_valid": experiments_valid,
                "has_experimental_evidence": experiments_valid > 0,
            },
            "baseline_results": state.get("baseline_results", {}),
            "dataset_properties": state.get("dataset_properties", {}),
            "incumbents": state.get("incumbents", {}),
            "baseline_result": state.get("baseline_result"),
            "baseline_evaluation": state.get("baseline_result"),
        }

    def _log_finished(self, program, reason):
        state = program["state"]
        log_trace(
            "program_lifecycle",
            "finished",
            program_id=program["program_id"],
            project_id=program["project_id"],
            stop_reason=reason,
            cycles=len(state["cycles"]),
            decisions=len(state["decisions"]),
        )
        logger.info(
            "Research program finished program=%s stop_reason=%s cycles=%d decisions=%d",
            program["program_id"],
            reason,
            len(state["cycles"]),
            len(state["decisions"]),
        )

    def reserve(self, program, kind):
        limit = program["mission"].get(f"max_{kind}")
        if limit is not None and program["state"]["usage"][kind] >= limit:
            raise ProgramBudgetError(f"{kind}_budget_exhausted")
        program["state"]["usage"][kind] += 1
        self.repository.save(program)  # consumed even if a call crashes

    def policy_event(self, program, proposed, effective, reason, **evidence):
        event = {"proposed": proposed, "effective": effective, "reason": reason, **evidence}
        program["state"].setdefault("policy_events", []).append(event)
        log_trace(
            "program_policy",
            "decision",
            program_id=program["program_id"],
            effective=effective,
            reason=reason,
            job_id=evidence.get("job_id"),
        )

    def exhaust_budget(self, program, reason):
        if not campaign.enabled(program):
            self.finish(program, reason)
            return
        state = program["state"]
        state["exploration_stop_reason"] = reason
        # exploration_only: never open holdout, finish directly.
        if program["mission"].get("exploration_only", False):
            self.finish(program, reason)
            return
        candidate = campaign.confirmation_candidate(program)
        if candidate is None:
            self.finish(program, reason)
            return
        state["confirmation_trial_job_id"] = candidate["job_id"]
        state["phase"] = "confirm_dispatch"
        self.policy_event(
            program,
            "budget_exhausted",
            "confirm",
            reason,
            job_id=candidate["job_id"],
            dataset_id=candidate["dataset_id"],
            selection="Best validation in last nominated or latest valid protocol; no cross-dataset ranking",
        )
        self.repository.save(program, release=True)

    def reject_proposal(self, program, reason, proposed, *, next_phase="scope", **evidence):
        state = program["state"]
        state.pop("pending_dataset_plans", None)
        state["stagnant_proposals"] = state.get("stagnant_proposals", 0) + 1
        state["phase"] = next_phase
        self.policy_event(
            program, proposed, "pivot_question" if next_phase == "scope" else "replan", reason, **evidence
        )
        if not (campaign.enabled(program) and program["mission"].get("continue_on_failure", False)):
            if state["stagnant_proposals"] >= program["mission"]["max_stagnant_proposals"]:
                self.block(program, "research_stagnated")
                return
        self.repository.save(program, release=True)

    def literature_unproductive(self, program, cycle, reason, *, infrastructure_skip=False):
        state = program["state"]
        # Unlike rejected question wording, this streak spans different questions.
        # Infrastructure errors and retries exhausted are not scientific lack of progress.
        if not infrastructure_skip:
            count = state.get("unproductive_literature_cycles", 0) + 1
            state["unproductive_literature_cycles"] = count
        else:
            count = state.get("unproductive_literature_cycles", 0)
        cycle["literature_outcome"] = {
            **cycle.get("literature_outcome", {}),
            "outcome": "infrastructure_skipped" if infrastructure_skip else "unproductive",
            "reason": reason,
        }
        self.policy_event(
            program,
            "literature_wait",
            "pivot_question",
            reason,
            cycle=cycle["number"],
            unproductive_literature_cycles=count,
        )
        if not (campaign.enabled(program) and program["mission"].get("continue_on_failure", False)):
            if count >= program["mission"]["max_stagnant_proposals"]:
                self.block(program, "research_stagnated")
                return
        state["phase"] = "scope"
        self.repository.save(program, release=True)

    @staticmethod
    def _control_for_dataset(program, control_reference, dataset_id):
        """control_reference for one dataset of a multi-dataset design: a referenced trial on another dataset
        is replaced by its sibling (same plan identity) on this dataset, else by this dataset's baseline."""
        if not control_reference:
            return control_reference
        trials = campaign.trials(program)
        ref = rigor.control_trial({"ablation": {"control_reference": control_reference}}, trials)
        if ref is None or ref.get("dataset_id") == dataset_id:
            return control_reference

        def identity(t):
            return t.get("spec", {}).get("plan_identity") or t.get("identity")

        sibling = next(
            (
                t
                for t in trials
                if t.get("job_id")
                and t.get("dataset_id") == dataset_id
                and identity(ref)
                and identity(t) == identity(ref)
            ),
            None,
        )
        return sibling["job_id"] if sibling else "baseline"

    def _can_explore(self, program, cycle, plan=None, *, sibling=False):
        """Whether an exploratory trial may run in this cycle: exploration allowed, a catalog exists, and
        requirements.admits() admits the plan (without a plan: the cycle's free exploratory budget remains).
        Queued per-dataset siblings of an admitted design are admitted with it."""
        if not program["mission"].get("allow_exploratory", False):
            return False
        if not self.repository.catalog(program["project_id"]):
            return False
        if sibling:
            return True
        if plan is None:
            return requirements.free_designs_remaining(program, cycle) > 0
        return requirements.admits(program, plan, cycle)[0]

    @staticmethod
    def _cycle_grants_exploration(cycle):
        outcome = (cycle or {}).get("literature_outcome") or {}
        return outcome.get("fallback") == "exploratory" or outcome.get("category") == "productive"

    def _requirement_planning_enabled(self, program):
        """The service plans outstanding work itself only for campaign missions that allow exploratory
        classification_split trials (the templates are scikit-learn/xgboost designs)."""
        mission = program["mission"]
        return (
            campaign.enabled(program)
            and mission.get("allow_exploratory", False)
            and mission.get("experiment_schema_version") == "classification_split"
            and rigor.thresholds(mission) is not None
        )

    def _questions_left(self, program):
        limit = program["mission"].get("max_questions")
        return limit is None or program["state"]["usage"]["questions"] < limit

    def _fresh_room(self, program):
        """Room of a continuation cycle (None: use the current cycle's room)."""
        cycle = program["state"]["cycles"][-1] if program["state"].get("cycles") else {"experiments": []}
        current = requirements.budget_room(program, cycle)
        if current is None or current > 0 or not self._questions_left(program):
            return None
        limit = program["mission"].get("max_experiments")
        left = None if limit is None else limit - program["state"]["usage"]["experiments"]
        per_q = program["mission"].get("experiments_per_question")
        rooms = [r for r in (left, per_q) if r is not None]
        return min(rooms) if rooms else None

    def _requirement_plan(self, program, cycle, *, prefer=None, room=None):
        """(plan, item, record) for the top plannable outstanding item in this cycle, or None."""
        if not self._requirement_planning_enabled(program):
            return None
        if cycle is None or not self._cycle_grants_exploration(cycle):
            return None
        available = [d["dataset_id"] for d in self._report_catalog(program)]
        built = requirements.requirement_plan(program, available, prefer=prefer, cycle=cycle, room=room)
        if built is None:
            return None
        values, item, record = built
        plan = ResearchPlan.model_validate(values)
        identity = self._plan_identity(program, plan)
        if plan.trial_kind != "analysis" and any(
            e.get("identity") == identity and e.get("dataset_id") in requirements.plan_targets(plan)
            for c in program["state"]["cycles"]
            for e in c["experiments"]
        ):
            return None
        return plan, item, record

    @staticmethod
    def _plan_identity(program, plan):
        if plan.trial_kind == "analysis":
            return sha256(canonical_json(plan.model_dump(mode="json")))
        where = {"dataset_ids": plan.dataset_ids} if plan.dataset_ids else {"dataset_id": plan.dataset_id}
        if plan.gap_id:
            return sha256(
                canonical_json(
                    {
                        "source_kind": "gap_backed",
                        **where,
                        "gap_id": plan.gap_id,
                        "hypothesis": signature(plan.hypothesis),
                        "method": signature(plan.method_description),
                    }
                )
            )
        return sha256(
            canonical_json(
                {
                    "source_kind": "exploratory",
                    "program_id": program["program_id"],
                    **where,
                    "hypothesis": signature(plan.hypothesis),
                    "method": signature(plan.method_description),
                }
            )
        )

    def _announce_requirement_plan(self, program, trigger, item, plan, record, **evidence):
        self.policy_event(
            program,
            trigger,
            "requirement_driven_plan",
            f"Outstanding {item.kind} work planned by the service: {item.reason}",
            item=item.as_dict(),
            trial_kind=plan.trial_kind,
            method_family=plan.method_family,
            dataset_ids=requirements.plan_targets(plan),
            template=record.get("template"),
            **evidence,
        )

    def _outstanding_feedback(self, program, items, prefix):
        """rigor_feedback naming the outstanding work when the service cannot plan it itself."""
        open_items = [i for i in items if i.plannable]
        text = (
            f"{prefix} Outstanding mission work: {requirements.describe(open_items)}. Plan one of these items "
            "(trial_kind, method_family and dataset_ids as listed); do not re-propose the question."
        )
        program["state"]["rigor_feedback"] = text
        return text

    def _open_continuation_cycle(self, program, trigger):
        """A repeated/out-of-scope question while outstanding work remains and the current cycle is full: continue
        the mission's work in a new cycle that inherits the latest assessed literature (no new search)."""
        state = program["state"]
        if not (self._requirement_planning_enabled(program) and self._questions_left(program)):
            return False
        source = next((c for c in reversed(state["cycles"]) if self._cycle_grants_exploration(c)), None)
        if source is None:
            return False
        number = len(state["cycles"]) + 1
        cycle = {
            "number": number,
            "premise_reframe": False,
            "requirement_continuation": True,
            "inherited_literature_from_cycle": source["number"],
            "literature_context": copy.deepcopy(source.get("literature_context", {})),
            "rationale": f"Continuation of cycle {source['number']}: outstanding mission requirements remain.",
            "review_job_id": source.get("review_job_id"),
            "experiments": [],
            "literature_outcome": {
                **copy.deepcopy(source.get("literature_outcome", {})),
                "inherited_from_cycle": source["number"],
            },
        }
        for key in ("report_version_id", "gaps", "literature_limitations", "graph_evidence"):
            if key in source:
                cycle[key] = copy.deepcopy(source[key])
        built = self._requirement_plan(program, cycle)
        if built is None:
            return False
        _plan, item, _record = built
        cycle["question"] = (
            f"Continuation of cycle {source['number']} (cycle {number}) for outstanding mission work: {item.reason}"
        )[:1000]
        state["cycles"].append(cycle)
        state["usage"]["questions"] += 1
        state["stagnant_proposals"] = 0
        state["phase"] = "plan"
        state["requirement_plan_due"] = trigger
        self.policy_event(
            program,
            trigger,
            "requirement_continuation_cycle",
            "Outstanding mission work remains and the question was not new; the work continues in a "
            "new cycle inheriting the assessed literature of an earlier cycle",
            cycle=number,
            inherited_from_cycle=source["number"],
            item=item.as_dict(),
        )
        return True

    def _exploratory_eligibility(self, program, cycle, result):
        """Owner policy (2026-10-02): explore on assessed literature whose coverage gate
        was unmet, when direct >= 1 OR supporting >= min_supporting_for_exploratory.

        The reason code ``insufficient_literature_evidence`` replaced
        ``insufficient_supporting_evidence``; no code reads either value.
        """
        diagnostics = result.get("diagnostics") or cycle.get("literature_outcome", {}).get("diagnostics") or {}
        evidence = screening_evidence(diagnostics)
        if not evidence["assessed"] and diagnostics.get("last_assessed_screening"):
            # A later repair pass that sent nothing to the judge must not hide an assessed one.
            evidence = screening_evidence(diagnostics["last_assessed_screening"])
        required = program["mission"].get("min_supporting_for_exploratory", 2)
        decision = {**evidence, "min_supporting": required, "eligible": False}
        if not program["mission"].get("allow_exploratory", False):
            decision["reason"] = "allow_exploratory_disabled"
        elif not evidence["assessed"]:
            decision["reason"] = "literature_not_assessed"
        elif evidence["coverage_gate_met"] is True:
            decision["reason"] = "coverage_gate_met"
        elif evidence["direct_count"] < 1 and evidence["supporting_count"] < required:
            decision["reason"] = "insufficient_literature_evidence"
        elif not self._can_explore(program, cycle):
            decision["reason"] = "catalog_empty_or_cycle_limit"
        elif evidence["direct_count"] >= 1:
            decision.update(eligible=True, reason="direct_present_gate_unmet")
        else:
            decision.update(eligible=True, reason="zero_direct_with_sufficient_supporting")
        return decision

    def _after_literature_blocked(self, program, cycle, result):
        """Unified decision after literature fails: retry → explore → unproductive/block.

        Centralises the three separate paths that previously existed in
        literature_wait and retry_literature so that 429-exhausted and
        unproductive searches can still fall through to exploratory trials.
        """
        outcome = result.get("outcome")
        blocked = result.get("blocked", "literature_did_not_complete")
        job_status = result.get("job_status")

        # A reframed question whose literature the judge assessed is not a configuration failure:
        # its unmet search may still fall through to the exploratory decision below.
        reframe_assessed = (
            outcome == "permanent_failure"
            and self._is_reframe_cycle(program, cycle)
            and self._exploratory_eligibility(program, cycle, result)["assessed"]
        )

        # 0. Fatal configuration errors, authentication failures, cancelled jobs, and manual review requirements block immediately.
        if (
            job_status == "cancelled"
            or blocked in {"job_cancelled", "cancelled", "literature_requires_review"}
            or (outcome == "permanent_failure" and not reframe_assessed)
        ):
            self.block(program, blocked)
            return

        # 1. Retry if transient and retries remain.
        retries_exhausted = False
        if outcome == "retryable_failure":
            retries = cycle.get("literature_retries", 0)
            if retries < program["mission"].get("max_literature_retries", 2):
                self._do_retry_literature(program, cycle)
                return
            retries_exhausted = True
            cycle["literature_outcome"] = {**cycle.get("literature_outcome", {}), "retries_exhausted": True}
            log_trace(
                "program_literature",
                "retries_exhausted",
                program_id=program["program_id"],
                project_id=program["project_id"],
                cycle=cycle["number"],
                retries=retries,
            )
            logger.warning(
                "Literature retries exhausted for program=%s cycle=%d",
                program["program_id"],
                cycle["number"],
            )

        # 2. Explore ONLY if eligible search failure (unproductive or retries exhausted)
        # AND the judge assessed the literature, the coverage gate was unmet, and
        # direct >= 1 or supporting >= min_supporting_for_exploratory.
        is_explorable_failure = (
            outcome in {"unproductive", "retryable_failure"} or blocked == "no_eligible_gap" or reframe_assessed
        )
        eligibility = None
        if is_explorable_failure and campaign.enabled(program):
            eligibility = self._exploratory_eligibility(program, cycle, result)
            cycle["literature_outcome"] = {
                **cycle.get("literature_outcome", {}),
                "exploratory_eligibility": eligibility,
            }
            self.policy_event(
                program,
                "literature_wait",
                "plan_exploratory" if eligibility["eligible"] else "no_exploration",
                f"Exploratory eligibility: {eligibility['reason']}",
                cycle=cycle["number"],
                direct_count=eligibility["direct_count"],
                supporting_count=eligibility["supporting_count"],
                min_supporting=eligibility["min_supporting"],
                assessed=eligibility["assessed"],
                coverage_gate_met=eligibility["coverage_gate_met"],
            )
        if eligibility and not eligibility["eligible"] and self._is_reframe_cycle(program, cycle):
            # The reframed question has enough assessed literature to explore, but nothing to explore it on.
            evidence_ok = (
                eligibility["assessed"]
                and eligibility["coverage_gate_met"] is not True
                and (
                    eligibility["direct_count"] >= 1 or eligibility["supporting_count"] >= eligibility["min_supporting"]
                )
            )
            if evidence_ok and program["mission"].get("allow_exploratory", False) and not self._report_catalog(program):
                self.policy_event(
                    program,
                    "literature_wait",
                    "block",
                    "Reframed question eligible for exploratory study but no registered dataset exists",
                    cycle=cycle["number"],
                    reason_code="no_dataset_for_reframed_question",
                )
                self.block(program, "no_dataset_for_reframed_question")
                return
        if eligibility and eligibility["eligible"]:
            lit_outcome = dict(cycle.get("literature_outcome", {}))
            category = lit_outcome.get("category") or result.get("category")
            reason = lit_outcome.get("reason") or result.get("reason")
            if not category:
                category, reason = classify_literature_category(
                    status=result, gaps=cycle.get("gaps", []), blocked=blocked
                )
            label, _disclaimer = exploratory_label_for(eligibility["direct_count"])
            lit_outcome.update(
                category=category,
                reason=reason,
                fallback="exploratory",
                fallback_reason=f"Literature unviable ({category}: {blocked}); exploratory trial permitted",
                is_exploratory=True,
                exploratory_label=label,
                supporting_paper_ids=eligibility["supporting_paper_ids"],
                direct_paper_ids=eligibility["direct_paper_ids"],
            )
            cycle["literature_outcome"] = lit_outcome
            cycle.setdefault("gaps", [])
            cycle.setdefault("literature_limitations", [f"Literature unviable: {category} ({blocked})"])
            program["state"]["phase"] = "plan"
            self.policy_event(
                program,
                "literature_wait",
                "plan_exploratory",
                f"Literature unviable ({category}: {blocked}); proceeding to exploratory planning",
                cycle=cycle["number"],
            )
            self.repository.save(program, release=True)
            return

        # 3. Fall back to unproductive / block.
        # Exhausted provider retries are reported as such (campaign.md: "hết retry" blocks with its
        # own reason); a single failed attempt and an exhausted retry budget are different events.
        if campaign.enabled(program) and program["mission"].get("continue_on_failure", False):
            infrastructure = outcome in {"retryable_failure", None}
            if retries_exhausted:
                reason = f"Literature retries exhausted ({blocked}); skipped to continue campaign"
            else:
                reason = f"Literature blocked ({blocked}); skipped to continue campaign"
            self.literature_unproductive(program, cycle, reason, infrastructure_skip=infrastructure)
            return
        if outcome == "unproductive":
            # campaign.md: a search without suitable papers or a completed review without an eligible
            # gap pivots the question and counts toward ``research_stagnated``; it is not an
            # infrastructure block. (Lost in the 7a46991 refactor; restored 2026-10-12.)
            self.literature_unproductive(program, cycle, f"Literature unproductive ({blocked}); pivoting question")
            return
        self.block(program, "literature_retries_exhausted" if retries_exhausted else blocked)

    def _do_retry_literature(self, program, cycle):
        """Schedule one more literature retry with exponential backoff."""
        cycle.setdefault("review_job_history", []).append(cycle["review_job_id"])
        retries = cycle.get("literature_retries", 0) + 1
        cycle["literature_retries"] = retries
        # A new child ID avoids replaying a terminal graph checkpoint. The
        # question, cycle and advisor budget stay unchanged; dispatch is idempotent.
        cycle["review_job_id"] = (
            f"job_{sha256(program['program_id'] + ':' + str(cycle['number']) + ':retry:' + str(retries))[:32]}"
        )
        program["state"]["phase"] = "literature_dispatch"
        delay = min(60 * 2 ** (retries - 1), 900)
        self.policy_event(
            program,
            "literature_wait",
            "retry_same_question",
            "Transient literature infrastructure failure",
            cycle=cycle["number"],
            retry=retries,
            delay_seconds=delay,
        )
        self.repository.save(program, release=True, delay=delay)

    def retry_literature(self, program, cycle):
        """Handle retryable literature failure; delegates to unified fallback."""
        retries = cycle.get("literature_retries", 0)
        if retries >= program["mission"].get("max_literature_retries", 2):
            # Retries exhausted — fall through to explore/unproductive/block.
            self._after_literature_blocked(
                program, cycle, {"blocked": "literature_retries_exhausted", "outcome": "retryable_failure"}
            )
            return
        self._do_retry_literature(program, cycle)

    async def _ensure_premise(self, program):
        """Premise check of the objective, once per program, before the first question."""
        state = program["state"]
        if "premise_assessment" in state or not callable(getattr(self.advisor, "premise", None)):
            return
        try:
            assessment = (await self.ask(program, "premise")).model_dump()
        except ProgramBudgetError:
            raise
        except Exception as exc:
            error = type(exc).__name__
            state["premise_check_error"] = error
            if premise.is_output_contract_error(exc):
                # The model answered but its assessment broke the contract (e.g. a non-sound status
                # without the stated result or reframe): degrade to questionable, never fail the program.
                state["premise_assessment"] = premise.degraded_assessment(error)
                state["premise_queries"] = []
                self.policy_event(
                    program,
                    "premise_check",
                    "premise_degraded_questionable",
                    f"Premise check output did not satisfy the assessment contract ({error}); "
                    "recorded as questionable without a stated result or reframe",
                )
                return
            # Provider, configuration or network failure: not a property of the objective. Leave the
            # premise unassessed for now and retry on a later scope tick (bounded), so a launch or
            # transient failure does not permanently skip the check.
            attempts = state["premise_check_attempts"] = state.get("premise_check_attempts", 0) + 1
            if attempts < premise.MAX_PREMISE_ATTEMPTS:
                self.policy_event(
                    program,
                    "premise_check",
                    "premise_retry_pending",
                    f"Premise check failed: {error}; retried on the next attempt",
                    attempt=attempts,
                )
                raise
            state["premise_assessment"] = None
            self.policy_event(
                program, "premise_check", "premise_unassessed", f"Premise check failed: {error}", attempt=attempts
            )
            return
        state["premise_assessment"] = assessment
        state["premise_queries"] = premise.premise_queries(assessment.get("core_concepts"))
        status = assessment["premise_status"]
        if status != "sound" and not assessment.get("assessment_degraded"):
            self.policy_event(
                program,
                "question",
                "reframe_question",
                f"Premise assessed as {status}; the first question is the reframe linked to the stated result(s)",
                premise_status=status,
                known_results=len(assessment.get("known_theoretical_results") or []),
                suggested_reframe=assessment.get("suggested_reframe"),
                reframe_link=assessment.get("reframe_link"),
            )

    def _invalidate_multi_family_selection(self, program, trial):
        """A main/ablation trial whose final model spans several estimator families (e.g. it fits two
        families and keeps the inner-CV winner) is not evidence for any single family: it is excluded
        from rigor, statistics and incumbents, and the advisor is told why."""
        selection = rigor.multi_family_selection(trial)
        if not selection or trial["result"].get("quality_status") not in rigor.VALID_QUALITIES:
            return
        trial["multi_family_selection"] = selection
        trial["result"]["original_quality_status"] = trial["result"]["quality_status"]
        trial["result"]["quality_status"] = rigor.MULTI_FAMILY_QUALITY
        feedback = (
            f"Trial {trial.get('job_id')} is invalid ({rigor.MULTI_FAMILY_QUALITY}): its final model spans the "
            f"estimator families {', '.join(selection['observed_families'])}"
            + (f" (the fitted model was {selection['selected_family']})" if selection.get("selected_family") else "")
            + ". A main or ablation trial must evaluate exactly one estimator family; evaluate each family in its "
            "own trial (an explicit voting/stacking ensemble must be declared as such in method_family)."
        )
        program["state"]["rigor_feedback"] = feedback
        self.policy_event(
            program,
            "experiment_result",
            rigor.MULTI_FAMILY_QUALITY,
            feedback,
            job_id=trial.get("job_id"),
            dataset_id=trial.get("dataset_id"),
            observed_families=selection["observed_families"],
            selected_family=selection.get("selected_family"),
        )

    def _is_reframe_cycle(self, program, cycle):
        """The cycle studies the premise reframe of a questionable/ill-posed objective."""
        assessment = program["state"].get("premise_assessment") or {}
        if assessment.get("premise_status") in (None, "sound"):
            return False
        if "premise_reframe" in cycle:
            return bool(cycle["premise_reframe"])
        reframe = (assessment.get("suggested_reframe") or "")[:1000]
        return bool(reframe) and cycle.get("question") == reframe

    def _premise_reframe_proposal(self, program):
        """First cycle of a questionable/ill-posed objective studies the advisor's linked reframe."""
        state = program["state"]
        assessment = state.get("premise_assessment") or {}
        if (
            state["cycles"]
            or assessment.get("premise_status") in (None, "sound")
            or len((assessment.get("suggested_reframe") or "").strip()) < 15
        ):
            return None
        return QuestionProposal(
            question=assessment["suggested_reframe"][:1000],
            question_type=assessment.get("reframe_question_type"),
            rationale=(
                f"Premise assessed as {assessment['premise_status']}: {assessment.get('explanation')} "
                f"Reframe link: {assessment.get('reframe_link')}"
            )[:3000],
            within_mission=True,
        )

    def _absorb_premise_evidence(self, program, cycle, report):
        """Keep premise-search papers and flag (never delete) claims conflicting with a stated result."""
        state = program["state"]
        evidence = report.get("premise_evidence")
        if evidence and not state.get("premise_evidence"):
            state["premise_evidence"] = evidence
            cycle["premise_evidence_status"] = evidence.get("status")
        flags = premise.flag_claim_conflicts(report.get("claims") or [], state.get("premise_assessment"))
        cycle["premise_claim_flags"] = flags
        if flags:
            self.policy_event(
                program,
                "literature_wait",
                "flag_claims",
                "Extracted claims assert a combination a stated premise result marks as incompatible",
                cycle=cycle["number"],
                claim_ids=[f["claim_id"] for f in flags],
            )

    def packet(self, program):
        state = program["state"]
        cycle = state["cycles"][-1] if state["cycles"] else {}
        evidence = []
        catalog = self.repository.catalog(program["project_id"])
        from src.experiments.design_analysis import KNOWN_ESTIMATORS

        evidence.extend(d["dataset_id"] for d in catalog)
        for c in state.get("cycles", []):
            if c.get("report_version_id"):
                evidence.append(c["report_version_id"])
                evidence.extend(g["gap_id"] for g in c.get("gaps", []))
            for trial in c.get("experiments", []):
                if trial.get("job_id"):
                    evidence.append(trial["job_id"])
        if cycle.get("graph_evidence"):
            ge = cycle["graph_evidence"]
            if ge.get("graph_version_id"):
                evidence.append(ge["graph_version_id"])
            for ent in ge.get("entities", []):
                if isinstance(ent, dict) and ent.get("entity_id"):
                    evidence.append(ent["entity_id"])
        evidence = list(dict.fromkeys(evidence))
        is_exploratory = cycle.get("literature_outcome", {}).get("fallback") == "exploratory"
        prior_cycles_summary = [
            {
                "cycle": c.get("number"),
                "question": c.get("question"),
                "experiments_count": len(c.get("experiments", [])),
                "literature_outcome": c.get("literature_outcome", {}).get("outcome"),
            }
            for c in state["cycles"][:-1]
        ]
        return {
            "mission": program["mission"],
            "question": cycle.get("question"),
            "current_cycle_context": {
                "cycle_number": cycle.get("number"),
                "question": cycle.get("question"),
                "is_exploratory_fallback": is_exploratory,
                "is_exploratory": is_exploratory,
                **(
                    {
                        "exploratory_label": cycle.get("literature_outcome", {}).get("exploratory_label")
                        or EXPLORATORY_LABEL,
                        "exploratory_disclaimer": exploratory_label_for(
                            len(cycle.get("literature_outcome", {}).get("direct_paper_ids", []))
                        )[1],
                        "supporting_paper_ids": cycle.get("literature_outcome", {}).get("supporting_paper_ids", []),
                        "direct_paper_ids": cycle.get("literature_outcome", {}).get("direct_paper_ids", []),
                    }
                    if is_exploratory
                    else {}
                ),
                "literature_status": {
                    "category": cycle.get("literature_outcome", {}).get("category", "unspecified"),
                    "outcome": cycle.get("literature_outcome", {}).get("outcome"),
                    "reason": cycle.get("literature_outcome", {}).get("reason")
                    or cycle.get("literature_outcome", {}).get("fallback_reason"),
                    "fallback": cycle.get("literature_outcome", {}).get("fallback"),
                    "fallback_reason": cycle.get("literature_outcome", {}).get("fallback_reason"),
                },
                "prior_cycles": prior_cycles_summary,
                "plan_repair_feedback": cycle.get("plan_repair_feedback"),
            },
            "gaps": cycle.get("gaps", []),
            "literature_limitations": cycle.get("literature_limitations", []),
            "graph_evidence": cycle.get("graph_evidence"),
            "datasets": catalog,
            "runtime_estimators": sorted(KNOWN_ESTIMATORS),
            "baseline_results": state.get("baseline_results", {}),
            "dataset_properties": state.get("dataset_properties", {}),
            "incumbents": state.get("incumbents", {}),
            "baseline_result": state.get("baseline_result"),
            "incumbent_model": get_current_incumbent(state),
            "latest_trial_comparison": state.get("latest_trial_comparison"),
            "baseline_specification": (
                state.get("baseline_result", {}).get("baseline_specification")
                or get_baseline_specification("nearest_centroid")
            ),
            "cycles": [
                {
                    "question": c["question"],
                    "literature_outcome": c.get("literature_outcome"),
                    "experiments": [
                        {
                            "job_id": t.get("job_id"),
                            "dataset_id": t["dataset_id"],
                            "source_kind": t.get("spec", {}).get("source_kind", "gap_backed"),
                            "hypothesis": t["spec"]["hypothesis"],
                            "method_description": t["spec"]["method_description"],
                            "expected_observation": t.get("expected_observation", ""),
                            "next_discriminating_test": t.get("next_discriminating_test", ""),
                            "ablation": t.get("ablation")
                            or {
                                "control_reference": t.get("spec", {}).get("control_reference"),
                                "manipulated_factor": t.get("spec", {}).get("manipulated_factor"),
                                "controlled_factors": t.get("spec", {}).get("controlled_factors", []),
                                "falsification_criteria": t.get("spec", {}).get("falsification_criteria"),
                            },
                            "incumbent_comparison": t.get("incumbent_comparison"),
                            "multi_family_selection": t.get("multi_family_selection"),
                            "attribution_audit": t.get("attribution_audit")
                            or compute_attribution_audit(
                                resolve_trial_baseline(t, state),
                                t.get("result", {}).get("rounds", []),
                            ),
                            "result": {k: v for k, v in t.get("result", {}).items() if k != "rounds"},
                            "rounds": [
                                {k: v for k, v in r.items() if k not in {"code", "executions"}}
                                for r in t.get("result", {}).get("rounds", [])
                            ],
                        }
                        for t in c["experiments"]
                    ],
                }
                for c in state["cycles"]
            ],
            "decisions": state["decisions"],
            "available_evidence_ids": evidence,
            "usage": state["usage"],
            "policy_events": state.get("policy_events", [])[-20:],
            "completion_policy": program["mission"].get("completion_policy", "advisor"),
            "rigor_status": {
                k: v
                for k, v in rigor.status(program).items()
                if k in {"enforced", "met", "missing", "families", "comparison_coverage"}
            },
            "outstanding_work": [i.as_dict() for i in requirements.outstanding_work(program)],
            "rigor_feedback": state.get("rigor_feedback"),
            "premise_assessment": state.get("premise_assessment"),
        }

    async def ask(self, program, method):
        self.reserve(program, "advisor_calls")
        start_time = monotonic()
        log_trace(
            "program_advisor",
            "call_started",
            program_id=program["program_id"],
            project_id=program["project_id"],
            method=method,
        )
        try:
            with bind_log_context(job_id=program["program_id"], project_id=program["project_id"]):
                result = await asyncio.wait_for(getattr(self.advisor, method)(self.packet(program)), 120)
            latency_ms = (monotonic() - start_time) * 1000
            log_trace(
                "program_advisor",
                "call_completed",
                program_id=program["program_id"],
                project_id=program["project_id"],
                method=method,
                latency_ms=latency_ms,
            )
            logger.info(
                "Research advisor call completed program=%s method=%s in %.2fs",
                program["program_id"],
                method,
                latency_ms / 1000,
            )
            return result
        except Exception as exc:
            latency_ms = (monotonic() - start_time) * 1000
            log_trace(
                "program_advisor",
                "call_failed",
                status="error",
                program_id=program["program_id"],
                project_id=program["project_id"],
                method=method,
                error_type=type(exc).__name__,
                latency_ms=latency_ms,
            )
            logger.warning(
                "Research advisor call failed program=%s method=%s error=%s",
                program["program_id"],
                method,
                type(exc).__name__,
            )
            raise

    def record(self, program, proposal):
        ids = set(self.packet(program)["available_evidence_ids"])
        if not proposal.evidence_ids or not set(proposal.evidence_ids) <= ids:
            raise ValueError("Decision cites missing or foreign evidence")
        program["state"]["decisions"].append(proposal.model_dump())

    def block(self, program, reason):
        if reason == "research_stagnated" and campaign.enabled(program) and self._base_conclusion_allowed(program):
            if rigor.thresholds(program["mission"]) is not None and not [
                i for i in requirements.outstanding_work(program) if not i.exhausted
            ]:
                self.policy_event(
                    program,
                    "research_stagnated",
                    "finish",
                    "requirements_complete: no outstanding mission work remains and the advisor "
                    "proposed no new admissible work",
                )
                self.finish(program, "requirements_complete")
                return
            self.policy_event(program, "research_stagnated", "finish", "stagnated_with_valid_evidence_no_confirmation")
            self.finish(program, "research_stagnated_with_evidence")
            return
        program["state"]["blocked_reason"] = reason
        program["state"]["report"] = self._build_report(
            program, f"blocked:{reason}", terminal_status="blocked", blocked_reason=reason
        )
        self._terminal_save(program, "resource_blocked", lambda: self._log_blocked(program, reason))

    def _log_blocked(self, program, reason):
        log_trace(
            "program_lifecycle",
            "blocked",
            program_id=program["program_id"],
            project_id=program["project_id"],
            reason=reason,
        )
        logger.warning(
            "Research program blocked program=%s reason=%s",
            program["program_id"],
            reason,
        )

    # ---------------------------------------------------------------- planning

    async def _repair_repeated_conclusion(self, program, cycle, plan):
        """Ask again (bounded) when the advisor repeats an earlier conclusion and no requirement work exists."""
        state = program["state"]
        max_repairs = 2
        while plan.action == "conclude" and cycle.get("plan_repairs", 0) < max_repairs:
            if self._requirement_plan(program, cycle) is not None:
                break  # the conclusion is refused and the outstanding work is planned instead
            prior_conclusions = [
                d["reason"].strip().lower() for d in state.get("decisions", []) if d.get("action") == "conclude"
            ]
            curr_reason = plan.reason.strip().lower()
            is_repeated = any(
                prev_c in curr_reason or curr_reason in prev_c or prev_c[:80] == curr_reason[:80]
                for prev_c in prior_conclusions
            )
            if not is_repeated:
                break
            max_adv = program["mission"].get("max_advisor_calls")
            if max_adv is not None and state["usage"]["advisor_calls"] >= max_adv:
                break

            cycle["plan_repairs"] = cycle.get("plan_repairs", 0) + 1
            logger.warning(
                "Advisor proposed conclusion repeated prior cycle reasoning; requesting repair (attempt %d/%d) program=%s",
                cycle["plan_repairs"],
                max_repairs,
                program["program_id"],
            )
            self.policy_event(
                program,
                "conclude",
                "repair_plan",
                f"Advisor conclusion repeated prior cycle reasoning; requesting plan repair {cycle['plan_repairs']}/{max_repairs}",
            )
            cycle["plan_repair_feedback"] = (
                f"The proposed conclusion repeated the conclusion of an earlier cycle ('{plan.reason[:150]}...'). "
                f"This is Cycle {cycle['number']} with question '{cycle.get('question')}'. "
                f"Under budget policy, you MUST formulate a concrete exploratory hypothesis and choose action='experiment' "
                f"to test an alternative model family or representation using available catalog datasets (e.g. testing Random Forest, SVM, or PCA with controlled ablation against the incumbent). "
                f"Do NOT choose 'conclude' or repeat prior conclusions."
            )
            plan = await self.ask(program, "plan")
        return plan

    def _screen_plan(self, program, cycle, plan):
        """None when the advisor's plan may proceed (with its admission reason), else the refusal."""
        mission = program["mission"]
        if plan.action == "conclude":
            if campaign.enabled(program) and not self.conclusion_allowed(program):
                return {"code": "conclusion_refused", "message": "Conclusion refused: outstanding mission work"}
            return None
        if plan.action == "pivot_question":
            if campaign.enabled(program) and self._requirement_plan(program, cycle) is not None:
                return {
                    "code": "pivot_with_outstanding_work",
                    "message": "Question pivot proposed while outstanding mission work can be planned",
                }
            return None
        if plan.action != "experiment":
            return None
        allowed, reason = requirements.admits(program, plan, cycle)
        if not allowed:
            return {"code": reason.split(":", 1)[0], "message": reason}
        if plan.trial_kind == "analysis":
            return {"admission": reason} if plan.dataset_id or plan.dataset_ids else None
        if plan.gap_id:
            gap = next((g for g in cycle.get("gaps", []) if g["gap_id"] == plan.gap_id), None)
            if gap is None:
                return {"code": "unknown_gap_id", "message": "unknown_gap_id"}
            if gap.get("verification_status") != "not_refuted_by_counter_search":
                return {"code": "gap_not_eligible", "message": "gap_not_eligible"}
        else:
            granted = cycle.get("literature_outcome", {}).get("fallback") == "exploratory"
            if not (
                campaign.enabled(program)
                and granted
                and mission.get("allow_exploratory", False)
                and self._report_catalog(program)
            ):
                return {"code": "exploratory_not_granted", "message": "exploratory_not_permitted"}
        identity = self._plan_identity(program, plan)
        targets = requirements.plan_targets(plan)
        if any(
            e["identity"] == identity and e.get("dataset_id") in targets
            for c in program["state"]["cycles"]
            for e in c["experiments"]
        ):
            return {"code": "repeated_hypothesis_and_method", "message": "repeated_hypothesis_and_method"}
        return {"admission": reason}

    def _legacy_refusal(self, program, cycle, plan, problem):
        """A refused advisor plan that the service cannot replace with requirement work. True = tick handled."""
        state, code = program["state"], problem["code"]
        if code == "conclusion_refused":
            self.record(program, plan)
            self._refuse_conclusion(program, "conclude", "pivot_question", "Continue literature search within budget")
            self.repository.save(program, release=True)
            return True
        if code == "pivot_with_outstanding_work":
            self.record(program, plan)
            state["phase"] = "scope"
            return False
        if code in {"tuning_cap", "method_family_required"}:
            refusal = problem["message"]
            refusal = refusal.split(": ", 1)[1] if code == "method_family_required" else refusal
            state.pop("pending_dataset_plans", None)
            state["rigor_feedback"] = refusal
            self.policy_event(
                program,
                "experiment",
                "analysis_required",
                refusal,
                dataset_id=plan.dataset_id,
                method_family=plan.method_family,
            )
            # Each refusal costs the advisor call that proposed it; repeated refusals also
            # count as stagnation so the loop is bounded even without an advisor budget.
            state["tuning_refusals"] = state.get("tuning_refusals", 0) + 1
            if state["tuning_refusals"] >= program["mission"].get("max_stagnant_proposals", 5):
                state["tuning_refusals"] = 0
                self.reject_proposal(program, "tuning_cap_repeated", plan.model_dump())
                return True
            self.repository.save(program, release=True)
            return True
        if code == "multi_dataset_budget_exceeded":
            self.reject_proposal(program, code, plan.model_dump())
            return True
        self.record(program, plan)
        if not campaign.enabled(program):
            self.finish(program, "exploratory_not_permitted" if code.startswith("exploratory_not_") else code)
            return True
        if code == "exploratory_not_permitted":
            items = [i for i in requirements.outstanding_work(program) if i.plannable]
            # Without requirement planning, the advisor keeps planning only for uncovered compare_families cells
            # (as before the refactor); other refusals pivot the question.
            if any(i.rigor_item == "compare_families" for i in items):
                text = self._outstanding_feedback(
                    program,
                    items,
                    "exploratory_not_permitted: this cycle's free exploratory designs are used and "
                    "the plan addresses no outstanding requirement.",
                )
                missing = {}
                for i in items:
                    if i.kind == "coverage" and i.rigor_item == "compare_families":
                        missing.setdefault(i.family, []).append(i.dataset_id)
                self.reject_proposal(
                    program,
                    "exploratory_not_permitted",
                    plan.model_dump(),
                    next_phase="plan",
                    outstanding=[i.as_dict() for i in items],
                    feedback=text,
                    **({"missing_compare_families": missing} if missing else {}),
                )
                return True
        self.reject_proposal(
            program, "exploratory_not_permitted" if code == "exploratory_not_granted" else code, plan.model_dump()
        )
        return True

    def _requirement_fallback(self, program, cycle, plan, problem):
        """Replace a refused advisor proposal by the service's plan for the top outstanding item."""
        code = problem["code"]
        targets = requirements.plan_targets(plan) if plan.action == "experiment" else []
        prefer = None
        if code == "tuning_cap":
            prefer = lambda i: i.kind == "analysis" and i.dataset_id in targets  # noqa: E731
        built = self._requirement_plan(program, cycle, prefer=prefer)
        if built is None:
            return None
        if code in {"tuning_cap", "method_family_required"}:
            program["state"]["rigor_feedback"] = problem["message"]
            self.policy_event(
                program,
                "experiment",
                "analysis_required",
                problem["message"],
                dataset_id=plan.dataset_id,
                method_family=plan.method_family,
            )
        elif code == "conclusion_refused":
            state = program["state"]
            state["rigor_refusals"] = state.get("rigor_refusals", 0) + 1
            self.policy_event(
                program,
                "conclude",
                "plan_missing_rigor_trial",
                "Outstanding mission work; the service plans it",
                refusals=state["rigor_refusals"],
            )
        else:
            self.policy_event(
                program,
                plan.action,
                "replan",
                problem["message"],
                proposed_plan={
                    k: v
                    for k, v in plan.model_dump().items()
                    if k in {"action", "trial_kind", "method_family", "dataset_id", "dataset_ids", "control_reference"}
                },
            )
        new_plan, item, record = built
        self._announce_requirement_plan(program, code, item, new_plan, record)
        return new_plan, item, record

    async def _plan_phase(self, program, cycle):
        """One planning step: a queued sibling, a due requirement plan, or the advisor's plan screened by
        requirements.admits(). Returns True when the step already saved or ended the program."""
        state, mission = program["state"], program["mission"]
        pending = state.get("pending_dataset_plans", [])
        queued_plan = bool(pending)
        admission, requirement = None, None
        trigger = state.pop("requirement_plan_due", None)
        if queued_plan:
            plan = ResearchPlan.model_validate(pending.pop(0))
            carried = state.get("pending_admission") or {}
            admission, requirement = carried.get("admission"), carried.get("requirement")
            if not pending:
                state.pop("pending_admission", None)
        else:
            state.pop("pending_admission", None)
            plan = None
            if trigger:
                built = self._requirement_plan(program, cycle)
                if built is not None:
                    plan, item, requirement = built
                    self._announce_requirement_plan(program, trigger, item, plan, requirement)
            if plan is None:
                plan = await self.ask(program, "plan")
                plan = await self._repair_repeated_conclusion(program, cycle, plan)
        cycle.pop("plan_repair_feedback", None)
        if not queued_plan:
            if requirement is None:
                problem = self._screen_plan(program, cycle, plan)
                if problem and "code" in problem:
                    built = self._requirement_fallback(program, cycle, plan, problem)
                    if built is None:
                        return self._legacy_refusal(program, cycle, plan, problem)
                    plan, _item, requirement = built
                elif problem:
                    admission = problem["admission"]
            if requirement is not None:
                allowed, admission = requirements.admits(program, plan, cycle)
                if not allowed:  # defensive: a requirement plan always addresses its item within budget
                    raise ValueError(f"Requirement plan not admitted: {admission}")
            if admission is not None:
                admission = {
                    "kind": requirements.admission_kind(admission),
                    "reason": admission,
                    "addresses": [i.key for i in requirements.addressed_items(program, plan)],
                }
        if plan.action != "experiment":
            self.record(program, plan)
            if plan.action == "conclude":
                self.finish(program, "advisor_conclusion")
                return True
            if plan.action == "wait_resource":
                if campaign.enabled(program) and mission.get("continue_on_failure", False):
                    log_trace(
                        "program_plan",
                        "wait_resource_skipped",
                        program_id=program["program_id"],
                        project_id=program["project_id"],
                        reason=plan.reason,
                    )
                    state["phase"] = "scope"
                    self.policy_event(
                        program, "wait_resource", "pivot_question", f"Skipping wait_resource: {plan.reason}"
                    )
                    self.repository.save(program, release=True)
                    return True
                self.block(program, plan.reason)
                return True
            state["phase"] = "scope"
            return False
        if not queued_plan:
            selected = list(dict.fromkeys(plan.dataset_ids)) or [plan.dataset_id]
            if plan.dataset_ids:
                for dataset_id in selected:
                    self.repository.dataset(program["project_id"], dataset_id)
            # A control on another dataset is not a control: every dataset uses its own sibling of the
            # referenced design, else its baseline.
            controls = {d: self._control_for_dataset(program, plan.control_reference, d) for d in selected}
            changed = {d: c for d, c in controls.items() if c != plan.control_reference}
            if changed:
                self.policy_event(
                    program,
                    "experiment",
                    "control_reference_per_dataset",
                    "A control on another dataset is not a control; each dataset uses its own "
                    "sibling of the referenced design, else its baseline",
                    proposed_control_reference=plan.control_reference,
                    resolved=changed,
                )
            if plan.dataset_ids:
                state["pending_dataset_plans"] = [
                    plan.model_copy(update={"dataset_id": d, "control_reference": controls[d]}).model_dump(mode="json")
                    for d in selected[1:]
                ]
                if state["pending_dataset_plans"]:
                    state["pending_admission"] = {"admission": admission, "requirement": requirement}
            plan = plan.model_copy(update={"dataset_id": selected[0], "control_reference": controls[selected[0]]})
        state.pop("tuning_refusals", None)
        trial_extra = {"admission": admission} if admission else {}
        if requirement is not None:
            record = dict(requirement)
            if record.get("kind") in {"coverage", "repetition"} and record.get("family"):
                record.update(
                    dataset_id=plan.dataset_id,
                    key=f"{record['kind']}:{rigor._family_key(record['family'])}:{plan.dataset_id}",
                )
            trial_extra["requirement"] = record
        if plan.trial_kind == "analysis":
            from src.research_programs.dataset_properties import rotation_probe

            if not plan.dataset_id:
                raise ValueError("Dataset analysis requires dataset_id")
            self.record(program, plan)
            self.reserve(program, "experiments")
            data = self.repository.dataset(program["project_id"], plan.dataset_id)
            properties = _safe_properties(data)
            if mission.get("enable_rotation_probe") and properties.get("status") != "unavailable":
                try:
                    properties["rotation_probe"] = await asyncio.to_thread(rotation_probe, data)
                except Exception as exc:  # noqa: BLE001 - analysis is optional evidence
                    properties["rotation_probe"] = {"status": "unavailable", "reason": type(exc).__name__}
            state.setdefault("dataset_properties", {})[plan.dataset_id] = properties
            cycle["experiments"].append(
                {
                    "job_id": f"analysis:{program['program_id']}:{state['usage']['experiments']}",
                    "dataset_id": plan.dataset_id,
                    "trial_kind": "analysis",
                    "identity": self._plan_identity(program, plan),
                    "spec": {
                        "mode": "explore",
                        "hypothesis": plan.hypothesis,
                        "method_description": plan.method_description,
                    },
                    "result": {"quality_status": "analysis_completed", "properties": properties},
                    **trial_extra,
                }
            )
            state.pop("rigor_feedback", None)
            state["stagnant_proposals"] = 0
            state["phase"] = "plan"
            self.repository.save(program, release=True)
            return True
        self.record(program, plan)
        common = dict(
            schema_version=mission.get("experiment_schema_version", "classification_single"),
            runtime_profile=mission.get(
                "runtime_profile",
                "cpu_ml" if mission.get("experiment_schema_version") == "classification_split" else "cpu_stdlib",
            ),
            candidate_interface=mission.get(
                "candidate_interface",
                "fit_predict_split"
                if mission.get("experiment_schema_version") == "classification_split"
                else "predict_single",
            ),
            program_id=program["program_id"],
            mode="explore",
            hypothesis=plan.hypothesis,
            method_description=plan.method_description,
            max_rounds=mission["experiment_rounds"],
            min_improvement=mission["min_improvement"],
            baseline=mission.get("baseline", "nearest_centroid"),
            fit_timeout_seconds=mission.get("fit_timeout_seconds", 60),
            predict_timeout_seconds=mission.get("predict_timeout_seconds", 30),
            probe_timeout_seconds=mission.get("probe_timeout_seconds", 15),
            control_reference=plan.control_reference,
            manipulated_factor=plan.manipulated_factor,
            controlled_factors=plan.controlled_factors,
            falsification_criteria=plan.falsification_criteria,
            cv_folds=rigor.planned_cv_folds(program, plan),
        )
        identity = self._plan_identity(program, plan)
        if plan.gap_id:
            dataset = self.repository.dataset(program["project_id"], plan.dataset_id)
            spec = ExperimentRequest(
                source_kind="gap_backed",
                idea_provenance="literature_grounded",
                report_version_id=cycle["report_version_id"],
                gap_id=plan.gap_id,
                plan_identity=identity,
                dataset=dataset,
                **common,
            )
        else:
            if not plan.dataset_id:
                raise ValueError("Exploratory experiment requires dataset_id")
            if not plan.hypothesis or not plan.method_description:
                raise ValueError("Exploratory experiment requires hypothesis and method_description")
            dataset = self.repository.dataset(program["project_id"], plan.dataset_id)
            spec = ExperimentRequest(
                source_kind="exploratory",
                idea_provenance=(
                    requirements.REQUIREMENT_PROVENANCE if requirement is not None else "autonomous_exploratory"
                ),
                plan_identity=identity,
                dataset=dataset,
                **common,
            )
        if any(
            e["identity"] == identity and e.get("dataset_id") == plan.dataset_id
            for c in state["cycles"]
            for e in c["experiments"]
        ):
            if campaign.enabled(program):
                self.reject_proposal(program, "repeated_hypothesis_and_method", plan.model_dump())
                return True
            self.finish(program, "repeated_hypothesis_and_method")
            return True
        self.reserve(program, "experiments")
        cycle["experiments"].append(
            {
                "identity": identity,
                "dataset_id": plan.dataset_id,
                "spec": spec.model_dump(mode="json"),
                "reason": plan.reason,
                "baseline_differentiation": plan.baseline_differentiation,
                "expected_observation": plan.expected_observation,
                "next_discriminating_test": plan.next_discriminating_test,
                "ablation": {
                    "control_reference": plan.control_reference,
                    "manipulated_factor": plan.manipulated_factor,
                    "controlled_factors": plan.controlled_factors,
                    "falsification_criteria": plan.falsification_criteria,
                },
                "key": f"{program['program_id']}:experiment:{state['usage']['experiments']}",
                "method_family": plan.method_family,
                "trial_kind": plan.trial_kind or "main",
                # Whether the kind was declared (an undeclared kind may be inferred as an ablation).
                "trial_kind_declared": bool(plan.trial_kind),
                **trial_extra,
            }
        )
        state.pop("rigor_feedback", None)
        if spec.source_kind == "exploratory":
            # Kept beside the spec, not inside ExperimentRequest, so the
            # child job's input hash and idempotent replay are unchanged.
            cycle["experiments"][-1].update(
                is_exploratory=True,
                exploratory_label=cycle["literature_outcome"].get("exploratory_label") or EXPLORATORY_LABEL,
                supporting_paper_ids=cycle["literature_outcome"].get("supporting_paper_ids", []),
                direct_paper_ids=cycle["literature_outcome"].get("direct_paper_ids", []),
            )
        if campaign.enabled(program):
            cycle["experiments"][-1]["spec"].pop("dataset")
        state["stagnant_proposals"] = 0
        state["phase"] = "experiment_dispatch"
        log_trace(
            "program_experiment",
            "planned",
            program_id=program["program_id"],
            project_id=program["project_id"],
            gap_id=plan.gap_id or "exploratory",
            dataset_id=plan.dataset_id,
        )
        logger.info(
            "Planned experiment program=%s gap=%s dataset=%s",
            program["program_id"],
            plan.gap_id or "exploratory",
            plan.dataset_id,
        )
        return False

    async def tick(self, program):
        program["_defer_terminal"] = True
        try:
            await self._tick(program)
        finally:
            program.pop("_defer_terminal", None)
            pending = program.pop("_pending_terminal", None)
            if pending:
                await self._attach_manuscript(program)
                self.repository.save(program, status=pending[0], release=True)
                pending[1]()

    async def _tick(self, program):
        state, mission = program["state"], program["mission"]
        if (
            mission.get("max_days") is not None
            and program.get("deadline")
            and datetime.fromisoformat(program["deadline"]) <= datetime.now(UTC)
        ):
            self.finish(program, "deadline_reached")
            return
        if state["phase"] == "decide" and state.get("pending_dataset_plans"):
            state["phase"] = "plan"
        phase = state["phase"]
        cycle = state["cycles"][-1] if state["cycles"] else None
        if campaign.enabled(program) and phase in {"scope", "plan", "decide"}:
            for kind in ("experiments", "advisor_calls"):
                limit = mission.get(f"max_{kind}")
                if limit is not None and state["usage"][kind] >= limit:
                    self.exhaust_budget(program, f"{kind}_budget_exhausted")
                    return
            if phase == "plan" and len(cycle["experiments"]) >= mission["experiments_per_question"]:
                state.pop("pending_dataset_plans", None)
                state.pop("pending_admission", None)
                state.pop("requirement_plan_due", None)
                state["phase"] = "scope"
                self.policy_event(program, "plan", "pivot_question", "experiments_per_question_reached")
                self.repository.save(program, release=True)
                return
        logger.info("Ticking research program program=%s phase=%s", program["program_id"], phase)
        log_trace(
            "program_lifecycle",
            "tick_started",
            program_id=program["program_id"],
            project_id=program["project_id"],
            phase=phase,
            revision=program.get("revision"),
        )
        if phase == "baseline":
            dataset_ids = list(
                dict.fromkeys(
                    ([mission["baseline_dataset_id"]] if mission.get("baseline_dataset_id") else [])
                    + mission.get("baseline_dataset_ids", [])
                )
            )
            results = state.setdefault("baseline_results", {})
            if state.get("baseline_result") and dataset_ids:
                results.setdefault(dataset_ids[0], state["baseline_result"])
            dataset_id = next((d for d in dataset_ids if d not in results), None)
            if not dataset_id:
                # No baseline requested or already completed; proceed to scope.
                state["phase"] = "scope"
            else:
                dataset_values = self.repository.dataset(program["project_id"], dataset_id)
                baseline_type = mission.get("baseline", "nearest_centroid")
                is_split_runner = mission.get("experiment_schema_version") == "classification_split"
                if is_split_runner:
                    from src.research_programs.baseline import run_baseline_development_v2

                    result = await run_baseline_development_v2(
                        dataset_values,
                        baseline_type=baseline_type,
                        fit_timeout=mission.get("fit_timeout_seconds", 60),
                        predict_timeout=mission.get("predict_timeout_seconds", 30),
                        probe_budget=mission.get("probe_timeout_seconds", 15),
                    )
                else:
                    from src.research_programs.baseline import run_baseline_development

                    result = run_baseline_development(dataset_values, baseline_type=baseline_type)
                results[dataset_id] = result
                if dataset_id == dataset_ids[0]:
                    state["baseline_result"] = result
                    state["baseline_evaluation"] = result
                    state["baseline_dataset_id"] = dataset_id
                if mission.get("baseline_dataset_ids"):
                    # Multi-dataset missions only; optional host analysis never blocks the baseline.
                    state["per_dataset_incumbents"] = True
                    state.setdefault("dataset_properties", {})[dataset_id] = _safe_properties(dataset_values)
                base_acc = result.get("validation_metrics", {}).get("accuracy")
                state.setdefault("incumbent_score", base_acc)
                state.setdefault("incumbent_job_id", "baseline")
                state.setdefault(
                    "incumbent_model",
                    {
                        "job_id": "baseline",
                        "score": base_acc,
                        "description": f"Registered baseline ({baseline_type})",
                        "hypothesis": "Baseline classification without drift adaptation",
                        "method_description": f"Standardized {baseline_type} fit on training split",
                    },
                )
                state["phase"] = "scope" if len(results) == len(dataset_ids) else "baseline"
                log_trace(
                    "program_lifecycle",
                    "baseline_completed",
                    program_id=program["program_id"],
                    project_id=program["project_id"],
                    dataset_id=dataset_id,
                    accuracy=result["validation_metrics"]["accuracy"],
                )
                logger.info(
                    "Baseline completed program=%s dataset=%s accuracy=%.4f",
                    program["program_id"],
                    dataset_id,
                    result["validation_metrics"]["accuracy"],
                )
        elif phase == "scope":
            if mission.get("max_questions") is not None and state["usage"]["questions"] >= mission["max_questions"]:
                raise ProgramBudgetError("questions_budget_exhausted")
            if campaign.enabled(program) and cycle is not None and self._requirement_plan(program, cycle) is not None:
                # Outstanding mission work fits the current cycle: plan it instead of opening a new question.
                state["phase"] = "plan"
                state["requirement_plan_due"] = "scope_with_outstanding_work"
                self.policy_event(
                    program,
                    "scope",
                    "continue_cycle",
                    "Outstanding mission work can be planned in the current cycle",
                    cycle=cycle["number"],
                )
                self.repository.save(program, release=True)
                return
            await self._ensure_premise(program)
            reframe = self._premise_reframe_proposal(program)
            proposal = reframe or await self.ask(program, "question")
            if not proposal.within_mission:
                if campaign.enabled(program):
                    if self._open_continuation_cycle(program, "no_in_scope_question"):
                        self.repository.save(program, release=True)
                        return
                    self.reject_proposal(program, "no_in_scope_question", proposal.model_dump())
                    return
                self.finish(program, "no_in_scope_question")
                return
            if signature(proposal.question) in {signature(c["question"]) for c in state["cycles"]}:
                if campaign.enabled(program):
                    if self._open_continuation_cycle(program, "repeated_question"):
                        self.repository.save(program, release=True)
                        return
                    self.reject_proposal(program, "repeated_question", proposal.question)
                    return
                self.finish(program, "repeated_question")
                return
            number = len(state["cycles"]) + 1
            # The mission objective's own wording fixes the question type: a mechanism objective (how/why a
            # factor affects a method) stays a mechanism cycle even when the advisor rewrote the question as
            # a head-to-head comparison or typed it 'comparative'. Otherwise the advisor's structured type is
            # used, else the deterministic classifier; screening still treats any question carrying an
            # explicit comparison cue as comparative.
            objective_type = classify_question_type(mission.get("objective") or "")
            advisor_type = getattr(proposal, "question_type", None)
            cycle_type = advisor_type or classify_question_type(proposal.question)
            if objective_type == "mechanism" and cycle_type != "mechanism":
                self.policy_event(
                    program,
                    "question",
                    "objective_question_type",
                    "Objective is a mechanism question; the cycle keeps that type over the advisor's",
                    cycle=number,
                    objective_question_type=objective_type,
                    advisor_question_type=advisor_type,
                    proposal_question_type=cycle_type,
                )
                cycle_type = "mechanism"
            lit_ctx = {
                "domain_terms": mission.get("literature_domain_terms") or proposal.domain_terms,
                "question_type": cycle_type,
            }
            if mission.get("literature_method_terms"):
                lit_ctx["method_terms"] = mission["literature_method_terms"]
            if mission.get("literature_min_embedding_score") is not None:
                lit_ctx["min_embedding_score"] = mission["literature_min_embedding_score"]
            if mission.get("literature_required_supporting") is not None:
                lit_ctx["required_supporting"] = mission["literature_required_supporting"]
            if state.get("premise_queries") and not state.get("premise_evidence"):
                assessment = state.get("premise_assessment") or {}
                lit_ctx["premise_queries"] = list(state["premise_queries"])
                lit_ctx["premise_concepts"] = list(assessment.get("core_concepts") or [])
            cycle = {
                "number": number,
                "question": proposal.question,
                "premise_reframe": reframe is not None,
                "literature_context": lit_ctx,
                "rationale": proposal.rationale,
                "review_job_id": f"job_{sha256(program['program_id'] + ':' + str(number))[:32]}",
                "experiments": [],
            }
            state["cycles"].append(cycle)
            state["stagnant_proposals"] = 0
            state["usage"]["questions"] += 1
            state["phase"] = "literature_dispatch"
            log_trace(
                "program_lifecycle",
                "cycle_started",
                program_id=program["program_id"],
                project_id=program["project_id"],
                cycle=number,
                question=proposal.question[:100],
            )
            logger.info(
                "Started new research cycle program=%s cycle=%d question=%s",
                program["program_id"],
                number,
                proposal.question[:80],
            )
        elif phase == "literature_dispatch":
            lit_ctx = cycle.setdefault("literature_context", {})
            for key in ("screening_mode", "screening_top_k"):
                if mission.get(f"literature_{key}") is not None:
                    lit_ctx[key] = mission[f"literature_{key}"]
            if mission.get("literature_method_terms") and "method_terms" not in lit_ctx:
                lit_ctx["method_terms"] = mission["literature_method_terms"]
            if mission.get("literature_min_embedding_score") is not None and "min_embedding_score" not in lit_ctx:
                lit_ctx["min_embedding_score"] = mission["literature_min_embedding_score"]
            if mission.get("literature_required_supporting") is not None and "required_supporting" not in lit_ctx:
                lit_ctx["required_supporting"] = mission["literature_required_supporting"]
            self.repository.dispatch(program, lambda: self.literature.submit(program, cycle))
            state["phase"] = "literature_wait"
            log_trace(
                "program_literature",
                "dispatched",
                program_id=program["program_id"],
                project_id=program["project_id"],
                cycle=cycle["number"],
                review_job_id=cycle.get("review_job_id"),
            )
            logger.info(
                "Dispatched literature review program=%s cycle=%d job_id=%s",
                program["program_id"],
                cycle["number"],
                cycle.get("review_job_id"),
            )
        elif phase == "literature_wait":
            result = self.literature.result(program, cycle)
            if result is None:
                self.repository.save(program, release=True, delay=10)
                return
            if result.get("blocked"):
                # Premise evidence from a failed/blocked review is kept; there are no claims to flag.
                self._absorb_premise_evidence(program, cycle, {"premise_evidence": result.get("premise_evidence")})
                # The adapter classified the full job status (error text, source health, screening
                # diagnostics); re-classifying this summary, which lacks them, fell through to the
                # infrastructure default and mislabelled an assessed-but-unmet screening.
                category, reason = result.get("category"), result.get("reason")
                if not category:
                    category, reason = classify_literature_category(
                        status=result,
                        gaps=cycle.get("gaps", []),
                        blocked=result.get("blocked"),
                    )
                cycle["literature_outcome"] = {
                    k: result[k] for k in ("blocked", "outcome", "job_status", "diagnostics") if k in result
                }
                cycle["literature_outcome"]["category"] = category
                cycle["literature_outcome"]["reason"] = reason
                if campaign.enabled(program):
                    self._after_literature_blocked(program, cycle, result)
                    return
                self.block(program, result["blocked"])
                return
            report = result["report"]
            self._absorb_premise_evidence(program, cycle, report)
            cycle.update(
                report_version_id=result["report_version_id"],
                gaps=report.get("potential_gaps", []),
                literature_limitations=report.get("source_warnings", []),
            )
            if campaign.enabled(program):
                if not any(g.get("verification_status") == "not_refuted_by_counter_search" for g in cycle["gaps"]):
                    category, reason = classify_literature_category(
                        status=result,
                        gaps=cycle["gaps"],
                        blocked="no_eligible_gap",
                    )
                    # Successful review but no eligible gap — try exploratory.
                    cycle["literature_outcome"] = {
                        "blocked": "no_eligible_gap",
                        "outcome": "unproductive",
                        "category": category,
                        "reason": reason,
                        "report_version_id": result["report_version_id"],
                        "diagnostics": result.get("diagnostics", {}),
                    }
                    self._after_literature_blocked(
                        program,
                        cycle,
                        {
                            "blocked": "no_eligible_gap",
                            "outcome": "unproductive",
                            "category": category,
                            "reason": reason,
                            "report_version_id": result["report_version_id"],
                            "diagnostics": result.get("diagnostics", {}),
                        },
                    )
                    return
                state["unproductive_literature_cycles"] = 0
                cycle["literature_outcome"] = {
                    "category": "productive",
                    "outcome": "productive",
                    "reason": "Found unrefuted empirical research gap",
                    "report_version_id": result["report_version_id"],
                }
            state["phase"] = "plan"
            log_trace(
                "program_literature",
                "completed",
                program_id=program["program_id"],
                project_id=program["project_id"],
                cycle=cycle["number"],
                report_version_id=result["report_version_id"],
                gaps_count=len(report.get("potential_gaps", [])),
            )
            logger.info(
                "Literature review completed program=%s version=%s gaps=%d",
                program["program_id"],
                result["report_version_id"],
                len(report.get("potential_gaps", [])),
            )
        elif phase == "plan":
            if await self._plan_phase(program, cycle):
                return
        elif phase == "experiment_dispatch":
            trial = cycle["experiments"][-1]
            values = trial["spec"]
            if "dataset" not in values:
                values = values | {"dataset": self.repository.dataset(program["project_id"], trial["dataset_id"])}
            response = self.repository.dispatch(
                program,
                lambda: self.experiments.enqueue(
                    project_id=program["project_id"],
                    actor_id=program["requested_by"],
                    spec=ExperimentRequest.model_validate(values),
                    idempotency_key=trial["key"],
                ),
            )
            trial["job_id"] = response["job_id"]
            state["phase"] = "experiment_wait"
            log_trace(
                "program_experiment",
                "enqueued",
                program_id=program["program_id"],
                project_id=program["project_id"],
                job_id=trial["job_id"],
                gap_id=trial["spec"].get("gap_id") or "exploratory",
            )
            logger.info("Enqueued child experiment program=%s job_id=%s", program["program_id"], trial["job_id"])
        elif phase == "experiment_wait":
            trial = cycle["experiments"][-1]
            result = self.experiments.get(project_id=program["project_id"], job_id=trial["job_id"])
            if result is None:
                if campaign.enabled(program) and program["mission"].get("continue_on_failure", False):
                    log_trace(
                        "program_experiment",
                        "child_missing_skipped",
                        program_id=program["program_id"],
                        project_id=program["project_id"],
                        job_id=trial["job_id"],
                        error="experiment_child_missing",
                    )
                    logger.warning(
                        "Child experiment missing program=%s job_id=%s; skipping to continue campaign",
                        program["program_id"],
                        trial["job_id"],
                    )
                    trial["result"] = {"quality_status": "infrastructure_failure", "error": "experiment_child_missing"}
                    state["phase"] = "plan"
                    self.repository.save(program, release=True)
                    return
                self.block(program, "experiment_child_missing")
                return
            if result["status"] in {"queued", "running"}:
                self.repository.save(program, release=True, delay=10)
                return
            trial["result"] = campaign.compact_result(result["state"]) if campaign.enabled(program) else result["state"]
            if result["status"] != "completed":
                if campaign.enabled(program) and program["mission"].get("continue_on_failure", False):
                    log_trace(
                        "program_experiment",
                        "failed_skipped",
                        program_id=program["program_id"],
                        project_id=program["project_id"],
                        job_id=trial["job_id"],
                        error=result.get("error") or "experiment_infrastructure_failure",
                    )
                    logger.warning(
                        "Child experiment failed program=%s job_id=%s; skipping to continue campaign",
                        program["program_id"],
                        trial["job_id"],
                    )
                    trial["result"] = {
                        "quality_status": "infrastructure_failure",
                        "error": str(result.get("error") or "experiment_infrastructure_failure"),
                        "rounds": [],
                    }
                    state["phase"] = "plan"
                    self.repository.save(program, release=True)
                    return
                self.block(program, "experiment_infrastructure_failure")
                return
            state["phase"] = "decide"
            self._invalidate_multi_family_selection(program, trial)
            baseline_score = resolve_trial_baseline(trial, state)
            audit = compute_attribution_audit(baseline_score, trial["result"].get("rounds", []))
            trial["attribution_audit"] = audit

            # Incumbent tracking & falsification evaluation
            current_incumbent = get_current_incumbent(state, trial.get("dataset_id"))
            incumbent_score = current_incumbent.get("score")
            trial_score = audit.get("best_score")
            if trial_score is None:
                trial_score = (trial.get("result", {}).get("metrics") or {}).get("mean")

            is_valid_exploration = (
                trial["result"].get("quality_status") == "valid_exploration"
                and not trial["result"].get("protocol_violation")
                and not trial.get("protocol_violation")
            )

            ref_baseline = baseline_score
            if ref_baseline is None:
                local_base = state.get("baseline_results", {}).get(trial.get("dataset_id"), {})
                base_metrics = (
                    local_base if state.get("per_dataset_incumbents") else state.get("baseline_result") or {}
                ).get("validation_metrics", {})
                ref_baseline = (
                    base_metrics.get("accuracy")
                    if isinstance(base_metrics, dict)
                    else (state.get("baseline_result") or {}).get("accuracy")
                )

            ref_hypothesis = ref_baseline
            control_ref = trial.get("spec", {}).get("control_reference")
            if control_ref and control_ref != "baseline":
                if control_ref == current_incumbent.get("job_id"):
                    ref_hypothesis = incumbent_score
                else:
                    for c in state.get("cycles", []):
                        for exp in c.get("experiments", []):
                            if exp.get("job_id") == control_ref:
                                ref_hypothesis = (exp.get("result", {}).get("metrics") or {}).get("mean")

            comparison = {
                "candidate_score": trial_score,
                "baseline_score": ref_baseline,
                "incumbent_score": incumbent_score,
                "incumbent_job_id": current_incumbent.get("job_id"),
                "delta_vs_baseline": (trial_score - ref_baseline)
                if (trial_score is not None and ref_baseline is not None)
                else None,
                "delta_vs_incumbent": (trial_score - incumbent_score)
                if (trial_score is not None and incumbent_score is not None)
                else None,
                "beat_baseline": (trial_score > ref_baseline)
                if (trial_score is not None and ref_baseline is not None)
                else False,
                "beat_incumbent": False,
                "hypothesis_status": "inconclusive",
                "hypothesis_reason": "",
            }

            if is_valid_exploration and trial_score is not None:
                if incumbent_score is None or trial_score > incumbent_score:
                    comparison["beat_incumbent"] = True
                    state["incumbent_score"] = trial_score
                    state["incumbent_job_id"] = trial["job_id"]
                    state["incumbent_model"] = {
                        "job_id": trial["job_id"],
                        "score": trial_score,
                        "hypothesis": trial["spec"].get("hypothesis"),
                        "method_description": trial["spec"].get("method_description"),
                        "rounds": len(trial["result"].get("rounds", [])),
                        "cycle": cycle.get("number"),
                    }
                    state.setdefault("incumbents", {})[trial["dataset_id"]] = dict(state["incumbent_model"])
                    state["nominated_job_id"] = trial["job_id"]
                    logger.info(
                        "New incumbent model established: %s score=%.4f (%s vs old incumbent %s)",
                        trial["job_id"],
                        trial_score,
                        f"{trial_score - incumbent_score:+.4f}" if incumbent_score is not None else "n/a",
                        current_incumbent.get("job_id"),
                    )
                else:
                    comparison["beat_incumbent"] = False
                    logger.info(
                        "Candidate %s score=%.4f failed to beat incumbent %s (%.4f). Incumbent retained.",
                        trial["job_id"],
                        trial_score,
                        current_incumbent.get("job_id"),
                        incumbent_score,
                    )

            result_dict = trial.get("result", {})
            best_rnd_num = result_dict.get("best_round")
            all_rounds = result_dict.get("rounds", [])
            executed_round = (
                next((r for r in all_rounds if r.get("round") == best_rnd_num), None)
                if best_rnd_num is not None
                else (all_rounds[-1] if all_rounds else None)
            )

            hyp_eval = self.evaluate_hypothesis(
                hypothesis=trial["spec"].get("hypothesis", ""),
                planned_method=trial["spec"].get("method_description"),
                candidate_score=trial_score,
                baseline_score=ref_hypothesis,
                is_valid=is_valid_exploration,
                min_improvement=float(trial["spec"].get("min_improvement", 0.01) or 0.01),
                executed_round=executed_round,
            )
            comparison["hypothesis_status"] = hyp_eval["status"]
            comparison["hypothesis_reason"] = hyp_eval["reason"]
            trial["incumbent_comparison"] = comparison
            state["latest_trial_comparison"] = comparison

            log_trace(
                "attribution_audit",
                "evaluated",
                program_id=program["program_id"],
                project_id=program["project_id"],
                job_id=trial["job_id"],
                audit_status=audit.get("audit_status", "evaluated"),
                risk_level=audit.get("risk_level", "no_spike_detected"),
                has_attribution_risk=audit["has_attribution_risk"],
                causation_verified=False,
                baseline_score=round(audit["baseline_score"], 4) if audit["baseline_score"] is not None else None,
                round_1_score=round(audit["round_1_score"], 4) if audit["round_1_score"] is not None else None,
                best_score=round(audit["best_score"], 4) if audit["best_score"] is not None else None,
                round_1_gain=audit["round_1_gain"],
                best_gain=audit["best_gain"],
            )
            if audit["has_attribution_risk"]:
                logger.warning(
                    "ATTRIBUTION RISK DETECTED in program %s job_id=%s: %s",
                    program["program_id"],
                    trial["job_id"],
                    audit["warning"],
                )
            log_trace(
                "program_experiment",
                "completed",
                program_id=program["program_id"],
                project_id=program["project_id"],
                job_id=trial["job_id"],
                quality_status=trial["result"].get("quality_status"),
            )
            logger.info(
                "Child experiment completed program=%s job_id=%s quality_status=%s",
                program["program_id"],
                trial["job_id"],
                trial["result"].get("quality_status"),
            )
        elif phase == "decide":
            decision = await self.ask(program, "decide")
            self.record(program, decision)
            if decision.action == "conclude":
                if campaign.enabled(program) and not self.conclusion_allowed(program):
                    self._refuse_conclusion(
                        program, "conclude", "pivot_hypothesis", "Continue exploration within budget"
                    )
                    self.repository.save(program, release=True)
                    return
                self.finish(program, "advisor_conclusion")
                return
            if decision.action == "wait_resource":
                if campaign.enabled(program) and program["mission"].get("continue_on_failure", False):
                    log_trace(
                        "program_decide",
                        "wait_resource_skipped",
                        program_id=program["program_id"],
                        project_id=program["project_id"],
                        reason=decision.reason,
                    )
                    state["phase"] = "plan"
                    self.policy_event(
                        program, "wait_resource", "pivot_hypothesis", f"Skipping wait_resource: {decision.reason}"
                    )
                    self.repository.save(program, release=True)
                    return
                self.block(program, decision.reason)
                return
            if decision.action == "confirm":
                trial = cycle["experiments"][-1]
                if (
                    trial["result"].get("quality_status") != "valid_exploration"
                    or trial["result"].get("protocol_violation")
                    or trial.get("protocol_violation")
                ):
                    raise ValueError("Cannot confirm an invalid exploration")
                comp = trial.get("incumbent_comparison") or {}
                if campaign.enabled(program):
                    if (
                        comp.get("beat_incumbent") is False
                        and state.get("incumbent_job_id")
                        and state.get("incumbent_job_id") != trial["job_id"]
                        and state.get("incumbent_job_id") != "baseline"
                    ):
                        inc_id = state.get("incumbent_job_id")
                        inc_score = comp.get("incumbent_score") if comp.get("incumbent_score") is not None else 0.0
                        cand_score = comp.get("candidate_score") if comp.get("candidate_score") is not None else 0.0
                        logger.warning(
                            "Trial %s (score=%.4f) did not beat incumbent %s (score=%.4f). Retaining incumbent as nominated.",
                            trial["job_id"],
                            cand_score,
                            inc_id,
                            inc_score,
                        )
                        self.policy_event(
                            program,
                            "confirm",
                            "retain_incumbent",
                            f"Candidate {trial['job_id']} ({cand_score:.4f}) <= incumbent ({inc_score:.4f}); retaining incumbent {inc_id}.",
                            job_id=trial["job_id"],
                        )
                        state["phase"] = "plan"
                        self.repository.save(program, release=True)
                        return
                    state["nominated_job_id"] = trial["job_id"]
                    state["phase"] = "plan"
                    self.policy_event(
                        program,
                        "confirm",
                        "nominate_and_continue",
                        "Holdout remains closed until exploration budget ends",
                        job_id=trial["job_id"],
                    )
                    self.repository.save(program, release=True)
                    return
                if program["mission"].get("exploration_only", False):
                    # exploration_only: nominate but never open holdout.
                    state["nominated_job_id"] = trial["job_id"]
                    state["phase"] = "plan"
                    self.policy_event(
                        program,
                        "confirm",
                        "nominate_exploration_only",
                        "exploration_only policy: holdout will not be opened",
                        job_id=trial["job_id"],
                    )
                    self.repository.save(program, release=True)
                    return
                state["phase"] = "confirm_dispatch"
            elif decision.action == "pivot_question":
                if campaign.enabled(program) and self._requirement_plan(program, cycle) is not None:
                    state["phase"] = "plan"
                    state["requirement_plan_due"] = "pivot_with_outstanding_work"
                    self.policy_event(
                        program,
                        "pivot_question",
                        "continue_cycle",
                        "Question pivot proposed while outstanding mission work can be planned",
                        cycle=cycle["number"],
                    )
                else:
                    state["phase"] = "scope"
            else:
                state["phase"] = "plan"
        elif phase == "confirm_dispatch":
            # Guard: exploration_only programs must not reach holdout reservation.
            if program["mission"].get("exploration_only", False):
                self.finish(program, state.get("exploration_stop_reason", "exploration_only_no_confirmation"))
                return
            selected = state.get("confirmation_trial_job_id")
            trial = (
                next(t for t in campaign.trials(program) if t.get("job_id") == selected)
                if selected
                else cycle["experiments"][-1]
            )
            self.repository.reserve_holdout(program, trial["dataset_id"])
            values = trial["spec"] | {
                "mode": "confirm",
                "confirmation_of": trial["job_id"],
                "dataset": self.repository.dataset(
                    program["project_id"], trial["dataset_id"], program_id=program["program_id"]
                ),
            }
            response = self.repository.dispatch(
                program,
                lambda: self.experiments.enqueue(
                    project_id=program["project_id"],
                    actor_id=program["requested_by"],
                    spec=ExperimentRequest.model_validate(values),
                    idempotency_key=f"{program['program_id']}:confirmation",
                ),
            )
            state["confirmation_job_id"] = response["job_id"]
            state["usage"]["confirmations"] = 1
            state["phase"] = "confirm_wait"
            log_trace(
                "program_confirmation",
                "enqueued",
                program_id=program["program_id"],
                project_id=program["project_id"],
                job_id=state["confirmation_job_id"],
            )
            logger.info(
                "Enqueued confirmation experiment program=%s job_id=%s",
                program["program_id"],
                state["confirmation_job_id"],
            )
        elif phase == "confirm_wait":
            result = self.experiments.get(project_id=program["project_id"], job_id=state["confirmation_job_id"])
            if result is None:
                if campaign.enabled(program) and program["mission"].get("continue_on_failure", False):
                    log_trace(
                        "program_confirmation",
                        "child_missing",
                        program_id=program["program_id"],
                        project_id=program["project_id"],
                        job_id=state["confirmation_job_id"],
                        error="confirmation_child_missing",
                    )
                    self.finish(program, "confirmation_inconclusive")
                    return
                self.block(program, "confirmation_child_missing")
                return
            if result["status"] in {"queued", "running"}:
                self.repository.save(program, release=True, delay=10)
                return
            state["confirmation"] = result["state"]
            log_trace(
                "program_confirmation",
                "completed",
                program_id=program["program_id"],
                project_id=program["project_id"],
                job_id=state["confirmation_job_id"],
                quality_status=result["state"].get("quality_status"),
            )
            logger.info(
                "Confirmation experiment completed program=%s job_id=%s quality_status=%s",
                program["program_id"],
                state["confirmation_job_id"],
                result["state"].get("quality_status"),
            )
            self.finish(
                program,
                "confirmation_completed"
                if result["state"].get("quality_status") == "valid_result"
                else "confirmation_inconclusive",
            )
            return
        else:
            raise ValueError("Unknown research program phase")
        if state["phase"] != phase:
            log_trace(
                "program_lifecycle",
                "phase_transition",
                program_id=program["program_id"],
                project_id=program["project_id"],
                from_phase=phase,
                to_phase=state["phase"],
            )
            logger.info(
                "Program phase transition program=%s from=%s to=%s", program["program_id"], phase, state["phase"]
            )
        self.repository.save(program, release=True)
