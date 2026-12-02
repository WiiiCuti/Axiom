"""Disqualify transductive candidate from campaign due to source-only protocol violation."""

import copy
from datetime import UTC, datetime

from src.config import get_settings
from src.db.session import session_scope
from src.experiments.models import ExperimentRun
from src.research_programs.models import ResearchProgram

PROGRAM_ID = "program_a006b1df2ea340d79d68e92f4ce7065e"
CANDIDATE_JOB_ID = "rjob_996079f25c57411e9272742d655fb65f"


def main():
    settings = get_settings()
    with session_scope(settings.database_url) as session:
        program = session.query(ResearchProgram).filter_by(program_id=PROGRAM_ID).first()
        if not program:
            print(f"Program {PROGRAM_ID} not found.")
            return

        state = copy.deepcopy(program.state_json or {})

        # 1. Revoke nomination
        if state.get("nominated_job_id") == CANDIDATE_JOB_ID:
            print(f"Revoking nomination of {CANDIDATE_JOB_ID}...")
            state["nominated_job_id"] = None

        # 2. Update trial in cycles
        found = False
        for cycle in state.get("cycles", []):
            for trial in cycle.get("experiments", []):
                if trial.get("job_id") == CANDIDATE_JOB_ID:
                    found = True
                    print(f"Marking trial {CANDIDATE_JOB_ID} as protocol_violation...")
                    trial.setdefault("result", {})
                    trial["result"]["quality_status"] = "protocol_violation"
                    trial["result"]["protocol_violation"] = True
                    trial["result"]["protocol_violation_reason"] = (
                        "Transductive test-time batch adaptation (eval_medians computed across eval_x) "
                        "violates source-only evaluation protocol. Evaluated with train-only medians, "
                        "accuracy is 39.32% (+0.00% gain vs baseline 39.32%)."
                    )
                    trial["protocol_status"] = "violated"
                    trial["protocol_violation"] = True

                    audit = trial.get("attribution_audit") or {}
                    audit.update(
                        {
                            "audit_status": "protocol_violated",
                            "risk_level": "protocol_violation",
                            "has_attribution_risk": True,
                            "protocol_compliant": False,
                            "warning": (
                                "Transductive test-time batch adaptation detected: evaluated with "
                                "train-only medians gain is 0.00%."
                            ),
                        }
                    )
                    trial["attribution_audit"] = audit

        if not found:
            print(f"Warning: trial {CANDIDATE_JOB_ID} not found in program cycles.")

        # 3. Add audit event to policy_events
        events = state.setdefault("policy_events", [])
        events.append(
            {
                "event": "protocol_enforcement",
                "action": "disqualify_candidate",
                "job_id": CANDIDATE_JOB_ID,
                "reason": (
                    "Disqualified transductive candidate: eval_medians computed across eval_x "
                    "violates source-only evaluation protocol."
                ),
                "timestamp": datetime.now(UTC).isoformat(),
            }
        )

        program.state_json = state
        print("Program record updated.")

        # 4. Update ExperimentRun record
        run = session.query(ExperimentRun).filter_by(job_id=CANDIDATE_JOB_ID).first()
        if run:
            run_state = copy.deepcopy(run.state_json or {})
            run_state["quality_status"] = "protocol_violation"
            run_state["protocol_violation"] = True
            run_state["protocol_violation_reason"] = (
                "Transductive test-time batch adaptation violates source-only evaluation protocol"
            )
            run.state_json = run_state
            print(f"ExperimentRun {CANDIDATE_JOB_ID} updated.")
        else:
            print(f"ExperimentRun {CANDIDATE_JOB_ID} not found in DB.")

    print("Disqualification completed successfully.")


if __name__ == "__main__":
    main()
