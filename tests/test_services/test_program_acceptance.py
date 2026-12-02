"""Axiom test program acceptance module."""

import asyncio
import hashlib
import json
import socket

import pytest
from tests.test_services.test_step3a_multidataset import (
    STDLIB_CANDIDATE,
    RegistrationRepo,
    _multi_pack,
    _run_wrapper,
    plan,
    source,
)

from src.agents.literature_policy import classify_question_type, question_type
from src.research_programs import manuscript, premise, rigor, stats
from src.research_programs.dataset_sources.openml import register_openml, source_sha256
from src.research_programs.schemas import ProgramRequest, QuestionProposal
from src.research_programs.service import ResearchProgramService
from src.research_programs.tuning import tuning_refusal
from tests.test_services.test_manuscript_and_rigor import FakeRepo, program, trial
from tests.test_services.test_premise_check import ILL_POSED, PremiseAdvisor
from tests.test_services.test_premise_check import program as premise_program
from tests.test_services.test_premise_check import service as premise_service


def multi_trial(job_id, families=("FamilyA", "FamilyB"), fitted=None, **kw):
    t = trial(job_id, families[0], **kw)
    rnd = t["result"]["rounds"][0]
    rnd["observed_design"] = {"estimators": list(families), "scalers": ["StandardScaler"]}
    if fitted is not None:
        rnd["fitted_model_classes"] = list(fitted)
    return t


# ---------------------------------------------------------------- 1. one estimator family per trial


def test_multi_family_selection_detection_is_generic():
    found = rigor.multi_family_selection(multi_trial("j1", fitted=["FamilyB"]))
    assert found == {
        "observed_families": ["FamilyA", "FamilyB"],
        "fitted_model_classes": ["FamilyB"],
        "selected_family": "FamilyB",
    }
    assert rigor.multi_family_selection(multi_trial("j2"))["selected_family"] is None
    # Preprocessing is not a family; one estimator is one family.
    single = trial("j3", "FamilyA")
    single["result"]["rounds"][0]["observed_design"]["scalers"] = ["StandardScaler"]
    assert rigor.multi_family_selection(single) is None
    # A declared voting/stacking ensemble is its own family.
    ens = dict(multi_trial("j4"), method_family="soft voting ensemble of A and B")
    assert rigor.multi_family_selection(ens) is None
    assert rigor.method_family(ens) == "soft voting ensemble of a and b"
    # A boosting meta-estimator with its tree base learner is one family.
    assert rigor.multi_family_selection(multi_trial("j5", ("AdaBoostClassifier", "DecisionTreeClassifier"))) is None
    # Analysis trials are not model trials.
    assert rigor.multi_family_selection(dict(multi_trial("j6"), trial_kind="analysis")) is None
    # Different fitted families across seeds is also an internal selection.
    seeds = trial("j7", "RandomForestClassifier")
    seeds["result"]["rounds"][0]["fitted_model_classes"] = ["MLPClassifier", "RandomForestClassifier"]
    assert rigor.multi_family_selection(seeds)["observed_families"] == ["RandomForestClassifier"]


class ChildExperiments:
    def __init__(self, result_state):
        self.result_state = result_state

    def get(self, project_id, job_id):
        return {"status": "completed", "state": self.result_state}


def _completed(p, finished):
    p["state"]["phase"] = "experiment_wait"
    pending = {
        "job_id": finished["job_id"],
        "dataset_id": "ds1",
        "trial_kind": finished.get("trial_kind", "main"),
        "spec": {"mode": "explore", "seeds": [11, 23, 37], "hypothesis": "h", "method_description": "m"},
    }
    p["state"]["cycles"][0]["experiments"].append(pending)
    p["state"]["cycles"][0].setdefault("question", "A scientific question")
    service = ResearchProgramService(
        FakeRepo(), literature=object(), advisor=object(), experiments=ChildExperiments(finished["result"])
    )
    asyncio.run(service.tick(p))
    return pending


def test_multi_family_trial_is_invalid_for_rigor_stats_incumbent_and_tuning():
    p = program([trial("j0", "FamilyC", mean=0.7)])
    done = _completed(p, multi_trial("j1", fitted=["FamilyB"], mean=0.9))
    state = p["state"]
    assert done["result"]["quality_status"] == "invalid_multi_family_selection"
    assert done["result"]["original_quality_status"] == "valid_exploration"
    assert done["multi_family_selection"]["selected_family"] == "FamilyB"
    ev = [e for e in state["policy_events"] if e["effective"] == "invalid_multi_family_selection"]
    assert len(ev) == 1 and ev[0]["job_id"] == "j1" and ev[0]["selected_family"] == "FamilyB"
    assert "exactly one estimator family" in state["rigor_feedback"]
    # Never an incumbent, never counted by rigor, cross-dataset statistics or the tuning cap.
    assert state.get("incumbent_job_id") != "j1" and not done["incumbent_comparison"]["beat_incumbent"]
    assert "FamilyA+FamilyB" not in rigor.status(p)["families"]
    assert not rigor.is_valid(done)
    rows = [manuscript._trial_row(dict(t, dataset_id=f"d{i}"), 0.5) for i, t in enumerate([done, done])]
    assert stats.cross_dataset_comparisons(rows) == []
    packet = ResearchProgramService(FakeRepo(), literature=object(), advisor=object(), experiments=object()).packet(p)
    shown = packet["cycles"][0]["experiments"][-1]
    assert shown["multi_family_selection"]["observed_families"] == ["FamilyA", "FamilyB"]
    assert shown["result"]["quality_status"] == "invalid_multi_family_selection"


def test_single_family_trial_is_unchanged_by_the_check():
    p = program([])
    done = _completed(p, trial("j1", "FamilyA", mean=0.9))
    assert done["result"]["quality_status"] == "valid_exploration"
    assert "multi_family_selection" not in done
    assert not [e for e in p["state"]["policy_events"] if e["effective"] == "invalid_multi_family_selection"]


def test_tuning_cap_ignores_invalid_multi_family_trials():
    trials = [multi_trial(f"j{i}", ("MLPClassifier", "FamilyB")) for i in range(3)]
    for t in trials:
        t["result"]["quality_status"] = "invalid_multi_family_selection"
        t["incumbent_comparison"] = {"candidate_score": 0.8, "beat_incumbent": False, "incumbent_job_id": "baseline"}
    assert tuning_refusal(program(trials), plan()) is None


def test_plan_prompt_states_one_family_per_trial_generically():
    import inspect

    from src.research_programs.advisor import ResearchAdvisor

    source_text = inspect.getsource(ResearchAdvisor.plan)
    assert "ONE ESTIMATOR FAMILY PER TRIAL" in source_text and "invalid_multi_family_selection" in source_text
    assert "comparison_coverage" in source_text


FITTED_CANDIDATE = """
class Scaler:
    def transform(self, x):
        return x
class Stump:
    def predict(self, x):
        return [0 if r[0] < 0.5 else 1 for r in x]
class Pipe:
    def __init__(self):
        self.steps = [("scale", Scaler()), ("model", Stump())]
    def predict(self, x):
        return self.steps[-1][1].predict(x)
def fit(train_x, train_y, seed):
    return {"scaler": Scaler(), "model": Pipe()}
def predict(model, eval_x):
    return model["model"].predict(eval_x)
"""


def test_sandbox_wrapper_reports_fitted_model_class(tmp_path):
    result, _ = _run_wrapper(tmp_path, FITTED_CANDIDATE)
    assert result["protocol_status"] == "passed" and result["fitted_model_classes"] == ["Stump"]
    plain, _ = _run_wrapper(tmp_path, STDLIB_CANDIDATE)
    assert plain["fitted_model_classes"] == []


# ---------------------------------------------------------------- 2. compare_families coverage


def _coverage_program(cells, **mission):
    trials = [dict(trial(f"{f}{d}", f), dataset_id=f"d{d}") for f, d in cells]
    return program(
        trials,
        baseline_dataset_ids=["d0", "d1", "d2", "d3"],
        rigor_min_datasets=3,
        rigor_min_ablation_trials=0,
        **mission,
    )


def test_compare_families_requires_each_listed_family_on_min_datasets():
    families = ["FamilyA", "FamilyB", "FamilyC"]
    cells = [(f, d) for f in ("FamilyA", "FamilyB") for d in range(3)] + [("FamilyC", 0)]
    legacy = _coverage_program([c for c in cells if c[0] != "FamilyC"])
    assert rigor.status(legacy)["met"] and "comparison_coverage" not in rigor.status(legacy)
    p = _coverage_program(cells, compare_families=families)
    st = rigor.status(p)
    assert not st["met"]
    cov = st["comparison_coverage"]
    assert cov["FamilyA"]["covered"] == ["d0", "d1", "d2"] and cov["FamilyA"]["missing"] == ["ds1", "d3"]
    assert cov["FamilyC"]["covered"] == ["d0"] and cov["FamilyC"]["missing"] == ["ds1", "d1", "d2", "d3"]
    message = next(m for m in st["missing"] if "compare_families" in m)
    assert "FamilyC: covered 1/3" in message and "FamilyA" not in message
    p["state"]["cycles"][0]["question"] = "A scientific question"
    packet = ResearchProgramService(FakeRepo(), literature=object(), advisor=object(), experiments=object()).packet(p)
    assert packet["rigor_status"]["comparison_coverage"]["FamilyC"]["missing"] == ["ds1", "d1", "d2", "d3"]
    done = _coverage_program(cells + [("FamilyC", 1), ("FamilyC", 2)], compare_families=families)
    assert rigor.status(done)["met"]


def test_compare_families_counts_only_valid_single_family_trials():
    cells = [("FamilyA", d) for d in range(3)]
    p = _coverage_program(cells, compare_families=["FamilyA", "FamilyB"])
    for d in range(3):  # FamilyB only appears inside internal-selection trials
        t = dict(multi_trial(f"m{d}", ("FamilyA", "FamilyB")), dataset_id=f"d{d}")
        t["result"]["quality_status"] = "invalid_multi_family_selection"
        p["state"]["cycles"][0]["experiments"].append(t)
    cov = rigor.status(p)["comparison_coverage"]
    assert cov["FamilyB"]["covered"] == [] and cov["FamilyA"]["covered"] == ["d0", "d1", "d2"]


def test_compare_families_mission_field_defaults_empty():
    base = dict(objective="An objective about model behaviour", scope="development data only")
    assert ProgramRequest(**base).compare_families == []
    assert ProgramRequest(**base, compare_families=["FamilyA", "FamilyB"]).compare_families == ["FamilyA", "FamilyB"]


# ---------------------------------------------------------------- 3. cross-dataset claims in limitations


def test_limitations_dataset_claims_need_the_cross_dataset_test():
    pk = _multi_pack()
    pk["statistics"]["comparisons"] = []  # no within-dataset paired test, only the cross-dataset test
    test_id = pk["cross_dataset"][0]["id"]
    prose = {
        "limitations": (
            "No statistical test was performed for the cross-dataset comparison. "
            "Conclusions may not hold on other datasets. "
            f"Only three datasets were used [{test_id}]."
        )
    }
    out = manuscript.compose(pk, prose)
    removed = {r["reason"] for r in out["validation"]["removed"]}
    assert removed == {"false_no_cross_dataset_test", "cross_dataset_claim_requires_test"}
    md = out["manuscript"]
    assert "No statistical test was performed for the cross-dataset" not in md
    assert f"Only three datasets were used [{test_id}]" in md
    # The mandatory limitation does not claim that no test at all was run.
    assert "No statistical test was performed: no paired" not in md
    assert "No within-dataset paired test was performed" in md


def test_no_cross_dataset_test_statement_kept_when_none_exists():
    pk = _multi_pack(cross=False)
    pk["statistics"]["comparisons"] = []
    prose = {"limitations": "No cross-dataset test was performed across the datasets."}
    out = manuscript.compose(pk, prose)
    assert not out["validation"]["removed"]
    assert "No cross-dataset test was performed across the datasets." in out["manuscript"]
    assert "No statistical test was performed: no paired" in out["manuscript"]


# ---------------------------------------------------------------- 4. premise check degrades gracefully


class AnyPremiseAdvisor(PremiseAdvisor):
    """Question advisor that accepts whatever premise record the program holds."""

    async def question(self, packet):
        self.questions += 1
        return QuestionProposal(
            question="Does a regularised model reduce the gap between the two properties?",
            rationale="Studied as posed.",
            within_mission=True,
        )


class ConfigFailingAdvisor(AnyPremiseAdvisor):
    """ConfigFailingAdvisor component."""

    def __init__(self, failures):
        super().__init__(
            {"core_concepts": ["property A"], "premise_status": "sound", "explanation": "No known result applies."}
        )
        self.failures = failures

    async def premise(self, packet):
        if self.failures:
            self.failures -= 1
            raise ValueError("LLM_PROVIDER='x' is invalid or incomplete. Details: API_KEY(S)")
        return await super().premise(packet)


def test_contract_violating_premise_output_degrades_to_questionable():
    p = premise_program()
    advisor = AnyPremiseAdvisor({**ILL_POSED, "suggested_reframe": "", "reframe_link": ""})
    asyncio.run(premise_service(advisor)._tick(p))
    state = p["state"]
    assessment = state["premise_assessment"]
    assert assessment["premise_status"] == "questionable" and assessment["assessment_degraded"]
    assert "ValidationError" in assessment["explanation"]
    assert [e["effective"] for e in state["policy_events"]][:1] == ["premise_degraded_questionable"]
    # No invented reframe: the objective's own question is asked and studied as posed.
    assert advisor.questions == 1 and not state["cycles"][0].get("premise_reframe")
    summary = premise.summary(state, objective=p["mission"]["objective"])
    assert "could not be assessed reliably" in summary["user_statement"]
    pk = {"language": "en", "objective": "O", "premise": manuscript._premise_pack(summary)}
    lines = manuscript.premise_lines(pk)
    assert len(lines) == 2 and "Reframed question" not in "\n".join(lines)
    assert "did not return a valid assessment" in manuscript.premise_limitation(pk)


def test_provider_failure_is_retried_not_sticky():
    p = premise_program()
    advisor = ConfigFailingAdvisor(failures=1)
    service = premise_service(advisor)
    with pytest.raises(ValueError):
        asyncio.run(service._tick(p))
    assert "premise_assessment" not in p["state"]
    assert p["state"]["policy_events"][-1]["effective"] == "premise_retry_pending"
    asyncio.run(service._tick(p))  # e.g. after the launch error is fixed and the program resumed
    assert p["state"]["premise_assessment"]["premise_status"] == "sound"


def test_persistent_provider_failure_ends_unassessed_after_bounded_attempts():
    p = premise_program()
    service = premise_service(ConfigFailingAdvisor(failures=premise.MAX_PREMISE_ATTEMPTS))
    for _ in range(premise.MAX_PREMISE_ATTEMPTS - 1):
        with pytest.raises(ValueError):
            asyncio.run(service._tick(p))
    asyncio.run(service._tick(p))
    assert p["state"]["premise_assessment"] is None
    assert p["state"]["policy_events"][-1]["effective"] == "premise_unassessed"
    assert p["state"]["cycles"], "the program continues to the first question"


# ---------------------------------------------------------------- 5. explanatory question type


GAP_OBJECTIVE = (
    "Why do neural networks still underperform gradient-boosted trees on tabular classification data, "
    "and under which dataset conditions does the gap narrow?"
)


@pytest.mark.parametrize(
    "text",
    [
        GAP_OBJECTIVE,
        "Why does method Alpha underperform method Beta on benchmark Gamma?",
        "Under which conditions does Alpha outperform Beta on Gamma?",
        "Alpha trails Beta on Gamma; under what data conditions does the gap narrow?",
    ],
)
def test_why_and_under_which_conditions_take_precedence(text):
    assert classify_question_type(text) == "mechanism"
    assert question_type({"literature_context": {"question_type": "mechanism"}}, text) == (
        "mechanism",
        "literature_context",
    )


@pytest.mark.parametrize(
    "text",
    [
        "Does method Alpha underperform method Beta on benchmark Gamma?",
        "How does Alpha compare with Beta on Gamma?",
        "Alpha versus Beta on Gamma",
    ],
)
def test_comparisons_without_explanatory_cue_stay_comparative(text):
    assert classify_question_type(text) == "comparative"


# ---------------------------------------------------------------- 6. OpenML download robustness in src


def _canonical_reference(data, target):
    """Stdlib-only re-implementation of the documented canonical serialisation."""

    def value(v):
        if isinstance(v, str):
            return v
        f = float(v)
        return None if f != f else repr(f)

    h = hashlib.sha256()
    h.update(
        json.dumps(
            {"columns": [str(c) for c in data.columns], "rows": len(data), "target": str(getattr(target, "name", ""))},
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    )
    for c in data.columns:
        h.update(json.dumps([value(v) for v in data[c].tolist()], separators=(",", ":")).encode())
    h.update(json.dumps([value(v) for v in target.tolist()], separators=(",", ":")).encode())
    return h.hexdigest()


def test_source_hash_is_a_canonical_serialisation_of_values_and_names():
    s = source()
    assert source_sha256(s.data, s.target) == _canonical_reference(s.data, s.target)
    renamed = s.data.rename(columns={"f0": "g0"})
    assert source_sha256(renamed, s.target) != source_sha256(s.data, s.target)
    summary = register_openml(RegistrationRepo(), "p", 1, fetcher=lambda **kw: source())
    assert summary["source_sha256"] == source_sha256(s.data, s.target)


def test_download_runs_under_socket_timeout_and_restores_it():
    seen = []

    def fetcher(**kwargs):
        seen.append(socket.getdefaulttimeout())
        return source()

    before = socket.getdefaulttimeout()
    repo = RegistrationRepo()
    register_openml(repo, "p", 1, fetcher=fetcher, timeout_seconds=7)
    assert seen == [7] and socket.getdefaulttimeout() == before
    provenance = json.loads(repo.registered[0]["provenance"])
    assert provenance["source_hash_method"] == "canonical_json_v1"


def test_expected_hash_guard_retries_and_never_registers_a_corrupted_download():
    good = source()
    expected = source_sha256(good.data, good.target)
    corrupted = source()
    corrupted.data.iloc[0, 0] = 99.0
    calls = []

    def flaky(**kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise TimeoutError("timed out")
        return corrupted if len(calls) == 2 else source()

    repo = RegistrationRepo()
    summary = register_openml(repo, "p", 1, fetcher=flaky, expected_source_sha256=expected, retry_delay_seconds=0)
    assert len(calls) == 3 and summary["source_sha256"] == expected and len(repo.registered) == 1
    repo = RegistrationRepo()
    with pytest.raises(ValueError, match="no verified download after 2 attempt"):
        register_openml(
            repo,
            "p",
            1,
            fetcher=lambda **kw: corrupted,
            expected_source_sha256=expected,
            attempts=2,
            retry_delay_seconds=0,
        )
    assert repo.registered == []
