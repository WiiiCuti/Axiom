"""Axiom test program generalization module."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from tests.test_services.test_step3a_multidataset import development_fixture

from src.research_programs import manuscript, rigor
from src.research_programs.schemas import ResearchPlan
from src.research_programs.service import ResearchProgramService
from tests.test_services.test_manuscript_and_rigor import FakeRepo, program, trial

DATASETS = ["d0", "d1", "d2", "d3"]


def cell(job_id, family, dataset, *, kind="main", declared=True, control=None, factor=None, identity=None, mean=0.8):
    t = trial(job_id, family, mean=mean, control=control or "baseline", factor=factor)
    t.update(dataset_id=dataset, trial_kind=kind, trial_kind_declared=declared)
    t["spec"].update(source_kind="exploratory", plan_identity=identity or f"design-{family}")
    t["identity"] = t["spec"]["plan_identity"]
    t["method_family"] = family
    if factor is None:
        t["ablation"]["manipulated_factor"] = None
    return t


def v2_pattern(declared=True):
    """Execute v2 pattern."""
    a = [cell(f"A{d}", "FamilyA", f"d{d}", mean=0.85) for d in range(3)]
    b = [
        cell(f"B{d}", "FamilyB", f"d{d}", declared=declared, control="A2", factor="model_family", mean=0.8)
        for d in range(3)
    ]
    return program(a + b, baseline_dataset_ids=DATASETS[:3], rigor_min_datasets=3)


# ---------------------------------------------------------------- 1. ablation classification


@pytest.mark.parametrize("declared", [True, False])
def test_v2_pattern_family_change_is_never_an_ablation(declared):
    p = v2_pattern(declared)
    ablations = next(i for i in rigor.status(p)["items"] if i["item"] == "ablation_trials")
    assert ablations["observed"] == 0 and ablations["detail"] == []
    p["state"]["per_dataset_incumbents"] = True
    pk = manuscript.build_evidence_pack(
        p,
        {"terminal_status": "completed", "rigor": rigor.status(p)},
        [{"dataset_id": d, "name": d.upper()} for d in DATASETS[:3]],
    )
    assert {t["trial_kind"] for t in pk["trials"]} == {"main"}
    # Both families stay main trials, so the cross-dataset test compares them over n = 3 datasets.
    assert [(c["n"], c["wins"], c["losses"]) for c in pk["cross_dataset"]] == [(3, 3, 0)]


def test_declared_main_is_never_an_ablation_even_within_the_family():
    prior = [cell("A0", "FamilyA", "d0")]
    same = cell("A0b", "FamilyA", "d0", control="A0", factor="max_depth")
    assert rigor.is_ablation(same, prior) is False
    same["trial_kind_declared"] = False  # undeclared kind: inferred from the single-factor change
    assert rigor.is_ablation(same, prior) is True
    legacy = dict(same)
    legacy.pop("trial_kind_declared")  # persisted before the flag: undeclared
    assert rigor.is_ablation(legacy, prior) is True


def test_undeclared_kind_needs_same_family_and_same_dataset():
    prior = [cell("A0", "FamilyA", "d0")]
    other_dataset = cell("A1", "FamilyA", "d1", declared=False, control="A0", factor="max_depth")
    other_family = cell("B0", "FamilyB", "d0", declared=False, control="A0", factor="max_depth")
    no_factor = cell("A0c", "FamilyA", "d0", declared=False, control="A0")
    baseline_control = cell("A0d", "FamilyA", "d0", declared=False, control="baseline", factor="max_depth")
    for t in (other_dataset, other_family, no_factor, baseline_control):
        assert rigor.is_ablation(t, prior) is False, t["job_id"]


def test_declared_ablation_counts_unless_it_changes_the_family():
    prior = [cell("A0", "FamilyA", "d0")]
    assert rigor.is_ablation(cell("A0e", "FamilyA", "d0", kind="ablation", control="A0", factor="lr"), prior)
    assert not rigor.is_ablation(cell("B0", "FamilyB", "d0", kind="ablation", control="A0", factor="model"), prior)
    # Legacy callers passing job ids only keep the declared-kind semantics.
    assert rigor.is_ablation(cell("A0e", "FamilyA", "d0", kind="ablation", control="A0", factor="lr"), ["A0"])


# ---------------------------------------------------------------- 2. compare_families beyond the exploratory cap


def coverage_program(**mission):
    trials = [cell(f"{f[-1]}{d}", f, f"d{d}") for f in ("FamilyA", "FamilyB") for d in range(3)]
    p = program(
        trials,
        baseline_dataset_ids=DATASETS[:3],
        rigor_min_datasets=3,
        rigor_min_ablation_trials=0,
        allow_exploratory=True,
        max_experiments=20,
        max_advisor_calls=10,
        experiments_per_question=20,
        experiment_rounds=1,
        min_improvement=0.02,
        experiment_schema_version="classification_split",
        **mission,
    )
    p["state"]["usage"]["advisor_calls"] = 0
    p["state"]["cycles"][0].update(
        question="A scientific question", report_version_id="r1", literature_outcome={"fallback": "exploratory"}
    )
    return p


def design(family, datasets=DATASETS[:3], **kw):
    return ResearchPlan(
        action="experiment",
        reason="Evaluate one design on several datasets",
        evidence_ids=["d0"],
        dataset_ids=list(datasets),
        method_family=family,
        hypothesis=f"{family} changes accuracy",
        method_description=f"{family} with fixed settings and fixed seeds",
        **kw,
    )


def service(advisor=None):
    repo = FakeRepo()
    repo.dataset = lambda project, dataset_id: development_fixture()
    repo.catalog = lambda project: [{"dataset_id": d} for d in DATASETS]
    return ResearchProgramService(repo, literature=object(), advisor=advisor or object(), experiments=object())


def test_cap_admits_one_design_per_uncovered_compare_family():
    families = ["FamilyA", "FamilyB", "FamilyC"]
    p = coverage_program(compare_families=families)
    cycle, s = p["state"]["cycles"][0], service()
    assert s._can_explore(p, cycle) is False  # two designs already: the plain cap is unchanged
    assert s._can_explore(p, cycle, design("FamilyC")) is True
    assert s._can_explore(p, cycle, design("FamilyA")) is False  # covered family
    assert s._can_explore(p, cycle, design("FamilyC", ["d0"], trial_kind="analysis")) is False
    # Covered datasets only: no coverage gained, no extra slot.
    p2 = coverage_program(compare_families=families)
    p2["state"]["cycles"][0]["experiments"].append(cell("C0", "FamilyC", "d0", identity="design-C-first"))
    assert s._can_explore(p2, p2["state"]["cycles"][0], design("FamilyC", ["d0"])) is False
    # Control refactor: a design addressing outstanding cells is admitted (budgets still bound it); the former
    # "one design per family per cycle" allowance no longer exists. Legacy missions keep the cap of two.
    assert s._can_explore(p2, p2["state"]["cycles"][0], design("FamilyC", ["d1", "d2"])) is True
    tight = coverage_program(compare_families=families)
    tight["mission"]["max_experiments"] = 8  # 6 used: two more fit, three do not
    assert s._can_explore(tight, tight["state"]["cycles"][0], design("FamilyC", ["d0", "d1"])) is True
    assert s._can_explore(tight, tight["state"]["cycles"][0], design("FamilyC")) is False
    legacy = coverage_program()
    assert s._can_explore(legacy, legacy["state"]["cycles"][0], design("FamilyC")) is False


@pytest.mark.asyncio
async def test_missing_family_design_is_planned_after_two_designs():
    p = coverage_program(compare_families=["FamilyA", "FamilyB", "FamilyC"])
    s = service(SimpleNamespace(plan=AsyncMock(return_value=design("FamilyC"))))
    await s.tick(p)
    assert p["state"]["phase"] == "experiment_dispatch", p["state"].get("policy_events")
    assert p["state"]["cycles"][0]["experiments"][-1]["method_family"] == "FamilyC"
    assert len(p["state"]["pending_dataset_plans"]) == 2


@pytest.mark.asyncio
async def test_cap_refusal_names_missing_families_and_keeps_planning():
    p = coverage_program(compare_families=["FamilyA", "FamilyB", "FamilyC"])
    s = service(SimpleNamespace(plan=AsyncMock(return_value=design("FamilyA", ["d3"]))))
    await s.tick(p)
    event = p["state"]["policy_events"][-1]
    assert event["reason"] == "exploratory_not_permitted" and event["effective"] == "replan"
    assert list(event["missing_compare_families"]) == ["FamilyC"]
    feedback = p["state"]["rigor_feedback"]
    assert "FamilyC" in feedback and "d0" in feedback and "do not re-propose the question" in feedback
    assert p["state"]["phase"] == "plan"  # the advisor plans the missing family, not a new question
    packet = s.packet(p)
    assert "FamilyC" in packet["rigor_feedback"]


@pytest.mark.asyncio
async def test_cap_refusal_without_compare_families_is_unchanged():
    p = coverage_program()
    s = service(SimpleNamespace(plan=AsyncMock(return_value=design("FamilyC"))))
    await s.tick(p)
    event = p["state"]["policy_events"][-1]
    assert event["reason"] == "exploratory_not_permitted" and event["effective"] == "pivot_question"
    assert p["state"]["phase"] == "scope" and not p["state"].get("rigor_feedback")


# ---------------------------------------------------------------- 3. per-dataset controls


@pytest.mark.asyncio
async def test_dataset_siblings_resolve_their_own_control():
    trials = [cell(f"A{d}", "FamilyA", f"d{d}") for d in range(3)]
    p = coverage_program()
    p["state"]["cycles"][0]["experiments"] = trials
    s = service(
        SimpleNamespace(
            plan=AsyncMock(
                return_value=design(
                    "FamilyA", DATASETS, trial_kind="ablation", control_reference="A2", manipulated_factor="max_depth"
                )
            )
        )
    )
    await s.tick(p)
    assert p["state"]["phase"] == "experiment_dispatch", p["state"].get("policy_events")
    first = p["state"]["cycles"][0]["experiments"][-1]
    assert first["dataset_id"] == "d0" and first["ablation"]["control_reference"] == "A0"
    assert first["spec"]["control_reference"] == "A0"
    pending = {q["dataset_id"]: q["control_reference"] for q in p["state"]["pending_dataset_plans"]}
    assert pending == {"d1": "A1", "d2": "A2", "d3": "baseline"}
    event = next(e for e in p["state"]["policy_events"] if e["effective"] == "control_reference_per_dataset")
    assert event["resolved"] == {"d0": "A0", "d1": "A1", "d3": "baseline"}


def test_control_without_reference_is_untouched():
    p = coverage_program()
    assert ResearchProgramService._control_for_dataset(p, None, "d0") is None
    assert ResearchProgramService._control_for_dataset(p, "baseline", "d1") == "baseline"
    assert ResearchProgramService._control_for_dataset(p, "A1", "d1") == "A1"


def test_manuscript_never_compares_a_control_on_another_dataset():
    trials = [cell(f"A{d}", "FamilyA", f"d{d}", mean=0.8) for d in range(2)]
    trials.append(cell("Ax", "FamilyA", "d0", kind="ablation", control="A1", factor="max_depth", mean=0.7))
    p = program(trials, baseline_dataset_ids=DATASETS[:2], rigor_min_ablation_trials=0)
    p["state"]["per_dataset_incumbents"] = True
    p["state"]["baseline_results"] = {d: {"validation_metrics": {"accuracy": 0.6}} for d in DATASETS[:2]}
    pk = manuscript.build_evidence_pack(
        p,
        {"terminal_status": "completed", "rigor": rigor.status(p)},
        [{"dataset_id": d, "name": d.upper()} for d in DATASETS[:2]],
    )
    row = next(t for t in pk["trials"] if t["id"] == "Ax")
    assert row["ablation_control_id"] == "A1" and row["control_dataset_mismatch"] is True
    assert row["delta_vs_control"] is None and row["control_mean"] is None
    assert any(c.startswith("dataset: control=d1, ablation=d0") for c in row["ablation_confounds"])
    table = manuscript.ablation_table(pk)
    line = next(x for x in table.splitlines() if x.startswith("| Ax"))
    assert "(other dataset; no Δ)" in line and "0.7000" not in line.split("|")[6]
    assert "dataset: control=d1" in manuscript.compose(pk, {})["manuscript"]
    # Same-dataset control: Δ vs control as before.
    trials[2]["ablation"]["control_reference"] = "A0"
    pk = manuscript.build_evidence_pack(
        p,
        {"terminal_status": "completed", "rigor": rigor.status(p)},
        [{"dataset_id": d, "name": d.upper()} for d in DATASETS[:2]],
    )
    row = next(t for t in pk["trials"] if t["id"] == "Ax")
    assert not row["control_dataset_mismatch"] and abs(row["delta_vs_control"] + 0.1) < 1e-9
    assert not any(c.startswith("dataset:") for c in row["ablation_confounds"])


# ---------------------------------------------------------------- 4. literature category of an assessed-unmet review


class ErrorJobLiterature:
    """Adapter result for a review job that ended 'error' after screening assessed 0 direct, 3 supporting."""

    def submit(self, program, cycle):
        pass

    def result(self, program, cycle):
        return {
            "blocked": "literature_did_not_complete",
            "outcome": "unproductive",
            "job_status": "error",
            "category": "insufficient_evidence",
            "reason": "Retrieved papers did not meet relevance or abstract quality thresholds: "
            "insufficient_direct_coverage",
            "diagnostics": {
                "reason": "insufficient_direct_coverage",
                "direct": 0,
                "supporting": 3,
                "required_supporting": 2,
                "direct_paper_ids": [],
                "supporting_paper_ids": ["p1", "p2", "p3"],
                "judge_decisions": [{"paper_id": f"p{i}", "label": "supporting", "reason": "r"} for i in (1, 2, 3)],
            },
        }


@pytest.mark.asyncio
async def test_assessed_unmet_review_keeps_its_evidence_category():
    p = coverage_program()
    p["state"]["phase"] = "literature_wait"
    p["state"]["cycles"][0]["experiments"] = []
    p["state"]["cycles"][0]["literature_outcome"] = {}
    p["mission"]["min_supporting_for_exploratory"] = 2
    s = service()
    s.literature = ErrorJobLiterature()
    await s.tick(p)
    outcome = p["state"]["cycles"][0]["literature_outcome"]
    assert outcome["category"] == "insufficient_evidence" and outcome["fallback"] == "exploratory"
    assert outcome["exploratory_eligibility"]["reason"] == "zero_direct_with_sufficient_supporting"
    assert p["state"]["phase"] == "plan"
    reasons = [e["reason"] for e in p["state"]["policy_events"]]
    assert not any("search_source_or_infrastructure" in r for r in reasons)


# ---------------------------------------------------------------- 5. generalisations without the word "datasets"


def multi_pack():
    rows = [
        dict(trial(f"{f}{d}", f, mean=m), dataset_id=f"d{d}") for d in range(3) for f, m in (("A", 0.8), ("B", 0.7))
    ]
    p = program(rows, rigor_min_ablation_trials=0)
    p["state"]["per_dataset_incumbents"] = True
    catalog = [
        {"dataset_id": f"d{d}", "name": name, "version": "1", "train_rows": 10, "validation_rows": 5, "features": 2}
        for d, name in enumerate(("alpha", "beta", "gamma"))
    ]
    return manuscript.build_evidence_pack(p, {"terminal_status": "completed", "rigor": rigor.status(p)}, catalog)


@pytest.mark.parametrize(
    "sentence",
    [
        "The performance gap between the two families is dataset-dependent.",
        "In general, family A outperforms family B [A0] [B0] [A1] [B1].",
        "Family A consistently outperforms family B [A0] [B0] [A1] [B1].",
        "Family A scored higher than family B across all evaluated data [A0] [B1].",
        "Family A is better on every task we evaluated.",
        "The ranking of the two families depends on the data.",
    ],
)
def test_generalisation_without_the_word_datasets_needs_the_cross_dataset_test(sentence):
    pk = multi_pack()
    for section in ("results", "conclusion", "limitations", "abstract"):
        out = manuscript.compose(pk, {section: sentence})
        assert [r["reason"] for r in out["validation"]["removed"]] == ["cross_dataset_claim_requires_test"], section
    test_id = pk["cross_dataset"][0]["id"]
    out = manuscript.compose(pk, {"conclusion": sentence.rstrip(".") + f" [{test_id}]."})
    # Citing the cross-dataset test satisfies this rule (other rules, e.g. trial citations, still apply).
    assert "cross_dataset_claim_requires_test" not in [r["reason"] for r in out["validation"]["removed"]]


@pytest.mark.parametrize(
    "sentence",
    [
        "Family A scored higher than family B on alpha [A0] [B0].",
        "Family A consistently outperforms family B on beta [A1] [B1].",
        "Family A scored higher across all five folds [A0].",
        "Per-seed scores were consistently close to the mean [A2].",
        "Family A reached 0.8 on gamma, in general above its baseline [A2].",
        "No cross-dataset test was performed; family A is generally ahead [A0] [B1].",
    ],
)
def test_scoped_or_within_dataset_sentences_are_kept(sentence):
    pk = multi_pack()
    if sentence.startswith("No cross-dataset test"):
        pk["cross_dataset"] = []
    out = manuscript.compose(pk, {"results": sentence})
    assert "cross_dataset_claim_requires_test" not in [r["reason"] for r in out["validation"]["removed"]]


def test_generalisation_rule_inactive_for_single_dataset_packs():
    p = program([trial("j1", "A"), trial("j2", "B")], rigor_min_ablation_trials=0)
    pk = manuscript.build_evidence_pack(
        p, {"terminal_status": "completed", "rigor": rigor.status(p)}, FakeRepo().catalog("pr1")
    )
    out = manuscript.compose(pk, {"conclusion": "In general, A outperforms B [j1] [j2]."})
    assert "cross_dataset_claim_requires_test" not in [r["reason"] for r in out["validation"]["removed"]]
