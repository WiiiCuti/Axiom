"""Rigor floor before conclusion, and the manuscript validator."""

import asyncio

from src.research_programs import manuscript, rigor
from src.research_programs.service import ResearchProgramService


def _spread(mean, n):
    """Seed-sensitive per-seed scores averaging to mean."""
    offsets = [0.01 * (i - (n - 1) / 2) for i in range(n)]
    return [mean + o for o in offsets]


def trial(job_id, estimator, *, seeds=(11, 23, 37), mean=0.8, kind=None, control="baseline", factor="model"):
    t = {
        "job_id": job_id,
        "dataset_id": "ds1",
        "spec": {
            "mode": "explore",
            "seeds": list(seeds),
            "metric": "accuracy",
            "hypothesis": "h",
            "method_description": f"{estimator} with 100 estimators",
            "control_reference": control,
        },
        "ablation": {"control_reference": control, "manipulated_factor": factor},
        "result": {
            "quality_status": "valid_exploration",
            "best_round": 1,
            "rounds": [
                {
                    "round": 1,
                    "status": "valid",
                    "metrics": {"mean": mean, "per_seed": _spread(mean, len(seeds)), "seed_stddev": 0.01},
                    "observed_design": {"estimators": [estimator]},
                }
            ],
        },
    }
    if kind:
        t["trial_kind"] = kind
    return t


def program(trials, **mission):
    return {
        "program_id": "p1",
        "project_id": "pr1",
        "mission": {
            "objective": "Compare classifier families on a numeric dataset",
            "scope": "dev only",
            "completion_policy": "budget",
            "exploration_only": True,
            "baseline_dataset_id": "ds1",
            "baseline": "nearest_centroid",
            "max_stagnant_proposals": 3,
            "rigor_min_method_families": 2,
            "rigor_min_seeds": 3,
            "rigor_min_ablation_trials": 1,
            **mission,
        },
        "state": {
            "phase": "plan",
            "cycles": [{"number": 1, "experiments": trials, "literature_outcome": {}}],
            "decisions": [],
            "usage": {"experiments": len(trials)},
            "policy_events": [],
            "baseline_result": {"validation_metrics": {"accuracy": 0.7}},
        },
    }


class FakeRepo:
    def __init__(self):
        self.saved = []

    def catalog(self, project_id):
        return [
            {
                "dataset_id": "ds1",
                "name": "D",
                "version": "1",
                "train_rows": 100,
                "validation_rows": 40,
                "features": 5,
                "holdout_available": False,
            }
        ]

    def save(self, program, status="running", release=False, delay=0):
        self.saved.append(status)

    def stop_children(self, program):
        pass


def svc():
    return ResearchProgramService(FakeRepo(), literature=object(), advisor=object(), experiments=object())


# ---------------------------------------------------------------- rigor gate


def test_rigor_unmet_with_single_family_blocks_conclusion():
    p = program([trial("j1", "RandomForestClassifier")])
    st = rigor.status(p)
    assert not st["met"] and len(st["missing"]) == 2  # families + ablation
    assert svc().conclusion_allowed(p) is False


def test_rigor_met_with_two_families_and_ablation():
    p = program(
        [
            trial("j1", "RandomForestClassifier"),
            trial("j2", "SVC"),
            trial("j3", "SVC", control="j2", factor="C=10", kind="ablation"),
        ]
    )
    assert rigor.status(p)["met"]
    assert svc().conclusion_allowed(p) is True


def test_too_few_seeds_do_not_count():
    p = program(
        [
            trial("j1", "RandomForestClassifier"),
            trial("j2", "SVC", seeds=(11,)),
            trial("j3", "RandomForestClassifier", control="j1", factor="depth"),
        ]
    )
    st = rigor.status(p)
    assert st["items"][0]["observed"] == 1 and not st["met"]


def test_ablation_detected_from_control_reference_to_prior_trial():
    p = program([trial("j1", "A"), trial("j2", "B"), trial("j3", "B", control="variant of j2", factor="scaler off")])
    assert rigor.status(p)["met"]


def test_legacy_mission_without_rigor_keys_is_not_gated():
    p = program([trial("j1", "A")])
    for k in rigor.RIGOR_KEYS:
        p["mission"].pop(k)
    assert rigor.status(p)["enforced"] is False
    assert svc().conclusion_allowed(p) is True


def test_refused_conclusion_plans_missing_trial_and_records_feedback():
    s, p = svc(), program([trial("j1", "A")])
    s._refuse_conclusion(p, "conclude", "pivot_question", "x")
    assert p["state"]["phase"] == "plan"
    assert p["state"]["rigor_feedback"] and p["state"]["policy_events"][-1]["effective"] == "plan_missing_rigor_trial"


def test_rigor_refusals_capped_then_finish_reports_unmet():
    s, p = svc(), program([trial("j1", "A")])
    p["state"]["rigor_refusals"] = 3
    assert s.conclusion_allowed(p) is True
    s.finish(p, "advisor_conclusion")
    report = p["state"]["report"]
    assert report["rigor_unmet"] and "Unmet rigor items" in report["conclusion"]
    assert "Rigor requirement not met" in report["manuscript"]
    assert "No final-test" in report["manuscript"]


# ---------------------------------------------------------------- validator


def pack():
    p = program([trial("j1", "RandomForestClassifier", mean=0.8907), trial("j2", "SVC", mean=0.85)])
    p["state"]["cycles"][0]["literature_outcome"] = {
        "supporting_paper_ids": ["W1"],
        "diagnostics": {
            "ranked_candidates": [{"paper_id": "W1", "title": "Paper one"}],
            "judge_decisions": [
                {
                    "paper_id": "W1",
                    "reason": "Uses the dataset.",
                    "abstract_excerpt": "We used the dataset in prior work.",
                }
            ],
        },
    }
    report = {
        "terminal_status": "completed",
        "is_exploratory": True,
        "exploratory_study": {"label": "Exploratory study", "statement": "No direct paper."},
        "rigor": rigor.status(p),
    }
    return manuscript.build_evidence_pack(p, report, FakeRepo().catalog("pr1"))


def test_valid_prose_passes():
    pk = pack()
    prose = {
        "results": "Trial [j1] reached mean accuracy 0.891, higher than the baseline 0.70 [j1].",
        "related_work": "Prior work used the dataset [W1].",
        "conclusion": "The ensemble [j1] scored 89.07% versus 85.0% for [j2].",
    }
    kept, _, v = manuscript.validate_prose(prose, pk)
    assert v["sentences_removed"] == 0, v
    assert "0.891" in kept["results"]


def test_fake_number_removed():
    pk = pack()
    kept, _, v = manuscript.validate_prose({"results": "Trial [j1] reached 0.9512 accuracy."}, pk)
    assert kept["results"] == "" and v["removed"][0]["reason"].startswith("unsupported_number")


def test_fake_citation_removed():
    pk = pack()
    kept, _, v = manuscript.validate_prose({"related_work": "A study showed this [W999]."}, pk)
    assert kept["related_work"] == "" and v["removed"][0]["reason"].startswith("unknown_citation")


def test_uncited_comparative_claim_removed():
    pk = pack()
    kept, _, v = manuscript.validate_prose(
        {"results": "The ensemble performed better than the baseline. Seeds were fixed."}, pk
    )
    assert kept["results"] == "Seeds were fixed."
    assert v["removed"][0]["reason"] == "comparative_claim_without_trial_citation"


def test_manuscript_sections_and_code_table():
    pack()

    async def writer(_pack):
        return {
            "title": "A report",
            "abstract": "Two families were tested [j1] [j2].",
            "results": "Invented 0.99 score [j1].",
            "conclusion": "It is better.",
        }

    out = asyncio.run(
        manuscript.synthesize(
            program([trial("j1", "RandomForestClassifier", mean=0.8907)]),
            {"terminal_status": "completed", "is_exploratory": False, "rigor": {}},
            FakeRepo().catalog("pr1"),
            writer,
        )
    )
    md = out["manuscript"]
    for h in (
        "## Abstract",
        "## Introduction",
        "## Related Work",
        "## Methods",
        "## Results",
        "## Ablation",
        "## Limitations",
        "## Conclusion",
    ):
        assert h in md
    assert "| j1 | RandomForestClassifier | main | 3 | accuracy | 0.8907 |" in md
    assert out["validation"]["sentences_removed"] == 3
    assert "100 training rows" in md


def test_vietnamese_headings():
    p = program([trial("j1", "A")], report_language="vi")
    out = asyncio.run(
        manuscript.synthesize(p, {"terminal_status": "completed", "rigor": rigor.status(p)}, FakeRepo().catalog("pr1"))
    )
    assert "## Kết quả" in out["manuscript"] and "## Hạn chế" in out["manuscript"]


def test_third_exploratory_trial_allowed_only_for_missing_ablation():
    # The missing ablation is a same-family single-factor change against a control trial on the same dataset
    # (requirements.outstanding_work); an "ablation" without such a control cannot satisfy it.
    class Plan:
        trial_kind = "ablation"
        method_family = "B"
        control_reference = "j2"
        dataset_id = "ds1"

    ts = [trial("j1", "A"), trial("j2", "B")]
    for t in ts:
        t["spec"]["source_kind"] = "exploratory"
    p = program(ts, allow_exploratory=True)
    cycle = p["state"]["cycles"][0]
    s = svc()
    assert s._can_explore(p, cycle) is False
    assert s._can_explore(p, cycle, Plan()) is True
    Plan.control_reference = None
    assert s._can_explore(p, cycle, Plan()) is False
    Plan.control_reference, Plan.method_family = "j2", "A"  # a different family is not an ablation of j2
    assert s._can_explore(p, cycle, Plan()) is False
    Plan.trial_kind, Plan.method_family = "main", "B"
    assert s._can_explore(p, cycle, Plan()) is False


# ---------------------------------------------------------------- claim-type rules, statistics, facts

from src.research_programs import facts, stats  # noqa: E402

GRID_CODE = """
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV

def fit(train_x, train_y, seed):
    grid = {'svc__C': [0.1, 1]}
    search = GridSearchCV(Pipeline([('s', StandardScaler()), ('svc', SVC(kernel='rbf'))]), grid, cv=5)
    search.fit(train_x, train_y)
    return search.best_estimator_
"""
PLAIN_CODE = """
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

def fit(train_x, train_y, seed):
    return RandomForestClassifier(n_estimators=200, max_depth=8, random_state=seed).fit(train_x, train_y)
"""


def rich_trial(job_id, estimator, code, *, per_seed, cv=None, kind=None, control="baseline"):
    t = trial(job_id, estimator, mean=sum(per_seed) / len(per_seed), kind=kind, control=control)
    rnd = t["result"]["rounds"][0]
    rnd["metrics"]["per_seed"] = per_seed
    rnd["code_facts"] = facts.code_facts(code)
    if cv:
        t["result"]["cv_evaluation"] = {
            "status": "completed",
            "split": "development_train_only",
            "folds": len(cv[0]),
            "per_fold": cv[0],
            "baseline_per_fold": cv[1],
            "fold_fingerprint": "f",
            "train_fingerprint": "t",
        }
    return t


def rich_pack(with_cv=False, abstract="We study fuzzy template fusion of classifier outputs."):
    cv_svc = ([0.88, 0.87, 0.89, 0.88, 0.86], [0.74, 0.73, 0.75, 0.72, 0.74]) if with_cv else None
    cv_rf = ([0.89, 0.88, 0.90, 0.88, 0.88], [0.74, 0.73, 0.75, 0.72, 0.74]) if with_cv else None
    ts = [
        rich_trial("svc1", "SVC", GRID_CODE, per_seed=[0.8824] * 3, cv=cv_svc),
        rich_trial("rf1", "RandomForestClassifier", PLAIN_CODE, per_seed=[0.888, 0.890, 0.892], cv=cv_rf),
        rich_trial("abl1", "SVC", PLAIN_CODE, per_seed=[0.813] * 3, kind="ablation", control="svc1"),
    ]
    p = program(ts)
    p["state"]["cycles"][0]["literature_outcome"] = {
        "supporting_paper_ids": ["W1", "W2"],
        "diagnostics": {
            "ranked_candidates": [
                {"paper_id": "W1", "title": "On combining classifiers by templates"},
                {"paper_id": "W2", "title": "A neuro-fuzzy classifier"},
            ],
            "judge_decisions": [
                {"paper_id": "W1", "label": "supporting", "reason": "judge note", "abstract_excerpt": abstract},
                {
                    "paper_id": "W2",
                    "label": "supporting",
                    "reason": "judge note",
                    "abstract_excerpt": "A neuro-fuzzy classifier with Gaussian membership functions.",
                },
            ],
        },
    }
    report = {"terminal_status": "completed", "is_exploratory": False, "rigor": rigor.status(p)}
    return manuscript.build_evidence_pack(p, report, FakeRepo().catalog("pr1"))


def reasons(prose, pk):
    _, _, v = manuscript.validate_prose(prose, pk)
    return [r["reason"] for r in v["removed"]]


def test_code_facts_detect_search_preprocessing_and_params():
    f = facts.code_facts(GRID_CODE)
    assert f["hyperparameter_search"] and f["search_methods"] == ["GridSearchCV"]
    assert f["search_grids"] == [{"svc__C": [0.1, 1]}] and f["cross_validation_in_code"]
    assert f["preprocessing_steps"] == ["StandardScaler"] and f["estimator_params"]["SVC"] == {"kernel": "rbf"}
    g = facts.code_facts(PLAIN_CODE)
    assert not g["hyperparameter_search"] and not g["cross_validation_in_code"]
    assert g["estimator_params"]["RandomForestClassifier"] == {"n_estimators": 200, "max_depth": 8}
    assert facts.seed_determinism([0.5, 0.5, 0.5]) == "deterministic_under_seeds"
    assert facts.seed_determinism([0.5, 0.51]) == "seed_sensitive"


def test_pack_carries_code_facts_seed_behaviour_and_abstracts():
    pk = rich_pack()
    by = {t["id"]: t for t in pk["trials"]}
    assert (
        by["svc1"]["code_facts"]["hyperparameter_search"]
        and by["svc1"]["seed_behaviour"] == "deterministic_under_seeds"
    )
    assert by["rf1"]["seed_behaviour"] == "seed_sensitive"
    assert pk["literature"][0]["abstract_excerpt"].startswith("We study") and "note" not in pk["literature"][0]


def test_fake_tuning_claim_removed():
    pk = rich_pack()
    # rf1's code has no hyperparameter search.
    assert reasons({"methods": "Hyperparameters were tuned with grid search for the forest [rf1]."}, pk) == [
        "tuning_claim_contradicts_code_facts"
    ]
    # Uncited claim covers every trial; abl1 and rf1 have no search.
    assert reasons({"abstract": "Hyperparameters were selected via cross-validation."}, pk) == [
        "tuning_claim_contradicts_code_facts"
    ]
    # True claim, cited, is kept.
    assert reasons({"methods": "The SVC used grid search with cross-validation [svc1]."}, pk) == []
    # A negated claim that matches the facts is kept.
    assert reasons({"methods": "No hyperparameter search was performed for the forest [rf1]."}, pk) == []


def test_robustness_claim_on_deterministic_trial_removed():
    pk = rich_pack()
    assert reasons({"methods": "The SVC was run with 3 seeds to ensure robustness [svc1]."}, pk) == [
        "seed_robustness_claim_on_deterministic_trial"
    ]
    assert reasons({"methods": "The forest was stable across 3 seeds [rf1]."}, pk) == []


def test_significance_without_test_removed_everywhere():
    pk = rich_pack()  # no CV; only deterministic SVCs pair with the forest -> no tests
    assert not pk["statistics"]["comparisons"]
    r = reasons(
        {
            "abstract": "The forest significantly outperforms the baseline [rf1].",
            "ablation": "This confirms that gamma matters [abl1] [svc1].",
            "conclusion": "The results conclusively favour the forest [rf1].",
        },
        pk,
    )
    assert r == ["statistical_claim_without_test"] * 3
    md = manuscript.compose(pk, {"results": "x"})["manuscript"]
    assert "No statistical test was performed" in md


def test_significance_allowed_with_cv_test():
    pk = rich_pack(with_cv=True)
    comps = pk["statistics"]["comparisons"]
    vs_base = next(c for c in comps if c["a"] == "svc1" and c["b"] == "baseline")
    assert vs_base["unit"] == "cv_fold" and vs_base["n"] == 5 and vs_base["p_value"] < 0.05
    assert reasons({"results": "The SVC was significantly higher than the baseline in CV folds [svc1]."}, pk) == []
    md = manuscript.compose(pk, {})["manuscript"]
    assert "paired t-test" in md and "svc1 − baseline" in md


def test_uncited_comparison_in_abstract_removed():
    pk = rich_pack()
    assert reasons({"abstract": "Non-linear models outperform the linear baseline."}, pk) == [
        "comparative_claim_without_trial_citation"
    ]
    assert reasons({"abstract": "The forest outperforms the baseline [rf1]."}, pk) == []


def test_ablation_compared_against_control_and_table_shows_delta_vs_control():
    pk = rich_pack()
    abl = next(t for t in pk["trials"] if t["id"] == "abl1")
    assert abl["ablation_control_id"] == "svc1"
    assert abs(abl["delta_vs_control"] - (0.813 - 0.8824)) < 1e-9
    assert reasons({"ablation": "The ablation scored lower than the baseline [abl1]."}, pk) == [
        "ablation_comparison_without_control_citation"
    ]
    assert reasons({"ablation": "The ablation scored lower than its control [abl1] [svc1]."}, pk) == []
    table = manuscript.ablation_table(pk)
    assert "Δ vs control" in table and "Δ vs baseline" in table
    assert "| abl1 | svc1 |" in table and "-0.0694" in table and "0.1130" in table


def _judged(prose, pk, table):
    """validate_prose with a fake citation-support LLM: table[paper_id] -> (supports, quote)."""
    import asyncio
    import json

    from src.agents.prompts.citation_support import CitationSupportResult, CitationSupportVerdict

    async def judge(inputs):
        return CitationSupportResult(
            verdicts=[
                CitationSupportVerdict(
                    item_id=i["item_id"],
                    supports=table.get(i["paper_id"], ("not_supported", ""))[0],
                    quote=table.get(i["paper_id"], ("not_supported", ""))[1],
                )
                for i in json.loads(inputs["items_text"])
            ]
        )

    return manuscript.validate_prose(prose, pk, asyncio.run(manuscript.check_citations(prose, pk, judge)))


def test_related_work_method_not_in_abstract_removed():
    pk = rich_pack()
    table = {"W2": ("supported", "A neuro-fuzzy classifier with Gaussian membership functions")}
    # A cited paper the support check rejects is dropped from the citation (the sentence goes when none remains).
    _, _, v = _judged({"related_work": "W1 proposes a neuro-fuzzy classifier [W1]."}, pk, table)
    assert [r["reason"] for r in v["removed"]] == ["unsupported_citation"]
    kept, _, v = _judged({"related_work": "Studies explore neuro-fuzzy classifiers [W1, W2]."}, pk, table)
    assert kept["related_work"] == "Studies explore neuro-fuzzy classifiers [W2]."
    assert [u["paper_id"] for u in v["unsupported_citation"]] == ["W1"]
    # With the citation kept (supported), the lexical method-name check still applies to related work.
    _, _, v = _judged(
        {"related_work": "W1 proposes a neuro-fuzzy classifier [W1]."},
        pk,
        {"W1": ("supported", "fuzzy template fusion of classifier outputs")},
    )
    assert [r["reason"] for r in v["removed"]] == ["method_not_in_cited_abstract:neuro-fuzzy"]
    # Without a citation the method check still applies.
    assert reasons({"related_work": "Studies explore neuro-fuzzy classifiers."}, pk)[0].startswith(
        "literature_claim_without_paper_citation"
    )
    assert reasons({"related_work": "One study fuses classifier outputs with fuzzy template fusion [W1]."}, pk) == []
    md = manuscript.compose(pk, {})["manuscript"]
    assert "Abstract excerpt" in md and "judge note" not in md


def test_rounded_numbers_accepted():
    pk = rich_pack()
    assert reasons({"results": "The forest reached 0.8900 accuracy [rf1]."}, pk) == []


def test_paired_statistics_helpers():
    c = stats.paired_comparison(
        [0.9, 0.91, 0.89, 0.92, 0.9], [0.8, 0.82, 0.79, 0.8, 0.81], unit="cv_fold", a_id="a", b_id="b"
    )
    assert abs(c["mean_diff"] - 0.1) < 1e-9 and c["ci95_low"] < 0.1 < c["ci95_high"] and c["p_value"] < 0.001
    assert c["sign_flip_p_value"] == 2 / 32
    assert abs(stats.t_test_p(2.776, 4) - 0.05) < 1e-3
    assert stats.paired_comparison([1, 1], [0, 0], unit="seed", a_id="a", b_id="b") is None


def test_deterministic_trial_needs_cv_for_rigor():
    det = trial("j1", "SVC")
    det["result"]["rounds"][0]["metrics"]["per_seed"] = [0.8, 0.8, 0.8]
    p = program(
        [
            det,
            trial("j2", "RandomForestClassifier"),
            trial("j3", "RandomForestClassifier", control="j2", factor="depth", kind="ablation"),
        ]
    )
    st = rigor.status(p)
    assert not st["met"]
    rep = next(i for i in st["items"] if i["item"] == "repeated_evaluation")
    assert rep["deterministic_without_cv"] == ["j1"]
    assert any("cv_folds" in m for m in st["missing"])
    det["result"]["cv_evaluation"] = {"status": "completed", "per_fold": [0.8, 0.79, 0.81, 0.8, 0.8]}
    assert rigor.status(p)["met"]


def test_planned_cv_folds_follow_rigor_floor():
    class Plan:
        cv_folds = None

    p = program([], experiment_schema_version="classification_split")
    assert rigor.planned_cv_folds(p, Plan()) == 5
    Plan.cv_folds = 7
    assert rigor.planned_cv_folds(p, Plan()) == 7
    p["mission"]["experiment_schema_version"] = "classification_single"
    assert rigor.planned_cv_folds(p, Plan()) is None


def test_significance_requires_test_between_cited_trials():
    pk = rich_pack(with_cv=True)
    # svc1 vs rf1 share CV folds -> a pairwise test exists; abl1 has no CV -> no test with svc1.
    assert reasons({"results": "The forest was significantly higher than the SVC [rf1] [svc1]."}, pk) in (
        [],
        ["significance_claim_not_supported_by_test"],
    )
    assert reasons({"ablation": "The difference was statistically significant [abl1] [svc1]."}, pk) == [
        "statistical_claim_without_test"
    ]
    # Limitations may describe caveats of the tests that were performed.
    assert reasons({"limitations": "Statistical tests over folds are optimistic."}, pk) == []


def test_confounded_ablation_cannot_be_called_controlled():
    pk = rich_pack()
    abl = next(t for t in pk["trials"] if t["id"] == "abl1")
    assert any("hyperparameter search" in c for c in abl["ablation_confounds"])  # control used GridSearchCV
    assert reasons({"ablation": "Only gamma changed while other settings were held fixed [abl1] [svc1]."}, pk) == [
        "controlled_claim_on_confounded_ablation"
    ]
    md = manuscript.compose(pk, {})["manuscript"]
    assert "differs from its control svc1 in more than the declared factor" in md


def test_uncited_superlative_removed():
    pk = rich_pack()
    assert reasons({"conclusion": "The forest showed the highest performance."}, pk) == [
        "comparative_claim_without_trial_citation"
    ]


def test_ablation_statistical_claim_needs_test_against_control():
    pk = rich_pack(with_cv=True)
    for t in pk["trials"]:
        if t["id"] == "abl1":
            t["cv"] = {"status": "not_run"}
    pk["statistics"]["comparisons"].append({"a": "abl1", "b": "baseline", "unit": "cv_fold", "n": 5, "p_value": 0.001})
    # A test against the baseline does not license a claim about the ablated factor.
    assert reasons({"abstract": "The ablation confirms that gamma matters [abl1]."}, pk) == [
        "statistical_claim_without_test"
    ]
