"""The mission objective's wording fixes a mechanism cycle's question type: the scope advisor cannot turn a
mechanism objective into a comparative cycle, and the advisor prompts ask it to preserve the type.
Objective wordings are the audited topics (tests may name them; decision code stays generic)."""

import asyncio
import inspect

import pytest

from src.agents.literature_policy import classify_question_type
from src.research_programs import advisor as advisor_module
from src.research_programs.schemas import PremiseAssessment, QuestionProposal
from tests.test_services.test_premise_check import ILL_POSED, PremiseAdvisor, program, service

COMPARATIVE_OBJECTIVES = {
    # audit/multitopic_gold_20261002/topics.json
    "T1": "Does a random forest outperform logistic regression in classification accuracy and AUC on the UCI Adult (Census Income) dataset?",
    "T2": "Does TabPFN match or outperform gradient-boosted trees (XGBoost/LightGBM/CatBoost) on small tabular classification datasets (<=10k rows)?",
    "T3": "Does SMOTE oversampling improve fraud recall/PR-AUC compared with class-weighted training on the Kaggle/ULB Credit Card Fraud Detection dataset?",
    "T4": "To what extent do non-linear decision boundaries, specifically those captured by kernel-based methods or ensemble models, improve classification performance on the Phoneme dataset compared to the linear assumptions inherent in the nearest-centroid baseline?",
    # audit/holdout_T5T6_20261005/run_live.py and audit/holdout_T7T8_20261005/run_live.py
    "T5": "Do gradient-boosted decision trees (e.g., XGBoost, LightGBM) outperform logistic regression for predicting in-hospital mortality of ICU patients on the MIMIC (MIMIC-III/MIMIC-IV) database?",
    "T6": "Does fine-tuned BERT outperform TF-IDF features with a linear SVM for spam detection on the UCI SMS Spam Collection dataset?",
    "T7": "Do graph neural networks outperform random forests for network intrusion detection on the CIC-IDS2017 dataset?",
    "T8": "Does CodeBERT outperform traditional token-based clone detectors (e.g., SourcererCC) for code clone detection on BigCloneBench?",
}
MECHANISM_OBJECTIVES = {
    "TB": "Why does increasing the number of trees in a random forest cause overfitting on the Phoneme dataset?",
    "NT": "How does the choice of kernel bandwidth (gamma) affect the generalization of RBF-kernel support vector machines on the Phoneme dataset?",
    "KN": "How does the number of neighbours (k) affect the generalization of k-nearest-neighbour classification on the Phoneme dataset?",
}
# Advisor rewrites observed in audit/mechanism_retrieval_20261012 (TB/run, NT/run): a reference comparison
# added to a mechanism question.
ADVISOR_REWRITES = {
    "TB": "How do different regularization parameters (e.g., max_depth, min_samples_leaf) affect the generalization performance of random forests on the Phoneme dataset compared to the nearest-centroid baseline?",
    "NT": "How does the choice of kernel bandwidth (gamma) affect the generalization performance of RBF-kernel support vector machines compared to random forest classifiers on the Phoneme dataset?",
}


@pytest.mark.parametrize("key", sorted(COMPARATIVE_OBJECTIVES))
def test_known_comparative_objectives_classify_comparative(key):
    assert classify_question_type(COMPARATIVE_OBJECTIVES[key]) == "comparative"


@pytest.mark.parametrize("key", sorted(MECHANISM_OBJECTIVES))
def test_mechanism_objectives_classify_mechanism(key):
    assert classify_question_type(MECHANISM_OBJECTIVES[key]) == "mechanism"


# ------------------------------------------------------------------ scope phase: objective wins


class TypedAdvisor(PremiseAdvisor):
    def __init__(self, assessment, question, question_type):
        super().__init__(assessment)
        self.proposal = (question, question_type)

    async def question(self, packet):
        self.questions += 1
        return QuestionProposal(
            question=self.proposal[0],
            question_type=self.proposal[1],
            rationale="Rationale of the advisor.",
            within_mission=True,
        )


SOUND = {
    "core_concepts": ["kernel bandwidth"],
    "premise_status": "sound",
    "explanation": "No known result applies.",
    "known_theoretical_results": [],
}


def _events(p):
    return [e for e in p["state"]["policy_events"] if e["effective"] == "objective_question_type"]


@pytest.mark.parametrize("key", ["TB", "NT"])
def test_mechanism_objective_overrides_advisor_comparative_type(key):
    p = program(objective=MECHANISM_OBJECTIVES[key])
    asyncio.run(service(TypedAdvisor(SOUND, ADVISOR_REWRITES[key], "comparative"))._tick(p))
    cycle = p["state"]["cycles"][0]
    assert cycle["question"] == ADVISOR_REWRITES[key]
    assert cycle["literature_context"]["question_type"] == "mechanism"
    ev = _events(p)
    assert len(ev) == 1 and ev[0]["advisor_question_type"] == "comparative"
    assert ev[0]["objective_question_type"] == "mechanism" and ev[0]["cycle"] == 1


def test_mechanism_objective_with_untyped_comparative_wording_is_still_mechanism():
    p = program(objective=MECHANISM_OBJECTIVES["KN"])
    question = "Does a small neighbourhood size outperform a large one on dataset D?"
    assert classify_question_type(question) == "comparative"
    asyncio.run(service(TypedAdvisor(SOUND, question, None))._tick(p))
    assert p["state"]["cycles"][0]["literature_context"]["question_type"] == "mechanism"
    ev = _events(p)
    assert len(ev) == 1 and ev[0]["advisor_question_type"] is None and ev[0]["proposal_question_type"] == "comparative"


def test_mechanism_objective_agreeing_advisor_logs_no_event():
    p = program(objective=MECHANISM_OBJECTIVES["NT"])
    asyncio.run(service(TypedAdvisor(SOUND, MECHANISM_OBJECTIVES["NT"], "mechanism"))._tick(p))
    assert p["state"]["cycles"][0]["literature_context"]["question_type"] == "mechanism"
    assert _events(p) == []


def test_comparative_objective_keeps_advisor_type():
    p = program(objective=COMPARATIVE_OBJECTIVES["T1"])
    asyncio.run(service(TypedAdvisor(SOUND, "How does tree depth affect accuracy on dataset D?", "mechanism"))._tick(p))
    assert p["state"]["cycles"][0]["literature_context"]["question_type"] == "mechanism"
    assert _events(p) == []
    p = program(objective=COMPARATIVE_OBJECTIVES["T1"])
    asyncio.run(service(TypedAdvisor(SOUND, "Does A outperform B on dataset D?", None))._tick(p))
    assert p["state"]["cycles"][0]["literature_context"]["question_type"] == "comparative"


def test_ill_posed_reframe_typed_comparative_on_mechanism_objective_is_mechanism():
    assessment = {
        **ILL_POSED,
        "reframe_question_type": "comparative",
        "suggested_reframe": "How far does property A degrade compared to a baseline model on dataset D?",
    }
    p = program(objective=MECHANISM_OBJECTIVES["TB"])
    advisor = PremiseAdvisor(assessment)
    asyncio.run(service(advisor)._tick(p))
    cycle = p["state"]["cycles"][0]
    assert cycle["premise_reframe"] and advisor.questions == 0
    assert cycle["literature_context"]["question_type"] == "mechanism"
    assert _events(p)[0]["advisor_question_type"] == "comparative"


# ------------------------------------------------------------------ advisor prompts preserve the type


def test_advisor_prompts_ask_to_preserve_the_objective_question_type():
    source = inspect.getsource(advisor_module.ResearchAdvisor.question)
    assert "PRESERVE THE OBJECTIVE'S QUESTION TYPE" in source
    assert "do not turn it into a head-to-head comparison" in source
    source = inspect.getsource(advisor_module.ResearchAdvisor.premise)
    assert "PRESERVE THE OBJECTIVE'S QUESTION TYPE" in source
    assert "do not add a comparison against another method" in source
    assert PremiseAssessment.model_fields["reframe_question_type"].default is None
