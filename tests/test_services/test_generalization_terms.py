"""Generic fixes: date fragments are not aliases; joined/spaced domain-term variants match (no network)."""

from urllib.parse import unquote_plus

from src.agents.literature_policy import anchor_queries, in_domain, select_candidates, validate_direct_quote
from src.services.academic_search import _anchor_search_query, _arxiv_search_query, cooccurrence_pairs
from src.services.dataset_aliases import (
    alias_quality_ok,
    calendar_word,
    derive_literature_domain_terms,
    extract_aliases,
    merge_domain_terms,
)
from src.services.term_variants import collapse_variants, compact_key, spaced_form, text_contains_term

# Exact OpenML 1597 description (public metadata; the "Source" line is the span
# recorded in audit/holdout_T3_20261003/T3_ON_relative/00_alias_derivation.json).
OPENML_1597 = {
    "name": "creditcard",
    "description": (
        "**Author**: Andrea Dal Pozzolo, Olivier Caelen and Gianluca Bontempi  \n"
        "**Source**: Credit card fraud detection - Date 25th of June 2015  \n"
        "**Please cite**: Andrea Dal Pozzolo, Olivier Caelen, Reid A. Johnson and Gianluca Bontempi. "
        "Calibrating Probability with Undersampling for Unbalanced Classification. In Symposium on "
        "Computational Intelligence and Data Mining (CIDM), IEEE, 2015  \n\n"
        "The datasets contains transactions made by credit cards in September 2013 by european cardholders. "
        "This dataset present transactions that occurred in two days, where we have 492 frauds out of 284,807 "
        "transactions. The dataset is highly unbalanced, the positive class (frauds) account for 0.172% of all "
        "transactions.\n\n"
        "It contains only numerical input variables which are the result of a PCA transformation. Unfortunately, "
        "due to confidentiality issues, we cannot provide the original features and more background information "
        "about the data. Features V1, V2, ... V28 are the principal components obtained with PCA, the only "
        "features which have not been transformed with PCA are 'Time' and 'Amount'. Feature 'Time' contains the "
        "seconds elapsed between each transaction and the first transaction in the dataset. The feature 'Amount' "
        "is the transaction Amount, this feature can be used for example-dependant cost-senstive learning. "
        "Feature 'Class' is the response variable and it takes value 1 in case of fraud and 0 otherwise.\n\n"
        "The dataset has been collected and analysed during a research collaboration of Worldline and the Machine "
        "Learning Group (mlg.ulb.ac.be) of ULB (Université Libre de Bruxelles) on big data mining and fraud "
        "detection. More details on current and past projects on related topics are available on "
        "http://mlg.ulb.ac.be/BruFence and http://mlg.ulb.ac.be/ARTML."
    ),
    "citation": None,
}


def _terms(meta, words=frozenset()):
    return [a["term"] for a in extract_aliases(meta, common_words=words)]


# ---- 1. date fragments ----------------------------------------------------


def test_openml_1597_yields_no_date_alias():
    got = _terms(OPENML_1597)
    assert "june" not in got and "september" not in got
    assert not any(calendar_word(t) for t in got)
    assert got[0] == "creditcard"


def test_openml_1597_derives_spaced_form_with_span():
    aliases = extract_aliases(OPENML_1597, source_label="openml:1597")
    spaced = [a for a in aliases if a["kind"] == "spaced_form"]
    assert [a["term"] for a in spaced] == ["credit card"]
    assert "Credit card fraud detection" in spaced[0]["span"]
    terms, prov = merge_domain_terms(["creditcard"], aliases)
    assert terms == ["creditcard", "credit card"]
    assert prov["creditcard"] == "user" and "june" not in terms


def test_derive_with_fake_fetch_uses_1597_description():
    fetch = lambda _id: {"data_set_description": OPENML_1597}  # noqa: E731
    terms, _ = derive_literature_domain_terms(
        ["creditcard"], [{"name": "creditcard", "provenance": "OpenML 1597"}], fetch=fetch
    )
    assert terms == ["creditcard", "credit card"]


def test_generic_date_expressions_rejected():
    for desc in (
        "**Source**: ZEPHYR archive, released 3rd of March 2011.\n",
        "**Source**: ZEPHYR archive, released on Tuesday, March 3, 2011.\n",
        "Hosted by the ZEPHYR repository since October 2012 (2012-10-01).\n",
        "**Source**: ZEPHYR database - Date 25th of Nopember 2015\n",  # date context, even with a misspelt month
    ):
        got = _terms({"name": "x1", "description": desc})
        assert "zephyr" in got, desc
        for noise in ("march", "tuesday", "october", "nopember", "3rd"):
            assert noise not in got, (desc, noise)


def test_alias_quality_minimum():
    for bad in ("june", "Sept", "monday", "25th", "first", "2015", "ab", "x9", "source", "openml"):
        assert not alias_quality_ok(bad), bad
    for good in ("uci", "keel", "elena", "worldline"):
        assert alias_quality_ok(good), good


def test_alias_requires_source_like_trigger():
    weak_only = "Released from the BRAEMAR project.\n"
    assert _terms({"name": "xset", "description": weak_only}) == ["xset"]
    for desc in (
        "The samples were collected by the BRAEMAR survey team.\n",
        "The data originates from the BRAEMAR survey.\n",
        "**Source**: BRAEMAR\n",
        "See [BRAEMAR](https://example.org/b).\n",
    ):
        assert "braemar" in _terms({"name": "x1", "description": desc}), desc


# ---- 2. joined / spaced / hyphen / CamelCase ------------------------------


def test_variant_matching_both_ways():
    assert compact_key("CreditCard") == compact_key("credit-card") == compact_key("credit_card") == "creditcard"
    assert text_contains_term("Credit card fraud detection with SMOTE", "creditcard")
    assert text_contains_term("A creditcard benchmark", "credit card")
    assert text_contains_term("CreditCard dataset", "credit card")
    assert text_contains_term("credit-card transactions", "creditcard")
    assert text_contains_term("credit_card data", "creditcard")
    assert text_contains_term("TabPFN beats boosting", "tabpfn")
    assert not text_contains_term("adulterated card credit", "creditcard")
    assert not text_contains_term("cards of credit", "creditcard")


def test_in_domain_and_select_candidates_accept_spaced_form():
    paper = {
        "paper_id": "p1",
        "title": "Credit card fraud detection under imbalance",
        "abstract": "We compare SMOTE and class weights for fraud detection on credit card transactions.",
    }
    other = {"paper_id": "p2", "title": "Image segmentation", "abstract": "Segmentation of medical images."}
    assert in_domain(paper, ["creditcard"]) and not in_domain(other, ["creditcard"])
    state = {"literature_context": {"domain_terms": ["creditcard"]}}
    _, diag = select_candidates([paper, other], state, ["fraud detection SMOTE"], 10)
    assert diag["domain_candidates"] == 1


def test_direct_quote_rule_accepts_spaced_form():
    abstract = "On the credit card dataset, class weighting beats SMOTE."
    paper = {"abstract": abstract, "evidence_quote": abstract, "evidence_basis": "abstract_only"}
    assert validate_direct_quote(paper, ["creditcard"]) == (True, "verbatim_quote_ok")


def test_spaced_form_derivation():
    assert spaced_form("creditcard", ["**Source**: Credit card fraud detection"]) == "credit card"
    assert spaced_form("credit-card") == "credit card"
    assert spaced_form("phoneme", ["Phoneme data from ELENA"]) is None
    assert collapse_variants(["creditcard", "credit card", "TabPFN"]) == ["credit card", "TabPFN"]


def test_anchoring_prefers_natural_spaced_form():
    terms = ["creditcard", "credit card"]
    assert anchor_queries(["SMOTE vs class weights"], terms) == ["credit card SMOTE vs class weights"]
    assert anchor_queries(["Credit card fraud SMOTE"], ["creditcard"]) == ["Credit card fraud SMOTE"]
    assert _anchor_search_query("SMOTE class weights", terms) == "credit card SMOTE class weights"
    assert _anchor_search_query("credit card fraud", ["creditcard"]) == "credit card fraud"
    q = unquote_plus(_arxiv_search_query("Credit card fraud SMOTE", anchor_terms=["creditcard"]))
    assert q.startswith('all:"credit card"') and "all:credit AND" not in q
    q = unquote_plus(_arxiv_search_query("fraud SMOTE", anchor_terms=terms))
    assert q.startswith('all:"credit card"')


def test_cooccurrence_pairs_do_not_pair_a_term_with_its_own_variant():
    assert cooccurrence_pairs(["creditcard", "credit card"]) == []
    assert cooccurrence_pairs(["creditcard", "credit card", "ulb"]) == [("credit card", "ulb")]
    assert cooccurrence_pairs(["phoneme", "elena", "keel"]) == [("phoneme", "elena"), ("phoneme", "keel")]
