"""Duplicate provider records of one work must be merged and counted once."""

from src.agents.literature_policy import check_direct_coverage, unique_work_label_counts
from src.services.academic_search import (
    AcademicSearchService,
    first_author_surname,
    group_same_works,
    is_preprint_doi,
    same_work_despite_doi,
)

TITLE = "An Investigation into the Prediction of Annual Income Levels Using a Modified Dataset"


def _paper(pid, title, doi=None, abstract="", label=None, source="openalex"):
    p = {
        "paper_id": pid,
        "title": title,
        "authors": [],
        "year": 2023,
        "doi": doi,
        "url": f"https://example.org/{pid}",
        "abstract": abstract,
        "cited_by_count": 0,
        "is_open_access": True,
        "source": source,
    }
    if label:
        p["relevance_label"] = label
    return p


def test_same_title_different_ids_counted_once():
    papers = [
        _paper("W1", TITLE, label="direct"),
        _paper("s2:abc", TITLE.upper() + ".", label="direct", source="semantic_scholar"),
    ]
    assert unique_work_label_counts(papers) == (1, 0)
    ok, _ = check_direct_coverage({}, 2, 0, papers=papers)
    assert not ok


def test_same_doi_different_titles_counted_once():
    papers = [
        _paper("W1", "Title variant one", doi="10.1/ABC", label="supporting"),
        _paper("s2:x", "A rather different provider title", doi="https://doi.org/10.1/abc", label="direct"),
    ]
    assert unique_work_label_counts(papers) == (1, 0)  # best label wins


def test_titles_differing_by_a_word_not_merged():
    a = _paper("W1", "Gradient boosting improves income prediction", label="direct")
    b = _paper("W2", "Gradient boosting improves wage prediction", label="direct")
    c = _paper("W3", "Income prediction improves gradient boosting", label="direct")
    assert len(group_same_works([a, b, c])) == 3
    assert unique_work_label_counts([a, b, c]) == (3, 0)


def test_latex_and_punctuation_normalized():
    a = _paper("W1", r"Learning on \textit{UCI Adult}: a study")
    b = _paper("W2", "Learning on UCI-Adult -- A Study")
    assert len(group_same_works([a, b])) == 1


def test_merge_keeps_richer_abstract_and_all_ids():
    short = _paper("W1", TITLE, doi="10.9/x", abstract="short")
    rich = _paper("s2:abc", TITLE, abstract="a much longer abstract text", source="semantic_scholar")
    (merged,) = AcademicSearchService._deduplicate([short, rich])
    assert merged["abstract"] == "a much longer abstract text"
    assert merged["doi"] == "10.9/x"
    assert set(merged["merged_paper_ids"]) == {"W1", "s2:abc"}


def test_transitive_doi_and_title_grouping():
    a = _paper("A", "First title of the shared work", doi="10.5/q")
    b = _paper("B", "Second title of the shared work", doi="10.5/q")
    c = _paper("C", "Second title of the shared work")
    assert len(group_same_works([a, b, c])) == 1


def test_same_title_different_dois_stay_separate():
    from src.services.academic_search import group_same_works

    title = "A Comparative Study of Classifiers on Census Income Data"
    a = {"paper_id": "a", "title": title, "doi": "10.1/aaa"}
    b = {"paper_id": "b", "title": title, "doi": "10.1/bbb"}
    c = {"paper_id": "c", "title": title}
    groups = group_same_works([a, b, c])
    ids = [sorted(p["paper_id"] for p in g) for g in groups]
    assert len(groups) == 2 and not any({"a", "b"} <= set(g) for g in ids)


def test_short_generic_titles_are_not_identity():
    from src.services.academic_search import group_same_works

    a = {"paper_id": "a", "title": "Editorial"}
    b = {"paper_id": "b", "title": "Editorial"}
    assert len(group_same_works([a, b])) == 2


# ---------------------------------------------------------------- same title, different DOIs (2026-10-12)
# A preprint and its journal version (or one article registered twice) share a title but never a DOI.
# They are merged only under an LLM-free heuristic: same first-author surname, OR |year diff| <= 2, OR one
# DOI is a preprint DOI. Unrelated papers with a generic title and different DOIs stay separate.


SHARED = "Boosted ensembles on tabular benchmarks: an empirical comparison"


def _rec(pid, doi, authors=(), year=None, title=SHARED, label=None, source="openalex"):
    p = _paper(pid, title, doi=doi, label=label, source=source)
    p["authors"], p["year"] = list(authors), year
    return p


def test_arxiv_preprint_and_journal_version_merge_and_keep_both_dois_and_ids():
    pre = _rec("arxiv:2401.1", "10.48550/arXiv.2401.00001", ["Ada Lovelace"], 2024, label="direct", source="arxiv")
    jour = _rec("W9", "10.1000/journal.2025.7", ["A. Lovelace", "C. Babbage"], 2025, label="supporting")
    assert is_preprint_doi(pre["doi"]) and not is_preprint_doi(jour["doi"])
    assert len(group_same_works([pre, jour])) == 1
    (merged,) = AcademicSearchService._deduplicate([pre, jour])
    assert merged["paper_id"] == "W9"  # journal version is the canonical record
    assert set(merged["merged_paper_ids"]) == {"arxiv:2401.1", "W9"}
    assert set(merged["merged_dois"]) == {"10.48550/arXiv.2401.00001", "10.1000/journal.2025.7"}
    assert unique_work_label_counts([pre, jour]) == (1, 0)


def test_same_first_author_surname_merges_despite_different_dois_and_distant_years():
    a = _rec("a", "10.1/aaa", ["Grace Hopper", "X. Y."], 2015)
    b = _rec("b", "10.2/bbb", ["Hopper, Grace"], 2021)
    assert first_author_surname(a) == first_author_surname(b) == "hopper"
    assert same_work_despite_doi(a, b)
    assert len(group_same_works([a, b])) == 1


def test_close_years_merge_without_author_information():
    a = _rec("a", "10.1/aaa", [], 2019)
    b = _rec("b", "10.2/bbb", [], 2021)
    c = _rec("c", "10.3/ccc", [], 2024)
    assert same_work_despite_doi(a, b) and not same_work_despite_doi(a, c)
    groups = group_same_works([a, b, c])
    assert [sorted(p["paper_id"] for p in g) for g in groups] == [["a", "b"], ["c"]]


def test_same_title_different_dois_different_authors_and_years_stay_separate():
    a = _rec("a", "10.1/aaa", ["Ada Lovelace"], 2010, label="direct")
    b = _rec("b", "10.2/bbb", ["Alan Turing"], 2020, label="direct")
    assert not same_work_despite_doi(a, b)
    assert len(group_same_works([a, b])) == 2
    assert unique_work_label_counts([a, b]) == (2, 0)
    assert "merged_dois" not in AcademicSearchService._deduplicate([a])[0]


def test_doi_less_record_joins_first_group_and_conflicting_member_blocks_join():
    # c has no DOI and joins a's group; b conflicts with a (different DOI, different author, 10 years apart).
    a = _rec("a", "10.1/aaa", ["Ada Lovelace"], 2010)
    c = _rec("c", None, [], None)
    b = _rec("b", "10.2/bbb", ["Alan Turing"], 2020)
    groups = group_same_works([a, c, b])
    assert [sorted(p["paper_id"] for p in g) for g in groups] == [["a", "c"], ["b"]]
