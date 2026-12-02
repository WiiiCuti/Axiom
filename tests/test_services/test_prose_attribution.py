"""Unverified attributions and citation support in advisor/LLM prose.

Fixtures use invented surnames and placeholder concepts ("zorbic lattice", "quandle flux"):
the rules under test are topic-agnostic.
"""

import asyncio
import copy
import inspect

from src.agents.nodes import axiom
from src.agents.prompts.citation_support import CitationSupportResult, CitationSupportVerdict
from src.research_programs import citation_support, manuscript, premise, prose_attribution
from src.research_programs.advisor import ResearchAdvisor
from tests.test_services.test_premise_check import (
    ILL_POSED,
    PremiseAdvisor,
    ill_posed_program_after_literature,
    program,
    service,
)

REFS = [
    {
        "id": "P1",
        "title": "Bounds on zorbic lattice flux",
        "authors": ["Ada Okafor", "Lin Marwick"],
        "year": 2017,
        "abstract_excerpt": "We prove that a zorbic lattice cannot conserve quandle flux under any finite partition.",
    },
]


# ---------------------------------------------------------------- FIX 1: unverified attributions


def test_unverified_author_year_pair_rewritten_as_unattributed():
    text = "As established by Lindqvist et al. (2016) and Haverty (2017), the two properties exclude each other."
    out, hits = prose_attribution.sanitize_attributions(text, REFS)
    assert out == "As established by prior work, the two properties exclude each other."
    assert [h["mention"] for h in hits] == ["Lindqvist et al. (2016)", "Haverty (2017)"]
    assert all(h["kind"] == "author_year" for h in hits)


def test_author_year_matching_a_retrieved_paper_is_kept():
    for text in (
        "Okafor et al. (2017) prove the bound.",
        "Marwick (2018) proves the bound.",
        "The bound holds (Okafor and Marwick, 2017).",
    ):
        out, hits = prose_attribution.sanitize_attributions(text, REFS)
        assert out == text and hits == [], text
    # surname matches but the year is far off: not the retrieved paper
    out, hits = prose_attribution.sanitize_attributions("Okafor (2003) proves the bound.", REFS)
    assert out == "Prior work proves the bound." and hits[0]["year"] == "2003"


def test_parenthetical_keeps_verified_items_and_drops_unverified():
    out, hits = prose_attribution.sanitize_attributions(
        "The bound is tight (Haverty, 2009; Okafor et al., 2017).", REFS
    )
    assert out == "The bound is tight (Okafor et al., 2017)." and hits[0]["mention"] == "Haverty, 2009"
    out, _ = prose_attribution.sanitize_attributions("The bound is tight (Haverty and Lee, 2009).", REFS)
    assert out == "The bound is tight."


def test_possessive_et_al_and_title_mentions():
    out, hits = prose_attribution.sanitize_attributions("Haverty's (2002) theorem rules it out.", REFS)
    assert out == "A known theorem rules it out." and hits
    out, hits = prose_attribution.sanitize_attributions("Lindqvist et al. showed this.", REFS)
    assert out == "Prior work showed this." and hits[0]["kind"] == "author_et_al"
    out, hits = prose_attribution.sanitize_attributions(
        'The paper "Inherent Limits of Quandle Partitions" proves it.', REFS
    )
    assert out == "Prior work proves it." and hits[0]["kind"] == "title"
    # a retrieved title, an abstract quotation and the objective are not unverified attributions
    for text in (
        'As "Bounds on Zorbic Lattice Flux" shows, it fails.',
        'The abstract states "a zorbic lattice cannot conserve quandle flux".',
        'The objective "Can A Lattice Conserve Flux" was assessed.',
    ):
        out, hits = prose_attribution.sanitize_attributions(text, REFS, ["Can a lattice conserve flux"])
        assert out == text and hits == [], text
    # eponymous results without a year are not paper attributions
    assert prose_attribution.sanitize_attributions("Jensen's inequality holds.", REFS) == (
        "Jensen's inequality holds.",
        [],
    )


def test_manuscript_prose_attribution_rewritten_and_listed():
    p, svc = ill_posed_program_after_literature([])
    rep = svc._build_report(p, "blocked:x", terminal_status="blocked", blocked_reason="x")
    pack = manuscript.build_evidence_pack(p, rep, [])
    out = manuscript.compose(
        pack, {"introduction": "Haverty (2001) showed that property A excludes property B."}, source="llm"
    )
    assert "Haverty" not in out["manuscript"]
    assert "Prior work showed that property A excludes property B." in out["manuscript"]
    ua = out["validation"]["unverified_attribution"]
    assert ua and ua[0]["section"] == "introduction" and ua[0]["mention"] == "Haverty (2001)"


def test_premise_explanation_names_removed_from_report_and_manuscript():
    named = copy.deepcopy(ILL_POSED)
    named["explanation"] = "As established by Lindqvist et al. (2016) and Haverty (2017), result 1 settles it."
    named["known_theoretical_results"][0]["statement"] += " (Haverty, 2017)"
    p = program()
    asyncio.run(service(PremiseAdvisor(named))._tick(p))
    svc = service(PremiseAdvisor(named))
    svc._absorb_premise_evidence(
        p, p["state"]["cycles"][0], {"premise_evidence": {"status": "completed", "papers": []}}
    )
    rep = svc._build_report(p, "blocked:x", terminal_status="blocked", blocked_reason="x")
    pa = rep["premise_assessment"]
    assert "Lindqvist" not in rep["conclusion"] and "Haverty" not in rep["conclusion"]
    assert "As established by prior work, result 1 settles it." in pa["user_statement"]
    assert {u["field"] for u in pa["unverified_attributions"]} == {
        "explanation",
        "known_theoretical_results[1].statement",
    }
    assert "Lindqvist" in pa["advisor_original"]["explanation"]  # raw advisor text kept for audit only
    out = manuscript.compose(manuscript.build_evidence_pack(p, rep, []))
    assert "Lindqvist" not in out["manuscript"] and "Haverty" not in out["manuscript"]
    sections = {u["section"] for u in out["validation"]["unverified_attribution"]}
    assert sections == {"premise_assessment"} and len(out["validation"]["unverified_attribution"]) == 3


def test_premise_names_of_retrieved_paper_are_kept():
    named = copy.deepcopy(ILL_POSED)
    named["explanation"] = "Okafor et al. (2017) settle it."
    papers = [
        {
            "paper_id": "T1",
            "title": "Bounds on zorbic lattice flux",
            "authors": ["Ada Okafor"],
            "year": 2017,
            "relation": "states_theoretical_result",
            "evidence_quote": "cannot conserve quandle flux",
        }
    ]
    p = program()
    asyncio.run(service(PremiseAdvisor(named))._tick(p))
    svc = service(PremiseAdvisor(named))
    svc._absorb_premise_evidence(
        p, p["state"]["cycles"][0], {"premise_evidence": {"status": "completed", "papers": papers}}
    )
    pa = svc._build_report(p, "blocked:x", terminal_status="blocked", blocked_reason="x")["premise_assessment"]
    assert pa["explanation"] == "Okafor et al. (2017) settle it." and pa["unverified_attributions"] == []


def test_premise_prompt_requires_name_free_prose():
    src = inspect.getsource(ResearchAdvisor.premise)
    assert "NAME-FREE" in src and "Do not name authors, papers, titles, years or venues" in src
    assert "Never name authors, years or paper titles from background knowledge" in inspect.getsource(
        ResearchAdvisor.write_report
    )


def test_retrieved_papers_carry_author_names():
    assert axiom._author_names([{"name": " Ada  Okafor "}, "Lin Marwick", {"name": ""}]) == [
        "Ada Okafor",
        "Lin Marwick",
    ]
    refs = premise.reference_papers(
        {
            "cycles": [],
            "premise_evidence": {
                "papers": [
                    {
                        "paper_id": "T1",
                        "title": "t",
                        "authors": ["Ada Okafor"],
                        "year": 2017,
                        "relation": "states_theoretical_result",
                        "evidence_quote": "q",
                        "abstract_excerpt": "a",
                    }
                ]
            },
        }
    )
    assert refs[0]["authors"] == ["Ada Okafor"] and refs[0]["abstract_excerpt"] == "a q"


# ---------------------------------------------------------------- FIX 2: citation support (LLM entailment)

LIT = {
    "P1": {
        "title": "Bounds on zorbic lattice flux",
        "abstract_excerpt": "We prove that a zorbic lattice cannot conserve quandle flux under finite partitions.",
    },
    "P2": {
        "title": "Sampling heuristics for graph colouring",
        "abstract_excerpt": "We compare greedy colouring orders.",
    },
    "P3": {
        "title": "Survey of partition schemes",
        "abstract_excerpt": "Partition schemes for sparse matrices are surveyed.",
    },
    "P4": {"title": "Notes on flux", "abstract_excerpt": ""},
}


class FakeJudge:
    """Fake LLM: table[(paper_id)] -> (supports, quote), or an exception to raise for every batch."""

    def __init__(self, table=None, error=None, omit=()):
        self.table, self.error, self.omit, self.calls = table or {}, error, set(omit), []

    async def __call__(self, inputs):
        import json as _json

        items = _json.loads(inputs["items_text"])
        self.calls.append(items)
        if self.error:
            raise self.error
        return CitationSupportResult(
            verdicts=[
                CitationSupportVerdict(
                    item_id=i["item_id"],
                    supports=self.table.get(i["paper_id"], ("not_supported", ""))[0],
                    quote=self.table.get(i["paper_id"], ("not_supported", ""))[1],
                )
                for i in items
                if i["paper_id"] not in self.omit
            ]
        )


def judge_sentence(sentence, judge, lit=LIT):
    items = [
        {
            "key": citation_support.item_key(sentence, pid),
            "sentence": sentence,
            "paper_id": pid,
            "title": lit[pid]["title"],
            "abstract_excerpt": lit[pid]["abstract_excerpt"],
        }
        for pid in prose_attribution.cited_papers(sentence, lit)
    ]
    raw = asyncio.run(citation_support.check_items(items, judge))
    verdicts = {it["paper_id"]: raw.get(it["key"]) for it in items}
    return prose_attribution.drop_unsupported_citations(sentence, lit, verdicts)


def test_paraphrase_supported_by_llm_is_kept_with_its_quote():
    # Almost no word overlap with the abstract: the old word matcher dropped such paraphrases.
    s = "Finite splittings make it impossible for these structures to preserve the flow [P1]."
    out, recs = judge_sentence(s, FakeJudge({"P1": ("supported", "cannot  conserve QUANDLE flux")}))
    assert out == s
    assert recs == [
        {
            "paper_id": "P1",
            "decision": "kept",
            "verdict": "supported",
            "llm_supports": "supported",
            "quote": "cannot  conserve QUANDLE flux",
            "quote_verified": True,
            "check_status": "checked",
            "error": None,
        }
    ]


def test_fabricated_quote_drops_the_citation():
    s = "Zorbic lattices conserve flux under coarse partitions [P1, P3]."
    judge = FakeJudge(
        {
            "P1": ("supported", "zorbic lattices always conserve flux"),
            "P3": ("partial", "Partition schemes for sparse matrices"),
        }
    )
    out, recs = judge_sentence(s, judge)
    assert out == "Zorbic lattices conserve flux under coarse partitions [P3]."
    assert [(r["paper_id"], r["decision"], r["verdict"]) for r in recs] == [
        ("P1", "dropped", "fabricated_quote"),
        ("P3", "kept", "partial"),
    ]


def test_not_supported_drops_citation_and_sentence_when_none_remains():
    out, recs = judge_sentence("Greedy orders conserve quandle flux [P2].", FakeJudge({}))
    assert out is None and recs[0]["verdict"] == "not_supported" and recs[0]["decision"] == "dropped"
    # A trial citation survives when the paper citation is dropped.
    out, _ = judge_sentence("Greedy orders were tested [P2] [j1].", FakeJudge({}))
    assert out == "Greedy orders were tested [j1]."


def test_llm_error_marks_citations_unchecked_and_keeps_sentence():
    s = "A zorbic lattice cannot conserve quandle flux [P1, P2]."
    out, recs = judge_sentence(s, FakeJudge(error=RuntimeError("provider down")))
    assert out == s
    assert {r["verdict"] for r in recs} == {"unchecked"} and {r["decision"] for r in recs} == {"unchecked"}
    assert all(r["error"] == "RuntimeError" for r in recs)
    # A verdict missing from the LLM response is unchecked too, never "supported".
    out, recs = judge_sentence(s, FakeJudge({"P1": ("supported", "cannot conserve quandle flux")}, omit={"P2"}))
    assert out == s and [(r["paper_id"], r["verdict"]) for r in recs] == [("P1", "supported"), ("P2", "unchecked")]
    assert recs[1]["error"] == "no_verdict_returned"
    # No verdict supplied at all (e.g. no check ran): unchecked.
    out, recs = prose_attribution.drop_unsupported_citations(s, LIT)
    assert out == s and {r["verdict"] for r in recs} == {"unchecked"}


def test_empty_abstract_prefiltered_without_llm_call():
    judge = FakeJudge({"P4": ("supported", "Notes on flux")})
    out, recs = judge_sentence("Flux has notes [P4].", judge)
    assert out is None and recs[0]["verdict"] == "empty_abstract" and judge.calls == []


def test_checks_are_batched():
    lit = {f"Q{i}": {"title": f"Paper {i}", "abstract_excerpt": "Five words in this abstract here."} for i in range(10)}
    items = [
        {
            "key": f"k{i}",
            "sentence": f"S {i} [Q{i}].",
            "paper_id": f"Q{i}",
            "title": lit[f"Q{i}"]["title"],
            "abstract_excerpt": lit[f"Q{i}"]["abstract_excerpt"],
        }
        for i in range(10)
    ]
    judge = FakeJudge({})
    out = asyncio.run(citation_support.check_items(items, judge, batch_size=8))
    assert [len(c) for c in judge.calls] == [8, 2] and len(out) == 10


def test_manuscript_validation_records_per_citation_verdicts():
    p, svc = ill_posed_program_after_literature([])
    rep = svc._build_report(p, "blocked:x", terminal_status="blocked", blocked_reason="x")
    pack = manuscript.build_evidence_pack(p, rep, [])
    pack["literature"] = [{"id": k, "role": "supporting", **v} for k, v in LIT.items()]
    prose = {
        "related_work": "A zorbic lattice cannot conserve quandle flux under finite partitions [P1, P2]. "
        "Greedy orders conserve quandle flux [P3]."
    }
    judge = FakeJudge({"P1": ("supported", "a zorbic lattice cannot conserve quandle flux")})
    verdicts = asyncio.run(manuscript.check_citations(prose, pack, judge))
    out = manuscript.compose(pack, prose, source="llm", citation_verdicts=verdicts)
    rw = out["manuscript"].split("## Related Work")[1].split("## Methods")[0]
    assert "under finite partitions [P1]." in rw and "[P1, P2]" not in rw and "Greedy orders" not in rw
    v = out["validation"]
    assert [(u["paper_id"], u["action"]) for u in v["unsupported_citation"]] == [
        ("P2", "dropped_from_citation"),
        ("P3", "sentence_removed"),
    ]
    assert [(c["paper_id"], c["verdict"], c["quote"]) for c in v["citation_checks"]] == [
        ("P1", "supported", "a zorbic lattice cannot conserve quandle flux"),
        ("P2", "not_supported", ""),
        ("P3", "not_supported", ""),
    ]
    assert v["removed_by_reason"]["unsupported_citation"] == 1 and v["citation_unchecked"] == 0


def test_synthesize_runs_the_check_and_fails_closed_on_error():
    p, svc = ill_posed_program_after_literature([])
    rep = svc._build_report(p, "blocked:x", terminal_status="blocked", blocked_reason="x")

    async def writer(pack):
        pack["literature"].extend({"id": k, "role": "supporting", **v} for k, v in LIT.items())
        return {"related_work": "A zorbic lattice cannot conserve quandle flux [P1]."}

    out = asyncio.run(manuscript.synthesize(p, rep, [], writer, citation_invoke=FakeJudge(error=TimeoutError())))
    v = out["validation"]
    assert [(c["paper_id"], c["verdict"]) for c in v["citation_checks"]] == [("P1", "unchecked")]
    assert "quandle flux [P1]." in out["manuscript"] and v["citation_unchecked"] == 1


def test_method_terms_ignore_function_words_and_verbs():
    terms = manuscript.method_terms(
        "A kernel-induced random forest was proposed to improve upon traditional methods like neural networks [W1]."
    )
    assert "like" not in terms and "traditional" not in terms and "neural" in terms
    terms = manuscript.method_terms("Objective functions have been characterized to identify admissible methods [W2].")
    assert "identify" not in terms and "admissible" in terms


def test_query_refinement_long_diagnosis_is_clipped_not_rejected():
    from src.agents.prompts.query_refinement import DIAGNOSIS_MAX_CHARS, QueryRefinementResult

    r = QueryRefinementResult.model_validate(
        {"diagnosis": "d" * 1600, "sub_queries": ["q1"], "required_terms": [], "excluded_terms": []}, strict=True
    )
    assert len(r.diagnosis) == DIAGNOSIS_MAX_CHARS and r.sub_queries == ["q1"]
