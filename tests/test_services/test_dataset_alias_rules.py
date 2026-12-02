"""Generic alias-extraction rules on synthetic OpenML-style descriptions (no network)."""

from src.services.dataset_aliases import common_english_words, extract_aliases, merge_domain_terms

# Small injected wordlist so the tests do not depend on the host's /usr/share/dict.
WORDS = {
    "annual",
    "harvest",
    "survey",
    "report",
    "quill",
    "learning",
    "neural",
    "networks",
    "technical",
    "letters",
    "pattern",
    "recognition",
    "march",
    "basic",
    "fast",
    "trees",
    "volume",
}

# 1. UCI-style page: Source line with link text, provenance prose, bibliography section.
UCI_STYLE = (
    "**Author**: R. Okafor, NORDLAB\n"
    "**Source**: [MORVEN](https://example.org/morven/42) - 2004\n"
    "**Please cite**: see below\n\n"
    "Each row describes one soil core. The cores were collected by the TARN Project and later\n"
    "deposited in the MORVEN archive.\n\n"
    "### Relevant Papers\n\n"
    "Okafor, R., Fast Learning Trees for Soil Data, IJCNN Proceedings, Technical Report TR-77, March 2005.\n"
    "Basic Pattern Recognition Letters, Volume 9, from the GLENCOE project series.\n"
)

# 2. Title-cased report name next to a provenance trigger; acronym must survive.
TITLE_CASE = (
    "The data originate from the Annual Harvest Survey Report of the TALON consortium and are hosted\n"
    "by the Quill Project database.\n"
)

# 3. Numbers and years near triggers.
NUMERIC = (
    "**Source**: GRIMSBY survey, repository record WX2003, archive key AB12345.\n"
    "Collected in 2011 and released from the BRAEMAR project.\n"
)

# 4. Ranking: link text + strong trigger beats an acronym with only weak triggers.
RANKING = (
    "Data were produced from the KESTREL project (KESTREL project phase II, KESTREL project phase III).\n"
    "**Source**: [OSPREY](http://example.org/osprey) repository.\n"
)


def terms(desc, name="cores", words=WORDS):
    return [a["term"] for a in extract_aliases({"name": name, "description": desc}, common_words=words)]


def test_bibliography_section_is_not_mined():
    got = terms(UCI_STYLE)
    assert got[0] == "cores"
    assert {"morven", "tarn"} <= set(got)
    for noise in ("ijcnn", "glencoe", "fast", "learning", "technical", "basic", "march"):
        assert noise not in got, noise


def test_link_text_with_strong_trigger_ranks_first():
    got = terms(UCI_STYLE)
    assert got.index("morven") < got.index("tarn")
    morven = next(
        a for a in extract_aliases({"name": "c", "description": UCI_STYLE}, common_words=WORDS) if a["term"] == "morven"
    )
    assert morven["link_text"] is True and morven["strong_support"] >= 2
    assert "MORVEN" in morven["span"]


def test_title_case_common_words_rejected_but_acronym_and_single_name_kept():
    got = terms(TITLE_CASE)
    for noise in ("annual", "harvest", "survey", "report"):
        assert noise not in got, noise
    assert "talon" in got
    # a single capitalised dictionary word mid-sentence (name of a project) is kept
    assert "quill" in got


def test_without_wordlist_only_builtin_stopwords_apply():
    got = terms(TITLE_CASE, words=set())
    assert "talon" in got and "annual" in got


def test_years_and_numeric_codes_rejected():
    got = terms(NUMERIC)
    assert "grimsby" in got
    # "released from the BRAEMAR project" has only weak triggers: not a source statement
    assert "braemar" not in got
    assert "wx2003" not in got and "ab12345" not in got
    assert not any(t.isdigit() for t in got)


def test_strong_and_link_evidence_beats_weak_repetition():
    aliases = extract_aliases({"name": "birds", "description": RANKING}, common_words=WORDS)
    got = [a["term"] for a in aliases]
    # KESTREL has only weak ("project", "from the") evidence, however repeated: not an alias.
    assert got == ["birds", "osprey"]
    merged, prov = merge_domain_terms(["birds"], aliases, cap=2)
    assert merged == ["birds", "osprey"] and prov["birds"] == "user"


def test_system_wordlist_loader_returns_lowercase_only():
    words = common_english_words()
    assert all(w.islower() for w in list(words)[:1000])
