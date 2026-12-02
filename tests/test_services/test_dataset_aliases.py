"""Dataset provenance alias derivation (no network)."""

import logging

import httpx

from src.agents.prompts.query_planning import QUERY_PLANNING_SYSTEM_PROMPT, get_query_planning_prompt
from src.research_programs.adapters import LiteratureAdapter
from src.services.dataset_aliases import (
    derive_literature_domain_terms,
    extract_aliases,
    merge_domain_terms,
    openml_id_from_text,
)

PROVENANCE_DESC = (
    "**Author**: Jane Doe, ACME-LABS\n"
    "**Source**: [ZORBA](http://example.org/zorba/set.php?id=7) - 1999\n\n"
    "The data were originally collected by the QUILL Project and later hosted in the ZORBA repository.\n"
    "The aim of this dataset is to classify widgets."
)
NO_PROVENANCE_DESC = "The aim of this dataset is to classify widgets into two classes using five numeric attributes."


def fake_openml(desc, name="widgets"):
    def fetch(data_id):
        return {"data_set_description": {"id": str(data_id), "name": name, "description": desc, "citation": None}}

    return fetch


def test_extracts_name_and_acronyms_with_spans():
    aliases = extract_aliases({"name": "widgets", "description": PROVENANCE_DESC}, source_label="openml:7")
    terms = [a["term"] for a in aliases]
    assert terms[0] == "widgets" and aliases[0]["kind"] == "dataset_name"
    assert "zorba" in terms and "quill" in terms
    # author affiliation is on a different line from the Source trigger
    assert "acme-labs" not in terms
    # URLs are not mined for tokens
    assert "example" not in terms
    for a in aliases[1:]:
        assert a["term"].upper() in a["span"].upper()
        assert a["source"] == "openml:7"
    # ZORBA has two supporting triggers (Source, repository) and ranks before QUILL
    assert terms.index("zorba") < terms.index("quill")


def test_no_provenance_yields_only_name():
    aliases = extract_aliases({"name": "widgets", "description": NO_PROVENANCE_DESC})
    assert [a["term"] for a in aliases] == ["widgets"]


def test_openml_id_from_provenance_text():
    assert openml_id_from_text("OpenML1489 v1; custom split") == 1489
    assert openml_id_from_text("from OpenML dataset id 42") == 42
    assert openml_id_from_text("local csv, no platform") is None


def test_merge_user_terms_win_and_cap():
    derived = [
        {"term": "widgets", "kind": "dataset_name", "field": "name", "span": "widgets", "source": "openml:7"},
        {"term": "zorba", "kind": "acronym", "field": "description", "span": "Source: ZORBA", "source": "openml:7"},
        {"term": "quill", "kind": "acronym", "field": "description", "span": "QUILL Project", "source": "openml:7"},
    ]
    terms, prov = merge_domain_terms(["Widgets", "gadget sets", "tabular data"], derived)
    assert terms == ["Widgets", "gadget sets", "tabular data", "zorba"]
    assert prov["Widgets"] == "user" and "Source: ZORBA" in prov["zorba"]
    full, _ = merge_domain_terms(["a1b", "c2d", "e3f", "g4h"], derived)
    assert full == ["a1b", "c2d", "e3f", "g4h"]
    name_first, _ = merge_domain_terms([], list(reversed(derived)))
    assert name_first[0] == "widgets"


def test_derive_fails_soft_on_network_error(caplog):
    def boom(data_id):
        raise httpx.ConnectError("offline")

    with caplog.at_level(logging.WARNING):
        terms, prov = derive_literature_domain_terms(["widgets"], [{"name": "W", "provenance": "OpenML7"}], fetch=boom)
    assert terms == ["widgets"] and prov == {"widgets": "user"}
    assert "alias derivation failed" in caplog.text


def test_derive_skips_datasets_without_openml_id():
    called = []
    terms, _ = derive_literature_domain_terms(
        ["widgets"], [{"name": "W", "provenance": "local file"}], fetch=lambda i: called.append(i)
    )
    assert terms == ["widgets"] and called == []


def test_adapter_flag_off_leaves_context(monkeypatch):
    adapter = LiteratureAdapter.__new__(LiteratureAdapter)
    monkeypatch.setattr(adapter, "dataset_metadata", lambda program: (_ for _ in ()).throw(AssertionError("no db")))
    cycle = {"literature_context": {"domain_terms": ["widgets"]}}
    adapter.derive_domain_terms({"project_id": "p", "mission": {"literature_derive_dataset_aliases": False}}, cycle)
    assert cycle["literature_context"] == {"domain_terms": ["widgets"]}


def test_adapter_flag_on_merges_and_records_provenance(monkeypatch):
    import src.research_programs.adapters as adapters_mod

    adapter = LiteratureAdapter.__new__(LiteratureAdapter)
    monkeypatch.setattr(adapter, "dataset_metadata", lambda program: [{"name": "W", "provenance": "OpenML7 v1"}])
    monkeypatch.setattr(
        adapters_mod,
        "derive_literature_domain_terms",
        lambda user, datasets: derive_literature_domain_terms(user, datasets, fetch=fake_openml(PROVENANCE_DESC)),
    )
    cycle = {"literature_context": {"domain_terms": ["widgets"]}}
    adapter.derive_domain_terms({"project_id": "p", "mission": {"literature_derive_dataset_aliases": True}}, cycle)
    ctx = cycle["literature_context"]
    assert ctx["domain_terms"][0] == "widgets"
    assert "zorba" in ctx["domain_terms"]
    assert ctx["domain_terms_provenance"]["widgets"] == "user"
    assert ctx["domain_terms_provenance"]["zorba"].startswith("openml:7 description:")


def test_adapter_catalog_failure_is_soft(monkeypatch):
    adapter = LiteratureAdapter.__new__(LiteratureAdapter)

    def fail(program):
        raise RuntimeError("db down")

    monkeypatch.setattr(adapter, "dataset_metadata", fail)
    cycle = {"literature_context": {"domain_terms": ["widgets"]}}
    adapter.derive_domain_terms({"project_id": "p", "mission": {"literature_derive_dataset_aliases": True}}, cycle)
    assert cycle["literature_context"] == {"domain_terms": ["widgets"]}


def test_flag_defaults_false():
    from src.config import Settings

    assert Settings.model_fields["literature_derive_dataset_aliases"].default is False


def test_query_planning_prompt_has_no_topic_specific_names():
    rendered = QUERY_PLANNING_SYSTEM_PROMPT + " ".join(
        str(getattr(m, "prompt", m)) for m in get_query_planning_prompt().messages
    )
    lowered = rendered.lower()
    for name in ("phoneme", "elena", "keel", "openml", "acoustic", "speech"):
        assert name not in lowered, name
