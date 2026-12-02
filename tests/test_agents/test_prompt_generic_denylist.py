"""Premise check, counter-search relevance and report code must stay topic-agnostic.

The premise-check fixes were motivated by one audit topic; nothing of that topic may leak into
prompts or decision code (no names, metrics, datasets or papers of any particular field).
"""

import importlib
import pkgutil
from pathlib import Path

import pytest

import src.agents.prompts as prompts_pkg

DENYLIST = (
    "fairness",
    "demographic parity",
    "equalized odds",
    "equalised odds",
    "equal opportunity",
    "kleinberg",
    "chouldechova",
    "compas",
    "uci adult",
    "recidivism",
    "disparate impact",
    "protected attribute",
    "protected group",
    "calibration within groups",
    # Round-2 trap topics (clustering axioms, forest size, boosting vs neighbours on a speech benchmark).
    "phoneme",
    "breiman",
    "scale-invariant",
    "scale invariance",
    "richness",
    "clustering",
    "overfitting",
    "number of trees",
    "gradient boosting",
    "k-nearest",
    # Placeholder names/concepts used by attribution tests.
    "okafor",
    "marwick",
    "lindqvist",
    "haverty",
    "zorbic",
    "quandle",
    # Placeholder method/dataset/property names used by the question-type retrieval tests.
    "zetatree",
    "omicron",
    "leaf budget",
    "split fraction",
)

PROMPT_ONLY_DENYLIST = ("tabular", "grinsztajn", "xgboost", "deep learning")

ROOT = Path(__file__).resolve().parents[2]
CODE_FILES = (
    "src/research_programs/advisor.py",
    "src/research_programs/premise.py",
    "src/research_programs/prose_attribution.py",
    "src/research_programs/citation_support.py",
    "src/research_programs/service.py",
    "src/research_programs/manuscript.py",
    "src/research_programs/schemas.py",
    "src/research_programs/literature_outcome.py",
    "src/agents/nodes/axiom.py",
    "src/agents/literature_policy.py",
    "src/agents/critic.py",
    "src/services/gap_countersearch.py",
)
PROMPT_MODULES = sorted(m.name for m in pkgutil.iter_modules(prompts_pkg.__path__))


def _hits(text):
    low = text.lower()
    return [name for name in DENYLIST if name in low]


def test_premise_prompt_module_is_scanned():
    assert "premise" in PROMPT_MODULES


@pytest.mark.parametrize("module_name", PROMPT_MODULES)
def test_prompt_modules_have_no_topic_words(module_name):
    module = importlib.import_module(f"{prompts_pkg.__name__}.{module_name}")
    source = Path(module.__file__).read_text(encoding="utf-8")
    rendered = " ".join(str(v) for v in vars(module).values() if isinstance(v, str))
    assert not _hits(source + " " + rendered), module_name
    assert not [word for word in PROMPT_ONLY_DENYLIST if word in (source + " " + rendered).lower()]


@pytest.mark.parametrize("path", CODE_FILES)
def test_decision_code_has_no_topic_words(path):
    assert not _hits((ROOT / path).read_text(encoding="utf-8")), path


def test_advisor_rendered_prompts_have_no_topic_words():
    import inspect

    from src.research_programs import advisor

    assert not _hits(inspect.getsource(advisor))
