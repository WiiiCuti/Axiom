"""Every LLM prompt module must stay topic-agnostic (no dataset/benchmark/method/domain hints)."""

import importlib
import pkgutil
from pathlib import Path

import pytest

import src.agents.prompts as prompts_pkg

# Names tied to the Phoneme pilot / its gold set. A prompt that contains any of
# them leaks evaluation knowledge into every topic.
DENYLIST = (
    "phoneme",
    "elena",
    "keel",
    "openml",
    "roars",
    "esprit",
    "thomson",
    "speech",
    "acoustic",
    "audio",
    "nasal",
    "vowel",
    "phonet",
    "nearest centroid",
    "nearest-centroid",
    "support vector",
    "svm",
    "boosting",
    "ensemble methods",
    "classifier fusion",
    "disease diagnosis",
    "plant pathology",
    "intrusion detection",
)

MODULES = sorted(m.name for m in pkgutil.iter_modules(prompts_pkg.__path__))


def test_prompt_modules_discovered():
    assert {"relevance", "query_planning", "extraction", "synthesis"} <= set(MODULES)


@pytest.mark.parametrize("module_name", MODULES)
def test_prompt_module_has_no_topic_specific_names(module_name):
    module = importlib.import_module(f"{prompts_pkg.__name__}.{module_name}")
    source = Path(module.__file__).read_text(encoding="utf-8").lower()
    rendered = " ".join(str(v) for v in vars(module).values() if isinstance(v, str)).lower()
    hits = [name for name in DENYLIST if name in source or name in rendered]
    assert not hits, f"{module_name}: {hits}"
