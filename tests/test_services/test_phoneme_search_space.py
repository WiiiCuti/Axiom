import json

from scripts.run_phoneme_search_base import SPACE as OLD_SPACE
from scripts.run_phoneme_search_wide import SPACE, code_for


def test_only_scaled_forests_removed_and_ids_preserved():
    assert len(SPACE) == 30
    removed = set(OLD_SPACE) - set(SPACE)
    assert len(removed) == 6
    assert all(OLD_SPACE[k]["model"] == "forest" and OLD_SPACE[k]["scale"] for k in removed)
    assert all(OLD_SPACE[k] == v for k, v in SPACE.items())
    assert len({json.dumps(v, sort_keys=True) for v in SPACE.values()}) == len(SPACE)


def test_remaining_forests_have_no_scaler_in_fit():
    for config in SPACE.values():
        if config["model"] == "forest":
            assert not config["scale"]
            assert "make_pipeline(StandardScaler()," not in code_for(config)
