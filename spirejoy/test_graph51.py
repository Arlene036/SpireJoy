"""Separation, coverage, provenance and training-target regressions for Scratch 51."""

import json

import numpy as np
import pytest

from g50_bank import TEST as PAST
from g50_followup import EXTRA
from g51_bank import CFG, SPLIT, TEST, validate
from g51_eval import records
from g51_graph import probabilities
from g51_play import config, options


def test_splits_and_masked_planning(tmp_path):
    splits = [set(TEST), set(PAST), set(EXTRA), set(range(143100000, 143101024))] + [
        set(range(s, s + n)) for s, n in SPLIT.values()
    ]
    assert len(TEST) == len(set(TEST)) == 1000
    assert len(set.union(*splits)) == sum(map(len, splits))
    for k in (
        "ref51",
        "strict51",
        "win51",
        "free51",
        "limited51",
        "cold51",
        "blind51",
        "heavy51",
    ):
        assert "SPIRE_BLIND51" not in options(config(k), tmp_path)
    assert config("plan51")["probe"] == list(CFG)
    assert config("mainplan51")["probe"][-1] == 2
    assert options(config("blind51"), tmp_path)["SPIRE_ZERO45"] == "1"
    assert config("heavy51")["gain"] == 4
    assert config("free51")["direct"] == "all"
    with pytest.raises(KeyError):
        config("teacher")


def test_reject_missing_classes_and_score_mismatches():
    r = {
        "index": 3,
        "n_classes": 2,
        "logits": np.array([1.0, 0.0]),
        "a": 1,
        "is_combat": True,
        "dtype": 1,
    }
    p = [3, 1, 2, 1, 1, [[0, 99]] * 3, 0, 1]
    assert validate(r, p).shape == (3, 2)
    for replacement in ([[0, 99]], [[0]] * 3, [[0, 0]] * 3, [[np.nan, 0]] * 3):
        with pytest.raises(ValueError):
            validate(r, [*p[:5], replacement, *p[-2:]])
    with pytest.raises(ValueError):
        validate({**r, "index": 0}, p)


def test_budget_and_failure_invariance():
    torch = pytest.importorskip("torch")
    from g51_fresh import PRETRAIN, STEPS
    from g51_train import distribution, fight_score
    from joyrm.scratch27 import reward

    assert STEPS == 2 * PRETRAIN == 128
    row = {"joy": 0.4, "won": 0, "cleared": 1, "acts": 0}
    assert reward(row, "joint") == 0.2
    assert reward(row, "win") == 0
    assert reward({**row, "won": 1}, "joint") == 0.7
    y = distribution(np.array([[1, 2, 100]] * 3), np.array([40.0, -9.0, -1.0]), 2)
    assert y.argmax() == 2 and np.isclose(y.sum(), 1)
    z = torch.tensor([99.0, -99.0])
    other = -z
    assert fight_score(other, z, "limited").argmax() == 0
    assert fight_score(other, z, "free").argmax() == 1


def test_graph_fixed_menu():
    p = probabilities(np.array([-15.0, -13.0]))
    assert np.isclose(p.sum(), 1)
    assert np.allclose(p, probabilities(np.array([0, 2])))
    assert p[0] < p[1]


def test_reject_partial_or_changed_inputs(tmp_path):
    path = tmp_path / "records"
    path.write_text(json.dumps({"hash": 1}) + "\n")
    with pytest.raises(ValueError, match="actor"):
        records("ref51", path, {"hash": 2})
    with pytest.raises(ValueError, match="opening"):
        records("ref51", path, {"hash": 1})
