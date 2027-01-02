"""Crossed design, class-blind alternatives, and attribution negative controls."""

import numpy as np
import pytest

from g146_flow import scan
from g146_play import DESIGN
from g146_report import contrasts
from joyrm.realized import Play


def test_effects():
    for design in (DESIGN, dict(reversed(list(DESIGN.items())))):
        y = [30 + 2 * c + 3 * w + 5 * w * c for c, w in design.values()]
        assert {k: np.dot(v, y) for k, v in contrasts(design).items()} == {
            "coverage": 4.5,
            "weight": 5.5,
            "interaction": 5,
            "both": 10,
        }
    with pytest.raises(ValueError):
        contrasts({"a": (True, True)})


def test_loss_mass_and_modal_ties():
    pytest.importorskip("torch")
    import g146_train as fit

    rows = [{"move": i == 0, "role": "draft" if i < 3 else "combat"} for i in range(4)]
    b = fit.budget(rows, [{"draft": [0, 1, 2], "combat": [3]}])
    f = fit.factors(rows[:3], b["draft"]["normalizer"])
    assert f.mean() == 1
    assert f[0] == 4 * f[1] == 4 * f[2]
    assert b["combat"]["normalizer"] == 1
    assert b["draft"]["seen_eligible"] == 1
    p = np.array([0.45, 0.45, 0.1])
    vals = np.array([[0.0, 0.1, 0.15], [0.1, 0.0, 0.5]])
    assert not fit.mark(vals, p).any()
    vals[0, 2] = 0.16
    assert fit.mark(vals, p).tolist() == [False, False, True]
    assert fit.mark(vals[:, ::-1], p[::-1]).tolist() == [True, False, False]
    vals[1, 2] = 0.05
    assert not fit.mark(vals, p).any()


def chain(extra, turn=1, discard=True):
    plays = {i: Play(i, 1, i, "X", i == 2, 0) for i in [1, 2, 3, 4]}
    plays[2].events["gain"].append((2, None))
    plays[2].source = 1 if discard else None
    plays[3].funds = {2}
    states = [(j, (turn, 0, 0, ["hit"])) for j in range(7)]
    paths = {
        "parents": {1: [], 2: [1], 3: [2], 4: []},
        "arrivals": {i: ((1, "extra", None) if i == extra else None) for i in plays},
        "ledger": [(5, 3, 11), (6, 4, 2)],
    }
    return scan(states, plays, paths)


def test_different_payoffs_in_one_turn_do_not_count_as_joint():
    result = chain(4)
    assert result["coincide"] == [1] and "same" not in result


def test_common_descendant_and_order():
    assert chain(3)["strict"] == [1]
    assert "strict" not in chain(3, discard=False)
    assert chain(3, discard=False)["same"] == [1]
    assert "same" not in chain(3, turn=2)
    assert "same" not in chain(None)
