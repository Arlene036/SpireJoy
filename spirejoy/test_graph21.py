from collections import Counter

import numpy as np
import pytest

import g21_data
from g21_collect import ARMS, BASE, FRESH, HOLD, TEST, TRAIN
from g21_effects import FIELDS, estimates, outcome, strata, summarize, values
from g21_observe import turns
from joyrm.realized import Play


def test_design():
    assert len(set(TRAIN + FRESH + HOLD + TEST)) == len(TRAIN + FRESH + HOLD + TEST)
    assert ARMS["fresh"][0] != ARMS["winfresh"][0]
    for k in ("base", "combat", "build", "joint"):
        assert ARMS[k][0] == BASE and ARMS[k][2] == HOLD


def test_partition(monkeypatch):
    monkeypatch.setattr(g21_data, "graph", lambda: {"targets": {"1": "A", "2": "B"}})
    opts = [(17, 1), (17, 2), (17, 3), (18, 0)]
    x = np.ones((4, 10))
    p = [2.0, 3.0, -2.0, 1.0]
    g21_data.mass(p, x, [3.0, 2.0, -2.0, 1.0], opts)
    for bad in ([2.0, 3.1, -2.0, 1.0], [2.0, 3.0, 2.0, 1.0], [2.0, 3.0, -2.0, 0.0]):
        with pytest.raises(ValueError):
            g21_data.mass(p, x, bad, opts)
    with pytest.raises(ValueError):
        g21_data.mass(p, x * 0, [3.0, 2.0, -2.0, 1.0], opts)


def test_same_menu_early_contrast():
    opts = [(17, 1), (17, 2), (17, 3), (18, 0)]
    catalog = {"targets": {"1": "A", "2": "B"}}
    x = np.ones((4, 10))
    args = opts, ["B"], [1, 3, 0, 1], x, catalog
    assert strata(2, *args) == [(0, 3, "A", True)]
    assert strata(3, *args) == [(0, 3, "A", False)]
    x[:] = 0
    assert strata(1, *args) == [(0, 3, "A", False)]
    assert strata(1, opts[:-1], [], [1, 3, 0], x[:3], catalog) == []


def test_failed_branch_is_not_combat_evidence():
    row = outcome({"picks": [], "won": False}, "A", [], {"targets": {}, "sources": {}})
    assert "paid" not in row
    assert not values((0, 0, 0), row).any()
    with pytest.raises(ValueError):
        values((1, 1, 1), Counter(wins=1, paid=1))


def test_equal_opening_weight_and_interaction():
    assert estimates([0, 1, 1, 1])["interaction"] == -1
    a = np.tile([0, 0, 0, 1], (len(FIELDS), 1))
    x = summarize({1: [a] * 9, 2: [a * 0]})
    assert x["observations"] == 10 and x["clusters"] == 2
    assert x["contrast"]["interaction"][0][0] == 0.5
    assert summarize({1: [a]})["contrast"]["both"] is None
    with pytest.raises(ValueError):
        summarize({1: [a[:, :3]]})


def test_spent_refund_is_not_yet_a_payoff():
    s = Play(1, 1, 2, "X", True, 0, end=3, source=0)
    s.events["gain"].append((2, ["gain", 2]))
    p = Play(4, 1, 3, "Y", False, 1, end=6, funds={1})
    p.events["block"].append((5, ["block", 10]))
    e = [(0, (1, 0, 0, ["incoming", 2]))]

    def count(n):
        return turns(e, {1: s, 4: p}, [(0, 4, n)], (1, 4))

    assert count(0) == Counter(refund=1, used=1, created_block=1)
    assert count(2)["used_block"] == count(2)["effective"] == 1
    p.turn = 2
    assert count(2)["effective"] == 0


def test_same_copy_required_and_redraw_distinct():
    plays = {i: Play(i, 1, 3, "Y", False, 0, end=i + 1) for i in (1, 5)}
    hit = (1, 0, 0, ["hit", 0, 5, 0, True, ["self"]])
    events = [(0, hit), (1, hit), (3, (1, 0, 0, ["draw", 3]))]

    def count():
        return turns(events, plays, [(0, 1, 5), (1, 5, 5)], (1, 5))

    assert count() == Counter(repeat=1, repeat_after_draw=1)
    plays[5].uid = 4
    assert not count()
    plays[5].uid = 3
    plays[5].auto = True
    assert not count()


def test_direct_and_residual_order_changes_are_separate():
    from g21_gaps import gap

    for raw, final, flag in [
        ([3, 2, 1, 0], [3, 2, 1, 0], "residual_veto"),
        ([5, 2, 1, 0], [1, 4, 2, 0], "residual_rescue"),
        ([3, 2, 1, 5], [3, 2, 1, 5], "skip"),
    ]:
        counts = Counter()
        gap(counts, np.array([0, 2, 0]), np.array(raw), np.array(final))
        assert counts[flag] == 1
    with pytest.raises(ValueError):
        gap(
            Counter(),
            np.array([0, 2, 0]),
            np.array([3, 2, 1, 0]),
            np.array([3, 2, 1, 5]),
        )


def test_stochastic_mass_must_not_change_greedy_skip(monkeypatch):
    import g21_alignment as a

    monkeypatch.setattr(a, "graph", lambda: {"targets": {"1": "a", "2": "b"}})
    opt = [(17, 1), (17, 2), (18, 0)]
    x = np.zeros((3, 10))
    x[1, 0] = 1
    assert a.selection(opt, [1, 0, 0.9], x, [0.5, 0.7, 0.9]) == (0, 1, 1)
    assert a.selection(opt, [1, 0, 1.1], x, [0.5, 0.7, 1.1]) is None
    assert a.selection(opt, [1, 0, 0.9], x * 0, [1, 0, 0.9]) == (0, 0, 0)
    v = np.zeros((2, 4))
    v[1, 3] = 0.125
    result = a.summarize({0: [v], 1: [v, v]})
    assert result["menus"] == 3 and result["diff"]["interaction"][1][0] == 0.125


def test_equal_win_yet_opposite_preference_signal():
    from g21_credit import geometry, paired

    game = np.array([[[1.0, 0, 0.7], [1.0, 0, 0.3]], [[1.0, 0, 0.3], [1.0, 0, 0.7]]])
    a, b, _ = paired(game, [0, 0])
    assert not a.any() and not b.any()
    game[1] = game[0]
    a, b, gap = paired(game, [0.0, 0.0])
    assert not gap.any() and not a.any() and b[0, 1] > 0
    assert geometry([1, -1], [-1, 1])["cosine"] == pytest.approx(-1)
    assert geometry([0], [1])["cosine"] is None


def test_decompose_scale_interaction():
    from g21_decompose import contrast

    z = {
        k: np.array([[0, 1, 2, v]])
        for k, v in {"soft": 0, "first": 4, "headfirst": 3, "bodyfirst": 2}.items()
    }
    a = contrast(z, "first", "")
    assert a["head_parallel"] == pytest.approx(0.75)
    assert a["body_parallel"] == pytest.approx(0.50)
    assert a["remainder_parallel"] == pytest.approx(-0.25)
