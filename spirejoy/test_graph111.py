"""Unit tests use no weights, draw labels, network, or proprietary game content."""

from itertools import permutations

import pytest

from g111_bank import TEST
from g111_blend import combine, first_loss
from g111_hold import discounted, summarize
from joyrm.earned111 import earned, evaluate
from joyrm.settled30 import evaluate as original


def test_fixed_denominator_and_saturation():
    rows = [(1, True, j) for j in (0.1, 0.2, 0.3, 0.4)]
    for perm in permutations(rows):
        assert earned(perm) == pytest.approx(1 / 12)
    assert earned(rows + [(1, True, 0.09)]) == earned(rows)
    assert earned(rows + [(1, True, 0.9)]) == pytest.approx(1.8 / 12)
    assert earned(rows + [(2, True, 0.09)]) > earned(rows)
    assert earned(rows + [(3, False, 1)]) == earned(rows)
    assert earned([(j, True, 1.0) for j in (1, 2, 3)] * 8) == 1.0
    assert earned([]) == 0


@pytest.mark.parametrize(
    "bad", [(1, None, 1.0), (5, True, 0.4), (1, False, float("nan"))]
)
def test_missing_data(bad):
    with pytest.raises(ValueError):
        earned([bad])


def test_no_feedback_from_win_hp_or_card_count():
    game = {"won": False, "bosses": {}}
    out = evaluate(game, full=True)
    other = evaluate(dict(game, won=True, hp=1, deck=[0] * 99), full=True)
    assert other["joy"] == out["joy"] == original(game, full=True)["joy"]
    assert other["won"] != out["won"]


def test_reversal_and_missing_outcomes():
    def sample(i, clear, j, t, cap=0):
        return ["Silent", i, "held", 0, 1, 0, clear, j, t, t, cap]

    rows = [
        sample(1, 1, 0.1, 0.1),
        sample(1, 0, 0.2, 0.1),
        sample(1, 1, 0.1, 0.1),
        sample(2, 1, 0.3, 0.3),
        sample(2, 0, 0.1, 0.2),
        sample(3, None, 0.2, 0.3),
        sample(2, 1, 0.0, 0.0, 1),
    ]
    data = summarize(rows)
    assert data["valid"] == 5 and data["pairs"] == 3
    assert data["values"]["mean_reversed"] == data["values"]["earned_tie"] == 0.5
    assert data["values"]["earned_reversed"] == 0
    assert summarize(rows[:1])["values"]["mean_gap"] is None
    assert len(set(TEST)) == len(TEST) == 1000


def test_soft_tail_is_monotone():
    a = [(1, True, 0.55)] * 4
    assert discounted(a) < discounted([*a, (1, True, 0.05)]) < 1 / 3
    assert discounted(a) == discounted([*a, (1, False, 0.95)])


def test_blended_signal():
    row = ["Silent", 42, "held", 3, 4, 0, 0, 0.2, 0.6, 0.4, 0]
    assert combine([row], 0.25)[0][8] == pytest.approx(0.50)
    assert combine([row], 0) == [row]
    assert combine([row], 1)[0][8] == row[7]
    values = [[0, x, 1, 0, 1, 0] for x in (0.2, 0.4)] * 4
    menu = {"hero": "Silent", "values": values, "options": 2}
    expected = first_loss([menu], "Silent")
    assert expected[0]["distinguishable"] == 0 and expected[-1]["distinguishable"] == 1
    assert expected[2]["mean_spread"] == pytest.approx(0.01)
    values[0][-1] = 1 / 3
    assert first_loss([menu], "Silent")[0]["n"] == 0


def test_starter_probe_keeps_the_skip_and_counts_matching_copies():
    import numpy as np

    from g27_graph import COEFS
    from g92_match import project
    from g111_coverage import basic_gap

    groups = {"BASE": [{"X", "Y"}, {"Z"}]}
    options = ["X", "Y", "Z", ""]
    cards = ["BASE_CARD", "X", "X_CARD"]
    gap = basic_gap(groups, cards, options)
    assert gap.tolist() == pytest.approx([1 / 3, 1 / 3, 1, 0])
    assert not basic_gap(groups, ["X"], options).any()
    mask = np.array([bool(label) for label in options])
    edges = np.zeros((4, len(COEFS["strong"])))
    logits = [1, 2, 0, 1]
    a = project(logits, edges, mask, 1)
    edges[:, 0] = gap
    b = project(logits, edges, mask, 1)
    assert a[-1] == b[-1]
    assert b.sum() == pytest.approx(1)
    assert b[2] > a[2]


def test_exploratory_fit_retains_win_and_uses_both_terminal_scores(monkeypatch):
    import g111_rescue as exp

    def fixture(game, *, full):
        assert full
        return {"won": game["won"], "joy": 0.4, "average": 0.7}

    monkeypatch.setattr(exp, "evaluate", fixture)
    for win in (False, True):
        v = exp.mixed({"won": win}, full=True)
        assert v["won"] == win and v["joy"] == pytest.approx(0.43)
