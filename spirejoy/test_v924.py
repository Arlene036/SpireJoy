from collections import Counter

import pytest

from test_v923 import FINISH, FLASH, HIT, SETUP, START, TABLE, fight
from v9_data import validate
from v923_effect import measure as control
from v924_curve import measure, smooth


def test_diminishing_and_bounded():
    for s in (0.0, 0.5, 0.9):
        scores = [smooth(s, i) for i in range(13)]
        assert scores[0] == s and scores[1] == s + (1 - s) / 8
        for a, b, c in zip(scores, scores[1:], scores[2:], strict=False):
            assert 0 < c - b < b - a
            assert c < s + (1 - s) / 4
    assert smooth(1.0, 9) == 1.0
    for bad in (-1, 0.5):
        with pytest.raises(ValueError):
            smooth(0.4, bad)


def test_credit_beyond_two_and_repeated_instance_dedup():
    action = [START, FLASH, HIT, FINISH]

    def game(n):
        actions = list(SETUP)
        for i in range(n):
            actions.extend(
                [
                    9 + i // 2,
                    ["play", 2 + i, "y", False, 0],
                    FLASH,
                    HIT,
                    ["finish", 2 + i, "y"],
                ]
            )
        return {
            "won": True,
            "bosses": {"1": fight(actions), "2": fight(SETUP + action * 4)},
            "picks": [],
            "start": 0,
            "end": 1,
            "counts": [1, 0],
        }

    counts = Counter()
    two, three = game(2), game(3)
    a, b = measure(two, TABLE, "R", counts)
    c, d = measure(three, TABLE, "R", counts)
    assert a == c == control(three, TABLE, "R")[1]
    assert b < d < c and counts["beyond_cap_with_room"] == 1
    assert validate([three], {}, [1], "R", TABLE, boss_pool="mean_curve")[0][0][3] == d
    three["won"] = False
    assert measure(three, TABLE, "R") == (0.0, 0.0)


def test_curve_requires_the_same_rollouts():
    pytest.importorskip("torch")
    from v98_run import train

    with pytest.raises(ValueError, match="full window"):
        train(
            boss_pool="mean_curve",
            tail=True,
            fixed_bias=True,
            fix_spread=True,
            reward_spread=True,
        )
