import numpy as np
import pytest

from g129_bank import SPLITS, TEST, schedule
from g129_objective import calibrate, distribution, score, targets


def test_disjoint_opportunity_assignment():
    starts = [set(x) for x in [*SPLITS.values(), TEST]]
    assert sum(map(len, starts)) == len(set.union(*starts)) == 1800
    assert {schedule(s) for s in SPLITS["train"]} == {
        (i, a, j) for i in [1, 3, 5, 7] for a in [1, 2] for j in range(6)
    }


def test_no_probability_floor_or_bonus_for_unconfirmed_winner():
    p = [1.0, 0.0]
    q = np.array([[0, 1]] * 3 + [[1, 0]] * 3)
    for y in (q, np.ones_like(q)):
        a, j, w = distribution(y, p, 0.1)
        np.testing.assert_allclose(a, p)
        np.testing.assert_allclose(j, p)
        assert w == 0
    a, j, w = distribution(np.array([[0, 1]] * 6), p, 0.1)
    assert w == 0.5
    np.testing.assert_allclose(a, p)
    np.testing.assert_allclose(j, [0.5, 0.5])


def test_holdout_and_symmetry():
    p = np.array([0.2, 0.799, 0.001])
    q = np.random.default_rng(42).random((6, 3, 2))
    tau = calibrate([q])
    t = targets(q, p, tau)
    other = targets(q[::-1, ::-1, :], p[::-1], tau)
    for k, v in t.items():
        assert np.isclose(v.sum(), 1) and v.min() >= 0
        np.testing.assert_allclose(v, other[k][::-1])
    prev = distribution(q[:4, :, 1], p, tau[1])[1]
    q[4:] = 0
    np.testing.assert_allclose(distribution(q[:4, :, 1], p, tau[1])[1], prev)
    for v in (q[:3, :, 0], q[:5, :, 0], np.full((6, 3), np.nan)):
        with pytest.raises(ValueError):
            distribution(v, p, 0.1)


def test_outcome_columns_and_no_reward_leaks():
    y = np.zeros((6, 2, 8))
    y[:, :, 6:] = 1
    assert not score(y).any()
    y[:, 0, :6] = [1, 0, 0, 0, 1, 0]
    np.testing.assert_allclose(score(y)[0, 0], [0.3, 0.4])
    with pytest.raises(ValueError):
        score(y[:5])
    with pytest.raises(ValueError):
        score(y[:, :1])


def test_hand_continuity_requires_no_intervening_movement():
    from g129_bridge import measure

    # One UID stays in hand and produces the draw used for an attack.
    zones = [[1, 1, [[5], [], [], [], []]], [3, 2, [[5], [], [], [], []]]]
    for kind, expected in (("other", 1), ("draw", 0), ("gen", 0), ("discard", 0)):
        events = [
            [i, [1 if i < 2 else 2, 0, 0, a]]
            for i, a in enumerate(
                [
                    ["begin"],
                    ["enemy"],
                    [kind, 5],
                    ["play", 5, None, False],
                    ["play", 6, None, False],
                    ["hit"],
                ]
            )
        ]
        path = {"ledger": [(5, 4, 61)], "parents": {4: [3], 3: []}}
        r = measure({"zones": zones, "events": events}, path)
        assert r["low_then_peak"] == 1
        assert r["carry"] == r["manual"] == r["low_paid_peak"] == expected
        path["parents"][4] = []
        assert measure({"zones": zones, "events": events}, path)["productive"] == 0
        events[3][1][3][-1] = True
        assert measure({"zones": zones, "events": events}, path)["manual"] == 0


def test_split_replication_detects_lucky_winner_and_neutral_ties():
    from g129_objective import reproducibility

    p = [0.999, 0.001]
    flip = np.array([[0, 1]] * 3 + [[1, 0]] * 3)
    r = reproducibility(flip, p)
    assert np.isclose(r["other_gain"], -0.5)
    assert np.isclose(r["fitted_gain"], 0.5)
    assert r["signal"] < 0 and r["agreement"] == 0
    equal = reproducibility(np.ones_like(flip), p)
    assert equal["agreement"] == 0.5 and equal["other_gain"] == 0
    fixed = reproducibility(np.array([[0, 1]] * 6), p)
    assert fixed["agreement"] == 1 and fixed["signal"] == fixed["total"]
    assert fixed["other_gain"] == fixed["tail_contribution"]
