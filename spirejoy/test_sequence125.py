"""No reward for survival within a tier, no joy for surviving alone."""

import pytest

from joyrm.sequence125 import contrasts, settle


def test_terminal_clears():
    rows = [
        (1, "boss", True, 0.8),
        (2, "boss", True, 0.4),
        (3, "boss", True, 0.3),
        (3, "boss", False, 0.95),
    ]
    s = settle(rows, False)
    assert s["progress"] == (0, 2, 3)
    assert s["T"] == pytest.approx((0.8 + 0.4 + 0.3) / 12)
    assert s["J"] == pytest.approx((0.8 + 0.4 + 0.3 + 0.95) / 4)
    assert s["S"] == pytest.approx(2 / 12 + 3 / 48)
    with pytest.raises(ValueError):
        settle(rows[1:], False)


def test_terminal_bounds():
    rows = [
        (a, room, True, 1.0)
        for a in (1, 2, 3)
        for room in ("normal", "normal", "elite", "boss")
    ]
    full = settle(rows, True)
    assert full == {"progress": (1, 3, 12), "S": 1.0, "T": 1.0, "J": 1.0}
    for score in (-0.001, 1.2, float("nan")):
        with pytest.raises(ValueError):
            settle([(1, "normal", True, score)], False)


def test_first_tier_only_and_orthogonal():
    rows = [settle([(1, "normal", True, x)], False) for x in (0.2, 0.4, 0.9)]
    rows.append(settle([(1, "normal", True, 1.0)] * 2, False))
    a = contrasts(rows)
    assert a[-1][1:] == (0.0, 1)
    assert sum(x for x, _, _ in a) == pytest.approx(0.0)
    assert sum(y for _, y, _ in a) == pytest.approx(0.0)
    assert sum(x * y for x, y, _ in a) == pytest.approx(0.0)
    assert a[2][1] == pytest.approx((0.9 - 0.3) / 12)
    assert a[0][0] == a[1][0] == a[2][0]
    assert a[3][0] > a[2][0]
    assert a[2][1] > 0 and a[0][1] < 0


def test_sustained_window():
    a = settle([(1, "normal", True, y) for y in (1.0, 0.0, 0.0, 0.0, 1.0)], False)
    b = settle([(1, "normal", True, y) for y in (0.0, 0.0, 0.0, 1.0, 1.0)], False)
    assert a["J"] == b["J"]
    assert a["T"] * 2 == b["T"]
    assert contrasts([a, b])[0][0] == 0


def test_slope_preserves_skip_and_matches_numerical_difference():
    import numpy as np

    pytest.importorskip("torch")
    from g27_graph import COEFS
    from g92_match import project
    from g125_signal import derivative

    cards = np.array([True, True, False])
    x = np.zeros((3, 10))
    x[0, 0], x[1, 4] = 0.3, 0.1
    z = np.array([0.2, 0.3, -0.4])
    logp = lambda w: np.log(project(z, x, cards, w))
    g = x @ COEFS["strong"]
    actual = [derivative(logp(1), cards, g, a) for a in range(3)]
    assert actual[-1] == 0.0
    assert np.allclose(actual, (logp(1.00001) - logp(0.99999)) / 2e-5)


def test_removing_event_credit_does_not_remove_the_fight():
    from g125_coverage import attribution

    rows = [(1, "normal", True, x) for x in (1.0, 1.0, 0.0, 1.0, 0.8)]
    assert attribution(rows, False, 4) == 0.0
    assert attribution(rows, False, 0) == pytest.approx(0.2 / 12)
    assert attribution(rows, False, 1) == pytest.approx(1 / 12)
    assert rows[0][-1] == 1.0
