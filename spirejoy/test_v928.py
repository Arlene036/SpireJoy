from collections import Counter

import numpy as np
import pytest

from v928_eight import combine, stable_eight


def panel(diff):
    grid = np.ones((len(diff), 2, 2))
    grid[:, 0, 1] = 0.5 + np.asarray(diff)
    grid[:, 1, 1] = 0.5
    return grid


def test_vote_is_strict_and_leave_one_out_bound_inclusive():
    assert stable_eight(panel([0.125] * 8), 0.8) == [(0, 1)]
    assert not stable_eight(panel([0.30] * 5 + [0] * 3), 0.8)
    assert stable_eight(panel([0.2] * 6 + [0] * 2), 0.8) == [(0, 1)]
    # 8/8 positive and the mean clears 0.1, but the best draw drives it.
    assert not stable_eight(panel([0.11] * 7 + [0.4]), 0.8)


def test_pooled_selector_is_symmetric_and_can_include_a_new_pair():
    a = panel([0, 0, 0.3, 0.3])
    b = panel([0.2] * 4)
    before = a.copy()
    stats = Counter()
    joint = combine(a, b, stats)
    assert stats["original"] == 0 and stats["pooled"] == 1
    assert (
        stable_eight(joint, 0.8)
        == stable_eight(combine(b, a, Counter()), 0.8)
        == [(0, 1)]
    )
    assert stable_eight(joint[::-1, ::-1], 0.8) == [(1, 0)]
    np.testing.assert_array_equal(a, before)


def test_reversed_and_tied_retests_are_reported_even_when_pair_drops():
    a = panel([0.3] * 4)
    c = Counter()
    for d in (-0.3, 0, 0.3):
        combine(a, panel([d] * 4), c)
    assert c["same"] == c["reversed"] == c["tied"] == 1
    assert c["original"] == 3 and c["pooled"] == c["repeated"] == 1
    assert c["options"] == 6 and c["pooled_options"] == 2


def test_incomplete_or_impossible_draws_raise():
    a = panel([0.2] * 8)
    for bad in (a[:7], a[:, :, 0], a * 2, a * np.nan):
        with pytest.raises(ValueError):
            stable_eight(bad, 0.8)
    with pytest.raises(ValueError, match="unpaired"):
        combine(a[:4], a[:4, :1], Counter())
    a[2, 1, 0] = 0
    with pytest.raises(ValueError):
        stable_eight(a, 0.8)
