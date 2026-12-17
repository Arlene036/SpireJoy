import numpy as np
import pytest

from v9_stability import leave_one_out, null_count, validate


def test_repetition_strictness_and_exchange():
    # Four equal absolute gaps, any 3 out of 4 agreeing imply a ranking.
    assert null_count([[1, 1, 1, 1]]) == 10 / 16
    assert null_count([[0.01, 0.01, 0.01, 0.01], [0, 0, 1, 1]]) == 0
    assert list(leave_one_out(np.array([0.5, 0.5, 0.5, -1.0]))) == [(0.5, -1.0)]
    assert list(leave_one_out(np.array([-0.5, 0.5, -0.5, 0.5]))) == []
    assert list(leave_one_out(np.array([-0.5, -0.5, -0.5, 0.2]))) == [(0.5, -0.2)]
    assert list(leave_one_out(np.array([0.0, 0.0, 0.0, 0.0]))) == []
    with pytest.raises(ValueError):
        list(leave_one_out([0.0, 0.0]))


def test_no_repetition_pseudoreplication():
    s = validate([[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, -1.0]], ["a", "a"])
    assert s["parent_count"] == 1 and s["heldout_count"] == 5
    assert s["heldout_better"] == 4 and s["heldout_worse"] == 1
    assert s["heldout_ci"] == [0.6, 0.6]
    assert not validate([[0, 0, 0, 0]], ["a"])["heldout_count"]


def test_copy_pooling_and_gap():
    pytest.importorskip("torch")
    from v9_diagnose import option_stats

    take, gap, mass = option_stats(np.array([1.0, 4.0, 3.0]), [0, 2])
    assert (take, gap) == (0, 1.0)
    assert mass == pytest.approx(
        (np.exp(-3) + np.exp(-1)) / (np.exp(-3) + np.exp(-1) + 1)
    )
    assert option_stats(np.array([0.0, 0.0]), [0]) == (1, 0.0, 0.5)
