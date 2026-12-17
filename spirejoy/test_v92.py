import numpy as np
import pytest

from v92_rank import stable_pairs
from v92_report import review


def grid(values):
    g = np.zeros((4, 2, 2))
    g[:, :, 0] = 1
    g[:, 0, 1] = values
    return g


def test_without_one_large_rollout():
    x = grid([1, 0.05, 0.05, 0.05])
    assert stable_pairs(x, 0.8) == []
    strong = grid([0.5, 0.125, 0.125, 0.125])
    assert stable_pairs(strong, 0.8) == [(0, 1)]
    assert stable_pairs(strong[::-1, ::-1], 0.8) == [(1, 0)]
    assert stable_pairs(grid([1, 1, 0, 0]), 0.8) == []
    assert stable_pairs(grid([1] * 4), 0.0) == []
    with pytest.raises(ValueError):
        stable_pairs(x[:3], 0.8)


def test_recheck_does_not_change_training_set():
    x = grid([0.2] * 4)
    y = grid([0.9] * 4)[:, ::-1]
    assert review(x, y)["kept_negative"] == 1
    assert review(x, x)["kept_repeat_pass"] == 1
    assert review(x, x)["kept"] == review(x, y)["kept"]
    weak = grid([1, 0.01, 0.01, 0.01])
    assert review(weak, y)["excluded_negative"] == 1
    assert review(weak, x)["excluded_positive"] == 1
