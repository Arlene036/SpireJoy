from itertools import permutations

import numpy as np
import pytest

from test_v928 import panel
from v929_weight import weighted_pairs
from v930_joint import analyze, joint_win_pairs


def test_only_shared_wins_contribute():
    grid = panel([-0.05] * 8)
    grid[0, 1] = 0
    assert (0, 1) in weighted_pairs(grid, 0.8)
    assert (1, 0) in joint_win_pairs(grid, 0.8)
    stats = analyze([grid])
    assert stats["changed"] == stats["prefers_fewer_wins"] == 1
    assert stats["survival_dominant"] == 1
    grid[1:, 0] = 0
    assert not joint_win_pairs(grid, 0.8)
    with pytest.raises(ValueError, match="no joint win"):
        analyze([grid])


def test_weak_joint_support_is_discounted_and_ties_vanish():
    grid = panel([0.1] * 8)
    expected = weighted_pairs(grid, 0.8)
    assert joint_win_pairs(grid, 0.8) == expected
    grid[:6, 1] = 0
    assert 0 < joint_win_pairs(grid, 0.8)[0, 1] < expected[0, 1] / 4
    grid[6:, 0, 1] = 0.5
    assert not joint_win_pairs(grid, 0.8)
    grid[0, 1, 1] = 1
    with pytest.raises(ValueError):
        joint_win_pairs(grid, 0.8)


def test_joint_comparison_is_action_and_repeat_equivariant():
    grid = np.ones((8, 3, 2))
    grid[:, :, 1] = [0.3, 0.5, 0.9]
    grid[:5, 2] = 0
    grid[1:4, 1] = 0
    ref = joint_win_pairs(grid, 0.8)
    assert len(ref) == 3
    for order in permutations(range(3)):
        pairs = joint_win_pairs(grid[::-1, order], 0.8)
        assert {
            (order[i], order[j]): w for (i, j), w in pairs.items()
        } == pytest.approx(ref)


def test_joint_requires_matched_training():
    pytest.importorskip("torch")
    from v98_run import train

    with pytest.raises(ValueError, match="requires weighted"):
        train(joint_win_rank=True)


def test_actual_audit_disagrees_or_abstains_on_unmatched_draws():
    pytest.importorskip("torch")
    from collections import Counter

    from v928_audit import weighted_count

    grid = panel([-0.1] * 4 + [0.2] * 4)
    z = np.array([[1, 0], [0, 1]])
    stats = Counter()
    weighted_count(stats, [17, 18], z, grid, shared=False)
    assert stats["split_disagree"] == 1 and stats["split_agree"] == 0
    assert stats["before_mass"] == stats["mass"] > 0 and not stats["after_mass"]
    grid[:4, 1] = 0
    stats.clear()
    weighted_count(stats, [17, 18], z, grid, shared=True)
    assert stats["split_tie"] == 1 and stats["pairs"] == 1
