import numpy as np
import pytest

from v97_sampling import dense_rows, expand


def test_preserves_parent_and_branch_mass():
    # Two roots. One with two active branches, the other has only one.
    # Include a natural screen, a combat action, and an empty suffix.
    states = {"tower": np.array([0, 0, 1, 0, 0, 0]), "h": np.arange(6)}
    episodes = [
        (0, 1, 0, 0, None),
        (1, 3, 0, 0, 10),
        (3, 4, 0, 0, 10),
        (4, 6, 0, 0, 20),
        (6, 6, 0, 0, 20),
    ]
    rows = {i: {"index": i, "dtype": 10, "is_combat": False} for i in [0, 1, 3, 4, 5]}
    added = dense_rows(rows, states, episodes, np.arange(6), np.arange(6), 2)
    assert [r["index"] for r in added] == [1, 3, 4, 5]
    assert [r["weight"] for r in added] == [0.5] * 4
    unchanged = [dict(rows[0], suffix=False), dict(rows[0], suffix=True, dtype=11)]
    assert expand(unchanged + [added[0], added[1]], added) == unchanged + added
    with pytest.raises(ValueError, match="mass"):
        expand(unchanged + [added[0]], added)
    with pytest.raises(ValueError, match="zero"):
        dense_rows(rows, states, episodes, np.arange(6), np.arange(6), 0)


def test_longer_suffix_does_not_receive_more_weight_for_one_reward():
    states = {"tower": np.zeros(4), "h": np.arange(4)}
    episodes = [(0, 0, 0, 0, None), (0, 3, 1, 0, 1), (3, 4, 0, 0, 2)]
    rows = {i: {"dtype": 10, "is_combat": False} for i in [0, 3]}
    dense = dense_rows(rows, states, episodes, np.arange(4), np.arange(4), 4)
    assert [r["weight"] for r in dense] == [1, 3]
    assert [r["target"] for r in dense] == [0, 3]


def test_positive_advantage_is_distinct_from_winning_and_from_policy_change():
    pytest.importorskip("torch")
    from v97_audit import stats

    row = {
        "adv": 1.0,
        "won": 1,
        "delta": -0.2,
        "source_gain": 0.4,
        "source_gap": 3.0,
        "gap": 2.9,
        "flip": 0,
        "control_top": False,
        "trial_top": False,
        "weight": 0.25,
        "behavior_p": 0.5,
    }
    result = stats([row, dict(row, adv=-1.0, delta=0.3), dict(row, won=0, delta=0.1)])
    assert result["winning_draws"] == result["positive"] == 2
    assert result["positive_in_wins"] == result["positive_with_higher_probability"] == 1
    assert result["negative"] == result["negative_above_source"] == 1
    assert result["weight"] == 0.75
    assert result["policy_term"] == 0.03125
    assert stats([])["median_log_p_gain"] is None
    # A retained winner is a top choice without being a new flip.
    audit = stats(
        [
            row,
            dict(row, control_top=True, trial_top=True),
            dict(row, control_top=True),
            dict(row, trial_top=True, flip=1),
        ]
    )
    assert audit["control_first_choice"] == audit["trial_first_choice"] == 2
    assert audit["became_first_choice"] == audit["lost_first_choice"] == 1
