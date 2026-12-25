"""Graph 22. Isolate calibrated terminal rewards and policy-only audit rolls."""

import numpy as np
import pytest

from g19_fit import agreement as two
from g22_batches import free, leave_out, reservoir
from g22_data import rng_states
from g22_fit import agreement
from g22_reward import scores, utility
from g22_signal import choose, cluster, paired
from prism_cache import stream


def test_reward_curvature():
    ref = [0.2, 0.4, 0.4, 0.6]
    y = scores([[0, 0, 0], [1, 0, 0.1], [1, 0, 0.4], [1, 0, 1]], ref)
    np.testing.assert_allclose(y[:, 2], [0, 0.02, 0.02 + 0.98 / 16, 1])
    np.testing.assert_allclose(y[:, 1], [0, 0.1, 0.4, 1])
    np.testing.assert_allclose(y[:, 0], [0, 1, 1, 1])
    assert (np.diff(utility(1, np.linspace(0.1, 1, 100), ref)) >= 0).all()
    for args in [
        (0, 0.4, ref),
        (1, 0, ref),
        (1, 0.5, []),
        (1, 0.2, [0.4, 0.2]),
        (1, np.nan, ref),
    ]:
        with pytest.raises(ValueError):
            utility(*args)


def test_advantages_and_reliability():
    x = np.array([[0, 1], [1, 1]] * 4)
    np.testing.assert_allclose(leave_out(x), np.array([[-4 / 7, 0], [4 / 7, 0]] * 4))
    with pytest.raises(ValueError):
        leave_out(x[:-1])
    d = np.array([[0, 1, -1, 0, 1], [0, 1, 1, 1, 0]])
    np.testing.assert_allclose(agreement(d), two(*d))
    np.testing.assert_allclose(agreement(np.tile([0, 1, -0.5], (8, 1))), [0, 1, 1])


def test_prefix_rng_extension():
    q = rng_states("Silent", 19, [14, 17])
    rng = stream(19 ^ 0x9ABA60F ^ 0x41ED7AC5)
    for i, r in [(14, 1), (14, 2), (17, 1), (17, 2), (14, 3)]:
        assert q[i, r] == next(rng)
    assert len(set(q.values())) == 16
    assert not (set(q.values()) & set(rng_states("Ironclad", 19, [14, 17]).values()))
    with pytest.raises(ValueError):
        rng_states("Silent", 1, [15, 15])


def test_no_replay_or_greedy_in_training():
    def rows(*nums):
        return [({"fork": [0, 1, i, 1, 3]}, []) for i in nums]

    assert [e[3] for e in free(rows(3, 8, 9), True)] == [3, 8]
    for i, extra in [(0, False), (0, True), (2, True), (3, False), (9, False)]:
        with pytest.raises(ValueError):
            list(free(rows(i), extra))
    q = [{"n_classes": c, "is_combat": b} for c in (1, 2, 3) for b in (False, True)]
    pick = list(reservoir(q, 133))
    assert [x["is_combat"] for x in pick] == [False, True]
    assert min(x["n_classes"] for x in pick) > 1


def test_common_wins_and_menu_transfer():
    x = np.array([[[1, 0.5, 0.3], [1, 0.3, 0.1], [0, 0, 0]]])
    y = np.array([[[1, 0.2, 0.1], [1, 0.4, 0.3], [1, 0.6, 0.9]]])
    np.testing.assert_allclose(paired(x, y), [1, 0, 0.2, -0.2])
    np.testing.assert_allclose(paired(x, x), [1, 1, 0.2, 0.2])
    assert not paired(y[:, :1], y[:, :1]).any()
    assert not paired(np.vstack((x, y)), np.vstack((x, y)), 2).any()
    np.testing.assert_allclose(choose(x, y, 0), [1, 1 / 3, 0, -0.1, 0.2 - 1.3 / 3])
    np.testing.assert_allclose(choose(y, x, 0), np.zeros(5))
    r = cluster([paired(x, x), paired(x, y)], ratios=True)
    assert r["eligible"] == 2 and r["pairs"] == 2
    np.testing.assert_allclose(r["est"], [0.5, 0.2, 0], atol=1e-14)


def test_counter_preserves_skip_and_has_no_sample_mass_bias():
    from g22_counter import choices

    opts = [[17, 1], [17, 2], [18, 0]]
    features = np.zeros((3, 10))
    features[1, 0] = 4
    # Stochastic graph uses a common offset for mapped choices. At greedy
    # deployment the original group's max competes with skip.
    assert set(
        choices(opts, [2, 0, 3], features, [1, 4, 3], {"1", "2"}, 3.5).values()
    ) == {2}
    x = choices(opts, [2, 0, 1.9], features, [0, 1.5, 1.9], {"1", "2"}, 3.5)
    assert x == {"off": 0, "on": 1, "heavy": 1, "prior": 1, "learned": 0}


def test_evaluation_reward_is_paired():
    from g22_eval import reward_summary

    q = reward_summary(
        {
            0: {"wins": 0, "reward": 0, "high": 0},
            1: {"wins": 1, "reward": 0.7, "high": 1},
        },
        [0.2, 0.5],
    )
    assert q["mean"] == 0.5 and q["wins_mean"] == 1 and q["ceiling"] == 1


def test_pulse_overlap_accounts_for_ties_and_ignores_losses():
    from g22_eval import reward_summary

    q = reward_summary(
        {
            i: {"wins": int(r > 0), "reward": r, "high": a}
            for i, (r, a) in enumerate([(0, 0), (0.5, 1), (0.5, 0), (0.1, 0)])
        },
        [0.2, 0.5, 0.7],
    )
    assert q["vs_pulse_auc_within_wins"] == 0.75


def test_cross_repeat_moment_includes_negative_estimates():
    from g22_repeat import block, moments

    np.testing.assert_allclose(moments([0.5] * 8), [1, 8, 0.25, 0.25])
    np.testing.assert_allclose(moments([1, -1]), [1, 2, -1, 1])
    np.testing.assert_allclose(moments([0.5]), [0] * 4)
    r = block(np.array([[[1, 0.5, 0.3], [1, 0.3, 0.1]], [[0, 0, 0], [1, 0.3, 0.1]]]))
    assert r[0, 0] == 1 and r[3, 0] == 0


def test_portable_receipts_match_trainer():
    from g22_payout import payouts

    ref = {"Silent": [0.2, 0.4, 0.4, 0.6], "floor": 0.02, "power": 4}
    for r in [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.9, 1]:
        result = payouts({"version": "JoyRM/17", "reward": r}, "Silent", ref)
        assert result["guide"] == pytest.approx(utility(int(r != 0), r, ref["Silent"]))
        assert result["standard"] == r
    with pytest.raises(ValueError):
        payouts({"version": "JoyRM/17", "reward": 0.05}, "Silent", ref)
