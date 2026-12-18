"""Regression tests at the policy, branch and combat-event boundaries."""

import numpy as np
import pytest

from g12_collect import TRAIN_REPS, VALID_REPS, priority
from g12_data import combine as average
from g12_model import WIDTH, combine, mix_logits, route
from g12_run import PREVIOUS, TEST, TRAIN
from g12_support import gain
from g12_use import turns
from test_g11 import attack, battle


def test_two_complete_streams_and_disjoint_seeds():
    assert len(set(TEST)) == 128
    assert not set(TEST) & set(PREVIOUS + TRAIN)
    assert not set(TRAIN_REPS) & set(VALID_REPS)
    base = np.ones((3, 2))
    np.testing.assert_allclose(average(base, [base * 0, base]), 0.75)
    with pytest.raises(ValueError):
        average(base, [base[1:], base[1:]])


def test_selector_prefers_different_outcomes_to_common_noise():
    noisy = priority([[1, 1], [0, 0]], [7, 0], 1)
    conflict = priority([[1, 0], [0, 1]], [0, 0], 2)
    assert conflict > noisy and noisy[0] == 0
    assert noisy > priority([[0, 0], [0, 0]], [0, 7], 2)
    with pytest.raises(ValueError):
        priority([[1, 1]], [0, 0], 4)


def test_weighted_order_rewards_neither_ties_nor_reversed_ranks():
    y = np.array([[[1, 1], [1, 0.25], [0, 0]]] * 2)
    assert gain(y, np.array([3, 2, 1])) == {"correct": 2.0, "total": 2.0}
    assert gain(y, np.array([1, 2, 3]))["correct"] == 0
    assert gain(y, np.ones(3))["correct"] == 1
    with pytest.raises(ValueError):
        gain(y[:1], np.ones(3))


def test_mask_and_temperature_before_exploration():
    t = pytest.importorskip("torch")
    raw = t.tensor([[3.0, 1.0, 0.0, 900.0]])
    x = t.ones(1, 4, 10)
    x[0, 1, 0] = 2
    x[0, 2] = 0
    x[0, 3] = 500
    legal = t.tensor([[True, True, True, False]])
    z = raw + t.tensor([[0.0, 1.0, 0.0, 0.0]])
    w = t.zeros(2, WIDTH, requires_grad=True)
    y, a, c = combine(raw, z, x, legal, w)
    t.testing.assert_close(y, z)
    y[0, 1].backward()
    assert (w.grad.abs().sum(1) > 0).all()
    w = w.detach().fill_(0.3)
    y, a, c = combine(raw, z, x, legal, w)
    assert (a.abs() <= 1).all() and (c.abs() <= 0.8).all()
    assert not a[0, 2:].any() and not c[0, 2:].any()
    assert y[0, 2] == raw[0, 2]
    y2 = combine(raw[:, :3], z[:, :3], x[:, :3], legal[:, :3], w)[0]
    t.testing.assert_close(y[:, :3], y2)
    for temp in [1.0, 1.5, 2.0]:
        b = {"temp": t.tensor([temp]), "graph": x, "legal": legal, "mixer": w}
        mixed, _ = mix_logits(z / temp, raw / temp, b)
        t.testing.assert_close(mixed[:, :3] * temp, y2)
        assert mixed[0, -1] < -1e6


def test_no_graph_no_correction():
    for kind, scale in [(0, 0.0), (1, 4.0), (2, 4.0)]:
        b = {"route": kind}
        assert route(None, b, None, None, scale, None, 32, None) is b


def test_hits_plays_and_reuse_are_separate():
    one = attack(1, targets=(1, 1))
    other = attack(2)
    draw = [["draw", 1, "A", False]]
    m = turns(battle([one, one + other, one + draw + one, one + one]))
    assert m["damaging_turns"] == m["repeated_hits"] == 4
    assert m["one_play"] == m["one_play_one_target"] == 1
    assert m["multiple_plays"] == 3 and m["turn_same_original"] == 2
    assert m["redrawn"] == m["no_observed_draw"] == 1
    assert "same_original" not in m
    assert not turns(battle([one, draw + one]))["redrawn"]
    assert not turns(battle([attack(4) + attack(4)]))["turn_same_original"]


def test_contextual_margin_cancels_unconditional_card_offsets():
    from g12_probe import effect

    z = np.array([[1.0, 2.0, 4.0], [1.0, 2.0, 4.0]])
    rows = [(0, 1, 0, 1)]
    base = z + [5.0, 4.0, -30.0]
    assert effect(z, base, rows)["average"] == 0
    base[0, 0] += 1.0
    assert effect(z, base, rows)["to_positive"] == 1
    assert effect(base, z, rows)["to_nonpositive"] == 1


def test_stronger_trial_leaves_original_manifest_untouched():
    import g12_fit as m
    from g12_boost import GROUP, experiment
    from g12_run import ARMS

    before = (m.CONFIG.copy(), ARMS.copy(), m.GAIN)
    with experiment():
        assert m.GAIN == 64
        assert all(k in ARMS and k in m.CONFIG for k in GROUP)
        with pytest.raises(ValueError), experiment():
            pass
    assert before == (m.CONFIG, ARMS, m.GAIN)
