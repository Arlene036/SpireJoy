"""The graph can influence the take mass without leaking into combat or labels."""

from collections import Counter

import numpy as np
import pytest

import g138_bank as bank
import g138_natural as natural
import g138_play as play
from g138_report import contrasts


def test_holdout_and_factors():
    seeds = [*bank.PARTS["train"], *bank.PARTS["hold"], *play.TEST]
    assert min(seeds) > max(play.prev.TEST)
    assert len(set(seeds)) == len(seeds) == 256 + 128 + 1000
    assert set(play.PROBES) == {"mute", "louder"}
    assert all(play.ARMS[k] == play.ARMS["joint"] for k in play.PROBES)
    assert contrasts(4, 6, 7, 9) == (2, 3, 0)
    assert contrasts(0, 0, 0, 1) == (0.5, 0.5, 1)
    assert list(bank.select([(1, 0, 1), (1, 0, 3), (10, 2, 4), (9, 2, 3)], 0)) == [2, 1]


def test_graph_replay_checks_logged_deployment():
    x = np.zeros((3, 10))
    x[0, 0] = 1
    pick = [1, 0, [[17, 1], [17, 2], [18, 0]], 2, 7]
    current = np.array([0.0, 0.0, 1.5])
    take = np.array([True, True, False])
    prob = natural.project(current, x, take, 1)
    observed = [7, [], [], current, x, np.log(prob)]
    _, _, skip, p, _ = natural.nested(observed, pick, [7, np.zeros(3)])
    diff = natural.impact(p, skip)
    assert diff["fixed_skip"] > 0 and diff["learned_skip"] == 0
    assert diff["learned_tv"] > 0
    with pytest.raises(ValueError):
        natural.nested(observed, pick, [8, current])
    with pytest.raises(ValueError):
        natural.nested([*observed[:-1], current], pick, [7, current])
    x[-1, 1] = 1
    with pytest.raises(ValueError):
        natural.nested(observed, pick, [7, current])


def test_opportunity_does_not_imply_full_run_joy():
    r = natural.temporal([(0.1, 0.9, 0.55), None, (0.8, 0.95, 0.8)])
    assert (r["n"], r["late_high"], r["late_high_only"]) == (2, 2, 1)


def test_uniform_schedule_and_outcomes():
    pytest.importorskip("torch")
    import g138_train as train

    rows = [
        {"role": role, "tag": tag, "hero": hero, "opening": 0}
        for hero in ("a", "b")
        for tag in ("ordinary", "a1", "a2", "a3")
        for role in ("draft", "combat")
    ]
    schedule = train.plan(rows)
    assert schedule == train.plan(rows)
    assert Counter(rows[b["draft"][0]]["tag"] for b in schedule) == {
        "ordinary": 96,
        "a1": 40,
        "a2": 40,
        "a3": 16,
    }
    assert all(len(b[k]) == 16 for b in schedule for k in b)
    x = np.zeros((4, 3, 9))
    x[:, 0, [0, 3, 6]] = 1
    x[:, 1, [0, 3, 8]] = [1, 0.75, 0.5]
    x[:, 2, 8] = 1
    q = train.outcomes(x)
    np.testing.assert_allclose(q["full"][0], [0.15, 0.85 * 0.85, 0.85 * 0.30])
    assert np.array_equal(q["full"], q["single"])
    with pytest.raises(ValueError):
        train.outcomes(x[:3])
    with pytest.raises(ValueError):
        train.outcomes(x * np.nan)


def test_token_projection_padding_and_zero_fallback():
    torch = pytest.importorskip("torch")
    import g138_model as model

    x = torch.zeros(2, 5, 32)
    pos = torch.tensor([[2, 3, 4], [1, 2, 0]])
    e = torch.zeros(2, 3, 10)
    e[1, 0, 2] = 1
    w = torch.zeros(10, 32, requires_grad=True)
    y = model.inject(x, pos, e, w)
    assert torch.equal(y, x)
    y.sum().backward()
    assert w.grad.count_nonzero() == 32
    w2 = w.detach() + 0.5
    y = model.inject(x, pos, e, w2)
    assert torch.equal(y[1, 1], w2[2])
    assert y.count_nonzero() == 32
    with pytest.raises(ValueError):
        model.inject(x, pos, e, w2[:9])


def test_pair_signs_exclude_skip_and_unequal_scale():
    edge = np.zeros((3, 10))
    edge[1, 0] = 1
    card = np.array([True, True, False])
    plain = [1.0, 0.0, 0.0]
    assert natural.alignment(card, edge * 0, plain, plain) is None
    a = natural.alignment(card, edge, plain, [1.0, -0.5, 100.0])
    assert a["opposing"] == a["prior_against"] == 1
    assert a["cancel"] == 0 and a["offset"] == -0.5
    b = natural.alignment(card, edge, plain, [1.0, -2.0, -200.0])
    assert b["cancel"] == 1 and b["fixed_gap"] == 1.2
    c = natural.alignment(card, edge, plain, [1.0, 1.5, 0.0])
    assert c["now_against"] == 0 and c["reinforcing"] == 1


def test_rank_gradient_at_fixed_take_mass_and_permutation_null():
    pytest.importorskip("torch")
    import g138_pressure as pressure

    p = np.array([0.6, 0.2, 0.2])
    t = np.array([0.3, 0.1, 0.6])
    cards = np.array([True, True, False])
    g = np.array([1.0, 0.1, 0.0])
    assert abs(pressure.derivative(p, t, cards, g)) < 1e-12
    t = np.array([0.3, 0.5, 0.2])

    def loss(a):
        z = np.log(p[:2]) + a * g[:2] / 0.35
        b = np.r_[natural.soft(z) * 0.8, 0.2]
        return float(t @ np.log(t / b))

    assert pressure.derivative(p, t, cards, g) == pytest.approx(
        (loss(0.00001) - loss(-0.00001)) / 0.00002
    )
    equal = np.ones((4, 3))
    assert pressure.measure(equal, p, cards, g, 0.1)["observed_minus_null"] == 0
    assert pressure.measure(equal, p, cards, g * 0, 0.1) is None
    a = np.tile([0.25, 0.75, 0.5], (4, 1))
    assert pressure.measure(a, p, cards, g, 0.1)["null"] == pytest.approx(
        pressure.measure(a[:, [1, 0, 2]], p, cards, g, 0.1)["null"]
    )


def test_centered_rank_is_a_distribution_for_every_rotation():
    pytest.importorskip("torch")
    from g138_center import rank_controls

    p = np.array([1e-4, 0.55, 0.2499, 0.2])
    q = np.array([[0.5, 0.1, 0.2, 0.4], [0.55, 0.1, 0.3, 0.45]])
    mask = np.array([True, True, True, False])
    raw, z, s = rank_controls(q, p, mask, 0.15)
    assert z.min() >= -1e-12 and 0 <= s <= 1
    assert np.allclose(z.mean(0), p)
    assert np.allclose(z[:, ~mask], p[~mask])
    assert 0.5 * np.abs(z - p).sum(1).max() <= 0.1200001
    q[:, mask] = np.roll(q[:, mask], 1, axis=1)
    assert np.allclose(rank_controls(q, p, mask, 0.15)[1][0], z[1])
    assert not np.allclose(raw.mean(0), p)
