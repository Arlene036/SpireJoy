"""The value and gradient of a draft must refer only to its legal continuations."""

import numpy as np
import pytest

from g127_return import centered, per_stream
from joyrm.post127 import evaluate, targets


def test_prefix_cannot_earn_credit(monkeypatch):
    import joyrm.post127 as rm

    monkeypatch.setattr(rm, "credit", lambda b, limit: (b["x"],))
    monkeypatch.setattr(rm, "scalar", lambda x: x)
    menus = {
        "0": None,
        "1": {"act": 3, "events": [], "x": 0.2, "cleared": True},
        "2": {"act": 3, "events": [], "x": 0.8, "cleared": False},
    }
    a = evaluate(menus, 1, False, 2)
    menus["0"] = {"act": 2, "events": [], "cleared": True, "x": 1}
    assert a == evaluate(menus, 1, False, 2)
    assert a == pytest.approx([1, 1 / 3, 0, 0.6, 0.2, 0, 0, 0])
    assert evaluate(menus, 2, False, 3) == [0] * 8
    assert evaluate(menus, 3, False, 3) == [0] * 8


def test_late_reward_and_realized_effects():
    rows = [(2, True, 0.6), (3, True, 0.2), (3, False, 1.0)]
    v = targets(rows, False, 2)
    assert v == pytest.approx([1, 2 / 3, 0.5, 0.8, 1.4 / 3, 0.4, 0, 1])
    assert targets([(3, True, 0.6)], True, 3) == pytest.approx(
        [1, 1, 1, 0.8, 0.8, 0.8, 1, 1]
    )
    for bad in ([(1, True, 1)], [(2, True, float("nan"))], [(2, False, 0.4)]):
        with pytest.raises(ValueError):
            targets(bad, True, 2)


def test_exact_centering_and_action_permutation():
    x = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 1.0]]).T
    y = np.stack([x[:, :, None]] * 8, axis=-1).reshape(3, 3, 8)
    v = per_stream(y).mean(0)
    z = np.array([7.0, -2.0, -3.0])
    a, p = centered(z, v)
    assert np.allclose(p @ a, 0)
    assert np.allclose(centered(z, v + 123)[0], a)
    assert np.allclose(centered(z[::-1], v[::-1])[0], a[::-1])
    with pytest.raises(ValueError):
        per_stream(y[:2])


def test_expected_clip_agrees_with_enumeration():
    torch = pytest.importorskip("torch")
    from g127_train import objective

    mask = torch.tensor([[True, True, True, False]])
    old = torch.tensor([[2.0, 1.0, 0.2, 12.0]])
    new = torch.tensor([[1.0, 1.0, 0.4, 14.0]], requires_grad=True)
    a = torch.tensor([[0.43, -0.23, 0.13, 0.0]])
    p = old[:, :3].softmax(1)[0]
    expected = sum(
        p[i] * objective(new, old, mask, torch.tensor([i]), a[:, i])[0]
        for i in range(3)
    )
    full = objective(new, old, mask, None, a)[0]
    torch.testing.assert_close(full, expected)
    grad = torch.autograd.grad(full, new)[0]
    torch.testing.assert_close(grad, torch.autograd.grad(expected, new)[0])
    assert grad[0, -1] == 0
    a[0, -1] = 0.01
    with pytest.raises(ValueError):
        objective(new, old, mask, None, a)


def test_conditional_intervention_preserves_card_mass_and_skip():
    from g127_signal import replay, soft

    card = np.array([True, False, True, True])
    raw = np.array([0.5, -0.1, 0.4, -0.2])
    g = np.array([0.0, 100.0, 1.0, 0.2])
    ps = replay(raw, g, card)
    for scale, p in ps.items():
        assert p[1] == soft(raw)[1]
        assert p.sum() == pytest.approx(1)
        assert np.log(p[2] / p[0]) == pytest.approx(
            raw[2] - raw[0] + (scale - 1) / 0.35
        )
    assert ps[4][2] > ps[1][2] > ps[0][2]
