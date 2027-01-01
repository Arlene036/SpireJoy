"""The action comparisons and the shared-encoder cache must not leak other menus."""

import numpy as np
import pytest

from g128_data import SPLITS, TEST, freeze, ordinal, thaw
from g128_objective import advantages, draft_target, scales


def test_alignment():
    assert len(set(TEST) | set(SPLITS["train"]) | set(SPLITS["hold"])) == 1640
    for seeds in SPLITS.values():
        assert [sum(ordinal(s) == i for s in seeds) for i in (1, 3, 5, 7)] == [
            len(seeds) // 4
        ] * 4
    x = {"cat": np.array([[1, 2], [3, 4]], dtype="<i2"), "a": 3}
    assert np.array_equal(thaw(freeze(x))["cat"], x["cat"])


def test_one_menu_per_opening():
    p = np.array([0.4, 0.5, 0.1])
    v = np.array([[0.6, 0.4, 0.3], [0.7, 0.5, 0.3], [0.4, 0.1, 0.3]])
    q = draft_target(v, p, 0.12)
    assert q.sum() == pytest.approx(1)
    assert (q >= 0.2 * p).all() and q[0] > p[0]
    assert np.allclose(q, draft_target(v[::-1, ::-1], p[::-1], 0.12)[::-1])
    assert np.allclose(draft_target(np.ones_like(v), p, 0.12), p)
    assert np.allclose(q, draft_target(v + np.arange(3)[:, None], p, 0.12))
    with pytest.raises(ValueError):
        draft_target(v[:2], p, 0.12)
    with pytest.raises(ValueError):
        scales([np.ones((3, 2, 8))])


def test_same_pick_baseline():
    y = np.arange(18).reshape(3, 3, 2) / 20
    a = advantages(y)
    assert np.allclose(a[1], y[1] - (y[0] + y[2]) / 2)
    assert np.allclose(a.sum(0), 0)
    y[:, 1] += 1
    assert np.allclose(advantages(y), a)


def test_cached_loss_and_per_menu_mass():
    torch = pytest.importorskip("torch")
    from g128_train import combat_loss, draft_loss, unpack

    rows = [
        (
            torch.ones(n, 32),
            torch.arange(k),
            torch.ones(k),
            torch.zeros(k, 10),
            torch.ones(k),
        )
        for n, k in [(4, 3), (6, 2)]
    ]
    args, _, mask = unpack(rows)
    assert args[1].sum(1).tolist() == [2, 0]
    assert mask.sum(1).tolist() == [0, 1]
    z = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 10.0]], requires_grad=True)
    p = torch.tensor([[1 / 3] * 3, [0.5, 0.5, 0.0]])
    loss = draft_loss(z, mask, p)
    assert loss.item() == pytest.approx(0, abs=1e-6)
    total = combat_loss(
        z,
        z.detach(),
        mask,
        torch.tensor([0, 1]),
        torch.tensor([1.0, -1.0]),
        torch.tensor([0.5, 0.5]),
    )
    assert torch.allclose(total, torch.zeros(3))
    total[0].backward()
    assert z.grad[1, 2] == 0


def test_crossed_effects():
    from g128_replay import factorial

    p = np.array([0.8, 0.2])
    q = p[::-1]
    x = np.array([1.0, 0.5])
    y = np.array([1.0, 1.0])
    z = factorial(p, q, x, y)
    assert z["pick"] == pytest.approx(-0.30)
    assert z["combat"] == pytest.approx(0.10)
    assert z["interaction"] == pytest.approx(0.30)
    assert z["both"] == pytest.approx(z["pick"] + z["combat"] + z["interaction"])
    assert z["both"] == pytest.approx(z["pick"] + z["combat_given_pick"])
    assert factorial(p, q, x, x)["interaction"] == 0
    assert factorial(p, p, x, y)["interaction"] == 0


def test_scope_of_highlights():
    from g128_scale import summarize

    full = {"burst": 1, "chain": 1, "flow": 1, "reuse": 1}
    empty = dict.fromkeys(full, 0)
    s = summarize([(True, full), (False, empty)])
    assert s["J"] == pytest.approx(0.5)
    assert s["boss_high"] == s["high_battles"] == s["any_high"] == 1
    assert s["high_runs"] == 0 and s["reuse_upper"] == 0
    assert summarize([(False, full)])["high_runs"] == 1
    with pytest.raises(ValueError):
        summarize([])


def test_search_diagnostic():
    from g128_startup import softmax

    z = np.array([-100, -99, -98], dtype=float)
    assert softmax(z).sum() == pytest.approx(1.0)
    assert np.allclose(softmax(z), softmax(z + 1000))
