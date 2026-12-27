"""Guard reward timing, disjointness, symmetric pressure and export swaps."""

from types import SimpleNamespace

import pytest

from g65_policy import FRESH, PRE, STEPS
from g66_play import TEST as PRIOR
from g67_panel import ROOTS
from g67_play import ARMS, TEST, folder


def test_opening_split():
    assert len(TEST) == len(set(TEST)) == 1000
    assert set(TEST).isdisjoint([*PRIOR, *ROOTS, *range(FRESH, FRESH + 8 * STEPS)])
    assert len({folder(ARMS[k]) for k in ("full", "off", "boost")}) == 1
    assert (
        len({folder(ARMS[k]) for k in ("full", "joint", "win", "bare", "free", "base")})
        == 6
    )


def test_swap_only_changes_combat():
    from g67_play import settings
    from g67_swap import swapped

    a, x = settings("full", "Silent", 10)
    b, _ = settings("base", "Silent", 10)
    c, y = swapped("full-base", "Silent", 10, version=67)
    assert x == y
    assert a[2] != b[2]
    a[2] = b[2]
    assert c == a and c[1] == c[-1]


def test_order_preserves_budget_and_mixes_starts(monkeypatch):
    pytest.importorskip("torch")
    import g67_train as t

    monkeypatch.setattr(t, "original", lambda _: list(range(STEPS)))
    order = t.schedule(None)
    assert sorted(order) == list(range(STEPS))
    assert sum(i >= PRE for i in order[:PRE]) == 32
    assert order[PRE:96] == list(range(1, 64, 2))


def test_spread_is_permutation_and_offset_invariant():
    torch = pytest.importorskip("torch")
    from g67_train import limit, pressure

    raw = torch.tensor(
        [[3.0, 0.0, 0.0, 999.0], [1.0, 0.0, 1.0, -999.0]], requires_grad=True
    )
    mask = torch.tensor([[True, True, True, False]] * 2)
    p = limit(raw, mask, 2.0)
    torch.testing.assert_close(p, torch.tensor([1.0, 0.0]))
    torch.testing.assert_close(p, limit(raw.flip(1) + 89, mask.flip(1), 2.0))
    p.sum().backward()
    torch.testing.assert_close(
        raw.grad, torch.tensor([[2.0, -1.0, -1.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
    )
    b = SimpleNamespace(
        is_combat=torch.zeros(2, dtype=torch.bool), dtype=torch.tensor([10, 8])
    )
    e = torch.zeros(2, 4, 10)
    e[:, 1, 0] = 9
    actor = SimpleNamespace(edges=torch.ones(10))
    key, v = pressure(actor, b, e, raw + e[..., 0], mask)
    assert key == "draft" and v.tolist() == [1.0]
    b.is_combat.fill_(True)
    key, v = pressure(actor, b, e, raw + e[..., 0], mask)
    assert key == "combat" and v.tolist() == [0.0, 0.0]


def test_pre_masks_both_main_and_branches():
    pytest.importorskip("torch")
    from g65_ppo import training_rows
    from joyrm.scratch27 import reward

    game = {"won": 1, "acts": 3, "joy": 0.32, "cleared": 17}
    data = [(game, [{"dtype": 10, "branches": [game, dict(game, won=0)]}])]
    for phase in (True, False):
        for key in ("full", "bare", "win"):
            ((m, rows),) = training_rows(data, key, phase)
            branch = rows[0]["branches"]
            expected = 1.0 if key == "win" else 0.16 if phase else 0.66
            objective = "win" if key == "win" else "joint"
            assert reward(m, objective) == pytest.approx(expected)
            assert reward(branch[0], objective) == pytest.approx(expected)
            assert reward(branch[1], objective) == pytest.approx(
                0 if key == "win" else 0.16
            )
            assert game["won"] == 1
