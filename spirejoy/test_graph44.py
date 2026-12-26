"""Check paired menus, outcome isolation, deployment routes and post-game audits."""

import numpy as np
import pytest

from g44_data import PRE, SPLITS, TEST, battles
from g44_play import POLICIES
from g44_report import graph_effect


def test_panel_and_route_isolation():
    opened = set(TEST)
    assert len(opened) == len(TEST) == 1000
    for start, n in SPLITS.values():
        rows = set(range(start, start + n))
        assert not rows & opened
        opened.update(rows)
    b, d, t, c = POLICIES["joint44"]
    assert b == PRE and len({b, d, t, c}) == 4
    assert POLICIES["turn44"] == (PRE, PRE, t, PRE)
    assert POLICIES["shared44"] == (d, d, PRE, None)
    assert POLICIES["draft44"] == (b, d, PRE, None)
    assert POLICIES["clear44"][:2] == (b, d)


def test_full_menu_required_before_scoring():
    g = {
        "combat_panel": [[0, 1, 3, 0, 0, [[0, 0, False, [], [], False]]]],
        "bosses": {"1": {}},
    }
    with pytest.raises(ValueError, match="partial"):
        battles(g)
    t = [[r, k, False, [], [], False] for r in range(3) for k in range(2)]
    g["combat_panel"][0][-1] = t
    g["bosses"]["1"] = {"cleared": True, "events": [], "observed": []}
    with pytest.raises(ValueError, match="unmatched"):
        battles(g)
    t[0][2] = True
    t[-1][-1] = True
    assert battles(g) == {}


def test_paired_change_requires_same_first_menu():
    def sample(action=0, floor=1):
        return [{"opening": 401, "picks": [[1, floor, [[1], [2]], action, 5]]}]

    assert graph_effect(sample(), sample()) == 0
    assert graph_effect(sample(1), sample()) == 1
    with pytest.raises(ValueError, match="different state"):
        graph_effect(sample(1, 2), sample())


def test_unanimous_weight_gap_cap_and_permutation():
    pytest.importorskip("torch")
    from g44_train import weights

    a = np.array([[0.9, 0.7, 0.3, 0.1], [0.9, 0.9, 0.2, 0.3]])
    w = weights(a)
    assert w[0, 1] == w[2, 3] == w[3, 2] == 0
    assert w[0, 3] == 1
    assert np.allclose(weights(a[:, ::-1]), w[::-1, ::-1])
    assert np.isclose(weights(np.array([[0.1, 0], [0.2, 0]]))[0, 1], 0.6)


def test_training_return_and_independent_local_joy():
    pytest.importorskip("torch")
    from g44_train import values

    menu = {"kind": 10, "n_classes": 2, "returns": [[[0, 1, 10, 2], [1, 0, 15, 3]]] * 4}
    assert np.allclose(values(menu), 1.5)
    assert np.allclose(values(menu, clear=True), [0.0, 1.0])
    menu = {"kind": 2, "n_classes": 2, "returns": [[[0, 1, 2000], [1, 0, 0]]] * 2}
    assert np.allclose(values(menu), [0.4, 0.6])
    assert np.allclose(values(menu, clear=True), [0, 1])
    menu["returns"].pop()
    with pytest.raises(ValueError):
        values(menu)


def test_direction_translation_padding_and_anchor():
    torch = pytest.importorskip("torch")
    from g44_train import loss

    old = torch.tensor([[-9.0, 8.0, -1e7]])
    mask = torch.tensor([[True, True, False]])
    w = torch.zeros(1, 3, 3)
    w[0, 0, 1] = 1
    z = old.clone().requires_grad_()
    cost = loss(z, old, mask, w)
    cost.backward()
    assert z.grad[0, 0] < 0 < z.grad[0, 1] and z.grad[0, 2] == 0
    assert loss(old + 7, old, mask, w) == cost
    assert loss(old + torch.tensor([1.0, 0.0, 1.0]), old, mask, w * 0) > 0
    assert loss(old, old, mask, w * 0) == 0


def test_option_projection_is_normalized_and_uses_selected_rows():
    torch = pytest.importorskip("torch")
    from g44_train import projection

    row = {
        "cont": np.array([[0] * 210, [3, 4] + [0] * 208, [0.5] + [0] * 209]),
        "cls_tok": [1, 0, 2],
    }
    x = projection([row], 4)
    assert torch.allclose(
        x[0, :, :2], torch.tensor([[0.6, 0.8], [0.0, 0.0], [0.5, 0.0], [0.0, 0.0]])
    )
