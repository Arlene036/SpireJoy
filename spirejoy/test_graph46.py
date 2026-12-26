"""Crossed draft and combat controls use the same legal menus and independent streams."""

import numpy as np
import pytest

from g44_data import PRE, SPLITS
from g45_data import TEST as PRIOR
from g46_data import TEST
from g46_play import ARMS, actor
from g46_report import diff


def test_held_out_and_crossed():
    assert len(TEST) == len(set(TEST)) == 1000
    assert set(TEST).isdisjoint(PRIOR)
    for start, n in SPLITS.values():
        assert set(TEST).isdisjoint(range(start, start + n))
    assert actor("paired46") == actor("control46")
    assert actor("oldBoth46") == actor("newOld46")
    assert actor("oldBoth46")[:2] == actor("control46")[:2]
    assert actor("oldBoth46")[2:] == (PRE, None)
    assert ARMS["control46"][2] == ARMS["oldBoth46"][2]
    assert ARMS["newOld46"][2] == ARMS["paired46"][2]
    assert ARMS["off46"] == ARMS["paired46"]
    with pytest.raises(ValueError, match="unmatched"):
        diff([{"opening": 2}], [{"opening": 1}])


def make_menu():
    x = np.array([[[0, 0.1, 14, 1], [0, 0.7, 4, 0]]] * 8)
    return {
        "kind": 10,
        "dtype": 10,
        "n_classes": 2,
        "old": x,
        "new": x[:, ::-1],
        "edge": np.array([[1.0] + [0.0] * 9, [0.0] * 10]),
    }


def test_clipped_progress_mixture_and_victory_only():
    pytest.importorskip("torch")
    from g44_train import values
    from g46_train import targets

    r = make_menu()

    def q(k):
        return values({**r, "returns": targets(r, k)})

    np.testing.assert_allclose(q("blend"), (q("old") + q("new")) / 2)
    assert np.all(q("win") == 0)
    assert q("new")[0, 0] < q("new")[0, 1]
    with pytest.raises(ValueError):
        targets(r, "unknown")


def test_switched_vs_repeated_streams():
    pytest.importorskip("torch")
    from g46_diagnose import analyze, best

    r = make_menu()
    z = analyze([r], True)
    assert z["counts"]["reversed"] == 1
    assert z["counts"]["old_noise"] == 0
    assert z["counts"]["new_oppose"] == 1
    assert z["counts"]["old_oppose"] == 0
    assert z["paired"]["cross_moment"][0] > 0
    assert z["paired"]["new_policy_gain"][0] > 0
    np.testing.assert_array_equal(best(np.array([1, 1, 0])), [0.5, 0.5, 0])
    with pytest.raises(ValueError, match="incomplete"):
        analyze([{**r, "new": r["new"][:7]}], True)


def test_additive_gain_is_not_a_change_of_preference():
    pytest.importorskip("torch")
    from g46_diagnose import movement

    x = np.arange(12).reshape(4, 3)
    np.testing.assert_allclose(movement(x, x + 3), np.zeros(3))


def test_finish_term_above_non_clear_and_ignores_common_damage():
    pytest.importorskip("torch")
    from g45_train import combat
    from g46_tactics import relabel

    r = {
        "n_classes": 2,
        "returns": np.array(
            [[[1, 0.4, 0, 500, 600, 0], [1, 0.4, 0, 0, 0, 1]]] * 2, dtype=float
        ),
    }
    q = combat(relabel(r), "tactical")
    assert q[0, 1] > q[0, 0]
    r["returns"][:, :, 3:5] += 100
    np.testing.assert_array_equal(q, combat(relabel(r), "tactical"))
    assert r["returns"][0, 1, 5] == 1


def test_skip_comparison_only_uses_independent_streams():
    pytest.importorskip("torch")
    from g46_opportunity import relative

    r = make_menu()
    r["cls_kind"] = np.array([17, 18])
    r["old"][:4] = 0
    ((i, x),) = relative(r)
    assert i == 0
    assert x[1] > 0 and x[2] < 0
    np.testing.assert_allclose(x[3:], [-0.6, 0.6])
    r["cls_kind"][:] = 17
    assert not list(relative(r))


def test_explicit_scale_uses_fixed_correction():
    pytest.importorskip("torch")
    from g46_scale import sweep

    r = make_menu()
    r["cls_kind"] = np.array([17, 18])
    x = dict(sweep(r, np.array([-1.0, 0.0]), np.zeros(2)))
    assert x["double"][0] == 1
    assert x["fourfold"][1] > x["double"][1] > 0
    assert x["double"][2] < 0 and x["double"][3] > 0
    assert x["no_bias"][1] < 0
    r["edge"][:] = 0
    assert not list(sweep(r, np.zeros(2), np.zeros(2)))


def test_graph_gradient_matches_training_loss():
    torch = pytest.importorskip("torch")
    from g45_train import loss
    from g46_gradient import parts

    z = np.array([2.2, -1.1, 0.3])
    g = np.array([2.0, 0.2, 0.7])
    w = np.array([[0, 0.4, 0], [0, 0, 0.9], [0.1, 0, 0]])
    scale = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    old = torch.tensor(z[None]) + scale * torch.tensor(g[None])
    loss(
        torch.zeros_like(old), old, old.bool(), torch.tensor(w[None]), False
    ).backward()
    total, aligns, opposes = parts(z, g, w)
    assert aligns < 0 < opposes
    np.testing.assert_allclose([total, aligns + opposes], scale.grad.item())
    split = parts(z, g, w, np.array([False, True, False]))
    np.testing.assert_allclose(split[3:].sum(), total)
