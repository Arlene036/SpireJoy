"""Paired self-play objectives and all-action diagnostics for Scratch 122."""

import numpy as np
import pytest

from g56_policy import offset
from g119_entries import RETIRED
from g122_diagnostic import crossfit
from g122_entries import SOURCES
from g122_forks import points
from g122_gain import adjusted, spread
from g122_play import prior
from g122_suite import ARMS, TEST, folder


def test_checkpoint_controls_and_no_shared_starts():
    used = set(RETIRED)
    for group in SOURCES.values():
        for m in group:
            assert used.isdisjoint(m.TEST)
            used.update(m.TEST)
    assert len(set(TEST)) == 1000 and used.isdisjoint(TEST)
    for k in ("practice", "binary", "parent", "build_only"):
        assert folder(ARMS[k]) == prior.folder(prior.ARMS[k])
    assert (
        folder(ARMS["sequence"])
        == folder(ARMS["combat_only"])
        != folder(ARMS["varied"])
    )
    assert folder(ARMS["gain"]) == folder(ARMS["uniform"]) == folder(ARMS["parent"])
    assert (
        ARMS["boost"]._replace(graph=1)
        == ARMS["joint"]
        == ARMS["off"]._replace(graph=1)
    )


def test_positional_interventions():
    g = {
        "probes51": [(j, 5, 0, 1, 2) for j in range(5)],
        "trace54": [[1, 0, v] for v in (1, 3, 5, 1, 4)],
    }
    assert points(g, 5) == {"start": 1, "middle": 2, "last": 4}
    assert not points(g, 4)
    g["probes51"] = g["probes51"][:2]
    assert points(g, 5) == {"start": 1}


def test_gain_is_permutation_equivariant_and_neutral():
    x = np.array([[0, -108, 0], [0, -54, -9], [-108, 0, -108]])
    assert spread(x) == 1
    assert spread(np.zeros_like(x)) == 0
    np.testing.assert_array_equal(adjusted(x, [1000000] * 2), offset(x))
    new = adjusted(x, [1250000, 750000])
    np.testing.assert_allclose(new, offset(x) * 0.75)
    np.testing.assert_allclose(adjusted(x[::-1, ::-1], [1250000, 750000]), new[::-1])
    for bad in (x[:2], x[:, :1], x - 1):
        with pytest.raises(ValueError):
            spread(bad)


def test_transfer_does_not_peek_at_the_third_stream():
    x = np.eye(3)
    np.testing.assert_allclose(crossfit(x, 1, [0.5, 0.25, 0.25]), [0, 1 / 3, 1 / 3])
    x = np.array([[1, 0]] * 3)
    np.testing.assert_allclose(crossfit(x, 1, [0.3, 0.7]), [1, 0, 0.3])
    with pytest.raises(ValueError):
        crossfit(x[:2], 0, [0.3, 0.7])


def test_advantage_uses_other_seven_continuations():
    pytest.importorskip("torch")
    from g122_train import rewards

    t = [{"clear": i == 0, "joy": 0.6, "terminal": 0.2, "cap": False} for i in range(8)]
    np.testing.assert_allclose(rewards(t), [0.4] + [-0.4 / 7] * 7)
    assert not rewards(
        [{"clear": False, "joy": 0, "terminal": 0, "cap": False}] * 8
    ).any()
    assert rewards(t).sum() == pytest.approx(0)
    with pytest.raises(ValueError):
        rewards(t[1:])
    t[1]["cap"] = True
    with pytest.raises(ValueError):
        rewards(t)


def test_ppo_mask_direction_and_old_new_kl():
    torch = pytest.importorskip("torch")
    from g122_train import kl, objective

    old = torch.zeros(1, 3)
    new = torch.tensor([[0.0, 0.0, 1e4]], requires_grad=True)
    m = torch.tensor([[True, True, False]])
    loss, stats = objective(new, old, m, torch.tensor([1]), torch.ones(1))
    loss.backward()
    assert stats == pytest.approx((-1, 0, 0))
    assert new.grad[0, 0] > 0 > new.grad[0, 1] and new.grad[0, 2] == 0
    assert kl(torch.tensor([[1.0, 0.0, 0.0]]), old, m).item() == pytest.approx(
        np.log(np.cosh(0.5))
    )


def test_joy_within_same_outcome_and_collinearity():
    pytest.importorskip("torch")
    from g122_credit import split, summarize, within_outcome

    group = [
        {
            "won": 0,
            "clear": int(i >= 4),
            "terminal": 0.05,
            "J": 0.1,
            "cap": False,
            "joy": 0.6,
        }
        for i in range(8)
    ]
    a = split(group)
    d = within_outcome(a, group)
    np.testing.assert_allclose(d, 0)
    rows = [[0.5, 0, *x, 0, t["clear"]] for x, t in zip(a, group, strict=True)]
    m = summarize(rows)
    assert m["clear_cosine"] == pytest.approx(1)
    assert m["residual_ratio"] == 0
    group[-1]["joy"] = 1
    v = within_outcome(split(group), group)
    np.testing.assert_allclose(v[:4], 0)
    assert v[4:].sum() == pytest.approx(0)
    assert v[-1] > 0 > v[4]


def test_centered_joy_has_zero_sum_and_no_bonus_for_a_single_clear():
    pytest.importorskip("torch")
    from g122_focus import rewards, standard

    group = [
        {"clear": int(i >= 6), "terminal": 0.3, "cap": False, "joy": i / 8}
        for i in range(8)
    ]
    diff = rewards(group) - standard(group)
    np.testing.assert_allclose(diff[:6], 0)
    assert diff.sum() == pytest.approx(0)
    assert diff[-1] == pytest.approx(2.25 / 14)
    group[6]["clear"] = 0
    np.testing.assert_allclose(rewards(group), standard(group))
