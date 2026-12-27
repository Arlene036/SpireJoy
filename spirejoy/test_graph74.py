"""Separation of gradient paths, independent labels and replication checks."""

import numpy as np
import pytest

from g74_panel import COUNT, START
from g74_play import ARMS, TEST, folder
from g74_retest import FIELDS, N, compare


def test_inference_interventions_and_held_out():
    assert len(TEST) == len(set(TEST)) == 1000
    assert not set(TEST).intersection(range(START, START + COUNT))
    for k in ("off", "boost", "block"):
        assert folder(ARMS["full"]) == folder(ARMS[k])
    assert ARMS["boost"].graph == 4
    assert ARMS["off"].graph == 0
    assert folder(ARMS["base"]).name == "step64"


@pytest.mark.parametrize("temperature", [1.0, 0.35])
def test_take_rank_and_skip_gradients(temperature):
    torch = pytest.importorskip("torch")
    from g74_model import combine, project

    z = torch.tensor([[1.0, 2.0, -5.0, 4.0]], dtype=torch.double, requires_grad=True)
    t = torch.tensor([[3.0, 2.0, 2.0, -1.0]], dtype=torch.double, requires_grad=True)
    b = torch.tensor([[0.0, 5.0, 0.0, 0.0]], dtype=torch.double, requires_grad=True)
    mask = torch.tensor([[True, True, False, False]])
    q = project(combine(z, t, mask), b, mask, temperature).softmax(1)
    expected = t.softmax(1)
    assert torch.allclose(q[~mask], expected[~mask])
    assert torch.allclose(
        q[mask] / q[mask].sum(), ((z + b)[mask] / temperature).softmax(0)
    )
    for p in torch.autograd.grad(q[mask].sum(), (z, b), retain_graph=True):
        assert p.abs().max() < 1e-12
    loss = (q[0, 0] / q[0, 1]).log()
    assert torch.autograd.grad(loss, t)[0].abs().max() < 1e-12


def test_initial_alignment_empty_and_singleton():
    torch = pytest.importorskip("torch")
    from g74_model import Policy, combine, project

    a, b = Policy("full"), Policy("rank")
    assert all(torch.equal(a.state_dict()[k], t) for k, t in b.state_dict().items())
    assert all(
        torch.equal(a.take.state_dict()[k], t)
        for k, t in a.base.head_ooc.state_dict().items()
    )
    assert a.take is not a.base.head_ooc
    z = torch.tensor([[0.3, 2.0], [0.4, 1.0]])
    t = torch.tensor([[0.4, 0.1], [0.5, 0.3]])
    m = torch.tensor([[False, False], [False, True]])
    assert torch.equal(combine(z, z, m), z)
    q = project(combine(z, t, m), torch.ones_like(z) * 7, m, 0.35)
    assert torch.allclose(q[0], z[0]) and torch.allclose(q[1], t[1])


def test_pretraining_suppresses_factual_and_fork_victory():
    pytest.importorskip("torch")
    from g65_ppo import training_rows
    from joyrm.scratch27 import reward

    x = {"won": 1, "joy": 0.4, "cleared": 14, "acts": 2}
    episodes = [(x, [{"dtype": 10, "branches": [x, dict(x, won=0)]}])]
    for arm, pre, target in [
        ("full", True, 0.2),
        ("full", False, 0.7),
        ("win", True, 1.0),
    ]:
        ((meta, seq),) = training_rows(episodes, arm, pre)
        for r in (meta, seq[0]["branches"][0]):
            assert reward(r, "win" if arm == "win" else "joint") == pytest.approx(
                target
            )
    assert episodes[0][1][0]["branches"][0]["won"] == 1


def test_retest_never_includes_screening_returns():
    v = np.zeros((2 + N, 3, len(FIELDS)))
    v[:2, 1, 1] = 0.9
    v[2:, [0, 2], 1] = 0.6
    r = compare([1, 0, 1], [1000, 0, 1001], v)
    assert r["group"] == "skip" and r["dominates"] and r["positive"] == 0
    assert r["fresh"][1] == pytest.approx(-0.6)
    with pytest.raises(ValueError):
        compare([1, 0, 1], [1, 0, 1], v[:-1])


def test_signed_gradient_ignores_win_only_in_first_stage():
    pytest.importorskip("torch")
    from g74_pressure import gap

    a = {
        "options": 2,
        "scores": [0, 0],
        "kinds": [17, 18],
        "values": [[1, 0.2, 0, 0, 0, 0], [0, 0.6, 0, 0, 0, 0]],
    }
    assert gap(a, "pre")["grad"] == pytest.approx(0.05)
    assert gap(a, "joint")["grad"] == pytest.approx(-0.075)
    assert gap(a, "win")["grad"] == pytest.approx(-0.25)
    assert gap(dict(a, kinds=[17, 17]), "joint") is None


def test_prefix_wins_are_distinct_from_expected_wins():
    from g74_near import summarize

    r = {
        "scores": [0.0, np.log(3.0)],
        "kinds": [18, 17],
        "wins": [[1, 0], [0, 0]],
        "joy": [[0.5, 0.5], [0.5, 0.5]],
        "caps": 0,
    }
    item = summarize([r])
    assert item["weighted_w"] == pytest.approx(0.125)
    assert (item["varies"], item["wins"], item["trials"]) == (1, 1, 4)
    with pytest.raises(ValueError):
        summarize([r, dict(r, kinds=[17, 18])])


def test_direct_win_credit_requires_informative_relative_outcomes():
    pytest.importorskip("torch")
    from g74_report import direct_credit

    v = np.zeros((2, 2, 6))
    v[:, :, 0] = 1
    v[:, 0, 1] = 0.75
    z = [1.0, 0.0]
    a = direct_credit(z, v, "full")
    assert a["w_sensitive"] == 0 and a["joint_l1"] > 0
    v[:, 0, 0] = 0
    b = direct_credit(z, v, "full")
    assert b["w_sensitive"] == 1 and b["w_shift_l1"] > 0
    c = direct_credit(z, v, "win")
    assert c["w_shift_l1"] == pytest.approx(c["joint_l1"])
