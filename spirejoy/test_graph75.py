"""Scratch initialization, early exploration and held-out attribution."""

import numpy as np
import pytest

from g75_panel import COUNT, START
from g75_pilot import DEV, PLANS
from g75_play import ARMS, TEST, folder
from g75_retest import FIELDS, N, compare


def test_panels_and_controls():
    assert len(set(TEST)) == 1000
    assert not set(TEST).intersection(range(START, START + COUNT))
    assert not set(TEST).intersection(DEV)
    for k in ("off", "boost", "old"):
        assert folder(ARMS[k]) == folder(ARMS["full"])
    assert ARMS["boost"].graph == 4
    assert ARMS["off"].graph == 0
    assert folder(ARMS["base"]).name == "step64"
    assert PLANS[ARMS["full"].horizon] == (3, 4, 30, 130, 33)
    assert ARMS["old"].horizon == "old"


def test_shared_random_start():
    torch = pytest.importorskip("torch")
    from g75_train import birth

    full = birth("full")
    assert full.take is None
    assert sum(p.numel() for p in full.parameters() if p.requires_grad) == 209810
    for k in ("bare", "win", "free", "standard"):
        alt = birth(k)
        for name, x in full.state_dict().items():
            if name == "edges" and k == "bare":
                assert alt.edges.count_nonzero() == 0 < int(x.count_nonzero())
            else:
                assert torch.equal(x, alt.state_dict()[name])


def test_spread_is_action_symmetric_and_padding_invariant():
    torch = pytest.importorskip("torch")
    from g75_policy import spread

    a = torch.tensor(
        [[2.0, -1.0, 0.5, -100.0], [2.0, 1.0, 0.5, 300.0]], requires_grad=True
    )
    m = torch.ones_like(a, dtype=torch.bool)
    m[:, -1] = False
    x = spread(a, m)
    assert torch.allclose(x, torch.tensor([2.25, 0.0]))
    assert torch.equal(x, spread(12.0 + a.flip(1), m.flip(1)))
    x.sum().backward()
    assert a.grad.tolist() == [[3, -3, 0, 0], [0, 0, 0, 0]]


def test_train_and_fork_terminal_target_only_changes_at_boundary():
    pytest.importorskip("torch")
    from g65_ppo import training_rows
    from joyrm.scratch27 import reward

    x = {"won": 1, "joy": 0.6, "cleared": 12, "acts": 3}
    episodes = [(x, [{"dtype": 10, "branches": [x, dict(x, won=0)]}])]
    for k, pre, target in [
        ("full", True, 0.3),
        ("full", False, 0.8),
        ("win", True, 1.0),
    ]:
        ((meta, rows),) = training_rows(episodes, k, pre)
        for r in (meta, rows[0]["branches"][0]):
            assert reward(r, "win" if k == "win" else "joint") == pytest.approx(target)
    assert x["won"] == 1


def test_selectivity_holds_skip_frequency_fixed_per_stratum():
    pytest.importorskip("torch")
    from g75_select import condition

    data = [((1, 4), 0.9, [1.0]), ((1, 4), 0.1, [-1.0]), ((2, 4), 0.7, [50.0])]
    d, y = condition(data)
    assert d == pytest.approx([0.4, -0.4, 0])
    assert y.ravel() == pytest.approx([0.4, 0.4, 0])
    assert np.allclose(condition([(key, 0.2, v) for key, _, v in data])[1], 0)
    with pytest.raises(ValueError):
        condition([((1, 4), 1.2, [1.0])])


def test_retest_excludes_screening_streams():
    v = np.zeros((2 + N, 3, len(FIELDS)))
    v[:2, 1, 1] = 0.9
    v[2:, [0, 2], 1] = 0.6
    r = compare([1, 0, 1], [1000, 0, 1001], v)
    assert r["group"] == "skip" and r["positive"] == 0
    assert r["fresh"][1] == pytest.approx(-0.6)
    assert np.array(r["payoff"])[:, 1] == pytest.approx([0.6, 0, 0.6])
    with pytest.raises(ValueError):
        compare([1, 0, 1], [1, 0, 1], v[:-1])
