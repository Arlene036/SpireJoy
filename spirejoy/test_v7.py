"""Invariants for simulation-only fork updates and a shared, symmetric readout."""

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")


def example(monkeypatch):
    import v2_net
    from v7_model import Policy

    torch.set_num_threads(1)
    torch.manual_seed(105)
    monkeypatch.setattr(v2_net, "entities", lambda: torch.zeros(1, 1, 345))
    m = Policy().eval()
    x = (
        torch.randn(8, 656),
        torch.arange(8),
        torch.tensor([0, 0, 0, 0, 17, 17, 17, 18]),
        torch.arange(4, 8),
        torch.tensor([0.7, -2.0, 3.0, 0.4]),
    )
    with torch.no_grad():
        m.policy.weight.normal_(0, 0.06)
        m.planner.gain.weight.normal_(0, 0.1)
    return m, x


def test_candidate_permutation_and_prior(monkeypatch):
    m, x = example(monkeypatch)
    a = m.parts(x)
    b = m.parts((*x[:-1], torch.full_like(x[-1], float("nan"))))
    for u, v in zip(a, b, strict=True):
        torch.testing.assert_close(u, v)
    torch.testing.assert_close(a[6].sum(), torch.tensor(0.0), atol=1e-6, rtol=1e-5)
    m.scale.fill_(0.2)
    y = m.parts(x)
    assert y[3].abs().max() <= 0.2
    torch.testing.assert_close(y[0], a[0] + y[3])
    order = torch.tensor([3, 0, 2, 1])
    z = m.parts((*x[:3], x[3][order], x[-1][order]))
    for i in (0, 2, 3, 4, 5, 6, 7):
        torch.testing.assert_close(z[i], y[i][order])


def test_only_planner_changes_and_equal_outcome_has_no_rank_signal(monkeypatch):
    from v7_train import objective

    m, x = example(monkeypatch)
    _, _, _, _, _, _, g, p = m.parts(x)
    loss = objective(p, g, torch.rand(4, 4))
    loss.backward()
    assert all(
        (v.grad is not None) == k.startswith("planner.")
        for k, v in m.named_parameters()
    )
    g = torch.zeros(4, requires_grad=True)
    objective(p.detach(), g, torch.ones(4, 4)).backward()
    torch.testing.assert_close(g.grad, torch.zeros_like(g))


def test_arms_ignore_prefix_and_terminal_deck():
    from v7_train import targets

    d = {"trace": [None], "events": [None], "deck": list(range(25)), "outcome": "won"}
    assert targets(d, 1) == targets(dict(d, deck=[]), 1) == (1, 0.0, 0.0, 0.16)
    assert targets(dict(d, outcome="lost"), 1)[-1] == 0


def test_split_independent_of_card_identity_and_guard():
    from v4_data import FORK, TEST, TRAIN
    from v4_train import guard
    from v7_data import STARTS, eligible

    assert not set(STARTS) & set(TEST + TRAIN + FORK)
    assert len(set(STARTS)) == 96
    menu = {"type": 10, "kinds": [18, 17, 17], "floor": 20}
    assert eligible(menu, 20) and not eligible(menu, 21)
    for f in (
        "runs/v7/history.json",
        "runs/v7/paired/a",
        "runs/v7/blind-key.json",
        "runs/v5/community.json",
        Path.home() / "Downloads" / "spirejoy-ratings.json",
    ):
        with pytest.raises(PermissionError):
            guard("open", (f,))


def test_verified_checkpoint_if_available():
    from v7_train import OUT, independent, restore

    if not (OUT / "policy.pt").exists():
        pytest.skip("requires local V7 training")
    frozen = independent()
    joint = restore()
    other = restore("v7i")
    for key, p in frozen.named_parameters():
        torch.testing.assert_close(p, joint.get_parameter(key), rtol=0, atol=0)
    for key, p in joint.named_parameters():
        torch.testing.assert_close(p, other.get_parameter(key), rtol=0, atol=0)
    assert not other.scale and joint.scale > 0


def test_shared_rule_rescaling_is_monotone_and_preserves_other_fields(monkeypatch):
    from v7_model import rule_rescale

    _, item = example(monkeypatch)
    x = item[0]
    x[:, 304:336] = 0
    x[:, 304] = torch.arange(8)
    x[:, 305] = -torch.arange(8)
    y = rule_rescale(item, torch.tensor(1.0))[0]
    norms = y[:, 304:336].norm(dim=-1)
    assert torch.all(norms[1:] > norms[:-1])
    assert norms[0] == 0 and norms[-1] < x[-1, 304:336].norm()
    assert torch.equal(y[:, 304], -y[:, 305])
    assert torch.equal(x[:, :304], y[:, :304]) and torch.equal(x[:, 336:], y[:, 336:])
