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


def test_unit_rules_change_only_nonzero_effect_norms(monkeypatch):
    from v7_model import rule_unit

    _, item = example(monkeypatch)
    x = item[0]
    x[0, 304:336] = 0
    x[1, 304:336] *= 100
    y, *rest = rule_unit(item)
    torch.testing.assert_close(
        y[:, 304:336].norm(dim=-1), torch.tensor([0.0] + [1.0] * 7)
    )
    assert torch.equal(y[:, :304], x[:, :304])
    assert torch.equal(y[:, 336:], x[:, 336:])
    torch.testing.assert_close(rule_unit((y, *rest))[0], y)


def test_rollout_utility_and_average_are_separate():
    from v7_objective import rollout_targets

    row = {
        "fights": 1,
        "dead": 0.5,
        "chain": 0.75,
        "repeat": 0.5,
        "peak": 0.6,
        "pace": 0.4,
        "win": 1,
    }
    w, e, c, u = rollout_targets(row)
    assert (w, e, c) == pytest.approx((1, 0.775, 0.51))
    assert u == pytest.approx(0.16 + 0.84 * ((0.775 + 0.51) / 2) ** 3)
    assert rollout_targets(dict(row, win=0)) == (0, e, c, 0)
    assert rollout_targets(dict(row, repeat=0.25)) == (1, e, c, u)


def test_exact_weighted_loss_uses_all_ordered_pairs():
    import math

    from v7_objective import loss_terms, objective

    gain = torch.tensor([0.25, -0.25])
    pred = torch.zeros(2, 3)
    y = torch.tensor([[1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]])
    expected = {
        "forecasts": 0.5,
        "advantage": 0.25**2,
        "ranking": 0.5 * math.log1p(math.exp(-0.5)) / 4,
        "shrinkage": 0.08 * 0.25**2,
    }
    terms = loss_terms(pred, gain, y)
    assert {k: float(v) for k, v in terms.items()} == pytest.approx(expected)
    assert float(objective(pred, gain, y)) == pytest.approx(sum(expected.values()))


def test_reporting_tag_cannot_alter_training_return(monkeypatch):
    import metrics
    from v7_objective import targets

    def forbidden(*args, **kwargs):
        pytest.fail("Reporting code called from training")

    monkeypatch.setattr(metrics, "measure", forbidden)
    run = {"outcome": "won", "trace": [], "events": [], "fun": True}
    assert targets(run, 0) == targets(dict(run, fun=False), 0)


def test_unit_checkpoint_limits_changes_to_reward_menus():
    from v7_train import OUT, restore

    if not (OUT / "unit" / "policy.pt").exists():
        pytest.skip("requires local V7 unit control")
    a, b = restore("v7i"), restore("v7i-l2")
    assert not b.scale and b.unit_rules
    for name, p in a.named_parameters():
        if not name.startswith("planner."):
            torch.testing.assert_close(p, b.get_parameter(name), rtol=0, atol=0)
    item = (
        torch.randn(4, 656),
        torch.arange(4),
        torch.tensor([0, 0, 24, 27]),
        torch.tensor([2, 3]),
        torch.randn(2),
    )
    torch.testing.assert_close(a(item), b(item), rtol=0, atol=0)
