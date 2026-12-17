from copy import deepcopy

import pytest


def test_private_block_keeps_moments_and_other_parameters(monkeypatch):
    torch = pytest.importorskip("torch")
    from v9_train import optimizer_step

    net = torch.nn.Module()
    net.base = torch.nn.Module()
    net.base.head_ooc = torch.nn.Linear(3, 1)
    net.build_last = torch.nn.Linear(3, 3)
    net.build_norm = torch.nn.LayerNorm(3)
    net.shared = torch.nn.Linear(3, 3)
    net.value = torch.nn.Linear(3, 2)
    net.double()

    def adam(net):
        return torch.optim.Adam(
            [
                {
                    "params": [
                        p
                        for k, p in net.named_parameters()
                        if not k.startswith("value.")
                    ]
                },
                {"params": net.value.parameters()},
            ],
            lr=3e-5,
        )

    old = adam(net)
    for p in net.parameters():
        p.grad = torch.ones_like(p)
    old.step()
    trial = deepcopy(net)
    scaled = adam(trial)
    scaled.load_state_dict(deepcopy(old.state_dict()))
    for i in (2.0, -3.0, 1.0):
        initial = [deepcopy(n.state_dict()) for n in (net, trial)]
        for n, opt, scale in ((net, old, 1.0), (trial, scaled, 4.0)):
            for p in n.parameters():
                p.grad = torch.full_like(p, i)
            optimizer_step(n, opt, 32.0, block_scale=scale)
        for name, val in trial.state_dict().items():
            if name.startswith(("build_last.", "build_norm.")):
                torch.testing.assert_close(
                    val - initial[1][name],
                    4 * (net.state_dict()[name] - initial[0][name]),
                    rtol=0,
                    atol=1e-14,
                )
            else:
                assert torch.equal(val, net.state_dict()[name])
        torch.testing.assert_close(
            old.state_dict(), scaled.state_dict(), rtol=0, atol=0
        )
    saved = deepcopy(scaled.state_dict())
    for invalid in (0, -1, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="block"):
            optimizer_step(trial, scaled, 32.0, block_scale=invalid)

    def fail():
        raise RuntimeError("interrupted")

    monkeypatch.setattr(scaled, "step", fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        optimizer_step(trial, scaled, 32.0, block_scale=4.0)
    torch.testing.assert_close(saved, scaled.state_dict(), rtol=0, atol=0)


def test_block_trial_rejects_mixed_treatments():
    pytest.importorskip("torch")
    from v98_run import train
    from v916_run import compare

    base = {"tail": True, "fixed_bias": True}
    for cfg in ({}, {"build_block_lr_multiplier": 4.0, "reward_spread": True}):
        with pytest.raises(ValueError, match="block"):
            compare(base, dict(base, **cfg))
    with pytest.raises(ValueError, match="fixed-bias"):
        train(fixed_bias=True, build_block_scale=4.0, reward_spread=True)


def test_rank_saturation_audit_handles_extremes():
    pytest.importorskip("torch")
    from v916_gaps import gap_stats

    data = gap_stats([[1000, 2000, 3000], [-1000, -10, 10], [0, 0, -10]])
    assert data["slope_below_one_percent"] == 1
    assert data["slope_above_99_percent"] == 1
    assert data["control_correct"] == 1 and data["trial_correct"] == 2
    assert data["trial_positive_shift"] == 2
    with pytest.raises(ValueError, match="finite"):
        gap_stats([[0, 1, float("nan")]])
