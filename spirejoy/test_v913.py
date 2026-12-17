from copy import deepcopy

import pytest

torch = pytest.importorskip("torch")


def test_sampling_keeps_near_odds_and_matches_replay():
    from v913_collect import sampled
    from v913_sampling import tail_logits

    z = torch.tensor([[40.0, 36.0, 32.0, 0.0, -torch.inf]])
    y = tail_logits(z)
    torch.testing.assert_close(y[0, :3], torch.tensor([0.0, -1.0, -2.0]))
    torch.testing.assert_close(y[0, 3], -2 - torch.tensor(9.0).log())
    assert y[0, 4] == -torch.inf
    p = y[0].softmax(-1)
    assert p[3] > 0.005 and p[4] == 0
    assert sampled(z[0, :4].numpy(), 0.999, tail=True) == 3
    assert sampled(z[0, :4].numpy(), 0.999, tail=False) == 2


def test_tail_both_ppo_sides_and_gradient():
    from v9_train import behavior_logits
    from v913_sampling import local_derivative, tail_logits

    reward = {"suffix": True, "dtype": 10, "is_combat": False}
    batch = [
        reward,
        dict(reward, suffix=False),
        dict(reward, dtype=5),
        dict(reward, is_combat=True),
    ]
    z = torch.tensor(
        [[16.0, 10.0, -17.0, -torch.inf]] * 4, dtype=torch.double, requires_grad=True
    )
    old = z.detach().clone()
    old[0, 2] -= 4
    new, ref, n = behavior_logits(batch, z, old, 4, tail=True)
    assert n == 1
    torch.testing.assert_close(new[1:], z[1:])
    torch.testing.assert_close(ref[1:], old[1:])
    torch.testing.assert_close(new[:1], tail_logits(z[:1]))
    torch.testing.assert_close(ref[:1], tail_logits(old[:1]))
    derivatives = local_derivative(z.detach())
    for a in range(3):
        g = torch.autograd.grad(new.log_softmax(-1)[0, a], z, retain_graph=True)[0]
        assert torch.isfinite(g).all()
        torch.testing.assert_close(g[0, a], derivatives[0, a])
        assert g[0, 3] == 0
    with pytest.raises(ValueError):
        behavior_logits(batch, z, old, 1.0, tail=True)


def test_tail_comparison_requires_same_natural_paths():
    from v913_run import compare

    a = dict.fromkeys(
        (
            "alpha",
            "rank_alpha",
            "source",
            "calibration",
            "build_lam",
            "fix_spread",
            "epoch",
            "batch",
            "pair_selector",
            "suffix_temperature",
            "all_suffix_rewards",
            "build_head_lr_multiplier",
            "boss_pool",
        ),
        1,
    )
    a["ppo"] = {"weight": 4096}
    a["training"] = dict.fromkeys(
        (
            "menus",
            "options",
            "suffixes",
            "Silent_starts",
            "Silent_natural_wins",
            "Silent_J",
            "Ironclad_starts",
            "Ironclad_natural_wins",
            "Ironclad_J",
        ),
        1,
    )
    b = deepcopy(a)
    b["tail"] = True
    b["training"]["available"] = 2000
    compare(a, b)
    b["training"]["menus"] += 1
    with pytest.raises(ValueError, match="budget"):
        compare(a, b)
    with pytest.raises(ValueError, match="optimizer"):
        compare(a, dict(b, reset_build_momentum=True))


def test_low_probability_sensitivity_with_equal_legal_odds():
    from v913_sensitivity import slope_ratios

    z = torch.tensor(
        [[0.0, -40.0, -torch.inf], [0.0, -8.0, -9.0], [0.0, -7.0, -torch.inf]],
        dtype=torch.double,
    )
    ratios = slope_ratios(z, torch.tensor([1, 1, 0]))
    assert ratios == pytest.approx([1 / 9, 1.0])
