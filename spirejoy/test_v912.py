from copy import deepcopy

import pytest


def test_clear_only_first_moment_in_one_head():
    torch = pytest.importorskip("torch")
    from v912_momentum import clear_first_moment

    net = torch.nn.ModuleList([torch.nn.Linear(3, 2), torch.nn.Linear(3, 2)])
    opt = torch.optim.Adam(net.parameters())
    with pytest.raises(ValueError):
        clear_first_moment(net[0], opt)
    sum(p.sum() for p in net.parameters()).backward()
    opt.step()
    before = deepcopy(opt.state_dict())
    weights = deepcopy(net.state_dict())
    assert clear_first_moment(net[0], opt)["head_tensors"] == 2
    for k, p in net.state_dict().items():
        assert torch.equal(weights[k], p)
    for i, slot in opt.state_dict()["state"].items():
        for key, value in slot.items():
            if key == "exp_avg" and i < 2:
                assert not value.count_nonzero()
            else:
                assert torch.equal(value, before["state"][i][key])
    with pytest.raises(ValueError, match="no inherited"):
        clear_first_moment(net[0], opt)


def test_optimizer_comparison_disallows_other_changes():
    pytest.importorskip("torch")
    from v912_run import compare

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
            "training",
            "training_A",
            "pairs_A",
            "pair_selector",
            "suffix_temperature",
            "all_suffix_rewards",
            "build_head_lr_multiplier",
        ),
        1,
    )
    a.update(
        boss_pool="mean",
        ppo={"draws": 3, "weight": 1, "heated_draws": 2},
        ranking={"ranked": 1, "pairs": 2, "menus": 3, "double_win_4x": 0},
        gradient={"coef": 0.02},
    )
    b = dict(
        deepcopy(a),
        reset_build_momentum=True,
        removed={"norm_before": 0.3, "head_tensors": 6},
    )
    compare(a, b)
    b["gradient"]["coef"] = 0.1
    with pytest.raises(ValueError, match="gradients"):
        compare(a, b)
    a["epoch"] = b["epoch"] = 2
    with pytest.raises(ValueError, match="additional"):
        compare(a, b)
    del b["removed"]
    compare(a, b)
    b["batch"] = 2
    with pytest.raises(ValueError, match="batch"):
        compare(a, b)
