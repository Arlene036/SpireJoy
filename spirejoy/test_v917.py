import math

import pytest


def test_initial_slope_and_offset_for_opposite_large_margins():
    torch = pytest.importorskip("torch")
    from v9_train import rank_penalty

    g = torch.tensor([-80.0, 0.0, 80.0], dtype=torch.double, requires_grad=True)
    r = g.detach().clone().requires_grad_()
    shifted = rank_penalty(g, r)
    torch.testing.assert_close(shifted, torch.full_like(g, math.log(2)))
    shifted.sum().backward()
    torch.testing.assert_close(g.grad, torch.full_like(g, -0.5))
    assert r.grad is None
    torch.testing.assert_close(rank_penalty(g), torch.nn.functional.softplus(-g))
    changed = rank_penalty(g + torch.tensor([-2.0, 0.0, 2.0]), r)
    assert changed[0] > changed[1] > changed[2]
    with pytest.raises(ValueError, match="reference"):
        rank_penalty(g, r[:1])
    with pytest.raises(ValueError, match="reference"):
        rank_penalty(g, r * torch.inf)


def test_relative_loss_preserves_raw_ranking_and_legal_masks(monkeypatch):
    torch = pytest.importorskip("torch")
    import numpy as np

    import v9_train

    model = torch.nn.Linear(1, 4, bias=False, dtype=torch.double)
    with torch.no_grad():
        model.weight[:, 0].copy_(torch.tensor([4.0, 1.0, -2.0, 0.0]))

    def forward(model, chunk, *args, **kwargs):
        scores = model(torch.ones((len(chunk), 1), dtype=torch.double)).masked_fill(
            torch.tensor([False, False, False, True]), -torch.inf
        )
        return scores, None, scores.detach()

    monkeypatch.setattr(v9_train, "checked_forward", forward)

    def pairs(grid, alpha):
        return [(0, 1), (2, 1)]

    menus = [(role, {"n_tok": 5}, np.ones((4, 3, 2))) for role in v9_train.ROLES]

    def loss(relative):
        return v9_train.ranking(
            model,
            menus,
            0.8,
            select_pairs=pairs,
            relative_rank=relative,
            fix_spread=True,
        )

    _, a = loss(False)
    grad, b = loss(True)
    assert b["loss"] == pytest.approx(math.log(2))
    assert a["correct_before"] == b["correct_before"] == 2
    assert a["pairs"] == b["pairs"] == 4
    assert b["loss"] < a["loss"]
    assert torch.isfinite(grad["weight"]).all() and grad["weight"][3].item() == 0
    with pytest.raises(ValueError, match="matched spread"):
        v9_train.ranking(model, menus, 0.8, relative_rank=True)


def test_relative_ranking_rejects_other_trials():
    pytest.importorskip("torch")
    from v98_run import train
    from v917_run import compare

    base = {"fixed_bias": True, "tail": True, "fix_spread": True}
    for change in (
        {},
        {"relative_rank": True, "build_block_lr_multiplier": 4.0},
        {"relative_rank": True, "reward_spread": True},
    ):
        with pytest.raises(ValueError, match="relative"):
            compare(base, dict(base, **change))
    with pytest.raises(ValueError, match="relative"):
        train(relative_rank=True, build_block_scale=4.0)
