import pytest

torch = pytest.importorskip("torch")


def test_spread_derivative_and_legal_mask():
    from v9_train import behavior_logits
    from v915_spread import local_slope

    reward = {"suffix": True, "dtype": 10, "is_combat": False}
    batch = [reward] * 4
    old = torch.tensor(
        [
            [2.0, -9.0, -21.0],
            [0.0, -40.0, -torch.inf],
            [4.0, 4.0, 4.0],
            [2.0, -torch.inf, -torch.inf],
        ],
        dtype=torch.double,
    )
    live = old.clone().requires_grad_()
    current, ref, count = behavior_logits(
        batch, live, old, 4, tail=True, fixed_bias=True, reward_spread=True
    )
    assert count == 4
    torch.testing.assert_close(current, ref)
    local = local_slope(old, ref.softmax(-1))
    for i, j in torch.isfinite(old).nonzero().tolist():
        g = torch.autograd.grad(current.log_softmax(-1)[i, j], live, retain_graph=True)[
            0
        ]
        torch.testing.assert_close(g[i, j], local[i, j])
        assert torch.isfinite(g).all() and not g[~torch.isfinite(old)].any()


def test_spread_only_applies_to_autonomous_suffix_rewards():
    from v9_train import behavior_logits
    from v915_spread import reward_shift

    r = {"suffix": True, "dtype": 10, "is_combat": False}
    batch = [r, dict(r, suffix=False), dict(r, is_combat=True), dict(r, dtype=1)]
    old = torch.tensor([[5.0, -15.0, 1.0, -torch.inf]] * 4, dtype=torch.double)
    live = old * 2 + 3
    a, b, n = behavior_logits(
        batch, live, old, 4, tail=True, fixed_bias=True, reward_spread=True
    )
    assert n == 1
    torch.testing.assert_close(a[1:], live[1:])
    torch.testing.assert_close(b[1:], old[1:])
    assert (a[0, :3] - b[0, :3]).abs().max() < 0.03
    torch.testing.assert_close(reward_shift(live, old), reward_shift(live - 30, old))
    with pytest.raises(ValueError, match="fixed"):
        behavior_logits(batch, live, old, 4, tail=True, reward_spread=True)
    with pytest.raises(ValueError, match="legal"):
        reward_shift(torch.zeros_like(old), old)


def test_invalid_spread_control():
    from v915_run import compare

    c = {"fixed_bias": True, "tail": True}
    with pytest.raises(ValueError, match="scale"):
        compare(c, c)
    with pytest.raises(ValueError, match="scale"):
        compare(c, dict(c, reward_spread=True, fixed_bias=False))


def test_slope_audit_excludes_singletons_and_retains_ties():
    from v915_sensitivity import slopes, summarize

    x = torch.tensor([[1.0, -torch.inf], [2.0, 2.0], [10.0, -10.0]], dtype=torch.double)
    rows = slopes(x, torch.tensor([0, 0, 1]))
    assert rows[0] == (False, 1.0, 1.0)
    assert rows[1][0] and rows[1][1:] == pytest.approx([1 / 101, 1 / 101])
    assert summarize(rows)["menus"] == 2


def test_layer_contributions_split_interactions_and_ignore_offsets():
    import numpy as np

    from v915_layers import decompose, group

    z = np.array(
        [[1 + (i & 1) + 2 * bool(i & 2) + 6 * ((i & 3) == 3), 0] for i in range(8)]
    )
    result = decompose([z + np.arange(8)[:, None]])
    assert result["shared"]["projection"] == pytest.approx(4 / 9)
    assert result["build_block"]["projection"] == pytest.approx(5 / 9)
    assert result["policy_head"]["rms"] == 0
    assert group("head_ooc.w") == 2
    assert group("blocks.3.a") == group("norm.weight") == 1
    assert group("blocks.0.a") == 0
    with pytest.raises(ValueError, match="eight"):
        decompose([z[:7]])
