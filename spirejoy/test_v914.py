import pytest

torch = pytest.importorskip("torch")


def test_anchor_mask_and_slope():
    from v9_train import behavior_logits
    from v913_sampling import tail_logits

    b = {"suffix": True, "is_combat": False, "dtype": 10}
    rows = [b, dict(b, suffix=False), dict(b, is_combat=True), dict(b, dtype=2)]
    old = torch.tensor([[1.0, 0.0, -39.0, -torch.inf]] * 4, dtype=torch.double)
    z = old.clone().requires_grad_()
    current, reference, n = behavior_logits(rows, z, old, 4, tail=True, fixed_bias=True)
    assert n == 1
    torch.testing.assert_close(current, reference)
    torch.testing.assert_close(reference[:1], tail_logits(old[:1]))
    torch.testing.assert_close(current[1:], old[1:])
    p = reference.softmax(-1)
    assert torch.all(p[:, 3] == 0)
    g = torch.autograd.grad(current.log_softmax(-1)[:, 2].sum(), z)[0]
    expected = -p.clone()
    expected[:, 2] += 1
    expected[0] /= 4
    torch.testing.assert_close(g, expected)
    assert torch.isfinite(g).all()
    with pytest.raises(ValueError, match="tail"):
        behavior_logits(rows, z, old, 4, fixed_bias=True)


def test_new_policy_uses_old_exploration_bonus():
    from v9_train import behavior_logits

    rows = [{"suffix": True, "is_combat": False, "dtype": 10}]
    old = torch.tensor([[0.0, -40.0]])
    z = torch.tensor([[-2.0, -38.0]])
    new, ref, _ = behavior_logits(rows, z, old, 4, tail=True, fixed_bias=True)
    torch.testing.assert_close(new - ref, torch.tensor([[-0.5, 0.5]]))
    adaptive, old_ref, _ = behavior_logits(rows, z, old, 4, tail=True)
    torch.testing.assert_close(old_ref, ref)
    assert adaptive.softmax(-1)[0, 1] < new.softmax(-1)[0, 1]


def test_reject_other_controls():
    from v914_run import compare

    with pytest.raises(ValueError, match="exploration"):
        compare({"tail": True}, {"tail": True})
    with pytest.raises(ValueError, match="alpha"):
        compare(
            {"tail": True, "alpha": 0.8},
            {"tail": True, "fixed_bias": True, "alpha": 0.7},
        )
