import pytest


def test_matched_scale_keeps_initial_margins_and_ignores_padding():
    torch = pytest.importorskip("torch")
    from v9_train import matched_scale

    z = torch.tensor([3.0, -5.0, 2.0, -torch.inf], requires_grad=True)
    ref = z.detach().clone().requires_grad_(True)
    transformed = matched_scale(z, ref)
    torch.testing.assert_close(transformed[0] - transformed[1], z[0] - z[1])
    torch.testing.assert_close(transformed, matched_scale(z + 15, ref))
    (transformed[0] - transformed[1]).backward()
    assert torch.isfinite(z.grad).all() and z.grad[3] == 0
    assert ref.grad is None
    with pytest.raises(ValueError, match="support"):
        matched_scale(z, torch.zeros(4))


def test_matched_scale_limits_uniform_shrinkage_but_allows_ties_to_break():
    torch = pytest.importorskip("torch")
    from v9_train import matched_scale

    z = torch.tensor([20.0, -20.0], requires_grad=True)
    out = matched_scale(z, z)
    (out[0] - out[1]).backward()
    assert 0 < z.grad[0] < 0.01
    tied = torch.zeros(2, requires_grad=True)
    out = matched_scale(tied, tied)
    (out[0] - out[1]).backward()
    torch.testing.assert_close(tied.grad, torch.tensor([1.0, -1.0]))


def test_action_kinds_follow_outcome_order_including_skip():
    pytest.importorskip("torch")
    from collections import Counter, defaultdict

    import numpy as np

    from v99_draft import breakdown

    counts = defaultdict(Counter)
    grid = np.ones((4, 3, 2))
    grid[0, 1, 0] = 0
    breakdown(
        counts,
        [17, 18, 17],
        [(1, 0), (2, 1), (2, 0)],
        np.array([[1.0, 0.0, 2.0], [0.0, 2.0, 1.0]]),
        grid,
    )
    assert counts["skip_over_card"]["correct_after"] == 1
    assert counts["card_over_skip"]["correct_after"] == 0
    assert counts["card_over_card"]["all_win"] == 1
    assert counts["skip_over_card"]["all_win"] == 0
