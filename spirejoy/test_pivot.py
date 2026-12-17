import pytest

from pivot_extend import plan
from pivot_trial import validate_split


def test_coverage_uses_anonymous_counts_and_one_prefix_per_seed():
    validate_split()
    old = {(1, 1, 1, 5): {"a", "b"}, (2, 4, 2, 16): {"c"}}
    candidates = {
        **old,
        (2, 1, 1, 2): {"a", "b"},
        (2, 2, 1, 3): {"c", "d"},
        (3, 2, 1, 11): {"d", "e", "f"},
        (3, 1, 1, 4): {"a", "d"},
        (4, 2, 1, 4): set(),
    }
    chosen, stats = plan(old, candidates, 2)
    assert chosen == {2: 2, 3: 1}
    assert stats["before"] == [2, 0, 0, 0, 0]
    assert stats["after"] == [4, 2, 0, 0, 0]

    def remap(d):
        return {k: {100 - ord(c) for c in v} for k, v in reversed(d.items())}

    assert plan(remap(old), remap(candidates), 2) == (chosen, stats)
    with pytest.raises(ValueError):
        plan(old, candidates, 3)


def test_scale_projection_removes_global_temperature_but_preserves_order():
    torch = pytest.importorskip("torch")
    from pivot_fit import norm, project

    z = torch.tensor(
        [[2.0, 4.0, 1.0], [0.0, 2.0, -torch.inf], [-1.0, 0.0, 5.0]], requires_grad=True
    )
    mask = z.isfinite()
    target = norm(z.detach()[1:], mask[1:])
    raw = z * 4 + torch.tensor([[3.0], [7.0], [-4.0]])
    y, g = project(raw, mask, 1, target)
    assert g.item() == pytest.approx(0.25)
    assert torch.allclose(y.softmax(1), z.softmax(1))
    assert y.argmax(1).equal(z.argmax(1))
    y[0, 2].backward()
    assert z.grad.isfinite().all() and z.grad[1:].abs().sum() > 0
    with pytest.raises(ValueError):
        norm(torch.ones_like(z), mask)
    with pytest.raises(ValueError):
        project(raw.masked_fill(~mask, 0), mask, 1, target)
    with pytest.raises(ValueError):
        norm(z, torch.zeros_like(mask))


def test_fixed_rank_export_roundtrip_and_guard_zero_gradient_on_padding():
    torch = pytest.importorskip("torch")
    from pivot_fit import SCALE, TV, learn, norm

    torch.manual_seed(412)
    nn = torch.nn
    head = nn.Module()
    head.opt = nn.Linear(6, 6)
    head.state = nn.Linear(6, 6)
    head.out = nn.Linear(6, 1)
    x = torch.randn(8, 4, 6)
    s = torch.randn(8, 1, 6)
    mask = torch.arange(4) < torch.tensor([3, 4, 3, 2, 3, 2, 2, 4])[:, None]

    def forward():
        y = head.out(nn.functional.silu(head.opt(x) + head.state(s))).squeeze(-1)
        return y.masked_fill(~mask, -torch.inf)

    z0 = forward().detach()
    stats = learn(forward, head, z0, mask, 2, [(0, 0, 1, 0.5), (1, 2, 1, 0.5)])
    assert stats["selected"]["tv"] <= TV
    assert stats["selected"]["loss"] < stats["initial"]["loss"]
    assert stats["rms_ratio"] == pytest.approx(1, abs=1e-5)
    assert forward().isfinite().equal(mask)
    assert torch.allclose(norm(forward()[2:], mask[2:]), SCALE * norm(z0[2:], mask[2:]))
    assert not any("parametrizations" in k for k in head.state_dict())


def test_pace_uses_effective_packets_and_turns_not_animations():
    from pivot_pace import shapes

    def boss(*xs):
        return {
            "events": list(
                enumerate((t, 0, 0, ("hit", 0, n, 0, marked)) for t, n, marked in xs)
            )
        }

    assert shapes(boss((1, 60, True), (3, 40, True))) == {"early"}
    assert shapes(boss((1, 40, True), (3, 60, True))) == {"late"}
    assert shapes(boss((3, 60, False), (1, 40, True))) == set()
    packets = [(1, 10, True)] * 3 + [(3, 10, True)] * 3 + [(4, 40, True)]
    assert shapes(boss(*packets)) == {"sustained"}
    assert shapes(boss((1, 30, True), *packets[3:])) == set()
    assert shapes(
        {
            "events": [
                (0, (1, 0, 0, ("hit", 0, 10, -70, True))),
                (1, (3, 0, 0, ("hit", 0, 12, 0, True))),
            ]
        }
    ) == {"late"}


def test_fixed_global_rms_can_still_hide_flattening_on_typical_menus():
    from duet_margin import compression

    base = [[0, 2]] * 20
    out = [[0, 0]] * 19 + [[0, 2 * (20**0.5)]]
    profile = compression(base, out, detail=True)
    assert profile["rms_ratio"] == pytest.approx(1)
    assert profile["spread_after"]["median_range"] == 0
    assert profile["spread_after"]["largest_5pct_share"] == pytest.approx(1)


def test_opening_fit_distinguishes_all_losses_and_tied_winners():
    from pivot_transfer import summary

    d = summary([0, 0], [1, 2], [2, 0])
    assert d["changed"] == 1 and not d["best_after"] and not d["pairs"]
    d = summary([1, 0.25, 1, 0], [1, 2, 1, 0], [3, 1, 2, 0])
    assert d["multiple"] == 1 and not d["all_win"]
    assert d["pairs"] == d["after"] == 2 and d["before"] == 0 and d["best_after"]
    with pytest.raises(ValueError):
        summary([1, 0.2], [1], [1])


def test_reversal_requires_joint_success_on_more_than_one_stream():
    import numpy as np

    from pivot_repeat import repeats

    y = np.zeros((4, 2, 4))
    y[:3, :, 0] = 1
    y[:3, :, 2] = [[0.2, 0.5], [0.5, 0.3], [0.8, 0.5]]
    y[3, 0, :3] = [1, 0, 0.6]
    d = repeats(y)
    assert d["joint_pairs"] == d["joint_reversed"] == 1
    assert d["joint_agree"] == 1 and d["joint_comparisons"] == 3
    assert d["win_signals"] == 1 and d["win_pairs"] == 0
    y[3, 1, 2] = 0.6
    with pytest.raises(ValueError):
        repeats(y)


def test_four_stream_prediction_leaves_target_out():
    import numpy as np

    from pivot_repeat import cross_check

    x = cross_check(np.array([0.3, 0.1, 0.1, -0.6]))
    assert x["four"] == 1 and x["majority"] == 3 and x["average"] == 0
    assert x["unanimous"] == 1 and x["confirmed"] == 0 and x["one_of_three"] == 6
    assert not cross_check(np.array([0.2, 0.2, 0.2]))
