from copy import deepcopy

import numpy as np
import pytest

from loom_cache import SHARDS, sample
from loom_data import paired_weights
from loom_reward import payout, recurrence, replay
from loom_trial import DEV
from prism_collect import TRAIN
from test_video_rules import event, fight, game, strike
from v9_collect import TEST


def second(uid=1, t=1):
    return [event(t, "draw", uid, "card", False), *strike(t, uid, 10, -1)[1:]]


def test_same_instance_earns_credit_only_after_real_redraw():
    first = strike(1, 1, 30)
    a = fight(*first, *second())
    assert recurrence(game(a)) == pytest.approx(0.5)
    assert recurrence({"won": False}) == 0
    for b in [
        second(2),
        second(t=2),
        second()[1:],
        [event(1, "enemy"), *second()],
        [event(1, "gen", 1, "card", "hand", False), *second()],
    ]:
        assert replay(fight(*first, *b)) == 0
    assert replay(fight(*first[:-1], event(1, "hit", 95, 10, 0, True), first[-1])) == 0
    with pytest.raises(ValueError):
        recurrence({"won": True, "bosses": {}})


def test_can_credit_real_draw_supplier_without_name_and_never_dry_cycles():
    def supply(recipient):
        return [
            event(1, "draw", 1, "supplier", False),
            event(1, "play", 1, "supplier", False, 0),
            event(1, "draw", recipient, "out", False),
            event(1, "finish", 1, "supplier"),
        ]

    first = supply(2) + strike(1, 2, 10)[1:]
    assert replay(fight(*first, *supply(3))) == 0
    assert replay(fight(*first, *supply(3), *strike(1, 3, 30)[1:])) == pytest.approx(
        0.75**0.5
    )
    both = fight(*first, *supply(2), *strike(1, 2, 30)[1:])
    assert replay(both) == pytest.approx(0.75**0.5)
    clone = deepcopy(both)
    for _, (*_, e) in clone["events"]:
        if e[0] in {"play", "draw", "finish"}:
            e[2] = "renamed"
    assert replay(clone) == replay(both)


def test_loom_terminal_only():
    assert payout(1, 1, 1) == 1
    assert payout(1, 0, 0) == 0.04
    assert payout(0, 0, 0) == 0
    assert payout(1, 0.6, 0.1) > payout(1, 0.6, 0) > payout(1, 0.5, 0)
    with pytest.raises(ValueError):
        payout(0, 0.2, 0)


def test_tie_and_reversal_abstain():
    x = np.array([[[1, 0.7], [0, 0], [1, 0.3]], [[1, 0.6], [1, 0.8], [1, 0.2]]])
    w = paired_weights(x)
    assert not w[0].any()
    assert w[1, 0, 2] == pytest.approx(0.4)
    assert np.count_nonzero(w) == 1
    np.testing.assert_allclose(w, paired_weights(x[::-1]))
    with pytest.raises(ValueError):
        paired_weights(x[:1])


def test_forced_decision_absent_from_ppo():
    assert not set(DEV) & (set(TRAIN) | set(TEST))
    assert [i for a, b in SHARDS for i in range(a, b)] == list(range(21))
    rows = [
        {"index": i, "dtype": 10, "n_classes": 4, "is_combat": False, "sample": True}
        for i in range(4)
    ]
    out = sample(rows, [{"start": 2, "end": 4, "heated": []}], 99, 0)
    assert list(out[0]) == [2, 3]
    rows[2]["sample"] = False
    with pytest.raises(ValueError):
        sample(rows, [{"start": 2, "end": 4, "heated": []}], 99, 0)


def test_query_selection_with_padding_preserves_values_and_gradients():
    torch = pytest.importorskip("torch")
    from loom_net import last
    from v8_model import N

    torch.manual_seed(18)
    b = N.Block(16, 4, 24)
    x = torch.randn(3, 12, 16)
    at = torch.tensor([[0, 1, 5], [0, 2, 3], [0, 2, 2]])
    keep = (torch.arange(12)[None, :] < torch.tensor([12, 7, 4])[:, None])[
        :, None, None, :
    ]
    ref = b(x, keep).gather(1, at[..., None].expand(-1, -1, 16))
    y = last(b, x, keep, at)
    torch.testing.assert_close(ref, y)
    for g, h in zip(
        torch.autograd.grad(ref.sum(), tuple(b.parameters())),
        torch.autograd.grad(y.sum(), tuple(b.parameters())),
        strict=True,
    ):
        torch.testing.assert_close(g, h)


def test_probe_requires_same_ordered_pair_across_fights():
    from loom_probe import trace

    def paid(source):
        return fight(
            event(1, "play", 1, source, False, 0),
            event(1, "draw", 2, "card", False),
            event(1, "finish", 1, source),
            *strike(1, 2, 6)[1:],
            *strike(1, 3, 4),
        )

    orphan = fight(*strike(1, 3, 4))
    a, b = paid("a"), paid("b")
    g = game(a)
    g["suffix"] = [orphan] * 3 + [b, b, a, a, a]
    assert trace(g) == ([("a", "card", False, True)], 0.6)
    g["suffix"][0] = a
    assert trace(g) == ([("a", "card", True, True)], 0.6)
    g["suffix"][-1] = g["bosses"]["2"] = b
    assert trace(g) == ([], 0.0)


def test_probe_never_sums_full_hit_for_each_ancestor():
    from loom_probe import trace

    seq = []
    for uid, source, next_name in ((1, "a", "b"), (2, "b", "card")):
        seq.extend(
            [
                event(1, "play", uid, source, False, 0),
                event(1, "draw", uid + 1, next_name, False),
                event(1, "finish", uid, source),
            ]
        )
    a = fight(*seq, *strike(1, 3, 10)[1:])
    g = game(a)
    g["suffix"] = [a] * 8
    pairs, share = trace(g)
    assert len(pairs) == 2 and share == 1


def test_full_cache_complement_disjoint():
    from loom_full import omitted

    rows = [
        {
            "index": j,
            "is_combat": j != 4,
            "sample": j != 0,
            "n_classes": 1 if j == 1 else 2,
        }
        for j in range(6)
    ]
    assert omitted(rows, 1, {3}).tolist() == [2, 5]
    with pytest.raises(ValueError):
        omitted(rows, 0, {3})
    with pytest.raises(ValueError):
        omitted(rows, 1, {4})


def test_independent_fork_votes():
    from loom_rank import votes

    sample = np.array([[[1.0, 0.6], [1.0, 0.1]], [[1.0, 0.4], [1.0, 0.3]]])
    c = votes(sample, {"parent": [0.4, 0.6], "rules": [0.55, 0.45]})
    assert c["win_pairs"] == 0 and c["rule_pairs"] == 1
    assert c["rule_right_rules"] == 1 and c["rule_right_parent"] == 0
    assert c["changed_rules"] == 1 and c["rule_selected_rules"] == 0.5


def test_persistent_generator_and_its_creation_are_not_two_independent_components():
    from loom_probe import trace

    b = fight(
        event(1, "play", 1, "generator", False, 0),
        event(1, "gen", 2, "created", "hand", True),
        event(1, "finish", 1, "generator"),
        event(1, "play", 2, "created", False, 0),
        event(1, "hit", 95, 10, 0, True),
        event(1, "finish", 2, "created"),
    )
    g = game(b)
    g["suffix"] = [b] * 8
    assert trace(g) == ([("generator", "created", True, True)], 1.0)
    assert trace(g, True) == ([], 0.0)
