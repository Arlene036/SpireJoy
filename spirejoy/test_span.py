from collections import Counter

import numpy as np
import pytest

from span_data import Stream, center, compare, partition, unpack
from span_latency import aggregate, gaps


def row(i, **other):
    return {
        "index": i,
        "sample": True,
        "is_combat": True,
        "n_classes": 2,
        "a": 1,
        "cls_kind": [1, 2],
        "logits": [0.25, 0.5],
        **other,
    }


def test_exact_partition():
    rows = [
        row(0),
        row(1, is_combat=False),
        row(2),
        row(3, n_classes=1),
        row(4),
        row(5),
    ]
    partition(rows, 2, np.array([2]), np.array([4, 5]))
    for left, right in [
        ([2, 2], [4, 5]),
        ([2], [2, 4, 5]),
        ([2], [5]),
        ([0, 2], [4, 5]),
        ([2], [4, 4, 5]),
        ([1], [2, 4, 5]),
        ([2], [5, 4]),
    ]:
        with pytest.raises(ValueError):
            partition(rows, 2, np.array(left), np.array(right))
    rows[5]["sample"] = False
    with pytest.raises(ValueError):
        partition(rows, 2, np.array([2]), np.array([4, 5]))


def sample():
    return {
        k: np.array(v)
        for k, v in {
            "route": [2, 2],
            "idx": [1, 2],
            "game": [0, 1],
            "action": [1, 1],
            "n": [2, 2],
            "kind": [1, 2, 1, 2],
            "logit": [0.25, 0.5, 0.25, 0.5],
            "temp": [1.0, 5.0],
        }.items()
    }


def test_row_alignment():
    rows = [row(i) for i in range(3)]
    games = [
        {"start": 1, "end": 2, "heated": []},
        {"start": 2, "end": 3, "heated": [2]},
    ]
    compare(sample(), rows, games)
    for k in ("game", "action", "logit", "temp", "kind", "n"):
        d = sample()
        d[k][-1] = 0
        with pytest.raises(ValueError):
            compare(d, rows, games)


def test_invariant_role_and_source_weight():
    x = np.array(
        [
            (h, c, s)
            for h in (0, 1)
            for c in (0, 1)
            for s in range(4)
            for _ in range(1 + h + c)
        ]
    )
    d = {
        "child": x[:, 1].astype(bool),
        "hero": x[:, 0],
        "fold": x[:, 2],
        "state": x.astype(float),
        "target": x[:, :2].astype(float),
    }
    adv, weights = center(d)
    assert adv.shape == (len(x), 2)
    for h in (0, 1):
        for c in (0, 1):
            mask = (d["hero"] == h) & (d["child"] == c)
            assert weights[mask].sum() == pytest.approx((0.35, 0.15)[c])
            assert np.ptp(weights[mask]) == 0
    d["child"][:] = True
    with pytest.raises(ValueError):
        center(d)


def test_pack_twice_without_reshuffling(tmp_path):
    torch = pytest.importorskip("torch")
    from loom_batches import collate

    p = tmp_path / "extra.npz"
    np.savez(
        p,
        **sample(),
        tokens=[3, 2],
        pos=[1, 2, 0, 1],
        x=np.arange(15).reshape(5, 3),
        state=np.eye(2, 3),
    )
    adv = np.arange(4).reshape(2, 2)
    rows = list(unpack(p, adv, [0.4, 0.6]))
    expected = collate(rows[::-1], None)
    stream = Stream([])
    stream.write(tmp_path, rows)
    assert not rows
    for _ in range(2):
        (b,) = stream
        for k, t in expected.items():
            if torch.is_tensor(t):
                torch.testing.assert_close(t, b[k])
            else:
                assert t == b[k]
    with pytest.raises(ValueError):
        list(unpack(p, adv[:1], [0.4, 0.6]))


def test_tail_excludes_nested_and_later_actions():
    def packet(t, kind, loss=0):
        return [t, 0, 0, [kind, 3, loss, 0, True]]

    events = list(
        enumerate(
            [
                packet(0, "hit", 10),
                packet(1, "play"),
                packet(1, "finish"),
                packet(1, "hit", 2),
                packet(1, "play"),
                packet(1, "play"),
                packet(1, "finish"),
                packet(1, "hit", 4),
                packet(1, "finish"),
                packet(1, "enemy"),
                packet(1, "hit", 12),
                packet(1, "hit", 3),
                packet(2, "hit", 9),
            ]
        )
    )
    x = gaps(events, {7}, Counter({1: 1, 4: 1}))
    assert x == {"loss": 40, "outside": 36, "tail": 15, "windows": [[1, 15, 2]]}
    y = {"loss": 100, "outside": 1, "tail": 1, "windows": [[5, 1, 2]]}
    assert aggregate([x, y])["refill_tail"] == 1
    assert aggregate([y, y])["large_tail"] == 0
    assert not any(aggregate([]).values())
    with pytest.raises(ValueError):
        aggregate([x])


def test_repeated_links_need_multiple_distinct_observations():
    from span_trace import recurrent

    def packet(t, n, uid=4, added=True, ambiguous=False, target=51):
        choices = [(target, "kind", uid, n, added)]
        if ambiguous:
            choices.append((target, "other", 3, n, True))
        return t, n - 1, n, choices

    x = packet(1, 8)
    for y in (
        packet(2, 8),
        packet(1, 7),
        packet(2, 7, 6),
        packet(2, 7, added=False),
        packet(2, 7, ambiguous=True),
        packet(2, 7, target=11),
    ):
        assert recurrent([x, y]) == 0
    y = packet(2, 7)
    assert recurrent([x, y]) == 13
    assert recurrent([x, y], 1) == 0


def test_delayed_unknown_applier_is_not_proven():
    from span_trace import count

    def events(t, n, who):
        return [
            [t, 0, 0, ["play", 29]],
            [t, 0, 0, ["power", "kind", 4, False, [51, who]]],
            [t, 0, 0, ["finish", 29]],
            [t, 0, 0, ["hit", 51, 99, 99 - n, False, [None, n, [["kind", 4, n]]]]],
        ]

    for a in ("self", None):
        x = count({"events": list(enumerate(events(1, 6, a) + events(2, 4, a)))})
        assert x["eligible"] == x["recurrent"] == 10
        assert x["explicit"] == (10 if a else 0)
        assert x["rotated"] == 0


def test_review_renders_new_filter(monkeypatch):
    import horizon_review
    import span_views

    saved = {}
    monkeypatch.setattr(horizon_review, "generate", lambda **kw: saved.update(kw))
    span_views.review()
    assert saved["template"].count('value="gaps"') == 1
    assert "gaps:a.gaps.length>0" in saved["template"]
    assert "a.deckKey===b.deckKey&&a.high!==b.high" in saved["template"]
    assert "g.battles[j][0]" in saved["template"]


def test_continuation_audit_is_disjoint():
    from span_audit import remaining

    assert remaining()[0][0] == 21
    assert remaining()[-1][1] == 96


def test_cross_stream_direction_and_replication():
    from span_switch import compare as switch

    x = switch([[[1, 0.4, 0], [1, 0.9, 1]], [[1, 0.5, 1], [0, 0, 0]]], [0, -9])
    assert x["switched"] == x["held_worse"] == 1
    assert x["held_win"] == -0.5
    assert x["selected_rule"] == 0.25 and x["held_rule"] == -0.25
    assert x["two_winners"] == x["consistent"] == 0
    y = switch([[[1, 0.4, 0], [1, 0.9, 1]], [[1, 0.5, 1], [1, 0.9, 1]]], [0, -9])
    assert y["switched"] == y["held_better"] == 2
    assert y["sparse_same_wins"] == y["all_winners"] == 1
    assert y["held_rule"] == pytest.approx(0.45)
    z = switch(np.zeros((2, 2, 3)), [-8, 0])
    assert z["switched"] == 0
    with pytest.raises(ValueError):
        switch(np.ones((2, 2, 3)), [0, 0])


def test_confirmation_skips_both_policy_streams():
    from prism_cache import stream
    from span_confirm import seeds

    for hero in ("Ironclad", "Silent"):
        rng, confirm = seeds(hero, 17)
        old = stream(rng ^ 0x41ED7AC5)
        assert set(confirm).isdisjoint({next(old), next(old)})
        assert confirm == [next(old), next(old)]


def test_replicate_uses_only_discovery_for_orienting_votes():
    from span_replicate import replay_votes

    a = [(1, 0.2), (1, 0.6)]
    b = [(1, 0.8), (1, 0.1)]
    x = replay_votes([a, a, b, b])
    assert x["both_won_pairs"] == x["rule_both_wrong"] == 1
    assert x["win_pairs"] == 0
    assert x["rule_new"] == pytest.approx(-0.7)
    y = replay_votes([a, b, b, b])
    assert y["rule_pairs"] == 0
    assert replay_votes([a, a, a, [(0, 0), (1, 0.8)]])["both_won_both_right"] == 1
    with pytest.raises(ValueError):
        replay_votes([a, a, b])


def test_continuation_reversal_keeps_identical_actions_paired():
    from span_shift import compare as change

    past = [(1, 0.2, 0), (1, 0.8, 1)]
    changed = [(1, 0.9, 1), (0, 0, 0)]
    c, d = change([[past, past], [changed, changed]])
    assert c["reversed"] == 1 and c["kept"] == 0
    assert c["lost"] == c["high_lost"] == c["high_gained"] == 2
    np.testing.assert_allclose(d, [-0.5, -0.05, 0])
    c, d = change([[past, past], [past, changed]])
    assert c["unresolved"] == 1 and c["reversed"] == 0
    with pytest.raises(ValueError):
        change([[past, past], [[[0, 0.3, 1], [0, 0, 0]], changed]])
