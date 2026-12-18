"""Conservation checks for directed routing and terminal evidence."""

import math

import pytest

from g15_model import rerank
from joyrm.joy17 import reconcile


def test_joint_hit_is_conserved():
    source = ("generated", "play", 18, 2)
    seen = reconcile(
        [
            (0, 1, 6, {"generated", "discard"}, {source}),
            (1, 1, 4, {"generated"}, {source}),
        ],
        20,
    )
    assert seen["by_kind"] == {"generated": 7, "discard": 3}
    assert seen["repeat"] == seen["reuse"] == 0
    assert seen["output"] == pytest.approx(math.hypot(7, 3) / 20)


def test_reuse_needs_fresh_activation_and_repeat_needs_distinct_sources():
    def row(i, turn, uid, act):
        return (i, turn, 4, {"generated"}, {("generated", "play", uid, act)})

    first = row(1, 1, 18, 0)
    assert not reconcile([first, row(2, 2, 18, 0)], 8)["reuse"]
    assert not reconcile([first, row(2, 1, 18, 1)], 8)["reuse"]
    a = reconcile([first, row(2, 2, 18, 1)], 8)
    assert a["later"] == 4 and a["repeat"] == 0
    b = reconcile([first, row(2, 2, 19, 1)], 8)
    assert b["later"] == 0 and b["repeat"] == 1
    with pytest.raises(ValueError):
        reconcile([first, first], 8)
    with pytest.raises(ValueError):
        reconcile([first], 3)
    with pytest.raises(ValueError):
        reconcile([], 0)


def test_routing_only_redistributes_covered_mass():
    t = pytest.importorskip("torch")
    raw = t.tensor(
        [[1.0, 0.9, 0.0, 0.0], [1.0, 0.8, 0.7, 2.0], [1.0, 1.0, 0.9, 0.0]],
        requires_grad=True,
    )
    mask = t.tensor(
        [[True, True, False, False], [True, True, True, False], [False] * 4]
    )
    x = t.zeros(3, 4, 10)
    x[:2, 1, 0] = 1.0
    temp = t.full((3, 1), 1.5)
    r = rerank(raw, raw, mask, x, temp, 4.0)
    t.testing.assert_close(r.softmax(1)[~mask], raw.softmax(1)[~mask])
    t.testing.assert_close(r[~mask], raw[~mask])
    assert r[0, 1] > r[0, 0] and r[0, 0] < raw[0, 0]
    z = rerank(raw, raw, mask, x, temp, 4.0, greedy=True)
    assert z.argmax(1).tolist() == [1, 3, 0]
    t.testing.assert_close(z.amax(1), raw.amax(1))
    t.testing.assert_close(rerank(raw, raw + 2.0, mask, x * 0, temp, 4.0), raw)
    t.testing.assert_close(rerank(raw, raw, mask, x, temp, 0.0), raw)
    r.sum().backward()
    assert t.isfinite(raw.grad).all()
    with pytest.raises(ValueError):
        rerank(raw, raw, mask, x, temp, -1.0)


def test_prior_envelope_can_be_empty_or_bounded():
    from g15_margin import threshold

    # A weak slope never catches the leader. An intermediate slope can
    # become best at 2 before being overtaken at 3.
    assert threshold([2, 1, 0], [1, 0, 1], 1) is None
    assert threshold([2, 0, -3], [0, 1, 2], 1) == 2
    assert threshold([2, 0, -1], [0, 1, 2], 1) is None
    assert threshold([2, 0, -1], [0, 1, 2], 2) == 1.5
