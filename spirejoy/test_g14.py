"""Invariants for the graph policy and its independent evaluation."""

from collections import Counter

import numpy as np
import pytest

from g14_collect import select
from g14_cycle import observe
from g14_model import conditional
from g14_signal import audit
from joyrm.realized import Play


@pytest.mark.parametrize("factor", [0.0, 1.0, 4.0, 8.0])
def test_conditional(factor):
    torch = pytest.importorskip("torch")
    raw = torch.tensor(
        [
            [2.0, 1.0, 0.0, 1.8],
            [0.1, 1.0, 3.0, 5.0],
            [0.0, 4.0, 0.0, 2.0],
            [1.0, 1.0, 0.0, 0.0],
        ],
        requires_grad=True,
    )
    proposed = torch.tensor(
        [
            [0.0, 4.0, 8.0, 8.0],
            [1.0, 0.0, 9.0, -9.0],
            [8.0, 9.0, 10.0, 20.0],
            [3.0, 8.0, 10.0, 50.0],
        ],
        requires_grad=True,
    )
    active = torch.tensor(
        [[1, 1, 0, 0], [1, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]], dtype=torch.bool
    )
    z = conditional(raw, proposed, active, factor)
    greedy = conditional(raw, proposed, active, factor, greedy=True)
    assert torch.equal(z[~active], raw[~active])
    assert torch.equal(greedy[~active], raw[~active])
    torch.testing.assert_close(z[2:], raw[2:])
    torch.testing.assert_close(greedy.amax(1), raw.amax(1))
    assert greedy.argmax(1).tolist() == [int(factor > 0), 3, 1, 0]
    for eps in (0.0, 0.16):

        def probability(v, eps=eps):
            return (1 - eps) * v.softmax(1) + eps / v.shape[1]

        torch.testing.assert_close(probability(z)[~active], probability(raw)[~active])
    order = [3, 0, 2, 1]
    torch.testing.assert_close(
        z[:, order],
        conditional(raw[:, order], proposed[:, order], active[:, order], factor),
    )
    z[:, 0].sum().backward()
    assert torch.isfinite(proposed.grad).all() and torch.isfinite(raw.grad).all()
    assert torch.count_nonzero(proposed.grad[~active]) == 0
    assert bool(proposed.grad[0, 1].abs() > 0) == (factor > 0)


def test_no_name_selection():
    picks = []
    rows = []
    for i, gap in enumerate((0.1, 1.0, 4.0, 6.0)):
        picks.append([1, i, [[17, 41], [17, 88], [18, 0]], 0, i])
        z = [1.0, 1.0 - gap, -10.0]
        rows.append([i, [], [], z, [[0] * 10, [1] * 10, [0] * 10], z])
    game = {"picks": picks, "kg": rows}
    assert select(game, 3) == [0, 2]
    for p in picks:
        p[2][0][1] = 99
        p[2][1][1] = 7
    assert select(game, 3) == [0, 2]
    rows[0][-1] = [0] * 3
    with pytest.raises(ValueError):
        select(game, 3)


def test_repeat_and_burn():
    plays = {}
    for j, uid, auto in [
        (1, 6, False),
        (9, 6, True),
        (14, 5, False),
        (21, 6, False),
        (28, 6, False),
    ]:
        p = Play(j, 2, uid, "attack", auto, 1, end=j + 3)
        p.events["hit"] = [(j + 1, ["hit", 0, 10, 0, True, ["self"]])] * 3
        plays[j] = p
    plays[1].events["burn"] = [(3, ["burn", k]) for k in (6, 7, 7, 99)]
    zones = [(4, 2, [[1, 2], [], [3, 4], [], []])]
    events = [(26, (2, 2, 1, ["draw", 6]))]
    c = observe([1, 20], zones, events, plays)
    assert c["different_originals_exhausted"] == 1 and c["last_pool"] == 4
    assert c["third_after_compression"] == c["redraw"] == c["no_draw_seen"] == 1
    for i in [21, 28]:
        plays[i].generated = True
    result = observe([1, 20], [], events, plays)
    assert not result["manual_replay"] and result["unknown_end"]


def test_paired_streams():
    scores = np.array([[[1, 0.9, 1], [1, 0.3, 0]], [[0, 0, 0], [1, 0.9, 1]]])
    c = audit(scores)
    assert c["R_high"] == 0 and c["W_high"] == 0.5
    assert c["correct"] == c["within_stream_pairs"] == 1
    assert Counter(audit(scores[::-1])) == c


def test_conditional_weight_scan():
    from g14_scope import inspect

    picks = [[1, i, [[17, 1], [17, 2], [18, 0]], a, i] for i, a in enumerate((1, 2, 0))]
    rows = [
        [0, [], [], [3, 0, 1], [[1], [1], [0]], [2, 3, 1]],
        [1, [], [], [3, 0, 4], [[1], [1], [0]], [2, 3, 4]],
        [2, [], [], [3, 0, 1], [[1], [0], [0]], [3, 0, 1]],
    ]
    c = inspect({"picks": picks, "kg": rows}, 4)
    assert (c["menus"], c["two"], c["eligible"]) == (3, 2, 1)
    assert c["changes_1"] == c["changes_2"] == 0
    assert c["changes_4"] == c["changes_16"] == 1


def test_generated_receipt():
    from g14_children import children

    origin = Play(1, 1, 1, "source", False, 1, end=4)
    origin.events["gen"] = [(2, ["gen", 8, "token"]), (3, ["gen", 9, "token"])]
    plays = {1: origin}
    for j, u in [(5, 8), (10, 8), (16, 9), (21, 10)]:
        child = Play(j, 1, u, "token", False, 0, end=j + 3, generated=True)
        if u != 9:
            child.events["hit"] = [(j + 1, ["hit", 2, 20, 1, True, ["self"]])] * 3
        plays[j] = child
    assert children(plays, "source") == Counter(plays=1, made=2, used=2, hit=1)


def test_finer_update_obeys_all_three_kl_limits():
    torch = pytest.importorskip("torch")
    from g14_refine import update

    p = torch.nn.Parameter(torch.tensor(0.0))
    opt = torch.optim.SGD([p], lr=1.0)
    p.grad = torch.tensor(-1.0)
    records = []

    def evaluate(scale):
        # Combat blocks the old smallest nonzero step although draft allows it.
        assert float(p) == scale - 4.0
        return {
            "values": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, float(p) * 0.044, 0.0]]
        }

    assert update(records, opt, [p], 4.0, evaluate) == (4.0 + 1 / 32, 1 / 32)
    assert p.detach().item() == 1 / 32
    assert [x["fraction"] for x in records[0]] == [1 / 16, 1 / 32]
