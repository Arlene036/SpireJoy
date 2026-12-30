"""Search repeatability, strict evidence links, and disjoint evaluation settings."""

from unittest.mock import patch

import numpy as np
import pytest

from g95_cases import downstream
from g95_play import ARMS, KEYS, PAIRS, TEST
from g95_temperature import DEV
from joyrm.realized import Play


def test_conditions():
    assert len(TEST) == len(set(TEST)) == 1000
    assert not set(DEV) & set(TEST)
    assert len(PAIRS) == len(set(PAIRS))
    for k in KEYS:
        assert ARMS[k]._replace(horizon="none") == ARMS[k + "_net"]
    assert ARMS["full"]._replace(graph=0) == ARMS["off"]
    assert ARMS["full"]._replace(graph=4) == ARMS["boost"]


def test_same_turn_funded_instance():
    def node(i, auto=False):
        return Play(i, 2, i, "any", auto, 0)

    plays = {i: node(i, i == 1) for i in (0, 1, 3, 6)}
    plays[1].source = 0
    plays[1].events["gain"].append((2, ["gain", 1]))
    plays[3].funds.add(1)
    draw = ["draw", 6, 0, False]
    plays[3].events["draw"].append((4, draw))
    seq = [
        (2, [2, 3, 0, ["gain", 1]]),
        (4, [2, 3, 0, draw]),
        (6, [2, 0, 0, ["play", 6]]),
    ]
    assert downstream(seq, plays, {6}) == {"positive_draw_used", "positive_draw_paid"}
    assert downstream(seq, plays, {3}) == {"positive_draw_used"}
    for tag in ("draw", "gen", "discard", "burn"):
        changed = seq[:2] + [(5, [2, 0, 0, [tag, 6]])] + seq[2:]
        assert not downstream(changed, plays, {6})
    seq[-1][1][0] = 3
    assert not downstream(seq, plays, {6})
    seq[-1][1][0] = 2
    plays[3].funds.clear()
    assert not downstream(seq, plays, {6})


def test_centering_and_balancing():
    torch = pytest.importorskip("torch")
    from g95_policy import reliability, weights

    assert reliability([[1, 1], [2, 2], [3, 3]]) == 0
    assert reliability([[0, 1], [0, -1], [0, 0]]) == 0
    assert reliability([[2, 6], [1, 5], [0, 4]]) == 1
    assert reliability([[1], [2], [3]]) == 0
    with pytest.raises(ValueError):
        reliability([[1, 2]] * 4)
    w = torch.tensor([0.0, 0.5, 1.0])
    mask = torch.tensor([True, False, True])
    x = weights(w, mask, True)
    assert torch.allclose(x.sum(), torch.tensor(2.0)) and x[1] == 0 and x[2] > x[0]
    assert torch.equal(weights(w, mask, False), mask.float())
    assert not weights(w, mask & False, True).any()


def test_conditional_teacher_gradient():
    torch = pytest.importorskip("torch")
    from g95_policy import lesson, loss

    edge = np.array([[-3], [0], [-2]])
    d = lesson(
        {
            "scores95": [[0, 1, 0]] * 3,
            "edge": edge,
            "cls_kind": [1, 2, 4],
            "n_classes": 3,
            "logits": np.array([1.0, 2.0, 1.0]),
        }
    )
    assert d["consistency"] == (1, 1) and "edge" not in d
    assert np.allclose(d["logits"], [-1, 1, -0.5])
    raw = torch.zeros(3, 3, requires_grad=True)
    teach = torch.tensor([[1.0, 4.0, 2.0]] * 3, requires_grad=True)
    kind = torch.tensor([[1, 2, 4], [1, 4, 4], [4, 4, 4]])
    mask = torch.tensor([[True, True, False], [True] * 3, [True] * 3])
    a, b, n = loss(raw, teach, mask, kind, torch.ones(3, 2), True)
    assert n == 1 and a > 0 and b > 0
    b.backward(retain_graph=True)
    assert not raw.grad[1:].any()
    a.backward()
    assert not raw.grad[0, 2] and teach.grad is None


def test_held_stream_never_enters_training_rows():
    pytest.importorskip("torch")
    import g95_collect as c
    from g95_report import replicate

    fit = [[0, 1]] * 3

    def fake(job):
        c.state.labels = [*fit, [1, 0]]
        c.state.table = {}
        return {"raw": True}, [
            {
                "is_combat": True,
                "branches": [{"streams": [{"next_clear": i}]} for i in [0, 1]],
            }
        ]

    with patch.object(c, "original", fake):
        meta, (row,) = c.rollout((0, 0, 0, 0, 0, True, "lead1"))
    assert row["fit95"] == fit and "probe95" not in row
    assert not vars(c.state)
    result = replicate(
        [{"seed": 1, "values": meta["probe95"], "live": True, "confidence": 1}]
    )
    assert result["effects"]["all"]["fit"][0] == 0.5
    assert result["effects"]["all"]["held"][0] == -0.5


def test_menu_transplant_does_not_move_state_or_graph():
    pytest.importorskip("torch")
    from g95_context import compare, transplant

    def menu(n):
        return {
            "dtype": 10,
            "cls_tok": np.arange(1, 5),
            "cls_kind": np.array([17, 17, 17, 18]),
            "sec": np.array([22, 32, 32, 32, 38]),
            "pool_tok": np.array([0]),
            "edge": np.ones((4, 10)),
            "cat": np.full((5, 3), n),
            "cont": np.full((5, 1), n),
            "tok_flags": np.full(5, n),
        }

    a, b = menu(1), menu(2)
    c = transplant(a, b)
    for k in ("cat", "cont", "tok_flags"):
        assert (c[k][0] == 2).all() and (c[k][1:] == 1).all()
        assert (b[k] == 2).all() and (a[k] == 1).all()
    assert not c["edge"].any()
    b["pool_tok"][0] = 1
    with pytest.raises(ValueError):
        transplant(a, b)
    m = {"take": [True] * 3 + [False], "bias": [1, 0, 0, 0]}
    v = compare(m, np.array([0.4, 0.2, 0.2, 0.2]), np.array([0.1, 0.2, 0.1, 0.6]))
    assert v[0] == 1 and np.isclose(v[1], 0.25) and np.isclose(v[5], 0.375)
