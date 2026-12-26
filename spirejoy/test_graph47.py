"""Conditional rank, take probability, paired outcomes and combat boundaries."""

import numpy as np
import pytest

from g47_data import SPLIT
from g47_eval import PRIMARY, REPLICATION
from g47_play import ARMS
from g47_probes import install
from g47_report import boss_check


def test_splits_and_controls():
    a, b = set(PRIMARY), set(REPLICATION)
    assert a.isdisjoint(b) and len(a) == len(b) == 1000
    for s, n in SPLIT.values():
        assert (a | b).isdisjoint(range(s, s + n))
    install()
    install()
    for x, y in (("joint47", "draft47"), ("boss47", "parent47"), ("carry47", "rank47")):
        assert ARMS[x][:3] == ARMS[y][:3]
        assert ARMS[x][3] == "boss" and ARMS[y][3] is None


def test_boss_entry_checks():
    r = {"opening": 51, "pre_boss47": "abc", "met_boss": 1, "act1": 0}
    assert boss_check([{**r, "act1": 1}], [r])["gain"] == 1
    with pytest.raises(ValueError, match="unmatched"):
        boss_check([r], [{**r, "pre_boss47": "x"}])
    r["met_boss"] = 0
    with pytest.raises(ValueError, match="changed"):
        boss_check([r], [{**r, "other": 1}])


def test_independent_gate_and_graph():
    pytest.importorskip("torch")
    from g33_fixed import prob
    from g47_fixed import split_logits

    k = np.array([17, 17, 18, 19])
    ref = np.array([2.0, 0.0, 1.0, 0.0])
    free = np.array([-1.0, 0.0, 3.0, 1.0])
    t = np.array([-1.0, -1.0, 1.0, 1.0])
    g = np.array([1.0, 0.0, 7.0, 8.0])

    def prediction(mode, scale=0.0):
        return prob(split_logits(k, ref, free, t, g, mode, scale))

    rank = prediction("rank")
    assert rank[0] < rank[1]
    np.testing.assert_allclose(rank[2:], prob(ref)[2:])
    gate = prediction("gate")
    assert gate[0] / gate[1] == pytest.approx(np.exp(2))
    assert gate[2] > rank[2]
    base, boost = prediction("split"), prediction("split", 4.0)
    np.testing.assert_allclose(base[2:], boost[2:])
    assert boost[0] > boost[1] and base[0] < base[1]
    assert base[-1] == pytest.approx(prob(ref)[-1])
    for kinds in [[18, 18, 17, 17], [18, 19, 19, 18], [17, 18, 17, 40]]:
        np.testing.assert_array_equal(
            split_logits(np.array(kinds), ref, free, t, g, "split", 1.0), ref
        )
    args = (np.full(4, 17), ref, free, t, g)
    np.testing.assert_array_equal(split_logits(*args, "split", 0.0), free)


def test_paired_supervision():
    pytest.importorskip("torch")
    from g47_train import battle, labels, train

    with pytest.raises(ValueError, match="panel"):
        train("panel")
    row = {
        "kind": 10,
        "n_classes": 3,
        "cls_kind": np.array([17, 17, 18]),
        "new": np.array([[[0, 0.8, 1, 0], [0, 0.1, 1, 0], [0, 0.4, 1, 0]]] * 4),
    }
    w, b = labels(row, "rank")
    assert w[0, 1] > 0 and np.count_nonzero(w) == 1
    assert b[0, 0] > 0 and b[1, 1] > 0 and not b[2].any()
    assert not labels({**row, "cls_kind": np.array([17, 17, 17])}, "gate")[1].any()
    v = {"returns": np.ones((2, 3, 6)), "n_classes": 3}
    v["returns"][:, :, 2] = 100
    np.testing.assert_allclose(battle(v, "boss"), 0.875)
    np.testing.assert_allclose(battle(v, "clear"), 1.0)
    with pytest.raises(ValueError, match="partial"):
        battle({**v, "n_classes": 4}, "boss")


def test_utility_decomposition_and_matching():
    pytest.importorskip("torch")
    from g47_gate_audit import compare, matched

    row = {
        "kind": 10,
        "n_classes": 3,
        "cls_kind": np.array([17, 17, 18]),
        "new": np.array([[[0, 0.6, 0, 0], [0, 0.1, 0, 0], [0, 0.5, 0, 0]]] * 8),
    }
    ref = np.array([4.0, 0.0, 0.0])
    name, x = compare(row, ref, np.array([4.0, 0.0, 3.0]))
    assert name == "mixed" and x["uniform_advantage"] < 0 < x["rank_advantage"]
    assert x["benefit"] < 0
    assert matched([x], 1.0)["gain"] == pytest.approx(0.0)
    with pytest.raises(ValueError, match="ranking"):
        compare(row, ref, np.array([1.0, 0.0, 3.0]))


def test_offline_gate_transform():
    pytest.importorskip("torch")
    from g47_calibrate import affine

    def forward(model):
        x = np.asarray(model["w"]) @ np.array([1.0, -1.0]) + model["b"]
        return (x / (1 + np.exp(-x))) @ model["out"]

    base = {"w": [[1.0, 2.0], [3.0, 4.0]], "b": [0.0, 1.0], "out": [2.0, 3.0]}
    for scale, offset in ((0.0, 3.0), (1.0, 2.0), (8.0, 0.2)):
        assert forward(affine(base, scale, offset)) == pytest.approx(
            scale * forward(base) + offset
        )
