"""Evidence checks for terminal returns, prefixes and post-hoc ranking."""

import gzip
import json
from pathlib import Path

import numpy as np
import pytest


def test_splits_budgets_and_source_identity():
    from g84_play import TEST as prior
    from g85_bank import FROZEN, INDEX
    from g85_panel import COUNT, START
    from g85_play import ARMS, PRE, STEPS, TEST
    from v8_collect import digest

    plan = json.loads(gzip.decompress(FROZEN.read_bytes()))
    old = json.loads(gzip.decompress(Path("results/graph82-plan.json.gz").read_bytes()))
    assert digest(FROZEN) == json.loads(INDEX.read_text())["frozen"]
    assert len(plan) == len(old) == STEPS
    assert plan[:PRE] == old[:PRE]
    assert len(TEST) == len(set(TEST)) == 1000
    all_starts = set(TEST) | set(range(START, START + COUNT))
    assert len(all_starts) == 1000 + COUNT
    assert all_starts.isdisjoint(prior)
    assert all_starts.isdisjoint(
        x[1] for p in (plan, old) for batch in p for x in batch
    )
    for i, (b, r) in enumerate(zip(plan, old, strict=True)):
        assert [x[4] for x in b] == [x[4] for x in r]
        assert len(b) == 16
        assert sum(bool(x[3]) for x in b) == (10 if i >= PRE else 0)
        for updated, ref in zip(b, r, strict=True):
            if updated != ref:
                assert i >= PRE and i % 2 == 1
                assert updated[0] == ref[0] and updated[3]
                assert (ref[2], updated[2]) in (("late", "late"), ("lead2", "boss"))
    assert ARMS["rank"]._replace(graph=0) == ARMS["off"]
    assert ARMS["rank"]._replace(graph=4) == ARMS["boost"]
    assert ARMS["rank"]._replace(mode="fight") == ARMS["cold"]


def test_no_direct_skip_gradient_with_mixed_lengths():
    torch = pytest.importorskip("torch")
    from g85_policy import conditional

    z = torch.tensor([[1.0, 2.0, 0.0, 4.0], [9.0, 4.0, 3.0, -1.0]], requires_grad=True)
    legal = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]], dtype=torch.bool)
    kind = torch.tensor([[17, 18, 17, 17], [19, 17, 17, 17]])
    y = [torch.tensor([0.2, 0.8]), torch.tensor([0.3, 0.4, 0.3])]
    loss = conditional(z, legal, kind, y)
    loss.backward()
    assert z.grad[0, 1] == z.grad[0, 3] == z.grad[1, 0] == 0
    assert torch.allclose(z.grad.sum(1), torch.zeros(2), atol=1e-7)
    for i, q in enumerate(y):
        m = legal[i] & kind[i].eq(17)
        assert torch.allclose(z.grad[i, m], (z.detach()[i, m].softmax(0) - q) / 2)
    with pytest.raises(ValueError):
        conditional(z, legal, kind, y[::-1])


def test_targets_ignore_noncard_outcomes_and_edge_bias():
    torch = pytest.importorskip("torch")
    from g85_policy import examples

    def branch(v):
        return {"streams": [{"joy": 0, "won": 0}] + [{"joy": v, "won": 0}] * 3}

    row = {
        "dtype": 10,
        "branches": [branch(0.03), branch(0.50), branch(0)],
        "n_classes": 3,
        "edge": [10.0, 2.0, -2.0],
        "cls_kind": [17, 18, 17],
    }
    rows = [({}, [row])]
    ((item, q),) = examples(rows, False)
    assert "edge" not in item and "branches" not in item
    assert torch.allclose(q, torch.tensor([1.0, 0.0]).softmax(0))
    row["branches"][1] = branch(0.90)
    assert torch.equal(next(examples(rows, False))[1], q)
    assert torch.equal(next(examples(rows, True))[1], torch.full((2,), 0.5))
    row["branches"][0] = branch(0)
    assert list(examples(rows, False)) == list(examples(rows, True)) == []
    row["n_classes"] = 2
    with pytest.raises(ValueError):
        list(examples(rows, False))


def test_terminal_difference_mixed_replica_only():
    from g85_boss import split

    loss = [0, 0.5, 0.7, 0.5, 0, 0]
    win = [1, 0.48, 0.8, 0.51, -0.03, 0]
    mixed = np.array([[loss, win], [win, win]])
    x = split(mixed)
    np.testing.assert_allclose(x, [-0.02, 0.1, 0.01, -0.03, 0, 1, 1, 1])
    assert split(mixed[1:]) is None
    mixed[0, 1, 1] = 0.51
    with pytest.raises(ValueError):
        split(mixed)


def test_cycle_does_not_count_hits_as_plays(monkeypatch):
    from collections import defaultdict
    from types import SimpleNamespace

    from g85_proof import cycle

    def play(i, t, u):
        events = defaultdict(list)
        events["hit"] = [(i + 1, ["hit", 0, 3, 0, True, ["self", None]])] * 3
        return SimpleNamespace(
            i=i, uid=u, turn=t, key="arbitrary", auto=False, events=events, end=i + 1
        )

    p = {0: play(0, 1, 1), 3: play(3, 2, 3)}
    p[0].events["burn"] = [(1, ["burn", 2])]
    seq = [(j, [0, 0, 0, ["draw", 3] if j == 5 else ["other"]]) for j in range(10)]
    monkeypatch.setattr("g85_proof.timeline", lambda b: (seq, p))
    b = {"original": [1, 14], "zones": [(2, 1, [[1, 3], [4, 5, 6], [7], [], [2]])]}
    assert "8_instance" not in cycle(b)
    p[6] = play(6, 2, 4)
    assert cycle(b)["8_name"] == 1 and "8_instance" not in cycle(b)
    p[6] = play(6, 2, 3)
    assert cycle(b)["8_instance"] == cycle(b)["8_drawn_again"] == 1
    p[6].turn = 3
    assert cycle(b)["8_across"] == 1 and "8_instance" not in cycle(b)
    p[6].auto = True
    assert "8_across" not in cycle(b)
    assert cycle({})["unknown"] == 1


def test_graph_can_override_and_be_wrong():
    pytest.importorskip("torch")
    from g85_conflict import RAW, T, measurements

    b = np.array([0.2, 0])
    y = np.array([[0.0, 0.5], [0.0, 1.0]])

    def dist(x):
        t = np.exp(x / T)
        return t / t.sum()

    x = np.array([0.0, 0.1])
    p = {k: dist(x) for k in RAW}
    p.update(rank=dist(x + b), boost=dist(x + 4 * b))
    r = measurements(b, y, p)
    assert r["graph_agree"] == 0 and r["graph_return"] == -0.75
    assert r["rank_raw_opposed"] == 1 and r["rank_opposed"] == 0
    assert r["rank_switch_gain"] == -0.75 and r["rank_raw_shift"] == 0
    assert measurements([0.0, 0.0], y, p) is None
    p["boost"] = dist(x)
    with pytest.raises(ValueError, match="log odds"):
        measurements(b, y, p)


def test_mapped_candidates_can_still_be_disconnected():
    pytest.importorskip("torch")
    from g85_conflict import coverage

    graph = {"sources": {"a": [["b"]]}, "targets": {"1": "b", "2": "c"}}
    e = np.zeros((3, 10))
    game = {
        "picks": [[1, 1, [[17, 1], [17, 2], [18, 0]], 0, 0]],
        "context57": [[0, ["d"], [], [], e, []]],
    }
    x = coverage([game], graph)["early"]
    assert x["known_empty"] == 1 and x["unmapped"] == x["varied"] == 0
    game["context57"][0][1] = ["a"]
    with pytest.raises(ValueError, match="features disagree"):
        coverage([game], graph)
    e[0, 0] = 1
    assert coverage([game], graph)["all"]["varied"] == 1
    graph["targets"].pop("2")
    assert coverage([game], graph)["all"]["unmapped"] == 1
