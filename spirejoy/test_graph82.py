"""Training starts, credit, legal alternatives and control conditions."""

import numpy as np
import pytest


def test_held_out():
    from g81_bank import FIRST, N
    from g82_panel import COUNT, START
    from g82_play import ARMS, TEST, folder

    assert len(set(TEST)) == len(TEST) == 1000
    assert not set(TEST).intersection(range(START, START + COUNT))
    assert not set(TEST).intersection(range(FIRST, FIRST + 2 * N))
    assert folder(ARMS["full"]) == folder(ARMS["off"]) == folder(ARMS["boost"])
    assert {a.horizon for a in ARMS.values()} == {"block"}
    assert folder(ARMS["bare"]) != folder(ARMS["off"])


def test_restored_repeat():
    from g82_repeat import measure

    x = np.zeros((2, 3, 6))
    x[:, 0, 0] = x[:, 0, 5] = 1
    row = {"phase": "late", "kinds": [17, 17, 18], "options": 3, "values": x}
    r = measure(row)
    assert 0 < r[1, 0] == pytest.approx(r[1, 1])
    x[1, :, 0] = x[1, :, 5] = [0, 1, 0]
    assert measure(row)[1, 0] < 0
    with pytest.raises(ValueError):
        measure(dict(row, phase="boss"))


def test_selfplay_starts():
    import gzip
    import json
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from g82_play import PRE, STEPS, TEST
    from v8_collect import digest

    data = gzip.decompress(Path("results/graph82-plan.json.gz").read_bytes())
    doc = json.loads(Path("results/graph82-pool.json").read_text())
    with TemporaryDirectory() as d:
        p = Path(d) / "plan"
        p.write_bytes(data)
        assert digest(p) == doc["files"]["runs/g82/plan.json"]
    plan = json.loads(data)
    assert len(plan) == STEPS and all(len(b) == 16 for b in plan)
    assert set(TEST).isdisjoint(x[1] for b in plan for x in b)
    first = {x[1] for b in plan[:PRE] for x in b}
    assert first.isdisjoint(x[1] for b in plan[PRE:] for x in b)
    assert not any(x[3] for b in plan[:PRE] for x in b)
    old = json.loads(gzip.decompress(Path("results/graph81-plan.json.gz").read_bytes()))
    assert plan[:PRE] == old[:PRE]
    for b, ref in zip(plan[PRE:], old[PRE:], strict=True):
        for a, t in zip(b, ref, strict=True):
            if t[2] in ("combat", "boss"):
                assert a[0] == t[0] and a[3] and a[4] == "1,2"
            else:
                assert a == t

        for h in doc["heroes"]:
            by_h = [x for x in b if x[0] == h]
            assert len(by_h) == 8
            assert sum(x[4] == "10" for x in by_h) == 5
            assert {x[2] for x in by_h if x[3]} == {
                "early",
                "middle",
                "late",
                "lead1",
                "lead2",
            }


def test_distinct_positions_and_two_streams():
    from g82_repeat import independent

    x = np.zeros((2, 3, 6))
    x[0, 0, 0] = 1
    a = {"values": x, "opening": 9, "at": 13, "options": 3}
    assert independent([a, a])["agree"] == 0
    b = dict(a, values=x.copy())
    b["values"][1, 0, 0] = 1
    d = independent([a, b, b, dict(b, at=16)])
    assert [
        d[k]
        for k in (
            "changes",
            "changing_positions",
            "changing_starts",
            "agree",
            "agree_positions",
        )
    ] == [4, 2, 1, 3, 2]


def test_consecutive_per_stream():
    from joyrm.continuation82 import augmented, consecutive

    assert [consecutive(i / 3, 0) for i in range(4)] == [0, 0.25, 1, 1]
    assert consecutive(1, 1) == 1
    for l, w in [(-1 / 3, 0), (0.5, 0), (2 / 3, 1), (1, 2), (4 / 3, 0)]:
        with pytest.raises(ValueError):
            consecutive(l, w)
    # Both samples are losses. Applying C to their mean would yield 0.25.
    b = {
        "joy": 0.4,
        "won": 0,
        "local": 1 / 3,
        "streams": [{"joy": 0.4, "won": 0, "local": l} for l in (0, 2 / 3)],
    }
    assert augmented(b)["joy"] == pytest.approx(0.9)
    assert b["joy"] == b["streams"][0]["joy"] == b["streams"][1]["joy"] == 0.4
    with pytest.raises(ValueError):
        augmented(dict(b, streams=[]))


def test_bonuses_only_on_forks():
    pytest.importorskip("torch")
    from g82_policy import training_data

    meta = {"joy": 0.5, "won": 0}
    first = {"joy": 0.2, "won": 0, "local": 1 / 3}
    x = [(meta, [{"branches": [first]}, {"action": 2}])]
    for k in ("full", "bare"):
        [(a, [b, c])] = training_data(x, k)
        assert a == meta and c == {"action": 2}
        assert b["branches"][0]["joy"] == pytest.approx(0.45)
    assert training_data(x, "strict") is training_data(x, "win") is x
    assert first["joy"] == 0.2


def test_lead_windows():
    from g82_schedule import leads

    path = {
        "gates": [
            [0, 1, 2, 0, "monster"],
            [4, 1, 3, None, None],
            [5, 1, 4, 1, "boss"],
            [6, 2, 7, 2, "boss"],
        ],
        "actions": [[1, 0, 3], [2, 1, 2], [10, 0, 3], [1, 0, 1], [1, 1, 3], [2, 0, 2]],
    }
    assert leads(path) == [(1, [1])]


def test_transfer_uses_other_stream():
    from g82_routes import transfer

    x = np.zeros((2, 2, 4))
    x[0, 0, 1] = x[1, 1, 1] = 1
    assert transfer(x, [0.5, 0.5])["further"][1] == -0.5
    x[1] = x[0]
    assert transfer(x, [0.5, 0.5])["further"][1] == 0.5
    assert transfer(x, [0.5, 0.5])["act1"][1] == 0
    with pytest.raises(ValueError):
        transfer(x[:1], [0.5, 0.5])


def test_no_self_scoring():
    from g82_panel import FIELDS, cross_score

    x = np.zeros((2, 2, len(FIELDS)))
    x[:, :, FIELDS.index("joy")] = [[0.1, 0.2], [0.1, 0.2]]
    for t in ("clear1", "clear2"):
        x[0, 0, FIELDS.index(t)] = x[1, 1, FIELDS.index(t)] = 1
    s = cross_score(x)
    assert s["C"]["fit"] == 0.5
    assert s["C"]["C"] == -0.5
    assert s["added"]["change"] == 0.5
    assert s["added"]["joy"] == pytest.approx(-0.05)
    assert s["added"]["C"] == pytest.approx(s["full"]["C"] - s["strict"]["C"])


def test_route_selection_ignores_outcome_and_future():
    from g82_map import locate

    g = {
        "trace54": [[1, 0, 2], [9, 0, 2], [2, 0, 2], [9, 0, 1], [9, 0, 2]],
        "gates54": [
            [0, 1, 1, 0, "monster"],
            [1, 1, 2, None, None],
            [2, 1, 3, 1, "elite"],
            [3, 1, 4, None, None],
        ],
    }
    assert locate(g) == 4
    assert locate(dict(g, won=True, trace54=g["trace54"] + [[9, 1, 2]])) == 4
    assert locate(dict(g, trace54=g["trace54"][:4])) is None
    g["gates54"][-1][1] = 2
    assert locate(g) is None


def test_boss_differences_require_the_same_handoff():
    from g82_exam import stats

    r = {
        "hero": "Silent",
        "opening": 1,
        "act": 2,
        "position": 9,
        "start": [["a"], ["b"]],
    }
    with pytest.raises(ValueError, match="unpaired"):
        stats({"strict": [r], "full": [dict(r, start=[["a"], ["x"]])]})


def test_first_graph_divergence_only():
    from g27_graph import COEFS
    from g70_panel import distribution
    from g82_diverge import changes

    def row(m, chosen):
        x = np.zeros((3, 10))
        x[1, 0] = 1
        z = np.array([0.8, 0.4, 0.0])
        take = np.array([True, True, False])
        probs = distribution(z, m * (x @ COEFS["strong"]), take, 0.35)
        return {
            "hero": "Silent",
            "opening": 1,
            "stream": 3,
            "picks": [[1, 2, [[17, 3], [17, 5], [18, 0]], chosen, 22]],
            "context57": [[22, [], None, z, x, np.log(probs)]],
            "trace54": "x",
        }

    assert changes(row(1, 1), row(0, 0), 0) == ("change", 1, 2, 1, 1, 5, 3)
    assert changes(row(1, 1), row(0, 1), 0) == ("same",)
    a = row(0, 0)
    a["context57"][0][1] = ["extra"]
    assert changes(row(1, 1), a, 0) == ("mismatch",)


def test_temperature_change_only_on_matched_encounters():
    from g82_temperature import compare

    row = {
        "hero": "Silent",
        "opening": 3,
        "act": 2,
        "position": 1,
        "start": [[2], [3]],
        "direct": 0,
        "target": 1,
        "both": 1,
        "two_j": 0.4,
        "direct_j": 0.4,
        "arrive": 1,
        "caps": 0,
    }
    with pytest.raises(ValueError):
        compare([row], [dict(row, act=1)])
    assert compare([dict(row, direct=1)], [row])["direct"]["delta"][0] == 1
