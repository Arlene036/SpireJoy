"""Training starts, credit, legal alternatives and control conditions."""

import numpy as np
import pytest


def test_held_out():
    from g81_bank import FIRST, N
    from g83_panel import COUNT, START
    from g83_play import ARMS, TEST, folder

    assert len(set(TEST)) == len(TEST) == 1000
    assert not set(TEST).intersection(range(START, START + COUNT))
    assert not set(TEST).intersection(range(FIRST, FIRST + 2 * N))
    assert folder(ARMS["full"]) == folder(ARMS["off"]) == folder(ARMS["boost"])
    assert {a.horizon for a in ARMS.values()} == {"block"}
    assert folder(ARMS["bare"]) != folder(ARMS["off"])


def test_selfplay_starts():
    import gzip
    import json
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from g83_play import PRE, STEPS, TEST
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


def test_no_leakage():
    from g83_draft import evaluate_choices
    from g83_late import estimate

    y = np.zeros((4, 2, 5))
    y[:2, 0, 0] = 1
    y[2:, 1, 0] = 1
    p = np.array([0.5, 0.5])
    r = evaluate_choices(y, p)
    assert r["policy"]["target"] == 0.5
    assert r["target"]["target"] == -0.5
    d = estimate(y, p, [1, 3])
    assert d["bonus3"][0] == -0.5
    assert d["boss3"][0] == -0.5
    assert d["joint3"][0] == 0
    assert d["boss1"][0] == pytest.approx(-1 / 6)
    with pytest.raises(ValueError):
        evaluate_choices(y[:3], p)


def test_fold_means_and_counts():
    from g83_repeat import independent, means, measure

    y = np.zeros((4, 3, 6))
    y[[0, 2, 3], 0, 0] = 1
    y[[0, 2, 3], 0, 2] = 2
    y[:, 1, 2] = 1
    row = {
        "values": y,
        "options": 3,
        "act": 2,
        "phase": "middle",
        "kinds": [17, 17, 18],
        "opening": 22,
        "at": 101,
    }
    assert means(row)[:, :, 2].tolist() == [[0.05, 0, 0], [0.1, 0, 0]]
    assert np.all(means(dict(row, act=3))[:, :, 2] == 0)
    assert independent([row, row])["wins"] == 6
    assert independent([row, row])["agree_positions"] == 1
    assert measure(row)[1, 0] > 0
    with pytest.raises(ValueError):
        means(dict(row, values=y[:2]))


def test_unchanged_traces_and_combat():
    pytest.importorskip("torch")
    from copy import deepcopy

    from g73_policy import value
    from g83_collect import aggregate
    from g83_policy import training_data

    choices = aggregate(
        [
            {"joy": 0.4, "won": int(a == 2), "acts": a, "cleared": 1, "local": 1}
            for a in (0, 1, 2, 2)
        ]
    )
    root = {"dtype": 10, "branches": [choices]}
    fight = {"dtype": 1, "branches": [{"joy": 0.4}]}
    a = [({"outcomes": {"act": 2}}, [root, fight, {"dtype": 10}])]
    before = deepcopy(a)
    for arm in ("strict", "full", "bare", "win"):
        meta, items = training_data(a, arm)[0]
        b = items[0]["branches"][0]
        assert items[1:] == [fight, {"dtype": 10}]
        assert meta == before[0][0]
        assert value(b, "win" if arm == "win" else "full") == pytest.approx(
            {"strict": 0.45, "win": 0.5, "full": 0.475, "bare": 0.475}[arm]
        )
        assert b["joy"] == pytest.approx(sum(x["joy"] for x in b["streams"]) / 2)
    assert a == before
    a[0][0]["outcomes"]["act"] = 3
    assert training_data(a, "full") == training_data(a, "strict")
    with pytest.raises(ValueError):
        aggregate(choices["streams"][:3])


def test_transfer_does_not_reward_act_three():
    from g83_panel import cross_score

    y = np.zeros((2, 2, 9))
    y[:, 0, 1] = 0.01
    y[:, 1, 5] = 1
    assert cross_score(y, np.zeros((2, 2)))["added"]["change"] == 0
    assert cross_score(y, y[:, :, 5])["added"]["boss"] == 1


def test_reversed_and_censored_evidence():
    from g83_distance import analyze, phase

    y = np.zeros((4, 2, 6))
    y[:2, 0, 2] = 2
    y[2:, 1, 2] = 2
    row = {
        "values": y,
        "act": 2,
        "options": 2,
        "phase": "middle",
        "opening": 7,
        "at": 10,
    }
    r = analyze(row)
    assert r["D_changes"] == 0 and r["D_joint"] == 1
    assert r["D_cross"] == pytest.approx(-r["D_total"])
    assert r["change_D"] == pytest.approx(-0.5)
    assert phase(row, {7: [(5, 2, 25), (11, 2, 27)]}) == "2e"
    assert phase(row, {7: [(9, 2, 26)]}) == "2l"


def test_shared_graph_can_erase_a_rank_change():
    pytest.importorskip("torch")
    from g83_scale import compare

    x = np.array([0.1, 0.0, -5.0])
    y = np.array([0.0, 0.1, -5.0])
    g = np.array([0.6, 0.0, 0.0])
    m = compare(x, y, g, np.array([True, True, False]), np.ones(3))
    assert m["0"]["flip"] == 1
    assert m["1"]["flip"] == 0
    assert m["size"]["hidden"] == 1
    assert m["size"]["exposed"] == 0
    assert m["1"]["target"] == pytest.approx(0)
    assert m["size"]["net"] == pytest.approx(0.2)
