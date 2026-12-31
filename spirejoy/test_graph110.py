from copy import deepcopy

import pytest

torch = pytest.importorskip("torch")

from g110_bank import TEST, jobs, rank
from g110_hold import ARMS, points, summarize, tasks
from g110_plan import consistency, pool, winner
from g110_play import ARMS as LIVE
from g110_play import folder


def match(a, b):
    return [[list(a), list(b)] for _ in range(2)]


def test_paired_sign_and_permutations():
    trial = match((0, 1, 1), (0, 0, 0))
    trial[1][0][2] = 1 / 3
    assert consistency(trial) == (0, 1, 1 / 3)
    assert consistency([r[::-1] for r in trial]) == (0, 1, 1 / 3)
    trial[1].reverse()
    assert consistency(trial) == (0, 0, 0)
    assert winner([trial] * 3) == 0
    trial[0][0][1] = None
    assert consistency(trial) == (-1, -1, -1)


def test_order_and_censoring():
    same = match((0, 0, 0), (0, 0, 0))
    later = match((0, 1, 1), (0, 1, 1 / 3))
    clear = match((0, 1, 1 / 3), (0, 0, 0))
    win = match((1, 1, 1), (0, 1, 1))
    assert winner([same, later, clear]) == 2
    assert winner([clear, win, win]) == 1
    for m in [same[:1], [same[0], same[1][:1]], match((2, 1, 1), (0, 1, 1))]:
        with pytest.raises(ValueError):
            consistency(m)
    with pytest.raises(ValueError):
        winner([same])


def test_no_overlap_or_checkpoint_swap():
    train = {n for _, n in jobs(False)}
    held = {n for _, n in jobs(True)}
    assert len(train) == 48 and len(held) == 24 and len(set(TEST)) == 1000
    assert len(train | held | set(TEST)) == 1072
    assert folder(LIVE["parent"]).name == "step152"
    assert folder(LIVE["off"]) == folder(LIVE["full"]) == folder(LIVE["boost"])
    assert folder(LIVE["local"]).name == "step176"
    a = {"won": 0, "acts": 3, "floor": 46, "joy": 1}
    assert rank(a) < rank(dict(a, won=1, joy=0))
    assert rank(dict(a, acts=2)) < rank(dict(a, joy=0))


def test_prefix_freezes_only_past():
    a = [
        [10, 0, 3],
        [10, 2, 3],
        [1, 1, 2],
        [2, 0, 1],
        [1, 2, 3],
        [1, 1, 2],
        [1, 1, 2],
        [1, 0, 1],
    ]
    p = {
        "actions": a,
        "gates": [[0, 1, 15, None, None], [2, 2, 17, 0, "room"], [7, 2, 18, 1, "boss"]],
    }
    r = {"best": p, "hero": "Silent", "opening": 100}
    assert {k: len(c) for k, c, _, _ in points(p)} == {
        "draft": 1,
        "first": 2,
        "late": 6,
    }
    assert pool([r], "Silent", 2, True)[0][1] == [("room", [2, 4, 5, 6])]
    prev = deepcopy(tasks([r]))
    p["actions"][-1][1] = 1
    assert prev == tasks([r])
    p["gates"][1][1] = 1
    assert not points(p)


def test_openings_are_the_unit():
    data = {
        k: {("Silent", s, "first"): [[0] * 8 for _ in range(5)] for s in [1, 2]}
        for k in ARMS
    }
    for item in data["full"]["Silent", 2, "first"]:
        item[2] = 1
    u = summarize(data, "Silent", "first")
    assert u["runs"] == 10 and u["openings"] == 2
    assert u["paired"]["full-local"]["clear1"] == [0.5, 0.0, 1.0]


def test_frozen_pair_retest():
    from g110_recheck import validate

    x = match((0, 1, 1), (0, 0, 0))
    y = deepcopy(x)
    y[1].reverse()
    assert validate(x, x + y).tolist() == [0, 0.5, 0.5]
    y[0][0][1] = None
    assert validate(x, x + y) is None
    with pytest.raises(ValueError):
        validate(x, x)


def test_uniform_pair_size():
    from g110_pairs import ratio

    a = [[0, 1, 1], [0, 0, 0], [0, 0, 0], [0, 0, 0]]
    assert ratio(a, a) == 0.5
    assert ratio(a, list(reversed(a))) == 0
    a[2][1] = None
    assert ratio(a, a) is None


def test_held_disagreement_uses_run_win():
    from g110_conflict import compare

    loss = [0, 0.8, 0, 0, 0, 0.6, 1, 0]
    clear = [0, 0.4, 1, 0, 0, 0.2, 1, 0]
    won = [1, 0.1, 1, 1, 1, 0.1, 1, 1]
    cap = [0, 0, 0, 0, 0, 0, 0, 0]
    assert compare([clear, won, cap]) is None
    r = compare([clear, loss, won, cap])
    assert r["pairs"] == 2 and r["worse"] == 0.5 and r["either_won"] == 0.5


def test_one_encounter_back():
    from g110_earlier import earlier

    a = [[10, 0, 2]] + [[1, 0, 2]] * 7
    g = [[0, 1, 14, None, None], [1, 2, 19, 1, "x"], [4, 2, 20, 2, "y"]]
    assert earlier({"actions": a, "gates": g}) == ("first", a[:1], 2, 19)
    g[1][1] = 1
    assert earlier({"actions": a, "gates": g}) is None


def test_attribution_averages_both_orders():
    import numpy as np

    from g110_graph import decomposition

    x = np.zeros((4, 10))
    x[:, 0] = [0.2, 0.2, 0.8, 2]
    r = decomposition([0.0, 0.0, 0.0, 0.0], x, [1, 1, 1, 0], [1, 1, 0, 0])
    assert r["higher_rival"] and r["own"] > 0 > r["other"] and r["lower"]
    assert r["without"] == pytest.approx(0.5)
    assert r["own"] + r["other"] == pytest.approx(r["with_all"] - 0.5)
    x[3] = 0
    q = decomposition([0.0, 0.0, 0.0, 0.0], x, [1, 1, 1, 0], [1, 1, 0, 0])
    assert r == q
