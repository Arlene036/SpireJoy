"""Verify the terminal rule, and ensure the loop observer cannot change its output."""

import json
from copy import deepcopy

import pytest

import mesh_rewards as rm
from joyrm.mesh import MeshRewardModel, friction, openings, payment, shared
from joyrm.realized import timeline
from mesh_loop import inspect, summarize
from test_braid import growth_game


def test_zip_and_zero_payment(tmp_path, monkeypatch):
    monkeypatch.setattr(rm, "PACKAGE", tmp_path / "score.pyz")
    monkeypatch.setattr(rm, "ROOT", tmp_path)
    rm.build()
    g = growth_game()
    games = [dict(g, won=False), g, dict(g, hp=1, deck=2 * g["deck"])]
    before = deepcopy(games)
    judge = MeshRewardModel()
    result = rm.isolated(games)
    assert json.loads(json.dumps([judge.evaluate(x) for x in games])) == result
    assert games == before
    assert all(r["version"] == "JoyRM/11" for r in result)
    assert result[0]["reward"] == 0
    assert result[1]["reward"] == result[2]["reward"]
    assert result[1]["continuity"] > 0


def test_pair_intersection_and_bounded_final():
    shared_pairs, x = shared(
        [
            {"weights": [["A", "B", 0.6], ["B", "C", 0.4]]},
            {"weights": [["A", "B", 0.25], ["C", "D", 0.75]]},
        ]
    )
    assert x == 0.5 and len(shared_pairs) == 1
    assert payment(1, 1, 0) == (1, 1)
    assert payment(0, 0, 1) == (0, 0.1)
    assert payment(1, 1, 1)[0] == 0.7
    with pytest.raises(ValueError):
        payment(1, 1, -0.1)


def events(seq):
    return [[i, [t, 3, 0, a]] for i, (t, a) in enumerate(seq)]


def test_follow_opening_copy():
    b = {
        "events": events(
            [
                (1, ["begin"]),
                (1, ["draw", 1, "A", True]),
                (1, ["draw", 2, "A", True]),
                (1, ["draw", 3, "C", True]),
                (1, ["gen", 4, "A", "hand", False]),
                (1, ["draw", 4, "A", True]),
                (2, ["play", 1, "A", False]),
                (2, ["discard", 3, "C"]),
                (2, ["finish", 1]),
                (3, ["draw", 2, "A", True]),
            ]
        )
    }
    rows = openings(b, timeline(b)[1], {"A", "C"})
    assert [x["result"] for x in rows] == ["play", "idle", "discard"]
    assert rows[0]["later"]
    f = {"opening": rows}
    misses, d = friction([f, f])
    assert d == pytest.approx(0.2) and misses[0]["weight"] == 0.5
    assert friction([f, f], {"A"}) == ([], 0)
    assert friction([f, {"opening": []}]) == ([], 0)


def example(extra=True, damage=True, other=2):
    e = events(
        [
            (1, ["begin"]),
            (1, ["play", 1, "B", False]),
            (1, ["burn", 9, "C"]),
            (1, ["finish", 1]),
            (1, ["play", 2, "A", False]),
            (1, ["hit", 0, 10, 5, True]),
            (1, ["finish", 2]),
            (2, ["draw", other, "A", not extra]),
            (2, ["play", other, "A", False]),
            (2, ["hit", 0, 10, 5, damage]),
            (2, ["finish", other]),
            (0, ["power"]),
        ]
    )
    return {
        "boss": "example",
        "events": e,
        "original": [1, 9],
        "buckets": [[2, 7, 0, 0, 0]] * 2 + [[1, 6, 1, 0, 1]] * 9 + [[0] * 5],
        "zones": [
            [1, 1, [[1, 2], [3, 4, 5, 6, 7, 8, 9], [], [], []]],
            [3, 1, [[2], [3, 4, 5, 6, 7, 8], [], [1], [9]]],
            [4, 1, [[2], [3, 4, 5, 6, 7, 8], [1], [], [9]]],
            [8, 2, [[2], [1, 3, 4, 5, 6, 7, 8], [], [], [9]]],
        ],
    }


def test_uid_cycle_and_next_setup():
    r = inspect(example())
    assert r["cycle"] and not r["sustained"]
    assert r["original_burn"] == r["burn"] == 1
    assert r["at_eight"]["at"] == 4
    assert r["closing"] == r["last"]["pool"] == 8
    assert r["conversion"]["signal"] > 0
    assert summarize([r])["cycle"] == 1
    for b in (example(extra=False), example(damage=False), example(other=3)):
        row = inspect(b)
        assert not row["cycle"] and not row["conversion"]["signal"]


def test_transient_expansion_and_corrupt_boundaries():
    b = example()
    b["buckets"][6] = [1, 6, 2, 0, 1]
    assert not inspect(b)["cycle"]
    b["zones"][0][2][1].append(1)
    with pytest.raises(ValueError, match="decision"):
        inspect(b)
    b["buckets"].pop()
    with pytest.raises(ValueError, match="zone"):
        inspect(b)
