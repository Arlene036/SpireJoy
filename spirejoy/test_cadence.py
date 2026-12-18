"""Only useful transfers or verified fast returns can earn flow credit."""

import json

import pytest

import cadence_rewards as rm
from joyrm.cadence import CadenceRewardModel, payment, rhythm
from test_braid import growth_game


def battle(events, total=100):
    rows = [[0, [1, 3, 0, ["begin"]]]]
    for t, actions in events:
        for a in actions:
            rows.append([len(rows), [t, 3, 0, a]])
    return rhythm({"boss": "case", "events": rows}, {"A", "B", "C"}, total)


def attack(uid=1, key="A", damage=10):
    return [["play", uid, key, False], ["hit", 0, damage, 0, True], ["finish", uid]]


def test_return_with_empty_turns():
    combo = [["draw", 1, "A", True], *attack()]
    f = battle([(1, combo), (2, combo), (3, combo)])
    assert f["redraw"]["sustained"]
    assert len(f["rapid"]) == 2 and f["redraw"]["damage"] == 20
    assert f["redraw"]["draws"] == f["redraw"]["used"] == 2
    assert f["redraw"]["score"] == pytest.approx((0.6 * 2 / 3) ** 0.5)
    assert battle([(1, combo), (2, combo), (3, combo), (8, [["enemy"]])]) == f
    assert battle([(1, combo), (3, combo)])["rapid"] == []


@pytest.mark.parametrize(
    "actions",
    [
        [["draw", 2, "A", False], *attack(2)],
        attack(),
        [["draw", 1, "A", False], ["discard", 1, "A"], *attack()],
        [["gen", 1, "A", "hand", False], ["draw", 1, "A", True], *attack()],
        [["burn", 1, "A"], ["draw", 1, "A", True], *attack()],
        [["draw", 1, "B", True], *attack(key="B")],
        [["draw", 1, "A", True], *attack(damage=0)],
    ],
)
def test_false_returns(actions):
    f = battle([(1, [*attack(), *actions])])
    assert not f["rapid"] and f["redraw"]["score"] == 0


def test_transfer_and_return_can_share_a_sink():
    line = [
        ["play", 1, "A", False],
        ["draw", 2, "B", False],
        ["finish", 1],
        ["play", 2, "B", False],
        ["draw", 3, "C", False],
        ["finish", 2],
        *attack(3, "C"),
    ]
    f = battle([(1, [*line, ["draw", 1, "A", True], *line])])
    assert f["relay"]["damage"] == 20 and f["redraw"]["damage"] == 10
    assert len(f["settlements"]) == 2 and len(f["settlements"][1]["returns"]) == 3
    assert sum(x["amount"] for x in f["settlements"]) == 20
    line[1][3] = True
    assert battle([(1, line)])["relay"]["score"] == 0


def test_resource_path_without_damage():
    block = [["play", 1, "A", False], ["block", 2], ["finish", 1], ["incoming", 2]]
    # Correct the observed shield so both blocks can be spent.
    events = [["begin"], *block, ["draw", 1, "A", True], *block]
    rows = [[i, [1, 3, 2 if a[0] == "block" else 0, a]] for i, a in enumerate(events)]
    f = rhythm({"boss": "case", "events": rows}, {"A"}, 10)
    assert len(f["rapid"]) == 1
    assert f["redraw"]["score"] == 0


def test_isolated_reward(tmp_path, monkeypatch):
    monkeypatch.setattr(rm, "ROOT", tmp_path)
    monkeypatch.setattr(rm, "PACKAGE", tmp_path / "standalone.pyz")
    rm.build()
    g = growth_game()
    cases = [
        {"deck": g["deck"]},
        dict(g, won=False),
        g,
        dict(g, hp=1, deck=g["deck"] * 2),
    ]
    judge = CadenceRewardModel()
    result = rm.isolated(cases)
    assert result == json.loads(json.dumps([judge.evaluate(x) for x in cases]))
    assert {x["version"] for x in result} == {"JoyRM/12"}
    assert "reward" not in result[0] and result[1]["reward"] == 0
    assert result[2]["reward"] == result[3]["reward"]
    assert result[2]["joy"] >= result[2]["cohort_joy"]
    assert payment(0, 0, 0) == (0, 0.1)
    assert payment(1, 1, 1) == (1, 1)
    with pytest.raises(ValueError):
        payment(0.5, 1, 2)


def test_coverage_is_a_separate_diagnostic():
    from cadence_coverage import classify
    from cadence_credit import rescore

    r = CadenceRewardModel().evaluate(growth_game())
    assert rescore(r) == r["reward"]
    assert rescore(r, "S") < r["reward"]
    # A rapid return and a small cycle can occur on separate plays.
    a = {
        "returns": [{"play": 2, "extra": True}],
        "at_eight": {"pool": 5},
        "sustained": False,
        "conversion": {"paid": [{"play": 2, "extra": True}]},
    }
    f = {"redraw": {"score": 0.5, "nodes": [1]}, "relay": {"score": 0.4}}
    assert classify(f, a)["cycle"] and not classify(f, a)["captured"]
    f["redraw"]["nodes"] = [2]
    assert classify(f, a)["captured"]
    f["relay"]["score"] = 0.8
    assert classify(f, a)["cycle"] and not classify(f, a)["captured"]
