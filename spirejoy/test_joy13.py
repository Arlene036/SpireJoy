"""Pay the strongest style once. A deck alone cannot receive any credit."""

import json
from copy import deepcopy

import pytest

import joy13_rewards as rm
from joyrm.joy13 import STYLES, Joy13RewardModel, combine, payment, strength_delta
from test_braid import growth_game


def fixture():
    g = growth_game()
    for b in g["bosses"].values():
        b.update(
            original=[1, 2],
            zones=[[1, 1, [[1, 2], [], [], [], []]]],
            buckets=[[2, 0, 0, 0, 0] for _ in b["events"]],
        )
    return g


def test_payment():
    no = dict.fromkeys(STYLES, 0.0)
    q = payment(0.8, 0.2, 0.6, 0.5, 0.3, no)
    assert q["P"] == pytest.approx(0.57)
    assert q["general"] == pytest.approx(0.485)
    assert q["reward"] == pytest.approx(0.1 + 0.9 * 0.485**2)
    for k in STYLES:
        values = dict(no)
        values[k] = 0.5
        assert payment(0.8, 0.2, 0.6, 0.5, 0.3, values)["joy"] == pytest.approx(0.56)
    assert payment(0.8, 0.2, 0.6, 0.5, 0.3, dict.fromkeys(STYLES, 0.5))[
        "joy"
    ] == pytest.approx(0.56)
    assert payment(1, 1, 1, 1, 1, dict.fromkeys(STYLES, 1.0))["reward"] == 1
    with pytest.raises(ValueError):
        payment(1, 1, 1, 1, 1, {})


def test_stable_mechanisms():
    f = {
        "mass": {"a": 0.5},
        "output": 0.5,
        "engine": 0.5,
        "conversion": 0.2,
        "reuse": 0.3,
        "styles": dict.fromkeys(STYLES, 0.0),
    }
    g = dict(f, mass={"b": 0.5})
    assert combine([f, g])["realization"] == 0
    assert combine([f, f])["realization"] == 0.5
    assert combine(
        [dict(f, friction=1, continuity=0, off_axis=1, conversion_old=1), g]
    ) == combine([f, g])


def test_isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(rm, "ROOT", tmp_path)
    monkeypatch.setattr(rm, "PACKAGE", tmp_path / "rm.pyz")
    rm.build()
    g = fixture()
    cases = [
        {"deck": g["deck"]},
        dict(g, won=False),
        g,
        dict(g, hp=1, deck=2 * g["deck"]),
    ]
    prev = deepcopy(cases)
    judge = Joy13RewardModel()
    rows = rm.isolated(cases)
    assert "reward" not in rows[0] and rows[1]["reward"] == 0
    assert rows[2]["reward"] == rows[3]["reward"]
    assert rows[2]["rule13"]["styles"]["strength"] == 0
    assert rows == json.loads(json.dumps([judge.evaluate(x) for x in cases]))
    assert prev == cases
    with pytest.raises(ValueError, match="zone"):
        judge.evaluate(growth_game())


def test_change_needs_a_matched_hit():
    actions = [["begin"]]
    for amount in [6, 14]:
        actions.extend(
            [
                ["play", 2, "A", False],
                ["hit", 2, 25, 25 - amount, True, ["self", amount, []]],
                ["finish", 2],
            ]
        )
    b = {
        "events": [[i, [1, 3, 0, a]] for i, a in enumerate(actions)],
        "strength": [0, 0, 0, 0, 5, 5, 5],
    }
    grant = {"hits": [{"play": 4, "hit": 5, "amount": 4, "damage": 14}]}
    assert strength_delta(b, grant) == {5: 4}
    assert not strength_delta(b, {"hits": []})
    actions[5][-1][-1] = [["Different", 77, 2]]
    assert not strength_delta(b, grant)


def fight(actions, catalog=None):
    from joyrm.cadence import rhythm
    from joyrm.joy13 import evidence

    seq = [["begin"], *actions]
    b = {
        "boss": "fixture",
        "events": [[i, [1, 3, 0, a]] for i, a in enumerate(seq)],
        "strength": [0] * len(seq),
        "observed": [[[], []] for a in seq],
        "buckets": [[3, 0, 0, 0, 0] for a in seq],
        "zones": [[1, 1, [[1, 2, 3], [], [], [], []]]],
        "original": [1, 3],
    }
    window = rhythm(b, {"A", "B", "C"}, 100)
    return b, evidence(b, 100, {"hits": []}, {"packets": []}, window, catalog or {})


def test_compression_requires_payoff():
    start = [["play", 1, "A", False], ["burn", 1, "A"], ["burn", 2, "B"], ["finish", 1]]
    play = [
        ["draw", 3, "C", False],
        ["play", 3, "C", False],
        ["hit", 1, 60, 20, True, ["self", 40, []]],
        ["finish", 3],
    ]
    _, a = fight([*start, *play])
    assert a["active"] == 1 and a["styles"]["exhaust_cycle"] == 0
    _, b = fight([*start, *play, *play])
    assert b["replayed_after"] == 1 and b["used_after"] == 2
    assert b["compression_score"] == pytest.approx((1 / 9) ** (1 / 3))
    assert b["reuse"] > 0


def test_automatic_discard_can_fund_a_later_hit():
    from joy13_support import support

    line = [
        ["play", 1, "A", False],
        ["discard", 2, "B"],
        ["finish", 1],
        ["play", 2, "B", True],
        ["draw", 3, "C", False],
        ["finish", 2],
        ["play", 3, "C", False],
        ["hit", 1, 45, 5, True, ["self", 40, []]],
        ["finish", 3],
    ]
    catalog = {"B": [["on_discard"]]}
    b, r = fight(line, catalog)
    assert r["sly"]["linked"] == 40 and r["sly"]["paid"] == 1
    assert r["styles"]["sly_cycle"] > 0
    audit = support(b, r, catalog)
    assert audit["via_only"] == audit["support_with_downstream_hit"] == 1
    assert not audit["direct"]
    line[4][3] = True
    assert fight(line, catalog)[1]["styles"]["sly_cycle"] == 0


def test_three_matched_policies_report_identical_denominators():
    from joy13_report import CONTROL, LABELS, OUT

    data = json.loads(OUT.read_text())
    old = json.loads(CONTROL.read_text())
    assert data["counts"]["Silent"]["auto"] == data["support"]["reachable"]
    assert sum(c["episodes"] for c in data["counts"].values()) == 2464
    assert data["actors"]["cadence"] == old["actors"]["cadence"]
    assert data["actors"]["binary"] == old["actors"]["binary"]
    for panel in ("dev", "fresh"):
        assert data[panel]["first"] == old[panel]["first"]
        for k in LABELS:
            r = data[panel]["stats"][k]
            total = r["overall"]
            assert total["starts"] == 2 * data[panel]["count"]
            for key in ("starts", "wins", "high"):
                assert total[key] == r["Silent"][key] + r["Ironclad"][key]
                if k != "joy13":
                    assert total[key] == old[panel]["stats"][k]["overall"][key]
            assert 0 <= total["high"] <= total["wins"] <= total["starts"]
            assert sum(total["leading"].values()) == total["wins"]
            assert total["counts"]["attributed"] <= total["counts"]["damage"]
            assert (
                0.1 * total["wins"]
                <= total["reward"] * total["starts"]
                <= total["wins"]
            )
