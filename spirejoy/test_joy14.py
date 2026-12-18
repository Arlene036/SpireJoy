"""Only downstream effects pay. The evaluator must work without actor weights."""

import json
from copy import deepcopy

import pytest

import joy14_rewards as rm
from joyrm.joy14 import Joy14RewardModel, credit
from test_joy13 import fixture


def case(effects, eligible=1, attributed=0, delayed=None):
    events = [[0, [1, 3, 0, ["begin"]]]]
    shield = 0
    for i, a in enumerate(effects, 1):
        if a[0] == "block":
            shield += a[1]
        if a[0] == "incoming":
            shield = max(0, shield - a[1])
        events.append([i, [1, 3, shield, a]])
    b = {
        "events": events,
        "original": [1, 3],
        "boss": "fixture",
        "observed": [[None, []] for _ in events],
        "strength": [0] * len(events),
    }
    before = {
        "damage": 100,
        "attributed": attributed,
        "compression_score": 0,
        "active": 0,
        "sly": {"eligible": eligible},
    }
    return credit(
        b,
        before,
        {"hits": []},
        {"packets": delayed or []},
        {"rapid": []},
        {"B": [["on_discard"]]},
    )


DISCARD = [
    ["play", 1, "A", False],
    ["discard", 2, "B"],
    ["finish", 1],
    ["play", 2, "B", True],
]
HIT = ["hit", 1, 50, 10, True, ["self", 40, []]]


def test_block_must_be_consumed_only_once():
    stack = [*DISCARD, ["block", 6], ["block", 6], ["block", 6], ["finish", 2]]
    unused = case(stack)
    assert unused["conversion"] == unused["styles"]["sly_cycle"] == 0
    paid = case([*stack, ["incoming", 18]])
    assert paid["flow"]["paid"] == paid["flow"]["via"] == paid["flow"]["outcomes"] == 1
    assert paid["flow"]["impact"] == paid["flow"]["block"] == 18
    assert paid["flow"]["budget"] == 118
    assert paid["conversion"] == pytest.approx((18 / 118) ** 0.5)
    assert paid["output"] == 0 and paid["styles"]["sly_cycle"] > 0
    partial = case([*stack, ["incoming", 9]])
    assert partial["flow"]["impact"] == 9
    large = case([*DISCARD, ["block", 600], ["finish", 2], ["incoming", 600]])
    assert large["flow"]["impact"] == 50 and large["flow"]["budget"] == 150


def test_delayed_receipt_no_double_count():
    line = [*DISCARD, ["finish", 2], ["finish_turn"]]
    packet = {
        "sources": {"p": 4},
        "supported": 20,
        "kind": "Poison",
        "index": 6,
        "turn": 1,
    }
    r = case(line, attributed=20, delayed=[packet])
    assert r["flow"]["automatic"] == {"poison": 20}
    assert r["mass"] == {"discard": 0.1, "poison": 0.1}
    assert r["flow"]["paid"] == 1
    with pytest.raises(ValueError, match="repeated"):
        case(line, attributed=40, delayed=[packet, packet])


def test_generated_attack_needs_additional_evidence():
    blade = [
        ["play", 1, "A", False],
        ["gen", 4, "SHIV", "hand", True],
        ["finish", 1],
        ["play", 4, "SHIV", False],
        HIT,
        ["finish", 4],
    ]
    single = case(blade, attributed=40)
    assert single["styles"]["shiv"] == single["conversion"] == 0
    multi = case(
        [["play", 3, "C", False], ["draw", 1, "A", False], ["finish", 3], *blade],
        attributed=40,
    )
    assert multi["styles"]["shiv"] > 0 and multi["conversion"] > 0
    assert multi["styles"]["burst"] == pytest.approx(0.3)


def test_no_pay_for_spare_draw():
    actions = [*DISCARD, ["draw", 3, "C", False], ["finish", 2]]
    assert case(actions)["flow"]["paid"] == 0
    follow = [["play", 3, "C", False], HIT, ["finish", 3]]
    assert case([*actions, *follow], attributed=40)["flow"]["paid"] == 1
    actions[4][-1] = True
    assert case([*actions, *follow], attributed=40)["flow"]["paid"] == 0


def test_isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(rm, "ROOT", tmp_path)
    monkeypatch.setattr(rm, "PACKAGE", tmp_path / "judge.pyz")
    rm.build()
    g = fixture()
    cases = [dict(g, won=False), g, dict(g, deck=2 * g["deck"], hp=1, skips=40)]
    prev = deepcopy(cases)
    judge = Joy14RewardModel()
    rows = rm.isolated(cases)
    assert rows[0]["reward"] == 0
    assert rows[1]["reward"] == rows[2]["reward"] == rows[1]["rule14"]["reward"]
    assert rows[1]["previous_reward"] == rows[1]["rule13"]["reward"]
    assert rows == json.loads(json.dumps([judge.evaluate(x) for x in cases]))
    assert prev == cases


def test_shapley_finds_a_single_term():
    from joy14_attribution import FULL, changes

    result = changes({i: float(i & 1) for i in range(FULL + 1)})
    assert result["output"] == sum(result.values()) == 1


def test_fit_uses_other_openings_only():
    import numpy as np

    from joy14_prior import refit

    x = np.arange(24, dtype=float).reshape(3, 4, 2)
    z = x[:, :, 0]
    y = np.zeros((3, 4, 4))
    first = refit(x, z, y, [0, 1], [2])
    y[2] = np.nan
    assert np.array_equal(first, refit(x, z, y, [0, 1], [2]))
    assert np.allclose(first[:, 0] - first[:, 2], z[[2]])
    assert np.allclose(first[:, 2], 0)


def test_one_step_diagnostic_needs_recurrence():
    from joy14_recurrence import missed, restore
    from test_joy13 import fight

    seq = [
        ["play", 1, "A", False],
        ["gen", 4, "SHIV", "hand", True],
        ["finish", 1],
        ["play", 4, "SHIV", False],
        HIT,
        ["finish", 4],
    ]
    b, _ = fight(seq)
    r = case(seq, attributed=40)
    gap = missed(b, {})
    assert gap == {1: 40}
    assert restore(r, gap, 2)["conversion"] == 0
    assert restore(r, gap, 1)["conversion"] == pytest.approx(0.4**0.5)
    assert restore(r, {1: 40, 2: 20}, 2)["conversion"] == pytest.approx(0.6**0.5)


def test_three_matched_policies_report_identical_denominators():
    from joy14_report import CONTROL, LABELS, OUT

    data = json.loads(OUT.read_text())
    old = json.loads(CONTROL.read_text())
    f = data["forks"]
    assert sum(q["menus"] for q in f["summary"].values()) == 160
    assert sum(r["streams"] for h in f["options"].values() for r in h.values()) == 2208
    for h in ("Ironclad", "Silent"):
        attr = data["attribution"][h]
        assert sum(attr["change"].values()) == pytest.approx(attr["to"] - attr["from"])
        assert data["prior"][h]["n"] == 80
    for k in LABELS:
        assert data["actors"][k][-1] == f["weights"][k]
    assert sum(c["episodes"] for c in data["counts"].values()) == 2464
    assert data["actors"]["joy13"] == old["actors"]["joy13"]
    assert data["actors"]["binary"] == old["actors"]["binary"]
    for panel in ("dev", "fresh"):
        assert data[panel]["first"] == old[panel]["first"]
        for k in LABELS:
            r = data[panel]["stats"][k]
            total = r["overall"]
            assert total["starts"] == 2 * data[panel]["count"]
            for key in ("starts", "wins", "high"):
                assert total[key] == r["Silent"][key] + r["Ironclad"][key]
                if k != "joy14":
                    assert total[key] == old[panel]["stats"][k]["overall"][key]
            assert 0 <= total["high"] <= total["wins"] <= total["starts"]
            assert sum(total["leading"].values()) == total["wins"]
            assert total["counts"]["attributed"] <= total["counts"]["damage"]
            assert (
                0.1 * total["wins"]
                <= total["reward"] * total["starts"]
                <= total["wins"]
            )


def test_pairing_preserves_character_blocks(monkeypatch):
    import joy14_report as summary

    monkeypatch.setattr(
        summary.trial, "PANELS", {"first": range(10, 14), "next": range(14, 18)}
    )
    entries = {}
    for p in summary.trial.PANELS:
        for label in ("binary", "joy14"):
            entries[label, p] = (
                None,
                {
                    h: [
                        {
                            "wins": 1,
                            "high": int((label == "joy14") == (h == "Silent")),
                            "reward": 0.1,
                        }
                        for _ in range(4)
                    ]
                    for h in summary.ROLES
                },
                None,
            )
    assert summary.pooled(entries, "binary") == {
        key: [0.0, 0.0, 0.0] for key in ("wins", "share", "overall", "reward")
    }
    monkeypatch.setitem(summary.trial.PANELS, "next", range(13, 17))
    with pytest.raises(ValueError, match="overlapping"):
        summary.pooled(entries, "binary")


def test_gap_between_exhaustion_and_actual_reuse():
    from joy14_report import fight_view
    from mesh_loop import inspect
    from test_joy13 import fight

    b, f = fight([["play", 1, "A", False], ["burn", 2, "B"], ["finish", 1]])
    result = inspect(b)
    display = fight_view(f, result)
    assert display["pool"]["burns"] == 1 and display["pool"]["returns"] == []
    assert display["compression_score"] == 0


def test_renaming_cards_preserves_functional_credit():
    line = [*DISCARD, HIT, ["finish", 2]]
    changed = [["play", 1, "XYZ", False], *line[1:]]
    assert case(line, attributed=40) == case(changed, attributed=40)
    with pytest.raises(ValueError, match="triggers"):
        case(line, eligible=0, attributed=40)
