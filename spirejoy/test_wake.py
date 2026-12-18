"""Independent terminal model, instance attribution and negative controls."""

import json
import subprocess
import sys
from copy import deepcopy

import pytest

from joyrm.wake import WIDTHS, WakeRewardModel, delayed, match, packets, recent, thin
from test_ember import observed
from test_rise import fight, run
from wake_rewards import build, verify


def detailed():
    b = json.loads(json.dumps(observed(fight([11, 11]))))
    for _, (*_, a) in b["events"]:
        if a[0] in WIDTHS:
            if a[0] == "finish":
                a.append("A")
            a.append({"power": ["self", None], "hit": ["self", 7, []]}.get(a[0], []))
    return run(b)


def test_end_to_end(tmp_path):
    app = tmp_path / "judge.pyz"
    build(app)
    verify(app)
    g = detailed()
    original = deepcopy(g)
    inputs = [
        {"deck": g["deck"]},
        dict(g, won=False),
        g,
        dict(g, hp=3, gold=9, deck=g["deck"] * 2),
    ]
    out = subprocess.check_output(
        [sys.executable, "-I", "-S", app],
        cwd=tmp_path,
        text=True,
        input="".join(json.dumps(r) + "\n" for r in inputs),
    )
    rows = list(map(json.loads, out.splitlines()))
    assert rows == json.loads(
        json.dumps([WakeRewardModel().evaluate(r) for r in inputs])
    )
    assert g == original
    assert "reward" not in rows[0] and rows[1]["reward"] == 0
    assert rows[2]["version"] == "JoyRM/8"
    assert rows[2]["growth_bonus"] > 0
    assert rows[2]["reward"] == rows[3]["reward"] == rows[2]["ember_reward"]
    with pytest.raises(ValueError, match="telemetry"):
        WakeRewardModel().evaluate(thin(g))


def fixture(other="B", instance=7, extra=False, by=None, second=8):
    events = []

    def add(t, a):
        events.append([len(events), [t, 1, 0, a]])

    add(0, ["begin"])
    for t, k, before, gain, amount in [(1, "A", 0, 6, 6), (2, other, 5, 3, second)]:
        uid = 7 if t == 1 else instance

        def status(n, uid=uid):
            return [["X", uid, n]] if n else []

        add(t, ["play", t, k, False, 0, [[9, status(before)]]])
        add(t, ["power", "X", gain, False, [9, by]])
        add(t, ["finish", t, k, [[9, status(before + gain)]]])
        states = status(amount)
        if extra:
            states.append(["Y", 8, amount])
        add(t, ["hit", 9, 50, 50 - amount, False, [None, amount, states]])
    return {"events": events, "boss": "fixture"}


def measure(b, deck=("A", "B")):
    return delayed(
        b, deck, {"linked_damage": 0, "effective_damage": 100, "productive_turns": 0}
    )


def test_delayed_only_after_support():
    r = measure(fixture())
    assert (r["matched"], r["linked"]) == (14, 8)
    assert r["packets"][0]["sources"] == {"A": 1}
    assert r["packets"][1]["sources"] == {"A": 1, "B": 5}
    assert measure(fixture(other="A"))["linked"] == 0
    assert measure(fixture(second=17))["linked"] == 8
    assert not match(packets(fixture(), {"A", "B"}), 1)
    assert not measure(fixture(), deck=("A",))["linked"]


@pytest.mark.parametrize(
    "kwargs", [{"instance": 10}, {"second": 6}, {"by": 9}, {"extra": True}]
)
def test_abstain(kwargs):
    assert not measure(fixture(**kwargs))["matched"]


def test_effect_cannot_jump_targets_or_come_from_future():
    for j in (6, 8):
        b = fixture()
        if j == 6:
            b["events"][j][1][-1][4][0] = 11
        else:
            b["events"][j][1][-1][1] = 11
        assert not measure(b)["linked"]
    b = fixture()
    b["events"][8][1][-1][5][0] = "self"
    assert not measure(b)["matched"]


def test_old_burn_cannot_sponsor_natural_returns_forever():
    b = {"events": [[i, [i, None, None, []]] for i in range(6)]}

    def returns(first, burn, drawer=None):
        r = {
            "first": first,
            "burn": burn,
            "draw": 4,
            "drawer": drawer,
            "turn": 4,
            "damage": 8,
        }
        return recent(b, {"returns": [r]}, 16)["repeated_damage"]

    assert returns(0, 3) == 8
    assert returns(0, 1) == 0
    assert returns(3, 2) == 0
    assert returns(3, None, 1) == 8


def test_unrelated_stacks_cannot_pay_and_damage_is_capped():
    b = fixture(second=17)
    b["events"][8][1][-1][2:4] = [2, -15]
    r = measure(b)
    assert r["linked"] == 2
    assert r["matched"] == 8
    assert r["packets"][1]["amount"] == 17
    b = fixture()
    b["events"][6][1][-1][2] = 4
    assert not measure(b)["linked"]


def test_relabeling_does_not_change_payment():
    b = fixture()
    for _, (*_, a) in b["events"]:
        if a[0] in {"play", "finish"}:
            a[2] += "X"
            for _, states in a[-1]:
                for state in states:
                    state[0] = "Z"
        elif a[0] == "hit":
            a[-1][-1][0][0] = "Z"
        elif a[0] == "power":
            a[1] = "Z"
    assert measure(b, ("AX", "BX"))["score"] == measure(fixture())["score"]


def test_cross_boss_diagnostic_needs_same_pair():
    from wake_routes import routes

    def fight(k, a, b):
        return {
            "packets": [
                {"kind": k, "sources": {a: 1, b: 2}, "turn": 1, "supported": 25}
            ]
        }

    first = fight("status", "one", "two")

    def amount(second):
        return routes(
            {
                "fights": [{"effective_damage": 100}, {"effective_damage": 25}],
                "delayed": [first, second],
            }
        )

    assert amount(fight("status", "two", "one")) == 0.5
    assert amount(fight("other", "one", "two")) == 0
    assert amount(fight("status", "one", "three")) == 0


def test_movement_does_not_require_reversal():
    import numpy as np

    from wake_transfer import compare

    old = np.ones((3, 4))
    new = old.copy()
    new[:, 0] = 0.25
    a = [3.0, 2.0, 1.0, 0.0]
    b = [2.5, 2.0, 1.0, 0.0]
    result = compare(old, new, a, b)
    assert result["resolved"] == result["resolved_moved"] == 3
    assert not result["changed"] and not result["resolved_crossed"]
