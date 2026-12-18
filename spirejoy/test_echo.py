"""Synthetic event ledgers, independent receipts and alignment with the previous judge."""

import json
import subprocess
import sys
from copy import deepcopy

import pytest

from echo_eval import compare
from echo_rewards import build, verify
from joyrm.echo import EchoRewardModel, delayed, observations
from joyrm.rise import RiseRewardModel
from test_realized import HIT, play


def staged(grant=False):
    events = []
    levels = []
    observed = []

    def add(turn, level, rows, uid=0):
        for row in rows:
            events.append([len(events), [turn, 0, 0, row]])
            observed.append(
                ["self" if row[0] == "flash" else None, [uid] if uid else []]
            )
            levels.append(level)

    add(0, 0, [["begin"]])
    add(1, 0, [["draw", 1, "DEFEND_IRONCLAD", True]])
    # The arbitrary fixture keys have no effect-specific role in the new matching code.
    add(1, 0, play(1, "DEFEND_IRONCLAD", ["power", "Example", 1, True]))
    if grant:
        add(1, 0, play(2, "TWIN_STRIKE", HIT))
        add(1, 0, [["flash", "Example"]])
        add(2, 0, [["draw", 2, "TWIN_STRIKE", True]], 2)
        add(
            2,
            0,
            play(
                3,
                "INFLAME",
                ["discard", 2, "TWIN_STRIKE"],
                *play(2, "TWIN_STRIKE", ["block", 4], auto=True),
            ),
            2,
        )
    else:
        for t in (2, 3):
            add(t, 2 * (t - 2), [["flash", "Example"], ["power", "Strength", 2, True]])
            add(t, 2 * (t - 1), play(2, "TWIN_STRIKE", HIT, HIT))
    b = {
        "boss": "fixture",
        "events": events,
        "strength": levels,
        "observed": observed,
        "opening_index": 1,
    }
    return {
        "deck": ["DEFEND_IRONCLAD", "TWIN_STRIKE", "INFLAME"],
        "won": True,
        "bosses": {"a": b, "b": deepcopy(b)},
    }


def test_growing_and_slow():
    g = staged()
    r = EchoRewardModel().evaluate(g)
    assert r["realized"] == 1 and r["credited"] == "delayed_growth"
    assert r["prior_reward"] == RiseRewardModel().evaluate(g)["reward"]
    assert r["prior_realized"] == 0
    assert all(len(x) == 2 for x in r["matches"][0]["proofs"])
    for b in g["bosses"].values():
        b["strength"][-1] = 0
    assert not list(delayed(g))


@pytest.mark.parametrize(
    "change",
    [
        "owner",
        "replaced",
        "wrong_card",
        "wrong_status",
        "late",
        "one_turn",
        "no_gain",
        "generated",
    ],
)
def test_no_growth_shortcuts(change):
    g = staged()
    for b in g["bosses"].values():
        e = b["events"]
        if change == "owner":
            b["observed"][5][0] = 2
        elif change == "replaced":
            b["strength"][7] = 0
        elif change == "wrong_card":
            g["deck"] = ["TWIN_STRIKE"]
        elif change == "wrong_status":
            e[5][1][3][1] = "Unrelated"
        elif change == "late":
            for _, x in e[11:]:
                x[0] = 7
        elif change == "one_turn":
            for _, x in e[11:]:
                x[0] = 2
        elif change == "no_gain":
            e[6][1][3][2] = 0
        else:
            e[1][1][3] = ["gen", 1, "DEFEND_IRONCLAD", "hand", True]
    assert not list(delayed(g))


def test_observed_new_ability_discard_and_block_without_energy():
    g = staged(True)
    (d,) = delayed(g)
    assert d["family"] == "granted_return" and d["credit"] == 0.5
    assert d["proofs"][0][0]["results"] == ["block"]
    assert d["proofs"][0][0]["instance"] == 2
    assert EchoRewardModel().evaluate(g)["realized"] == 0.5


@pytest.mark.parametrize(
    "change",
    [
        "lost",
        "wrong_id",
        "already",
        "owner",
        "no_result",
        "early",
        "cleanup",
        "unrelated_status",
    ],
)
def test_no_return_shortcuts(change):
    g = staged(True)
    for b in g["bosses"].values():
        o, e = b["observed"], b["events"]
        if change == "lost":
            o[11][1] = []
        elif change == "wrong_id":
            o[9][1] = [9]
        elif change == "already":
            o[8][1] = [2]
        elif change == "owner":
            o[8][0] = None
        elif change == "no_result":
            e[13][1][3][1] = 0
        elif change == "early":
            for _, x in e[9:]:
                x[0] = 1
        elif change == "cleanup":
            e[11][1][3] = ["discard", 7, "TWIN_STRIKE"]
        else:
            e[8][1][3][1] = "Other"
    assert not list(delayed(g))


def test_bad_observations_and_no_leakage():
    g = staged()
    old = deepcopy(g)
    for b in old["bosses"].values():
        del b["observed"]
    compare(g, old)
    with pytest.raises(ValueError, match="per-event"):
        EchoRewardModel().evaluate(old)
    old["won"] = False
    assert EchoRewardModel().evaluate(old)["reward"] == 0
    with pytest.raises(ValueError, match="observer"):
        compare(g, old)
    g["bosses"]["a"]["observed"][0] = [None, [1, 1]]
    with pytest.raises(ValueError, match="invalid"):
        observations(g["bosses"]["a"])


def test_standalone_and_deck_only(tmp_path):
    app = tmp_path / "reward.pyz"
    build(app)
    verify(app)
    rows = [staged(), staged(True), {"deck": ["INFLAME"]}]
    payload = "".join(json.dumps(g) + "\n" for g in rows)
    raw = subprocess.check_output(
        [sys.executable, "-I", "-S", app], cwd=tmp_path, text=True, input=payload
    )
    receipts = list(map(json.loads, raw.splitlines()))
    assert receipts == [EchoRewardModel().evaluate(g) for g in rows]
    assert "reward" not in receipts[-1]


@pytest.mark.parametrize(
    "reset,missing,expected", [(False, False, 5), (True, False, 0), (False, True, 0)]
)
def test_block_margin_carry_resets_and_unknowns(reset, missing, expected):
    from echo_spend import margin

    rows = [
        (1, 0, 13, ["play"]),
        (1, 0, 31, ["block", 18]),
        (2, 0, 0 if reset else 31, ["draw"]),
        (2, 0, 58, ["block", 26 if missing else 27]),
        (2, 0, 13, ["incoming", 45]),
    ]
    m = margin(list(enumerate(rows)), 1)
    assert m["gap"] == expected
    assert m["when"] == (2 if expected else None)


def test_end_payment_requires_growth_and_stranding_evidence():
    from test_rise import fight, run

    def sample(*levels, unused=False, closing=None):
        extras = [["draw", 7, "GRAND_FINALE", True]] if unused else []
        g = run(fight(levels, end=closing, extra=extras))
        g["deck"].append("GRAND_FINALE")
        for b in g["bosses"].values():
            b["observed"] = [[None, []] for _ in b["events"]]
        return g

    judge = EchoRewardModel()
    kept = sample(6, 6)
    a = judge.evaluate(kept)
    assert a["scaling"] == 0.5 and a["gap_cost"] == 0
    assert judge.evaluate(sample(6, 6, closing=1))["scaling"] == 0
    assert judge.evaluate(sample(1, 1, closing=99))["growth_bonus"] == 0
    b = judge.evaluate(sample(6, 6, unused=True))
    assert b["gap_cost"] == 0.08
    assert a["reward"] - b["reward"] == pytest.approx(0.9 * b["gap_cost"])
    for hp in (1, 75):
        assert judge(dict(kept, hp=hp, deck=kept["deck"] * 4)) == a["reward"]
    assert judge(dict(kept, won=False)) == 0
