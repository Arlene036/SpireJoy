from copy import deepcopy

import pytest

from v9_data import validate
from v9_score import reward
from v923_effect import encounter, measure

TABLE = {"R": {"*": {"access": [0, 10], "sustain": [0, 10], "link": [0, 10]}}}
SETUP = [["play", 1, "X", False, 0], ["power", "A", 1, True], ["finish", 1, "X"]]
FLASH = ["flash", "A"]
START = ["play", 2, "Y", False, 0]
FINISH = ["finish", 2, "Y"]
TRANSFER = [["draw", 3, "Z", False], FLASH, ["power", "B", 4, False]]
HIT = ["hit", 15, 10, 6, True]
CASH = [["play", 3, "Z", False, 0], HIT, ["finish", 3, "Z"]]


def fight(actions):
    events = [(0, 0, 0, ["begin"])]
    t = 9
    for event in actions:
        if type(event) is int:
            t = event
            continue
        events.append((t, int(event[0] == "gain"), int(event[0] == "block"), event))
    return {"boss": "b", "events": list(enumerate(events))}


def value(actions):
    return encounter(fight(actions), TABLE, "R")


def test_only_effectful_chain_moves_reward():
    a = SETUP + [START, *TRANSFER, FINISH] + CASH
    old, new, facts = value(a)
    assert old == 0.1 and new == pytest.approx(0.1 + 0.9 / 8)
    assert facts["observed"] == {"status_with_paid_flow": 1}
    renamed = deepcopy(a)
    for e in renamed:
        for k, v in enumerate(e):
            if isinstance(v, str) and len(v) == 1:
                e[k] = "other-" + v
    assert value(renamed) == value(a)
    more = deepcopy(a)
    more[6][2] = 999
    assert value(more) == value(a)
    for ix in (1, 6):
        zero = deepcopy(a)
        zero[ix][2] = 0
        assert value(zero)[:2] == (old, old)


@pytest.mark.parametrize(
    "actions",
    [
        SETUP,
        SETUP + [START, FLASH, FINISH],
        SETUP + [START, *TRANSFER, FINISH],
        SETUP + [START, FLASH, ["power", "B", 1, False], HIT, FINISH],
        SETUP + [START, *TRANSFER, FINISH, ["burn", 3, "Z"]] + CASH,
        SETUP + [START, FLASH, ["block", 1], FINISH],
        SETUP + [START, FLASH, ["gain", 1], FINISH] + CASH,
        SETUP + [START, FLASH, ["hit", 1, 7, 7, True], FINISH],
        SETUP + [START, FLASH, ["hit", 1, 9, 1, False], FINISH],
        SETUP + [FLASH, HIT],
        SETUP + [SETUP[0], FLASH, HIT, SETUP[-1]],
        SETUP + [START, FLASH, 10, HIT, FINISH],
        SETUP + [START, FLASH, ["enemy"], HIT, FINISH],
        SETUP + [START, FLASH, ["gen", 3, "Z", "hand", True], FINISH],
        SETUP + [START, FLASH, ["draw", 3, "Z", True], FINISH] + CASH,
        SETUP
        + [
            START,
            FLASH,
            ["draw", 3, "Z", False],
            FINISH,
            ["discard", 3, "Z"],
            ["draw", 3, "Z", True],
        ]
        + CASH,
        SETUP + [START, ["power", "A", 1, True], FLASH, HIT, FINISH],
        [FLASH] + SETUP + [START, FLASH, HIT, FINISH],
        [["power", "A", 2, True]] + SETUP + [START, FLASH, HIT, FINISH],
        SETUP + [["power", "A", 2, False], START, FLASH, HIT, FINISH],
        SETUP + [["power", "A", -1, True], START, FLASH, HIT, FINISH],
        SETUP[:-1] + [START, FLASH, HIT, FINISH, SETUP[-1]],
    ],
)
def test_uncertain_or_unspent_is_unpaid(actions):
    old, new, facts = value(actions)
    assert old == new and not facts["peak"]


@pytest.mark.parametrize(
    "actions,channel",
    [
        ([START, FLASH, HIT, FINISH], "hit"),
        ([START, FLASH, ["block", 1], FINISH, ["incoming", 1]], "block"),
        ([FLASH, ["gen", 3, "Z", "hand", True]] + CASH, "gen"),
        ([FLASH, ["draw", 3, "Z", False]] + CASH, "draw"),
        ([FLASH, ["gain", 1], ["spend", 1]] + CASH, "gain"),
    ],
)
def test_direct_or_consumed_effect(actions, channel):
    before, after, facts = value(SETUP + actions)
    assert facts["observed"] == {channel: 1} and after > before


def test_caps_and_stalling():
    a = [START, FLASH, HIT, FINISH]
    assert value(SETUP + a + a)[1] == value(SETUP + a)[1] == 0.125
    assert value(SETUP + a + [10] + a + [11] + a)[1] == 0.25
    assert value(SETUP + a + [11] + a + [22, ["enemy"]])[1] == 0.125
    full = {"R": {"*": {"access": [0, 1], "sustain": [0, 1], "link": [0, 1]}}}
    assert encounter(fight(SETUP + [START, *TRANSFER, FINISH] + CASH), full, "R")[
        :2
    ] == (1.0, 1.0)


def test_joint_and_ranking_targets_change_together():
    opts = [[17, 1], [18, 0]]
    row = {
        "dtype": 10,
        "a": 0,
        "n_classes": 2,
        "is_combat": False,
        "cls_kind": [17, 18],
    }
    games = []
    for i in range(9):
        g = {
            "start": i,
            "end": i + 1,
            "counts": [1, 0],
            "won": i != 8,
            "picks": [[1, 1, opts, 0, 0]],
            "bosses": {
                "1": fight(SETUP + [START, FLASH, HIT, FINISH]),
                "2": fight(SETUP),
            },
        }
        if i:
            g["fork"] = (0, 1, (i - 1) // 2, (i - 1) % 2, 2)
        games.append(g)
    for pool, expected in (("mean_full", 0.0), ("mean_effect", 1 / 16)):
        episodes, grids = validate(
            games, {0: row}, range(9), "R", TABLE, boss_pool=pool
        )
        assert all(e[3] == expected for e in episodes[:-1])
        assert grids[0][0, 0, 1] == expected
        assert episodes[-1][3] == grids[0][3, 1, 1] == 0
        assert reward(True, expected, 0.8) == pytest.approx(0.2 + 0.8 * expected)
    assert measure(games[-1], TABLE, "R") == (0.0, 0.0)
    with pytest.raises(ValueError, match="both boss"):
        measure({"won": True, "bosses": {}}, TABLE, "R")


def test_censoring_status_preserves_other_evidence():
    from collections import Counter

    from v923_audit import check

    a = fight(SETUP + [START, *TRANSFER, FINISH] + CASH)
    b = fight(SETUP)
    g = {"won": True, "bosses": {"a": a, "b": b}, "fork": (0, 1, 1, 2, 4)}
    unchanged = deepcopy(g)
    counts = Counter()
    check(g, TABLE, "R", counts)
    assert g == unchanged
    assert counts["encounters"] == 2
    assert counts["status_with_paid_flow"] == 1
    assert (
        counts["checked_without_power"]
        == counts["checked_without_flash"]
        == counts["wins_increased"]
        == 1
    )


def test_credit_audit_keeps_win_targets_and_loss_weights():
    from v923_credit import compare

    a = {
        "index": 0,
        "target": [1.0, 0.0],
        "adv": [0.2, 0.0],
        "weight": 0.25,
        "h": [0.0],
    }
    b = dict(a, index=1, weight=0.75)
    data = compare([a, b], [dict(a, adv=[0.2, 0.1]), b])
    assert data["weight"] == 1.0 and data["changed_weight"] == 0.25
    assert data["mean_abs_delta_J_adv"] == 0.025
    with pytest.raises(ValueError, match="changed win"):
        compare([a], [dict(a, target=[0.0, 0.0])])
    with pytest.raises(ValueError, match="different sample"):
        compare([a], [b])
