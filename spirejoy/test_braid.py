"""The isolated judge should reward attributed growth and abstain on invalid links."""

import json
import subprocess
import sys
from collections import Counter
from copy import deepcopy

import pytest

import braid_rewards
from braid_forks import choose, validate
from joyrm.braid import BraidRewardModel, debit, retained, stranded_cost
from test_wake import detailed


def growth_game():
    g = detailed()
    for b in g["bosses"].values():
        for i in range(4, len(b["events"])):
            b["strength"][i] = 5
    return g


def test_rule_is_standalone(tmp_path, monkeypatch):
    monkeypatch.setattr(braid_rewards, "ROOT", tmp_path)
    package = tmp_path / "judge.pyz"
    monkeypatch.setattr(braid_rewards, "PACKAGE", package)
    # Build uses explicit content verified against its own source, no ML imports.
    braid_rewards.build()
    g = growth_game()
    rows = [
        {"deck": g["deck"]},
        dict(g, won=False),
        g,
        dict(g, hp=0, size=999, deck=g["deck"] * 2),
    ]
    before = deepcopy(rows)
    p = subprocess.check_output(
        [sys.executable, "-I", "-S", package],
        cwd=tmp_path,
        text=True,
        input="".join(json.dumps(r) + "\n" for r in rows),
    )
    judge = BraidRewardModel()
    result = [json.loads(line) for line in p.splitlines()]
    assert result == json.loads(json.dumps([judge.evaluate(r) for r in rows]))
    assert rows == before
    assert "reward" not in result[0] and result[1]["reward"] == 0
    assert all(r["version"] == "JoyRM/9.1" for r in result)
    assert result[2]["reward"] == result[3]["reward"]
    assert result[2]["scaling"] == pytest.approx(4 / 14)
    assert len(result[2]["growth_flow"][0]["hits"]) == 4


@pytest.mark.parametrize(
    "case", ["other", "repaid", "no-tag", "event", "single", "generated", "wrong-owner"]
)
def test_growth_needs_support(case):
    g = growth_game()
    for b in g["bosses"].values():
        if case == "other":
            b["events"][3][1][3][4][1] = 3
        if case == "repaid":
            b["strength"][8] = 1
        if case == "no-tag":
            b["events"][2][1][3][2] = "TWIN_STRIKE"
        if case == "event":
            b["events"][3][1][3][2] = 3
        if case == "single":
            for i in [5, 9]:
                b["events"][i][1][3][2] = "INFLAME"
        if case == "generated":
            b["events"][1][1][3] = ["gen", 2, "TWIN_STRIKE", 0, True]
        if case == "wrong-owner":
            for i in [6, 7, 10, 11]:
                b["events"][i][1][3][5][0] = None
    r = BraidRewardModel().evaluate(g)
    assert r["wake_scaling"] > 0
    assert r["scaling"] == 0 and r["growth_bonus"] == 0


def test_fallback_after_loss_and_refill():
    lots = Counter({2: 4, 7: 6})
    debit(lots, 5)
    assert dict(lots) == {7: 5}
    debit(lots, 100)
    assert not lots
    b = growth_game()["bosses"]["a"]
    b["strength"][7] = 3
    evidence = retained(b, {"INFLAME": {"strength"}})
    assert evidence[0]["kept"] == 2


def test_distinct_opportunities():
    def case(why, turns, known=False):
        return {
            "decision": why,
            "draws": turns,
            "missing_roles": {"r": ["draw"]} if known else {},
        }

    unknown = case("unknown_role", [[1, 1], [1, 1], [2, 1]])
    assert stranded_cost([unknown])[1] == 0
    unknown["draws"].append([2, 4])
    assert stranded_cost([unknown] * 3)[1] == 0.25
    half = case("one_fight", [[1, 1], [1, 2]], True)
    assert stranded_cost([half, unknown])[1] == 0.5
    full = case("unsupported", [[1, 2], [2, 2]], True)
    assert stranded_cost([half, full])[1] == 1
    assert stranded_cost([case("alternate_partner", unknown["draws"], True)])[1] == 0


def test_panel_does_not_choose_by_card():
    m = [
        [1, 4, [[17, 1], [17, 2], [17, 3], [18, 0]], 1, 43],
        [1, 5, [[17, 4], [17, 5], [17, 6], [18, 0]], 2, 50],
    ]
    g = {"picks": m, "won": True}
    idx = choose(g, "h-s")[-1]
    for item in m:
        item[2][0][1] = 321
        item[3] = 3
    assert choose(dict(g, won=False), "h-s")[-1] == idx


def test_wrong_first_action_stops_replay():
    rows = [
        {"end": 4},
        *({"fork": [3, 1, 0, i, 4], "start": 4 + i, "end": 5 + i} for i in range(4)),
    ]
    menu = [1, 2, [], 1, 3]
    assert len(validate(rows, rows[0], menu, "braid")) == 4
    rows[-1]["fork"][-2] = 0
    with pytest.raises(ValueError, match="intervention"):
        validate(rows, rows[0], menu, "braid")


def test_tower_comparison_counts_each_menu_once():
    from braid_report import MODES, ROLES, fork_stats

    panel = [
        {
            "hero": h,
            "seed": seed,
            "action": i,
            "results": {
                k: {
                    "won": True,
                    "high": k in ("braid", "combat"),
                    "removed": 0,
                    "reward": 0.5,
                    "follow": {
                        "played": [int(k == "build"), int(k == "build")],
                        "copies": 1,
                        "gap": 0,
                    },
                }
                for k in MODES
            },
        }
        for h in ROLES
        for seed in range(2)
        for i in range(4)
    ]
    overall = fork_stats(panel)["overall"]
    assert overall["effects"]["high"]["combat"] == [1, 1, 1]
    assert overall["effects"]["high"]["interaction"] == [0, 0, 0]
    assert overall["uptake"]["modes"]["build"]["both"] == 12
    assert overall["uptake"]["shared"]["build"]["only_treatment"] == 12
    with pytest.raises(ValueError, match="missing paired"):
        fork_stats(panel[:-1] + panel[-2:-1])


@pytest.mark.parametrize(
    "case", ["valid", "wrong_source", "different_owner", "same_turn", "orphan"]
)
def test_observed_passive_without_role_tag(case):
    b = growth_game()["bosses"]["a"]
    b["events"][3][1][-1][1] = "StatusA"
    b["strength"][4] = 1
    for i, item in b["events"][5:]:
        item[0] += 1
    t = 1 if case == "same_turn" else 2
    b["events"][5:5] = [
        [5, [t, 0, 0, ["flash", "StatusB" if case == "orphan" else "StatusA", "self"]]],
        [
            6,
            [
                t,
                0,
                0,
                [
                    "power",
                    "Strength",
                    4,
                    True,
                    ["self", 3 if case == "wrong_source" else None],
                ],
            ],
        ],
    ]
    b["strength"][5:5] = [1, 1]
    b["observed"][5:5] = [
        [None if case == "different_owner" else "self", []],
        [None, []],
    ]
    for i, item in enumerate(b["events"]):
        item[0] = i
    evidence = retained(b, {"INFLAME": set()})
    assert len(evidence) == int(case == "valid")
    if evidence:
        assert evidence[0]["mode"] == "trigger" and evidence[0]["kept"] == 4
