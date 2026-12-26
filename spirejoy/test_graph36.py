"""Isolation, training branches and direct held-out resource accounting."""

import json
from pathlib import Path

import numpy as np
import pytest

from g36_design import ARMS, BASE, RETEST, STEPS, TEST
from g36_events import receipt
from g36_menus import FIXED
from g36_objective import prepare
from g36_report import choose
from joyrm.scratch27 import reward
from test_graph30 import battle, finish, play


def outcome(j):
    return {"joy": j, "won": False, "acts": 0, "cleared": 0}


def episode():
    row = {
        "sample": False,
        "n_classes": 2,
        "edge": [],
        "trials": [[outcome(a), outcome(b)] for a, b in [(0, 0.6), (0.3, 0), (0, 0.9)]],
    }
    return [(outcome(0.4), [row], [], {})]


@pytest.mark.parametrize("k", ARMS)
def test_no_victories_and_branch_prices(k):
    runs, _, target, counts = prepare(episode(), k)
    g, rows = runs[0]
    assert reward(g, "joint") == 0.2 and reward(g, "win") == 0
    mean = k in ("repeat", "list")
    assert counts["draws"] == 6 and counts["used_draws"] == (6 if mean else 2)
    assert np.allclose(
        [v["joy"] for v in rows[0]["branches"]], [0.1, 0.5] if mean else [0.3, 0]
    )
    if k == "list":
        assert len(target) == 1 and np.allclose(target[0][1], [0.05, 0.25])
    else:
        assert not target


def test_full_menu_or_fail():
    runs = episode()
    runs[0][1][0]["trials"][2].pop()
    with pytest.raises(ValueError, match="incomplete"):
        prepare(runs, "repeat")
    runs = episode()
    runs[0][1][0]["trials"] = [[outcome(0.1)] * 2] * 3
    assert prepare(runs, "list")[2] == []


def attack(uid):
    return [play(uid), ["hit", 2, 5, 0, True, ["self", 5, []]], finish(uid)]


def test_resource_spent_on_effect():
    b = battle(
        [
            play(1),
            ["discard", 2, "FAKE"],
            finish(1),
            ["play", 2, "FAKE", True, 0, []],
            ["gain", 1],
            finish(2),
            ["spend", 1],
            *attack(3),
        ]
    )
    b["original"] = [1, 4]
    b["events"][5][1][1] = 1
    assert receipt(b) == {"discard_auto", "funded_payoff", "discard_payoff"}
    b["events"][2][1][3][1] = 4
    assert receipt(b) == {"funded_payoff"}
    b["events"][5][1][1] = 0
    assert not receipt(b)


def test_burn_then_same_original_attacks_twice():
    b = battle(
        [
            play(1),
            ["burn", 2, "FAKE"],
            finish(1),
            *attack(3),
            ["draw", 3, "FAKE", True],
            *attack(3),
        ]
    )
    b["original"] = [1, 4]
    assert receipt(b) == {"burn_hit_twice", "burn_hit_redrawn"}
    b["events"][7][1][3][1] = 4
    assert receipt(b) == {"burn_hit_twice"}
    b["events"][2][1][3][1] = 5
    assert not receipt(b)


def test_protocol():
    groups = [FIXED, TEST, RETEST, range(BASE, BASE + 8 * STEPS)]
    assert sum(map(len, groups)) == len(set().union(*groups))
    assert len(TEST) == len(RETEST) == 1000

    def score(w, a, j):
        return {"hero": {"wins": w, "act1": a, "means": {"complete_j": j}}}

    assert choose({"b": score(0, 1, 0.9), "c": score(0, 2, 0.1)}) == "c"
    assert choose({"b": score(1, 1, 0.1), "c": score(0, 2, 0.9)}) == "b"


def test_summary_if_generated():
    file = Path("results/graph36.json")
    if not file.exists():
        return
    result = json.loads(file.read_text())
    assert choose({k: result["cells"][k] for k in ARMS}) == result["candidate"]
    assert set(result["replication"]) >= {
        "list",
        "repeat",
        "win",
        "joint",
        result["candidate"],
    }
    for k, t in result["training"].items():
        assert len(t["blocks"]) == 6
        for b in t["blocks"]:
            assert b["draft"]["draws"] == 3 * b["options"]
            assert b["n_targets"] == (
                b["draft"].get("variable", 0) if k == "list" else 0
            )


def test_cap_censors_whole_menu_only_with_factual_match():
    from g36_recover import check

    game = {
        "picks": [[1, 2, [], 0, 11]],
        "bosses": {},
        "floor": 4,
        "won": False,
        "deck": [],
    }
    forks = [{**game, "fork": [11, 1, t, i, 2]} for t in range(3) for i in range(2)]
    forks[-1]["cap"] = ["turns", 100, 1]
    assert check(game, forks) == {
        "options": 2,
        "branches": 6,
        "turn_caps": 1,
        "completed_wins": 0,
    }
    forks[0]["floor"] = 1
    with pytest.raises(ValueError, match="factual"):
        check(game, forks)
    forks[0]["floor"] = 4
    with pytest.raises(ValueError, match="unmatched"):
        check(game, forks[:-1])
    forks[-1].pop("cap")
    with pytest.raises(ValueError, match="unexplained"):
        check(game, forks)
