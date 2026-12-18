from collections import Counter
from copy import deepcopy

import pytest

from v9_data import validate
from v9_score import fights, raw

TABLE = {"r": {"*": {"access": [0, 1], "sustain": [0, 1], "link": [0, 1]}}}


def encounter(turn):
    records = [
        (0, 0, 0, ["begin"]),
        (turn, 1, 0, ["draw", 1, "a", True]),
        (turn, 1, 0, ["play", 1, "a", False, 0]),
        (turn, 1, 0, ["draw", 2, "b", False]),
        (turn, 1, 0, ["finish", 1, "a"]),
        (turn, 1, 0, ["play", 2, "b", False, 0]),
        (turn, 1, 0, ["hit", 7, 10, 3, True]),
        (turn, 1, 0, ["finish", 2, "b"]),
    ]
    return {"boss": "test", "events": list(enumerate(records))}


def test_same_chain_before_and_after_cutoff():
    early, late = encounter(8), encounter(9)
    assert raw(early) == raw(early, k=None)
    assert raw(late)["link"] == 0
    assert raw(late, k=None)["link"] == raw(early)["link"] == 1
    assert raw(late, k=None) == raw(late, k=9)
    empty_turn = deepcopy(late)
    empty_turn["events"].append((8, (20, 1, 0, ["enemy"])))
    for key in ("access", "sustain", "link"):
        assert raw(empty_turn, k=None)[key] == raw(late, k=None)[key]


def test_both_return_and_rank_grid_switch_together():
    options = [[17, 1], [18, 0]]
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
            "picks": [[1, 1, options, 0, 0]],
            "bosses": {"1": encounter(9), "2": encounter(8)},
        }
        if i:
            g["fork"] = (0, 1, (i - 1) // 2, (i - 1) % 2, 2)
        games.append(g)
    for mode, expected in (("mean", 0.5), ("mean_full", 1.0)):
        episodes, roots = validate(
            games, {0: row}, range(9), "r", TABLE, boss_pool=mode
        )
        assert all(r[3] == expected for r in episodes[:-1])
        assert roots[0][0, 0, 1] == expected
        assert episodes[-1][3] == roots[0][3, 1, 1] == 0
    assert fights(games[0])[0]["link"] == 0


def test_window_audit_accounts_for_the_same_wins():
    pytest.importorskip("torch")
    from v922_window import measure

    counts = Counter()
    game = {"won": True, "bosses": {"1": encounter(9), "2": encounter(8)}}
    assert measure(game, TABLE, "r", counts) == (0.5, 1.0)
    game["won"] = False
    assert measure(game, TABLE, "r", counts) == (0, 0)
    assert counts["runs"] == 2 and counts["wins"] == counts["increased"] == 1
    assert counts["extra_turns"] == counts["late_encounters"] == 1
    assert counts["max_full"] == 1 and counts["max8"] == 0


def test_full_window_excludes_conflicting_treatments():
    pytest.importorskip("torch")
    from v98_run import train
    from v922_run import compare

    with pytest.raises(ValueError, match="full window"):
        train(
            boss_pool="mean_full",
            diagnostic_rank=True,
            tail=True,
            fixed_bias=True,
            fix_spread=True,
        )
    with pytest.raises(ValueError, match="scoring windows"):
        compare({"boss_pool": "mean"}, {"boss_pool": "mean"})
