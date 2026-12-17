import pytest

from v9_usage import observe


def boss(events):
    return {
        "events": [[i, [turn, 0, 0, action]] for i, (turn, action) in enumerate(events)]
    }


def test_acquisition_and_use_have_different_denominators():
    game = {
        "start": 0,
        "won": True,
        "deck": [["A", True], ["A", False], ["C", False]],
        "picks": [
            [1, 2, [[17, 1], [17, 1], [18, 0]], 0, 1],
            [2, 15, [[17, 1], [18, 0]], 1, 2],
        ],
        "bosses": {
            "x": boss(
                [
                    (1, ["gen", 1, "B"]),
                    (2, ["play", 1, "B", False]),
                    (2, ["play", 2, "A", True]),
                ]
            ),
            "y": boss(
                [
                    (1, ["play", 1, "A_CARD", False]),
                    (1, ["play", 1, "A_CARD", False]),
                    (2, ["draw", 2, "C"]),
                    (3, ["play", 2, "C", False]),
                    (5, ["play", 2, "C", False]),
                ]
            ),
        },
    }
    x = observe(game, {1: (None, "A_CARD")})
    assert x["A"]["offers"] == 2 and x["A"]["offers_runs"] == 1
    assert x["A"]["taken"] == x["A"]["taken_and_manual_runs"] == 1
    assert x["A"]["manual_no_gen_seen"] == 2 and x["A"]["repeat_instances"] == 0
    assert x["A"]["end_copies"] == 2 and x["A"]["end_copies_runs"] == 1
    assert x["A"]["auto"] == 1 and x["B"]["manual_generated"] == 1
    assert x["B"]["manual_no_gen_seen"] == x["C"]["taken"] == 0
    assert x["C"]["repeat_instances_runs"] == 1 and x["C"]["draws"] == 1


def test_exclude_forks():
    with pytest.raises(ValueError, match="unbranched"):
        observe({"start": 0, "fork": [1, 2]}, {})
