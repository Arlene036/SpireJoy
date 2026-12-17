from copy import deepcopy

import numpy as np
import pytest

from video_rules import blend, combine, encounter, profile, terminal
from video_rules_audit import compare, grids, stability


def event(t, *entry):
    return [t, 0, 0, list(entry)]


def strike(t, uid, n, after=0):
    return [
        event(t, "draw", uid, "card", True),
        event(t, "play", uid, "card", False, 0),
        event(t, "hit", 95, n, after, True),
        event(t, "finish", uid, "card"),
    ]


def fight(*entries):
    return {
        "boss": "anonymous",
        "events": list(enumerate([event(0, "begin"), *entries])),
    }


def game(b):
    return {"won": True, "bosses": {"1": b, "2": deepcopy(b)}}


def test_equal_win_different_experience():
    a = game(fight(*strike(1, 1, 50), *strike(2, 2, 50)))
    b = game(fight(*strike(1, 1, 50), *strike(2, 1, 50)))
    assert terminal(b)["J"] > terminal(a)["J"]
    assert terminal(b)["J"] == 1
    assert terminal(b)["R"] == terminal(a, alpha=0)["R"] == 1
    assert terminal(dict(b, won=False))["R"] == 0
    assert terminal(a)["R"] == pytest.approx(0.2 + 0.8 * terminal(a)["J"])


@pytest.mark.parametrize(
    "turn,amount,expected", [(1, 60, 80), (3, 99, 2), (4, 50, 0), (12, 50, 0)]
)
def test_redraw_must_be_close_and_pay_twice(turn, amount, expected):
    f = fight(*strike(1, 1, amount), *strike(turn, 1, 100 - amount))
    assert encounter(f)["repeated"] == expected


def test_multihit_copy_and_replay_without_fresh_draw():
    events = strike(1, 1, 50)
    multi = fight(*events[:3], events[2], events[-1])
    for b in (multi, fight(*events, *events[1:]), fight(*events, *strike(1, 2, 50))):
        assert encounter(b)["repeated"] == 0


def test_no_count_bonus_no_overkill_and_no_time_cutoff():
    base = game(fight(*strike(1, 1, 100)))
    junk = [event(1, "draw", j, "card", False) for j in range(5, 105)]
    late = game(fight(*junk, *strike(13, 1, 100, -999)))
    assert terminal(base)["J"] == terminal(late)["J"] == 1
    assert encounter(fight(*strike(20, 1, 100)))["traced"] == 100
    assert encounter(fight(*strike(2, 1, 30), *strike(3, 2, 70)))["burst"] < 1


def test_name_and_player_state_invariance():
    base = game(fight(*strike(1, 1, 24), *strike(2, 1, 14)))
    clone = deepcopy(base)
    clone.update(hp=1, deck=["M"] * 99, picks=[None], removals=99, ratings=[0])
    for b in clone["bosses"].values():
        for _, (_, _, _, e) in b["events"]:
            if e[0] in {"play", "draw", "finish"}:
                e[1] += 200
                e[2] = "other"
    assert terminal(clone) == terminal(base)


def test_discard_autoplay_then_spend_only_real_transfers():
    source = [
        event(1, "play", 1, "x", False, 0),
        event(1, "discard", 2, "x"),
        event(1, "finish", 1, "x"),
        event(1, "play", 2, "x", True, 0),
        [1, 1, 0, ["gain", 1]],
        event(1, "finish", 2, "x"),
    ]
    payout = strike(1, 3, 35)
    linked = encounter(fight(*source, event(1, "spend", 1), *payout))
    assert linked["linked"] == linked["traced"] == 35
    assert encounter(fight(*source, *payout))["linked"] == 0
    assert encounter(fight(*source, *strike(2, 3, 35)))["linked"] == 0


def test_earlier_access_can_be_the_repeated_enabler():
    def cycle(t, dest):
        return [
            event(t, "draw", 5, "x", True),
            event(t, "play", 5, "x", False, 0),
            event(t, "draw", dest, "x", False),
            event(t, "finish", 5, "x"),
            *strike(t, dest, 50)[1:],
        ]

    row = encounter(fight(*cycle(1, 1), *cycle(2, 2)))
    assert row["repeated"] == row["linked"] == row["total"] == 100


def test_uncredited_effect_is_separate():
    x = encounter(fight(*strike(1, 1, 10), event(2, "hit", 95, 90, -80, False)))
    assert x["unattributed"] == 90
    assert x["inclusive_burst"] > x["burst"]
    assert x["linked"] == x["repeated"] == 0


def test_profile_preserves_specialists_and_secondary_contributions():
    peak = {"burst": 1, "chain": 0, "return": 0}
    low = {"burst": 0, "chain": 0, "return": 0}
    assert combine([peak, peak]) == 1
    assert combine([peak, low]) == pytest.approx(0.65)
    values = profile([peak, low])
    assert blend({**values, "return": 0.2}) > blend(values)
    with pytest.raises(ValueError):
        combine([peak, dict(low, burst=np.nan)])


def test_incomplete_and_invalid_games_fail_closed():
    with pytest.raises(ValueError):
        terminal({"won": True, "bosses": {"1": fight(*strike(1, 1, 20))}})
    with pytest.raises(ValueError):
        terminal(game(fight(event(1, "gain", 1))))
    with pytest.raises(ValueError):
        terminal(game(fight(*strike(1, 1, 20)[:-1])))
    with pytest.raises(ValueError):
        terminal({"won": False}, alpha=1.5)


def test_leave_one_out_and_grids():
    d = np.array([[0.2, 0.2, 0.2, 0, 0.1]] * 3 + [[0.2, -0.2, -0.2, 0, 0.1]])
    v = stability({10: [d], 11: []})
    assert v["active_parents"] == 1 and v["folds"] == 4
    assert v["by_rule"]["v9"]["agreement"] == 1
    assert v["by_rule"]["blend"]["agreement"] == 0.75
    assert v["by_rule"]["blend"]["strict_agreement"] == 0
    assert v["by_rule"]["inclusive_burst"]["agreement"] == 0.5
    with pytest.raises(ValueError):
        compare({1: None}, {2: None})
    main = {"picks": [[1, 2, [1, 2], 0, 3]]}
    suffix = {"fork": [3, 1, 0, 1, 2], "won": False}
    with pytest.raises(ValueError, match="missing"):
        grids(main, [suffix], "Silent")
    with pytest.raises(ValueError, match="duplicate"):
        grids(main, [suffix, suffix], "Silent")


def test_fixed_taste_does_not_change_evidence_or_force_named_items():
    g = game(fight(*strike(1, 1, 50), *strike(2, 2, 50)))
    base = terminal(g)
    focused = terminal(g, focus="return")
    assert base["profiles"] == focused["profiles"]
    assert focused["J"] == base["J"] / 2
    assert terminal(g, focus="burst")["J"] == base["J"]
    assert terminal(dict(g, won=False), focus="return")["R"] == 0
    with pytest.raises(ValueError):
        terminal(g, focus="named_card")
