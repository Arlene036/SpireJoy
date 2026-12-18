"""Regression checks for an independently runnable, evidence-only payout."""

import pytest

from joyrm.evidence import reuse_only
from joyrm.realized import RealizedRewardModel
from joyrm.reuse import ReuseRewardModel
from recur_audit import chains
from test_realized import DRAW, HIT, battle, play


def evidence(n):
    return battle(
        play(1, "INFLAME", ["power", "Strength", 1, True])
        + play(2, "TWIN_STRIKE", HIT, HIT) * n
        + play(3, "OTHER", HIT)
    )


@pytest.mark.parametrize("first", range(4))
@pytest.mark.parametrize("last", range(4))
def test_saturation_per_encounter_and_no_duplicate_incentive(first, last):
    g = {
        "deck": ["INFLAME", "TWIN_STRIKE"],
        "won": True,
        "bosses": {"a": evidence(first), "b": evidence(last)},
    }
    m = ReuseRewardModel()
    sheet = m.evaluate(g)
    expected = (min(2, first) + min(2, last)) / 4
    assert sheet["version"] == "JoyRM/3"
    assert (
        sheet["realized"] == expected == reuse_only(RealizedRewardModel().evaluate(g))
    )
    assert sheet["joy"] == (expected + sheet["combat"]) / 2
    assert m(g) == 0.1 + 0.9 * sheet["joy"]
    assert m(dict(g, won=False)) == 0
    for k in [1, 2, 5]:
        altered = m.evaluate(dict(g, deck=["TWIN_STRIKE"] * k + g["deck"][::-1]))
        assert altered["build"] > sheet["build"]
        for key in ("reward", "joy", "credited", "realized"):
            assert altered[key] == sheet[key]
    assert m.evaluate(dict(g, deck=["INFLAME"]))["realized"] == 0


def test_incomplete_or_invalid_game():
    m = ReuseRewardModel()
    assert m({"won": False, "deck": ["INFLAME"]}) == 0
    assert "reward" not in m.evaluate({"deck": ["INFLAME"]})
    with pytest.raises(ValueError):
        m({"deck": ["INFLAME"]})
    with pytest.raises(ValueError):
        m({"deck": ["INFLAME"], "won": True, "bosses": {"one": evidence(1)}})


def test_discard_continuation_requires_same_turn_real_draw_and_correct_uid():
    source = play(1, "P", DRAW, ["discard", 42])
    auto = play(42, "Y", ["gain", 1], auto=True)
    hit = play(5, "C", HIT)
    event = ["spend", 1]
    assert chains(battle(source + auto)) == {"discard_return"}
    assert chains(battle(source + auto + hit)) == {"discard_return", "discard_continue"}
    assert chains(battle(source + auto + [event] + hit)) == {
        "discard_return",
        "discard_continue",
        "return_spent",
    }
    assert not chains(battle(play(1, "P", DRAW, ["discard", 12]) + auto + hit))
    assert not chains(
        battle(play(1, "P", [*DRAW[:3], True], ["discard", 42]) + auto + hit)
    )
    assert not chains(battle(play(1, "P", ["discard", 42], DRAW) + auto + hit))
    assert not chains(battle(source + play(42, "Y", HIT, auto=True) + hit))
    cross = battle(source + auto + hit)
    for _, row in cross["events"][-len(hit) :]:
        row[0] = 2
    assert chains(cross) == {"discard_return"}


def test_incompatible_deck_breaks_credit_with_fixed_play_logs():
    from recur_audit import pairing_check

    m = ReuseRewardModel()
    g = {
        "deck": ["INFLAME", "TWIN_STRIKE"],
        "won": True,
        "bosses": {"a": evidence(2), "b": evidence(2)},
    }
    alt = dict(g, deck=["INFLAME"])
    result = pairing_check([(x, m.evaluate(x)) for x in (g, alt)])
    assert result["tested"] == 2
    assert result["actual"] == 0.5
    assert result["raised"] == result["coincident"] == 1
    assert result["same_credit"] == 0
    assert pairing_check([(g, m.evaluate(g))]) == {"tested": 0}


def test_alignment_traces_instances_and_counts_each_hit_only_once():
    from joyrm.review import overlap

    events = play(1, "A", DRAW) + play(42, "Y", HIT, HIT) + play(2, "Y", HIT)
    boss = battle(events)
    assert overlap(boss, [{"result_play": 1}, {"result_play": 4}]) == {
        "linked": 14,
        "shared": 14,
        "results": [1, 4],
    }
    assert overlap(boss, [{"result_play": 8}]) == {
        "linked": 14,
        "shared": 0,
        "results": [],
    }
    for _, row in boss["events"][4:]:
        row[0] = 2
    assert overlap(boss, [{"result_play": 1}])["linked"] == 0


def test_audit_is_separate_from_scoring():
    from copy import deepcopy

    from joyrm.review import audit

    m = ReuseRewardModel()
    game = {
        "deck": ["INFLAME", "TWIN_STRIKE"],
        "won": True,
        "bosses": {"a": evidence(2), "b": evidence(1)},
    }
    snap = deepcopy(game)
    s = m.evaluate(game)
    assert audit(m, game, s)["alignment"]["share"] is None
    assert snap == game
    assert s == m.evaluate(snap)
    assert "alignment" not in audit(
        m, {"deck": game["deck"]}, m.evaluate({"deck": game["deck"]})
    )
