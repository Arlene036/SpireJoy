"""Regression fixtures for standalone JoyRM 4, signal isolation and replay integrity."""

import json
import subprocess
import sys
from copy import deepcopy

import numpy as np
import pytest

from joyrm.realized import timeline
from joyrm.rise import RiseRewardModel, growth, inspect_deck
from rise_bundle import build, verify
from rise_fit import relabel
from test_realized import HIT, play


def fight(levels, opening=1, end=None, extra=None):
    events = []
    points = []

    def put(t, s, a):
        events.append([len(events), [t, 0, 0, a]])
        points.append(s)

    put(0, 0, ["begin"])
    put(1, opening, ["draw", 1, "INFLAME", True])
    for a in play(1, "INFLAME", ["power", "Strength", 4, True]):
        put(1, opening, a)
    for t, s in enumerate(levels, 1):
        if extra:
            for a in extra:
                put(t, s, a)
        for a in play(2, "TWIN_STRIKE", HIT, HIT):
            put(t, s, a)
    if end is not None:
        put(len(levels), end, ["block", 1])
    return {"events": events, "opening_index": 1, "strength": points, "boss": "test"}


def run(b):
    return {
        "deck": ["INFLAME", "TWIN_STRIKE"],
        "won": True,
        "bosses": {"a": b, "b": deepcopy(b)},
    }


@pytest.mark.parametrize(
    "levels,end,expected",
    [
        ([8, 8], None, 0.7),
        ([8, 8], 4, 0.3),
        ([8, 1], 1, 0),
        ([8], 8, 0),
        ([1, 1], 40, 0),
        ([1, 1, 1, 1, 1, 2, 99, 99], 99, 0),
        ([20, 20], None, 1),
        ([5, 5], -1, 0),
        ([2, 5, 8], 6, 0.4),
    ],
)
def test_growth_requires_early_hits_and_retained_stacks(levels, end, expected):
    b = fight(levels, end=end)
    assert growth(b, timeline(b)[1])["score"] == expected


def test_expired_strength_never_credits_multihit_or_training_score():
    judge = RiseRewardModel()
    stale = judge.evaluate(run(fight([1, 1])))
    assert stale["previous_joy"] > 0 and stale["realized"] == stale["scaling"] == 0
    good = judge.evaluate(run(fight([5, 5])))
    assert good["growth_bonus"] > 0 and good["reward"] > stale["reward"]
    assert judge({"won": False, "deck": ["INFLAME"]}) == 0
    assert "reward" not in judge.evaluate({"deck": ["INFLAME"]})


def test_missing_or_wrong_snapshot_rejected():
    b = fight([4, 4])
    b["strength"].pop()
    with pytest.raises(ValueError, match="strength"):
        RiseRewardModel()(run(b))


def test_disconnected_card_requires_actual_waste_and_no_alternative_use():
    model = RiseRewardModel()
    card = "GRAND_FINALE"
    draw = ["draw", 7, card, True]
    game = run(fight([6, 6], extra=[draw]))
    game["deck"].append(card)
    r = model.evaluate(game)
    assert r["gap_cost"] == 0.08 and r["stranded"][0]["draws"] == [[1, 1], [2, 1]]
    assert model(dict(game, deck=game["deck"] * 2)) == r["reward"]
    for usage in [
        play(7, card, HIT),
        play(3, "A", ["discard", 7, card]),
        play(3, "A", ["burn", 7, card]),
    ]:
        alternative = deepcopy(game)
        alternative["bosses"]["b"] = fight([6, 6], extra=usage)
        assert model.evaluate(alternative)["gap_cost"] == 0
    solo = deepcopy(game)
    solo["bosses"]["a"] = fight([6, 6])
    assert model.evaluate(solo)["gap_cost"] == 0
    assert (
        model.evaluate(
            run(fight([6, 6], extra=[["gen", 7, card, 0, True], draw]))
            | {"deck": game["deck"]}
        )["off_axis"]
        == 0
    )


def test_generic_utility_and_secondary_engines_are_protected():
    result = {
        "profiles": {"other": {"score": 1, "partners": {"fuel": {"y": 1}}}},
        "matches": [{"anchor": "x", "family": "other", "potential": 1}],
    }
    cards = {
        "x": set(),
        "y": set(),
        "z": {"guard"},
        "e": {"energy"},
        "d": {"draw"},
        "u": set(),
    }
    assert inspect_deck(result, cards, set(cards)) == [{"key": "u", "incomplete": []}]


def test_standalone_matches_and_no_size_or_hp_bonus(tmp_path):
    f = tmp_path / "m.pyz"
    assert build(f) == build(tmp_path / "copy.pyz")
    verify(f)
    g = run(fight([7, 7]))
    judge = RiseRewardModel()
    score = judge(g)
    assert judge(dict(g, hp=5, deck=g["deck"] + ["DEFEND_IRONCLAD"] * 15)) == score
    out = subprocess.check_output(
        [sys.executable, "-I", "-S", f], input=json.dumps(g), text=True, cwd=tmp_path
    )
    assert json.loads(out) == judge.evaluate(g)


def test_payoff_alignment_preserves_branch_identity(tmp_path):
    p = tmp_path / "key.npz"
    np.savez(p, game=np.array([1, 1, 0, 2]))
    x = {"target": np.array([[1.0, 1.0], [1.0, 1.0], [0.0, 0.0], [1.0, 1.0]])}
    relabel([(p, 4)], x, {"key": [0, 0.57, 0.73]}, branched=True)
    assert x["target"][:, 1].tolist() == [0.57, 0.57, 0, 0.73]
    with pytest.raises(ValueError):
        relabel([(p, 4)], x, {"key": [0.8, 0, 0.5]}, branched=True)


def test_next_encounter_round_zero_cannot_reset_score_or_hide_stranded_draws():
    model = RiseRewardModel()
    game = run(fight([6, 6], extra=[["draw", 7, "GRAND_FINALE", True]]))
    game["deck"].append("GRAND_FINALE")
    expected = model.evaluate(game)
    b = game["bosses"]["a"]
    b["events"].append([len(b["events"]), [0, 0, 0, ["power", "next", 1, False]]])
    b["strength"].append(0)
    actual = model.evaluate(game)
    assert actual["growth"] == expected["growth"]
    assert actual["off_axis"] == 1 and actual["reward"] == expected["reward"]


def test_trigger_evidence_can_cross_turns_without_a_card_list():
    from joyrm.lasting import inspect

    rows = []
    strength = []

    def add(turn, points, events):
        for e in events:
            rows.append([len(rows), [turn, 0, 0, e]])
            strength.append(points)

    add(0, 0, [["begin"]])
    add(1, 0, play(1, "source", ["power", "custom", 1, True]))
    for t in (2, 3):
        add(t, t - 2, [["flash", "custom", "self"], ["power", "Strength", 1, True]])
        add(t, t - 1, play(2, "other", HIT))
    b = {"events": rows, "strength": strength, "opening_index": 0}
    assert inspect(b, {"source", "other"})[0]["turns"][1]["turn"] == 3
    assert not inspect(b, {"source"})
    rows[4][1][3][2] = 17
    assert not inspect(b, {"source", "other"})


def test_controlled_menu_contrast_preserves_ties_and_losses():
    from rise_signal import contrast

    base = [[0, 0.25, 0.5, 0.25]] * 3
    after = [[0, 0.75, 0.5, 0.25]] * 3
    result = contrast(base, after)
    assert result["label_flips"] == 1
    assert result["win_order_flips"] == result["win_ties_broken"] == 3
    assert result["both_won"] == 9
    assert contrast(base, base)["label_flips"] == 0
