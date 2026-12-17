from math import sqrt

import numpy as np
import pytest

from reprise_audit import COLUMNS, folds
from reprise_reward import Reprise, observe
from reprise_reward import fight as payoff
from reprise_trial import DEV, validate_split
from tempo_fit import preferences
from test_tempo import refresh
from test_video_rules import event, fight, game, strike


def chain(t, source, sink, amount=10):
    return [
        event(t, "play", source, "one", False, 0),
        event(t, "draw", sink, "two", False),
        event(t, "finish", source, "one"),
        *strike(t, sink, amount)[1:],
    ]


def test_effective_roles_across_turns_preserve_exact_instance():
    a = chain(1, 1, 2)
    score, facts = payoff(fight(*a, *chain(3, 1, 2)))
    assert score == 1
    assert facts["repeated_sources"] == facts["repeated_payoffs"] == 1
    assert facts["late"] == 2
    for left, right in [(1, 4), (3, 2)]:
        assert payoff(fight(*a, *chain(2, left, right)))[0] == pytest.approx(sqrt(0.5))
    for other in (chain(2, 3, 4), chain(1, 1, 2), chain(2, 2, 1), chain(2, 1, 2, 0)):
        assert payoff(fight(*a, *other))[0] == 0


def test_overkill_multi_hit_enemy_phase_and_delayed_effects():
    a = refresh(1, 1)
    b = refresh(2, 1)
    split = [
        *b[:2],
        event(2, "hit", 501, 50, 15, True),
        event(2, "hit", 501, 15, -90, True),
        b[-1],
    ]
    original = payoff(fight(*a, *b))
    assert payoff(fight(*a, *split)) == original
    assert original[0] == pytest.approx(sqrt(0.5))
    assert payoff(fight(*a, *b[:2], event(2, "enemy"), *b[2:]))[0] == 0
    assert payoff(fight(*a, *b[:2], b[-1], event(2, "hit", 501, 50, 0, False)))[0] == 0
    assert payoff(fight(*a, *strike(2, 1, 50)))[0] == 0
    assert payoff(fight(*a, *b, *refresh(3, 1, 5)))[0] < original[0]


def test_nested_sources_split_budget_and_no_dry_loop_credit():
    def nested(t):
        return [
            event(t, "play", 1, "a", False, 0),
            event(t, "draw", 2, "b", False),
            event(t, "finish", 1, "a"),
            *chain(t, 2, 3),
        ]

    data = {}
    s, v = payoff(fight(*nested(1), *nested(2)), detail=data)
    assert s == 1 and v["linked"] == 20 and v["repeated_sources"] == 2
    assert data["supply"][1][1] == data["supply"][2][1] == 5
    assert data["output"][3][1] == 10
    with pytest.raises(ValueError):
        payoff(fight(*refresh(1, 1, 0)))


def test_terminal_no_named_bonus_health_deck_or_player_decision():
    validate_split()
    assert len(DEV) == 64
    for role in ("Ironclad", "Silent"):
        rule = Reprise(role)
        x = game(fight(*chain(1, 1, 2), *chain(4, 1, 2)))
        val = rule.target(x)
        assert (
            0.5 <= val <= 1
            and rule.target(dict(x, hp=1, deck=[0] * 90, picks=["x"])) == val
        )
        assert rule.target({"won": False}) == 0
        with pytest.raises(ValueError):
            observe({"won": True, "bosses": {}})
        with pytest.raises(ValueError):
            observe({"won": 1})


def test_rank_signal_uses_new_channel_even_when_it_disagrees_with_old():
    y = np.array([[[1, 0, 1], [1, 1, 0], [0, 0, 0]]])
    menus = [(role, 1, None, None, y, None) for role in ("Ironclad", "Silent")]
    pairs, _ = preferences(menus, "reprise")
    assert sum(w for _, a, b, w in pairs if (a, b) == (0, 1)) == pytest.approx(0.65)
    assert not any((a, b) == (1, 0) for _, a, b, _ in pairs)


def test_selection_audit_excludes_held_stream_and_averages_ties():
    y = np.zeros((4, 2, len(COLUMNS)))
    y[:2, 0] = 1
    y[2:, 1] = 1
    assert folds(y, "win")[1] == pytest.approx(-0.5)
    assert np.allclose(folds(y * 0, "win"), 0)
    with pytest.raises(ValueError):
        folds(y[:3], "win")


def test_held_output_analysis_requires_shared_type_across_both_bosses():
    from reprise_drivers import leading
    from reprise_expand import validate

    validate()
    b = fight(*chain(1, 1, 2))
    c = fight(*chain(1, 5, 6))
    assert leading([b, c]) == ("card", 1.0)
    assert leading([b, fight(*strike(1, 6, 10))]) == ("unresolved", 0.0)


def test_annotations_agree_with_raw_reward():
    from reprise_review import explain

    b = fight(*chain(1, 10, 12), *chain(4, 10, 12))
    rows = explain(b)
    assert len(rows) == 2 and "#10" in rows[0] and "#12" in rows[1]
    assert all("第 1 回合" in t and "第 4 回合" in t for t in rows)
