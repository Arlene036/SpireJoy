from collections import Counter

import numpy as np
import pytest

from v91_audit import check_pairs, detailed
from v91_collect import ROLES, offered, reservoir, schedule, verify
from v91_probe import missing


def fixture(offset=0):
    def card(key):
        return [17, offset + key]

    picks = [
        [1, 1, [card(1), card(2), [18, 0]], 0, 10],
        [1, 2, [card(2), card(3), [18, 0]], 1, 11],
        [1, 4, [card(4), card(5), card(6), [18, 0]], 0, 14],
        [2, 18, [card(2), card(3), [18, 0]], 2, 22],
        [2, 20, [card(7), card(7), [18, 0]], 0, 30],
    ]
    return {(r, s): {"picks": picks} for r in ROLES for s in range(1, 5)}


def test_counts_ignore_names_wins_and_action_preferences():
    records = fixture()
    prior = {r: Counter({1: 9, 2: 2}) for r in ROLES}
    plan, conf, stats = schedule(records, prior, range(1, 5))
    other = fixture(88)
    for d in other.values():
        d["won"] = False
        for item in d["picks"]:
            item[3] = len(item[2]) - 1
    shifted = {r: Counter({89: 9, 90: 2}) for r in ROLES}
    assert (plan, conf, stats) == schedule(other, shifted, range(1, 5))
    for (r, s), g in records.items():
        assert set(conf.get((r, s), [])) <= set(plan[r, s])
        controls = reservoir(r, s, g["picks"])
        lut = {i: (a, len(o)) for a, _, o, _, i in g["picks"]}
        assert sorted(lut[i] for i in plan[r, s]) == sorted(
            lut[i] for i in controls.values()
        )
    assert offered([[17, 1], [17, 1], [18, 0]]) == {1}


def test_set_cover_completes_without_duplicates(monkeypatch):
    import v91_probe

    monkeypatch.setattr(v91_probe, "STARTS", range(1, 5))
    records = fixture()
    plan = {t: [10, 22] for t in records}
    probes = missing(records, {r: Counter() for r in ROLES}, plan)
    for r in ROLES:
        seen = set()
        for (who, s), g in records.items():
            if who == r:
                for act, _, o, _, i in g["picks"]:
                    if i in plan[r, s] or any(i in p.get((r, s), []) for p in probes):
                        seen.update(offered(o))
        assert seen == set(range(1, 8))


def test_verification_fails_on_changed_parent_or_incomplete_grid(monkeypatch):
    import v91_collect

    records = fixture()
    main = records["Silent", 1]
    branches = [{"fork": [10, 1, z, a, 3]} for z in range(4) for a in range(3)]
    monkeypatch.setattr(v91_collect, "read", lambda _: [main, *branches])
    args = ([("Silent", 1, None)], records, {("Silent", 1): [10]})
    verify(*args)
    branches.pop()
    with pytest.raises(ValueError, match="intervention"):
        verify(*args)
    monkeypatch.setattr(v91_collect, "read", lambda _: [{}])
    with pytest.raises(ValueError, match="replay"):
        verify(*args)


def test_confirmation_uses_training_direction_and_fresh_means():
    g = np.array([[[1, 0.8], [1, 0.1]]] * 4)
    d = check_pairs(g, g[:, ::-1])
    assert d["all"] == d["both_won_again_negative"] == d["all_reversed"] == 1
    assert d["all_replicated"] == 0
    assert check_pairs(g, np.ones_like(g))["all_tied"] == 1
    assert check_pairs(np.ones_like(g), g)["all"] == 0
    with pytest.raises(ValueError):
        check_pairs(g, g[:1])


def test_delayed_trigger_cannot_cross_boss_turn_or_redraw():
    events = [
        (1, ["play", 1, "A", False]),
        (1, ["discard", 2, "B"]),
        (1, ["play", 2, "B", True]),
        (2, ["discard", 3, "B"]),
        (2, ["draw", 3, "B"]),
        (2, ["play", 3, "B", True]),
        (2, ["discard", 4, "B"]),
        (3, ["play", 4, "B", True]),
    ]
    game = {
        "bosses": {
            "1": {"events": [[i, [t, 0, 0, e]] for i, (t, e) in enumerate(events)]}
        }
    }
    assert detailed(game, "A") == {
        "draws": 0,
        "discards": 0,
        "casts": 1,
        "auto_after": 1,
        "later_plays": 3,
    }
    assert detailed(game, "C")["auto_after"] == 0


def test_diagnostic_replay_checks_turns_shop_and_state():
    from v91_replay import summarize

    game = {"start": 0, "end": 20, "picks": [[3, 41, [[17, 5]], 0, 2]], "removals": 1}
    branch = dict(
        game,
        start=16,
        end=36,
        picks=[[3, 41, [[17, 5]], 0, 18]],
        audit=[
            ["remove", 42, 7],
            ["playable", 1, 1, [7, 7], None],
            ["playable", 1, 1, [7], 7],
            ["playable", 2, 1, [7], None],
        ],
    )
    assert summarize(branch, 7, game) == {
        "removed_at": [42],
        "playable_turns": 2,
        "manual_plays": 1,
    }
    with pytest.raises(ValueError, match="diverged"):
        summarize(branch, 7, dict(game, end=19))
    branch["audit"].pop(0)
    with pytest.raises(ValueError, match="shop action"):
        summarize(branch, 7, game)
