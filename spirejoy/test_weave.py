from copy import deepcopy

import pytest

from loom_reward import payout
from test_flux import interval
from test_video_rules import event, fight, game
from weave_reward import measure, observe, refreshed, terminal


def fetch(t, a=2, b=1, generated=False):
    move = (
        event(t, "gen", b, "x", "hand", True)
        if generated
        else event(t, "draw", b, "x", False)
    )
    return [
        event(t, "play", a, "s", False, 0, []),
        move,
        event(t, "finish", a, "s", []),
    ]


def hit(t, a=2, b=1, generated=False):
    return [
        *fetch(t, a, b, generated),
        event(t, "play", b, "x", False, 0, []),
        event(t, "hit", 9, 20, 10, True, ["self", 10, []]),
        event(t, "finish", b, "x", []),
    ]


def test_passive_tick_and_extra_hits_cannot_prove_reuse():
    old = interval()
    next_turn = [
        event(2, "play", 1, "x", False, 0, []),
        event(2, "finish", 1, "x", []),
        interval(2, 18)[-1],
    ]
    f = fight(*fetch(1), *old, deepcopy(old[-1]), *fetch(2), *next_turn)
    totals = measure(f, True)
    assert totals["bound"] == 58 and totals["fresh"] == 20
    assert totals["active"] == 0 and totals["pair"] == 0
    assert not measure(fight(*hit(1), *hit(1)), False)["active"]


def test_delta_caps_and_same_pair_diagnostic():
    second = interval(2, 18)
    second[0][-1][-1] = [[9, [["Z", 7, 12]]]]
    second[1][-1][2] = 6
    f = fight(*fetch(1), *interval(), *fetch(2), *second)
    result = measure(f, True)
    assert result["pair"] == result["active"] == result["fresh_active"] == 26
    assert result["bound"] == 38
    assert observe(game(f), True)[0] == pytest.approx((26 / 38) ** 0.5)
    second[1][-1][2] = 7
    assert (
        measure(fight(*fetch(1), *interval(), *fetch(2), *second), True)["active"] == 0
    )


def test_distinct_instances_turns_and_names():
    assert measure(fight(*hit(1), *hit(2, 3, 4)), False)["active"] == 0
    assert measure(fight(*hit(1), *hit(2, generated=True)), False)["active"] == 0
    f = fight(*hit(1), *hit(2, 2, 4))
    a = measure(f, False)
    assert a["active"] == 20 and not a["pair"]
    for _, (*_, e) in f["events"]:
        if e[0] in ("play", "finish", "draw"):
            e[2] = "blind"
    assert measure(f, False) == a
    assert measure(fight(*hit(1), event(2, "enemy"), *hit(2)), False)["active"] == 0


def test_nested_application_and_ambiguous_or_stale_status():
    first = interval()
    other = interval(2, 18)
    nested = [
        event(1, "play", 2, "s", False, 0, []),
        *first[:-1],
        event(1, "finish", 2, "s", []),
        first[-1],
    ]
    assert sum(x[1] for x in refreshed(fight(*nested, *other))[1].values()) == 18
    for x in [interval(2, 18, uid=6), interval(2, 18, target=2), interval(2, 20)]:
        assert refreshed(fight(*first, *x)) == (0, {})
    other[-1][-1][5][-1].append(["other", 124, 18])
    assert refreshed(fight(*first, *other)) == (0, {})


def test_end_only():
    assert terminal((0, 0, 0, 0), 0) == 0
    assert observe({"won": False}, False)[0] == 0
    with pytest.raises(ValueError):
        terminal((0, 0, 0, 0), 0.1)
    with pytest.raises(ValueError):
        observe({"won": True, "bosses": {}}, True)
    x = (1, payout(1, 0.5, 0.4), 0.5, 0.4)
    assert (
        terminal(x, 0.3)
        == terminal(x, 0)
        == pytest.approx(0.04 + 0.48 * (0.5**3 + 0.4))
    )
    assert terminal((1, 1, 1, 1), 1) == 1


def test_same_menu_sibling_replay_and_order():
    from types import SimpleNamespace

    from weave_checks import tally

    m = [3, 39, [[17, 23], [17, 18], [18, 0]], 0, 300]
    later = [3, 42, [[17, 41], [18, 0]], 1, 342]
    g = {
        "won": True,
        "deck": [],
        "bosses": {},
        "suffix": [1, 2],
        "floor": 49,
        "end": 390,
        "picks": [m, later],
        "value": 0.8,
    }
    arms = [
        dict(
            g,
            start=900,
            end=989,
            suffix=[2],
            fork=[300, 3, 0, j, 3],
            picks=[[*later[:4], 941]],
        )
        for j in range(3)
    ]
    arms[2].update(value=0.3)
    rule = SimpleNamespace(target=lambda x: x["value"], reference={"cut": 0.7})
    row = tally([g, *arms], rule)
    assert row["options"] == 3 and row["both_win"] == 1 and row["all_win"] == 1
    assert row["lost_high"] == 1 and row["high_varies"] == 1 and row["natural_win"] == 1
    assert row["safe_mixed"] == row["safe_selected_high"] == 1
    assert row["safe_random_expected"] == pytest.approx(2 / 3)
    assert row["safe_skip_high"] == row["missed_high"] == 0
    alt = [dict(g, value=0.3), dict(arms[0], value=0.3), *arms[1:]]
    missed = tally(alt, rule)
    assert missed["missed_high"] == missed["missed_high_on_win"] == 1
    assert missed["safe_mixed"] == 1 and missed["safe_selected_high"] == 0
    alt[-1]["won"] = False
    lost = tally(alt, rule)
    assert lost["safe_mixed"] == lost["safe_random_expected"] == 0
    with pytest.raises(ValueError):
        tally([g, *arms[:2]], rule)
    arms[0]["picks"][0][4] += 1
    with pytest.raises(ValueError):
        tally([g, *arms], rule)


def test_gradient_split_integrity():
    import numpy as np

    from weave_direction import residuals, split

    folds = np.arange(128) % 4
    chosen = split(folds, np.random.default_rng(175))
    assert np.all(np.bincount(folds[chosen]) == 16) and np.all(
        np.bincount(folds[~chosen]) == 16
    )
    with pytest.raises(ValueError):
        split(folds[:11], np.random.default_rng(1))
    gs = np.array([[[1.0, 2.0], [0.5, 0.2]], [[0.5, 0.5], [0.7, 0.7]]])
    x = residuals(gs)
    assert np.allclose((x * gs[:, 0]).sum(axis=-1), 0)
    assert np.allclose(x[1], 0)


def test_chance_pair_reference():
    from weave_repeat import check, count_pairs

    a = check(fight(*hit(1), *hit(2)))
    assert a["matches"] == 1 and a["expected"] == 0.5
    assert not check(fight(*hit(1), *hit(2, 3, 4)))["opportunities"]
    b = count_pairs({1: {1, 2, 3}, 2: {1, 2, 4}}, {1: {(1, 2)}, 2: {(2, 1)}})
    assert b["matches"] == 0 and b["expected"] == pytest.approx(2 / 36)
    with pytest.raises(ValueError):
        count_pairs({1: {1, 2}}, {1: {(2, 2)}})
