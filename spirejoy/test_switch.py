from copy import deepcopy

import numpy as np
import pytest

from switch_audit import study
from switch_fit import menu_target, sibling_baseline
from switch_reward import Relay, normalize, overlap, shares
from switch_trial import validate_split
from test_video_rules import event, fight, game, strike
from v9_collect import collect


def engine(driver="a", sink="z", offset=0, extra=True):
    a, b = offset + 1, offset + 2
    return fight(
        event(1, "play", a, driver, False, 0),
        event(1, "draw", b, sink, not extra),
        event(1, "finish", a, driver),
        event(1, "play", b, sink, False, 0),
        event(1, "hit", 95, 50, -25, True),
        event(1, "finish", b, sink),
        event(2, "hit", 93, 50, 0, False),
    )


def test_both_ends_require_paid_repeat_across_fights():
    g = game(engine())
    assert overlap(g) == (0.5, 0.5)
    g["bosses"]["2"] = engine(offset=40)
    assert overlap(g) == (0.5, 0.5)
    g["bosses"]["2"] = engine(driver="b")
    assert overlap(g) == (0, 0.5)
    g["bosses"]["2"] = engine(sink="b")
    assert overlap(g) == (0.5, 0)
    g["bosses"]["2"] = engine(extra=False)
    assert overlap(g) == (0, 0)


def test_invariant_to_type_renaming_and_noncombat_metadata():
    g = game(engine())
    z = game(engine("C", "D"))
    z.update(hp=3, deck=["unknown"] * 30, picks=[1], feedback="great")
    for role in ("Ironclad", "Silent"):
        f = Relay(role)
        assert 0 < f.target(g) == f.target(z) <= 1
        assert f.target({"won": False}) == 0
    with pytest.raises(ValueError):
        overlap(dict(g, won=1))
    with pytest.raises(ValueError):
        overlap(dict(g, bosses={"1": engine()}))


def test_ancestors_split_sink_paid_once():
    b = fight(
        event(1, "play", 1, "a", False, 0),
        event(1, "draw", 2, "b", False),
        event(1, "finish", 1, "a"),
        event(1, "play", 2, "b", False, 0),
        event(1, "draw", 3, "c", False),
        event(1, "finish", 2, "b"),
        event(1, "play", 3, "c", False, 0),
        event(1, "hit", 99, 100, 0, True),
        event(1, "finish", 3, "c"),
    )
    assert shares(b) == ({"a": 0.5, "b": 0.5}, {"c": 1.0})
    alt = deepcopy(b)
    for _, ev in alt["events"]:
        if "b" in ev[3]:
            ev[3][2] = "a"
    assert shares(alt) == ({"a": 1.0}, {"c": 1.0})
    assert overlap(game(fight(*strike(1, 1, 10)))) == (0, 0)


def test_uid_reuse_cannot_pay_itself():
    b = fight(
        event(1, "play", 1, "a", False, 0),
        event(1, "draw", 1, "a", False),
        event(1, "finish", 1, "a"),
        event(1, "play", 1, "a", False, 0),
        event(1, "hit", 95, 100, 0, True),
        event(1, "finish", 1, "a"),
    )
    assert overlap(game(b)) == (0, 0)


def test_check_normalization():
    assert [normalize(x, [0, 0.2, 0.5]) for x in (0, 0.2, 0.5, 1)] == [0, 0.5, 0.85, 1]
    with pytest.raises(ValueError):
        normalize(0.3, [0, 0.2, 0.1])


def test_other_repeats_only():
    x = np.arange(24).reshape(4, 3, 2)
    b = sibling_baseline(x, 2, 1)
    x[2, 1] = 5000
    assert np.array_equal(b, sibling_baseline(x, 2, 1))
    assert np.array_equal(b, x[[0, 1, 3], 1].mean(0))
    with pytest.raises(ValueError):
        sibling_baseline(x[:3], 0, 0)


def test_no_named_or_positional_prior_in_projection():
    y = np.array([[[1.0, 0.95], [1.0, 0.1], [1.0, 0.2]]] * 4)
    u = y[:, [1, 0, 2]]
    m, w, k = menu_target(y, u, 0)
    assert not m.any() and w == k == 0
    m, w, k = menu_target(y, u, 0.8)
    assert m.argmax() == 1 and 0 < w <= 1 and 0 < k <= 1
    n, v, t = menu_target(y[:, ::-1], u[:, ::-1], 0.8)
    assert np.allclose(m, n[::-1]) and v == pytest.approx(w) and t == pytest.approx(k)
    assert menu_target(y, y, 0.8)[2] == 0


def test_reversal_ties_and_independent_scoring():
    y = np.array([[[1.0, 0.95], [1.0, 0.1]]] * 4)
    u = y[:, ::-1]
    c, z = study(y, u, y[:2], u[:2])
    assert c["disjoint"] == c["strict_both_confirm"] == 1
    assert z["specific_minus_common"] == pytest.approx(0.34)
    c, z = study(y, u, u[:2], y[:2])
    assert c["strict_contradicted"] == 1
    assert z["specific_minus_common"] == pytest.approx(-0.34)
    c, z = study(y, u, y[:2], np.zeros_like(y[:2]))
    assert c["strict_unclear"] == 1
    c, z = study(y, y, y[:2], y[:2])
    assert c["disjoint"] == c["reversed"] == 0 and z["specific_minus_common"] == 0
    with pytest.raises(ValueError):
        study(y, u, y[:1], u[:2])


def test_fork_only_intervention(tmp_path):
    validate_split()
    with pytest.raises(ValueError):
        collect(tmp_path, [], [123], "eval", after=["b", "c", "d"])


def test_overlapping_autoplays_match_by_uid():
    from soft_window import markers
    from v9_score import raw

    b = fight(
        event(1, "play", 1, "a", False, 0),
        event(1, "draw", 2, "b", False),
        event(1, "play", 2, "b", True, 0),
        event(1, "finish", 1, "a"),
        event(1, "hit", 99, 100, 0, True),
        event(1, "finish", 2, "b"),
    )
    assert shares(b) == ({"a": 1}, {"b": 1})
    assert markers(b) == set()
    assert Relay("Silent").target(game(b)) > 0
    with pytest.raises(ValueError, match="unbalanced"):
        raw(fight(event(1, "play", 1, "a", False, 0), event(1, "finish", 2, "b")))
    with pytest.raises(ValueError, match="unfinished"):
        raw(fight(event(1, "play", 1, "a", False, 0)))


def test_extension_minimizes_uncovered_types_without_name_priority():
    from switch_expand import cover

    s = {(1, 1): {11, 12}, (1, 2): {14}, (2, 5): {13, 14}, (2, 6): {11, 12}}
    original = cover({13}, s)
    assert original == [(1, 1), (2, 5)]
    assert cover({-13}, {k: {-t for t in a} for k, a in s.items()}) == original
    assert cover({11, 12, 13, 14}, s) == []


def test_autoplay_trace_reaches_a_hit_through_an_extra_draw():
    from switch_window import autoplay

    b = fight(
        event(1, "play", 1, "a", False, 0),
        event(1, "discard", 2, "b"),
        event(1, "discard", 3, "c"),
        event(1, "finish", 1, "a"),
        event(1, "play", 2, "b", True, 0),
        event(1, "draw", 4, "d", False),
        event(1, "finish", 2, "b"),
        event(1, "play", 3, "c", True, 0),
        event(1, "finish", 3, "c"),
        event(1, "play", 4, "d", False, 0),
        event(1, "hit", 95, 40, 10, True),
        event(1, "finish", 4, "d"),
    )
    assert autoplay(b) == {
        "automatic": 2,
        "reaches_hit": 1,
        "reaches_block_only": 0,
        "no_traced_return": 1,
        "repeated_fights": 0,
    }


def test_cli_uses_same_terminal_rewards_and_evaluation():
    from switch_play import scores

    g = dict(game(engine()), floor=49, deck=[])
    r = Relay("Silent")
    y = [scores(g, "Silent", k) for k in ("win", "pulse", "relay")]
    assert len({q["proxy_high"] for q in y}) == 1
    assert [q["terminal_reward"] for q in y] == pytest.approx(
        [1.0, 0.2 + 0.8 * r.base.target(g), 0.2 + 0.8 * r.target(g)]
    )
    for k in ("win", "pulse", "relay"):
        assert scores(dict(g, won=False), "Ironclad", k)["terminal_reward"] == 0


def test_common_selector_averages_ties_without_inspecting_confirmation():
    from switch_audit import budgets

    y = np.array([[[1.0, 0.95], [1.0, 0.1]]] * 4)
    u = y[:, ::-1]
    a = budgets(y, u, y[:2], y[:2])
    assert a["four_minus_uniform"] == pytest.approx(0)
    b = budgets(y, y, u[:2], u[:2])
    assert b["four_minus_uniform"] < 0
    assert b["four_minus_one"] == pytest.approx(0)
