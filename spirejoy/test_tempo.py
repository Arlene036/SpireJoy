from copy import deepcopy

import numpy as np
import pytest

from tempo_data import choose
from tempo_fit import comparisons, preferences
from tempo_reward import Tempo, observe
from tempo_reward import fight as renew
from tempo_trial import validate_split
from test_video_rules import event, fight, game, strike


def refresh(t, u, n=50):
    return [
        event(t, "draw", u, "item", False),
        event(t, "play", u, "item", False, 1),
        event(t, "hit", 501, n, 0, True),
        event(t, "finish", u, "item"),
    ]


def test_credit_requires_play_before_payoff():
    assert renew(fight(event(1, "draw", 1, "a", False), *strike(1, 2, 50)))[0] == 0
    assert renew(fight(*strike(1, 2, 50), *refresh(1, 3, 0)))[0] == 0
    assert renew(fight(*refresh(1, 3, 50)))[0] == pytest.approx(0.35 / np.sqrt(3))


def test_no_multihit_overkill_or_empty_draw_inflation():
    x = refresh(1, 1)
    a = renew(fight(*x))
    b = renew(
        fight(
            *x[:2],
            event(1, "hit", 501, 50, 25, True),
            event(1, "hit", 501, 25, -999, True),
            x[-1],
            *[event(1, "draw", i, "item", False) for i in range(10, 17)],
        )
    )
    assert a == b
    c = renew(
        fight(*x, event(2, "play", 1, "item", False, 0), event(2, "finish", 1, "item"))
    )
    assert a == c


def test_handoff_is_scoped_to_the_players_turn():
    x = refresh(1, 1)
    for end in ["enemy", "burn", "discard", "gen"]:
        e = {
            "enemy": event(1, "enemy"),
            "burn": event(1, "burn", 1, "item"),
            "discard": event(1, "discard", 1, "item"),
            "gen": event(1, "gen", 1, "item", "hand", True),
        }
        assert renew(fight(x[0], e[end], *x[1:]))[0] == 0
    assert renew(fight(x[0], *refresh(2, 1)[1:]))[0] == 0
    assert renew(fight(x[0], event(1, "draw", 1, "item", True), *x[1:]))[0] == 0


def test_active_discard_followed_by_auto_only_once():
    rows = [
        event(1, "play", 2, "a", False, 0),
        event(1, "draw", 3, "b", False),
        event(1, "discard", 3, "b"),
        event(1, "finish", 2, "a"),
        event(1, "play", 3, "b", True, 0),
        event(1, "finish", 3, "b"),
        event(1, "hit", 99, 50, 0, False),
    ]
    s, r = renew(fight(*rows))
    assert s > 0 and r["via_auto"] == 1 and r.get("via_draw", 0) == 0
    wrong = deepcopy(rows)
    wrong[4][-1][1] = 4
    wrong[5][-1][1] = 4
    assert renew(fight(*wrong))[0] == 0
    assert renew(fight(*rows[1:3], *rows[4:]))[0] == 0
    assert renew(fight(*rows[:4], event(1, "enemy"), *rows[4:]))[0] == 0


def test_repeated_output_in_late_turns():
    x = renew(fight(*refresh(1, 1, 100)))
    y = renew(fight(*refresh(1, 1), *refresh(2, 2)))
    z = renew(fight(*refresh(9, 1), *refresh(11, 2), *strike(18, 4, 0)))
    assert y == z and y[0] > x[0]
    assert y[1]["repeat"] == 1


def test_player_metadata_and_card_name_do_not_enter_rule():
    g = game(fight(*refresh(1, 1), *refresh(2, 2)))
    other = deepcopy(g)
    other.update(hp=1, picks=[[1, 2, 3]], deck=["foo"] * 35, ratings=[5])
    for b in other["bosses"].values():
        for _, (_, _, _, e) in b["events"]:
            if e[0] in ("draw", "play", "finish"):
                e[2] = "anonymous"
    for k in ("Ironclad", "Silent"):
        f = Tempo(k)
        assert f.target(g) == f.target(other) and 0 < f.target(g) <= 1
        assert f.target(dict(other, won=False)) == 0
    with pytest.raises(ValueError):
        observe(dict(g, bosses={}))
    with pytest.raises(ValueError):
        observe(dict(g, won=1))


def test_quality_pairs_require_two_wins():
    grid = np.array([[[1, 0.35, 0.9], [1, 0.8, 0.8], [0, 0, 0]]])
    assert [t[:2] for t in comparisons(grid, 0)] == [(0, 2), (1, 2)]
    assert [t[:2] for t in comparisons(grid, 1)] == [(1, 0)]
    assert [t[:2] for t in comparisons(grid, 2)] == [(0, 1)]
    assert [t[:2] for t in comparisons(grid[:, ::-1], 2)] == [(2, 1)]
    assert not list(comparisons(np.vstack([grid, grid[:, [1, 0, 2]]]), 2))
    grid[0, 2, 1] = 1
    with pytest.raises(ValueError):
        list(comparisons(grid, 1))


def test_balanced_preference_weights_and_no_card_lookup():
    g = np.array([[[1, 0.35, 0.9], [1, 0.8, 0.8], [0, 0, 0]]])
    menus = [
        (k, act, None, None, g, None)
        for k in ["Ironclad", "Silent"]
        for act in [1, 1, 1, 2]
    ]
    for label in ["win", "pulse", "tempo"]:
        rows, meta = preferences(menus, label)
        assert sum(t[-1] for t in rows) == pytest.approx(1)
        assert sum(w for i, a, b, w in rows if i == 3) == pytest.approx(0.25)
        assert ("quality" in meta) == (label != "win")
        if label == "win":
            assert all(b == 2 for i, a, b, w in rows)
        else:
            assert sum(w for i, a, b, w in rows if b != 2) == pytest.approx(0.65)


def test_equal_mass_by_act_then_screen():
    validate_split()
    groups = [(1, "a", 1, "x")] * 10 + [(2, "b", 1, "y"), (2, "c", 2, "z")]
    sample = choose(groups, 100, np.random.default_rng(10))
    assert [sample.count(k) for k in "xyz"] == [50, 25, 25]
    with pytest.raises(ValueError):
        choose([], 1, np.random.default_rng(10))


def test_inventory_edits_preserve_both_views():
    from tempo_probe import signature, swap

    r = {
        "cat": np.array([[7, 8], [9, 8], [7, 8]]),
        "cont": np.zeros((3, 1)),
        "tok_flags": np.ones(3),
        "pool_vid": np.array([7, 9]),
        "pool_w": np.ones(2),
        "cls_tok": np.array([2]),
    }
    slots = np.arange(2)
    pattern = signature(r, 0, 0)
    first, second = swap(r, slots, (7, 10), 0, pattern)
    assert first["cat"].tolist() == r["cat"].tolist()
    assert second["cat"][:, 0].tolist() == [10, 9, 7]
    assert second["pool_vid"].tolist() == [10, 9] and r["pool_vid"][0] == 7
    assert swap(r, slots, (7, 9), 0, pattern) is None
    r["pool_w"][0] = 2
    assert swap(r, slots, (7, 10), 0, pattern) is None


def test_evidence_ablation_and_fixed_measurement():
    from tempo_play import scores
    from tempo_report import sensitivity

    g = game(fight(*refresh(1, 1), *refresh(2, 2)))
    g.update(floor=49, deck=[1])
    original = deepcopy(g)
    assert sensitivity(g, "draw") == 0
    assert sensitivity(g, "play") == observe(g)[0]
    assert g == original
    with pytest.raises(ValueError):
        sensitivity(g, "other")
    a, b, c = [scores(g, "Silent", arm) for arm in ("win", "pulse", "tempo")]
    assert a["terminal_reward"] == 1
    assert a["proxy_high"] == b["proxy_high"] == c["proxy_high"]
    assert b["terminal_reward"] <= c["terminal_reward"] <= 1
    assert c["terminal_reward"] == pytest.approx(0.2 + 0.8 * Tempo("Silent").target(g))
    for arm in ("win", "pulse", "tempo"):
        assert scores(dict(g, won=False), "Ironclad", arm)["terminal_reward"] == 0


def test_launcher_rejects_wrong_calibration(tmp_path):
    import json

    from tempo_play import run

    (tmp_path / "summary.json").write_text(
        json.dumps({"label": "win", "alpha": 0, "config": {"tempo": "tampered"}})
    )
    with pytest.raises(ValueError, match="calibration"):
        run(tmp_path, "Silent", 77)


def test_depth_schedule_uses_distinct_starts_and_no_id_priority():
    from tempo_depth import choose

    known = {1: {2}, 2: {3, 4}, 3: {6, 7, 8}}
    choices = {(2, 90): {1}, (3, 88): {1, 2}, (3, 80): {2}, (1, 1): {3}, (4, 7): {1, 4}}
    first, after = choose(known, choices, 2)
    assert first == {4: 7, 3: 88}
    assert after[1] == {2, 3, 4} and known[1] == {2}

    def rename(items):
        return {91 - i for i in items}

    other, _ = choose(
        {91 - k: v for k, v in known.items()},
        {k: rename(v) for k, v in choices.items()},
        2,
    )
    assert other == first


def test_second_pass_values_context_over_novelty():
    from tempo_depth import choose

    choices = {(2, 17): {1, 2}, (2, 26): {3, 4, 5}}
    assert choose({1: {4}, 2: {6, 7}}, choices, 1, (1, 2))[0] == {2: 17}


def test_possession_is_not_usage():
    from tempo_report import utilization

    g = game(fight(event(1, "draw", 1, "GRAND_FINALE", True), *strike(1, 2, 20)))
    g["deck"] = [["GRAND_FINALE", True]]
    assert utilization(g, "Silent")["GRAND_FINALE"] == {
        "draw": 2,
        "held_wins": 1,
        "copies": 1,
        "played_wins": 0,
    }
    assert not utilization(dict(g, won=False), "Silent")
