import numpy as np
import pytest

from axis_rollout import OPENINGS
from axis_trial import DEV
from prism_collect import TRAIN
from relay_cache import paths
from relay_data import centered
from relay_fit import ARMS
from v9_collect import TEST


def test_fresh_sample_and_objective_contract():
    assert set(OPENINGS).isdisjoint((*TRAIN, *DEV, *TEST))
    assert ARMS["relay"] == ("binary", 1)
    assert ARMS["binary"] == ("binary", 0)
    assert ARMS["continued"] == ("span", 1)
    assert (
        paths("binary", "Silent", OPENINGS[0])[1]
        != paths("span", "Silent", OPENINGS[0])[1]
    )
    with pytest.raises(ValueError):
        paths("binary", "Silent", TEST[0])


def test_equal_hero_mass_and_no_mixed_baselines():
    rng = np.random.default_rng(333)
    data = np.array(
        [
            (route, hero, fold)
            for route in range(3)
            for hero in range(2)
            for fold in range(4)
            for _ in range(hero + 2)
        ]
    )
    x = {
        "route": data[:, 0],
        "hero": data[:, 1],
        "fold": data[:, 2],
        "state": rng.normal(size=(len(data), 5)),
        "target": rng.random((len(data), 2)),
    }
    adv, weight = centered(x)
    for k in range(3):
        for hero in range(2):
            m = (x["route"] == k) & (x["hero"] == hero)
            assert weight[m].sum() == pytest.approx(0.5)
            np.testing.assert_allclose(np.mean(adv[m] ** 2, axis=0), 1)
    affected = (data[:, 0] == 1) & (data[:, 1] == 0)
    x["target"][affected, 1] = 0
    after, _ = centered(x)
    np.testing.assert_allclose(adv[:, 0], after[:, 0])
    np.testing.assert_allclose(adv[~affected], after[~affected])
    assert not after[affected, 1].any()
    x["route"][affected] = 0
    with pytest.raises(ValueError):
        centered(x)


def test_no_confirmation_leakage_or_tie_switching():
    from relay_recheck import aggregate, nominations

    x = np.zeros((4, 3, 3))
    z = [5, -1, 1]
    x[:2, :, 0] = 1
    x[:2, :, 1] = [[0.2, 0.9, 0.55], [0.4, 0.1, 0.55]]
    x[2:, 0] = [1, 0.6, 1]
    rows = nominations(x, z)
    assert rows["one"]["initial_rule"] == pytest.approx(0.7)
    for k in ("strict", "two"):
        assert rows[k]["changed"] == 1
        assert rows[k]["initial_rule"] == pytest.approx(0.25)
        assert rows[k]["held_rule"] == pytest.approx(-0.6)
        assert rows[k]["held_high"] == -1
    assert not rows["win"]["changed"]
    x[2:, 1:] = [1, 0.9, 0]
    after = nominations(x, z)
    assert after["two"]["initial_rule"] == rows["two"]["initial_rule"]
    assert after["two"]["held_rule"] == pytest.approx(0.3)
    out = aggregate([(12, rows["two"]), (12, after["two"])])
    assert out["openings"] == 1
    assert out["deltas"]["held_rule"] == pytest.approx([-0.15] * 3)
    x[1] = 0
    assert not nominations(x, z)["strict"]["changed"]
    with pytest.raises(ValueError):
        nominations(x[:-1], z)


def test_supply_can_change_payoff_card_without_confusing_a_generator_for_a_loop():
    from relay_engine import supply
    from test_reprise import chain
    from test_video_rules import event, fight, strike

    def spawned(t):
        return [
            event(t, "play", 2, "B", False, 0),
            event(t, "gen", 10 + t, "C", "hand", True),
            event(t, "finish", 2, "B"),
            *strike(t, 10 + t, 20)[1:],
        ]

    def backed(t):
        return [*chain(t, 1, 2)[:3], *spawned(t)]

    a = supply(fight(*spawned(1), *spawned(2)))
    assert a["repeated"] == 1 and a["embedded"] == 0
    b = supply(fight(*backed(1), *backed(2)))
    assert b == {"supported": 0.5, "embedded": 0.5, "repeated": 1}
    assert supply(fight(*chain(1, 5, 6), *chain(3, 5, 7)))["embedded"] == 1
    assert supply(fight(*chain(1, 5, 6), *chain(3, 8, 6)))["embedded"] == 0
    for f in (
        fight(*chain(1, 5, 6), *chain(1, 5, 7)),
        fight(*chain(1, 5, 6), event(2, "enemy"), *chain(2, 5, 7)),
    ):
        assert supply(f)["repeated"] == 0
    assert (
        supply(fight(*chain(1, 5, 6), *chain(2, 5, 7), *strike(3, 9, 30)))["embedded"]
        == 0.4
    )


def test_snapshot_requires_correct_recipient_increment_and_instance():
    from relay_trace import bind, recurrent
    from test_video_rules import event, fight

    def trace(target=51, uid=10, after=15, by=None):
        v = [[51, [["kind", 10, after]]]]
        return fight(
            event(1, "play", 1, "X", False, 0, [[51, [["kind", 10, 3]]]]),
            event(1, "power", "kind", 12, False, [target, by]),
            event(1, "finish", 1, "X", v),
            event(1, "hit", 51, 100, 85, False, [None, 15, [["kind", uid, 15]]]),
            event(2, "play", 2, "Y", False, 0, v),
            event(2, "finish", 2, "Y", v),
            event(2, "hit", 51, 85, 72, False, [None, 13, [["kind", uid, 13]]]),
        )

    assert recurrent(bind(trace())) == 28
    for b in (trace(target=52), trace(uid=11), trace(after=14), trace(by=55)):
        assert recurrent(bind(b)) == 0
    assert recurrent(bind(trace()), 1) == 0


def test_menu_distance_accounts_for_more_than_two_contenders():
    from relay_coverage import tie_cost

    p = np.array([0.45, 0.4, 0.1, 0.05])
    assert tie_cost(p, 0) == 0
    q = np.array([0.425, 0.425, 0.1, 0.05])
    assert tie_cost(p, 1) == pytest.approx((p * np.log(p / q)).sum())
    q = np.array([0.3, 0.3, 0.1, 0.3])
    assert tie_cost(p, 3) == pytest.approx((p * np.log(p / q)).sum())
    assert tie_cost(p[::-1], 0) == pytest.approx(tie_cost(p, 3))
    with pytest.raises(ValueError):
        tie_cost([0.3, 0.8], 1)


def test_mixture_treats_legal_positions_equally():
    from relay_explore import EPS, mixed

    z = np.array([-19.0, 0.0, -1.0, 2.0])
    a, b = mixed(z)
    assert b.sum() == pytest.approx(1.0)
    assert (b >= EPS / 4).all()
    assert b.argmax() == a.argmax()
    ix = [2, 1, 3, 0]
    assert np.allclose(b[ix], mixed(z[ix])[1])
    assert mixed([1])[1][0] == 1
    with pytest.raises(ValueError):
        mixed([])


def test_delayed_summary_includes_missed_wins_and_losses():
    from flux_eval import summarize

    row = {
        "won": 1,
        "replayed": 1,
        "high": 0,
        "bound": 35,
        "rotated": 1.0,
        "ordinary": 0.02,
        "adjusted": 0.12,
        "delayed": 0.6,
    }
    loss = dict.fromkeys(row, 0)
    counts = summarize([row, loss])
    assert counts["starts"] == 2
    assert counts["wins"] == counts["matched"] == counts["changed"] == 1
    assert counts["matched_high"] == 0
    assert counts["per_start"]["adjusted"] == 0.06
    assert counts["per_start"]["delayed"] == 0.3


def test_menu_swap_preserves_real_context_and_excludes_chosen_action():
    from relay_context import transplant

    a = {
        "act": 2,
        "cls_kind": np.array([17, 18]),
        "cls_tok": np.array([2, 3]),
        "sec": np.array([22, 29, 32, 38]),
        "pool_tok": np.array([0]),
        "cat": np.array([10, 20, 30, 40]),
        "cont": np.arange(4),
        "tok_flags": np.arange(4),
        "opts": [[17, 30], [18, 0]],
        "choice": 1,
    }
    b = dict(a, cat=np.array([50, 60, 70, 40]), opts=[[17, 70], [18, 0]])
    t = transplant(a, b)
    assert t["cat"].tolist() == [10, 20, 70, 40]
    assert "choice" not in t and a["cat"][2] == 30 and t["opts"] == b["opts"]
    with pytest.raises(ValueError):
        transplant(a, dict(b, act=3))
    with pytest.raises(ValueError):
        transplant(a, dict(b, pool_tok=np.array([2])))


def test_skip_probability_cannot_mask_decreasing_card_margin():
    from relay_context import compare

    out = compare([[0, 1, 1, 6], [0, 2, 2, 0]], [("MASTER_PLANNER", 0, 0, 0)])[
        "MASTER_PLANNER"
    ]
    assert out["higher"] == 1
    assert out["higher_vs_best_other_card"] == 0
    assert out["margin_vs_best_other_card"] == [-1, -2]
    assert out["top"] == [0, 0]


def test_exposure_matches_physical_event_name_suffixes():
    from relay_exposure import use

    b = {
        "events": [
            [0, [1, 0, 0, ["draw", 14, "EXAMPLE_CARD", True]]],
            [1, [1, 0, 0, ["play", 14, "EXAMPLE_CARD", False]]],
        ]
    }
    obs = use("EXAMPLE", [b, {"events": []}])
    assert obs["draw_events"] == obs["used"] == 1
    assert obs["both_bosses"] == obs["drawn_unused"] == 0


def test_single_intervention_averages_all_legal_continuations():
    from relay_single import effects

    a = np.array([[[1.0, 0.5, 0.0], [0.0, 0.0, 0.0]]] * 4)
    d = effects(a, np.log([0.99, 0.01]))
    assert d["ordinary_win"] == pytest.approx(0.99)
    assert d["uniform_win"] == pytest.approx(0.5)
    assert d["held_win"] == pytest.approx(-0.49)
    assert d["uniform_rare"] == pytest.approx(0.5)
    assert d["uniform_rare_win"] == 0
    with pytest.raises(ValueError):
        effects(a, [0, 0])
