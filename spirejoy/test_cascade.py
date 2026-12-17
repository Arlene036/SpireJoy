import numpy as np
import pytest

from cascade_audit import agreement
from cascade_report import deferred
from cascade_reward import Cascade, observe
from cascade_reward import fight as score
from cascade_trial import validate_split
from tempo_fit import preferences
from tempo_reward import fight as tempo
from test_tempo import refresh
from test_video_rules import event, fight, game, strike


def test_unrelated_payoff_or_late_power_is_not_a_hit_by_a_refreshed_play():
    rows = refresh(1, 1)
    b = fight(
        *rows[:2],
        event(1, "power", "anonymous", 2, False),
        rows[-1],
        *strike(1, 2, 10),
        event(1, "hit", 77, 25, 0, False),
    )
    assert tempo(b)[0] > 0
    c, details = score(b)
    assert c == 0 and details["linked"] == 0
    assert deferred(b) == {"enemy_power": 1, "no_path": 1, "outside": 25, "later": 1}


def test_reachability_deepens_a_chain_without_double_counting_damage():
    one, stats = score(fight(*refresh(1, 1)))
    assert one == pytest.approx(0.75 / np.sqrt(3))
    assert stats["linked"] == 50
    pair = fight(
        *refresh(1, 1)[:2], refresh(1, 2)[0], refresh(1, 1)[-1], *refresh(1, 2)[1:]
    )
    s, meta = score(pair)
    assert meta["productive"] == 2 and meta["multiple"] == 1
    assert meta["linked"] == 50 and s > one
    split = fight(
        *refresh(1, 1)[:2],
        event(1, "hit", 501, 50, 22, True),
        event(1, "hit", 501, 22, -55, True),
        refresh(1, 1)[-1],
    )
    assert score(split) == (one, stats)


def test_same_entity_replayed_after_another_draw_and_resets():
    r = refresh(1, 1)
    assert score(fight(*r, *r))[1]["reuse"] == 1
    assert score(fight(*r, *refresh(2, 1)))[1]["reuse"] == 0
    for reset in [
        event(1, "enemy"),
        event(1, "burn", 1, "card"),
        event(1, "discard", 1, "card"),
        event(1, "draw", 1, "card", True),
    ]:
        assert score(fight(r[0], reset, *r[1:]))[0] == 0
    assert score(fight(r[0], *refresh(2, 1)[1:]))[0] == 0


def test_automatic_discard_must_bind_the_same_instance():
    source = [
        event(1, "play", 2, "a", False, 0),
        event(1, "discard", 3, "b"),
        event(1, "finish", 2, "a"),
    ]

    def payoff(u):
        return fight(
            *source,
            event(1, "play", u, "b", True, 0),
            event(1, "hit", 2, 15, 0, True),
            event(1, "finish", u, "b"),
        )

    assert score(payoff(3))[1]["auto"] == 1
    assert score(payoff(4))[0] == 0


def test_terminal_only_no_card_target_or_health_bonus_and_fail_closed():
    validate_split()
    a = game(fight(*refresh(1, 1), *refresh(1, 2)))
    rule = Cascade("Ironclad")
    assert rule.target(a) > 0
    assert rule.target(dict(a, hp=999, deck=[None] * 100, picks=["x"])) == rule.target(
        a
    )
    assert rule.target({"won": False}) == 0
    with pytest.raises(ValueError):
        observe({"won": True, "bosses": {}})
    with pytest.raises(ValueError):
        score(fight(event(1, "enemy")))


def test_channel_is_not_the_old_pulse_or_win_target():
    y = np.array([[[1, 0.4, 0.99], [1, 0.8, 0.8], [0, 0, 0]]])
    menus = [(k, 2, "sample", {}, y, []) for k in ("Ironclad", "Silent")]
    p, stats = preferences(menus, "cascade")
    assert stats["quality"]["terms"] == 2
    assert (0, 0, 1) in [t[:3] for t in p]
    assert (0, 1, 0) not in [t[:3] for t in p]


def test_discovery_and_recheck_are_separate_and_ties_unbiased():
    a = np.array([[0.0, 1.0], [0.0, 1.0], [1.0, 0.0], [1.0, 0.0]])
    d = agreement(a)
    assert d["discordant"] == 4 and d["naive"] == 0 and d["uniform"] == 2
    assert d == agreement(a[:, ::-1])
    assert agreement(np.ones((4, 2)))["unique"] == 0
    with pytest.raises(ValueError):
        agreement(a[:3])


def test_only_full_win_pairs_enter_the_quality_recheck():
    from cascade_audit import equal_wins

    x = np.array([[0.5, 0.8, 0.9], [0.4, 0.9, 0.8], [0.5, 0.7, 0.9], [0.6, 0.5, 0]])
    r = equal_wins(x)
    assert r["eligible"] == 1 and r["stable_wrong"] == 1 and r["stable_right"] == 0
    assert r["all_wrong"] == 1 and r["all_right"] == 3
    assert equal_wins(x[:, 1:])["eligible"] == 0


def test_option_and_followup_are_two_distinct_interventions():
    from cascade_transfer import compare

    scores = {"win": [1, 0], "cascade": [0, 1]}
    w = np.array([[1.0, 0.5, 0.6], [1.0, 0.3, 0.3]])
    c = w[::-1]
    r = compare(scores, {"win": w, "cascade": c})
    assert r["flipped"] == r["different_choice"] == 1
    assert r["win_then_cascade_pulse"] == 0.3 and r["cascade_then_cascade_pulse"] == 0.5
    assert r["double_win"] == 2


def test_early_credit_requires_same_type_in_both_fights_and_same_role():
    from cascade_report import continuity

    def chain(card):
        return fight(
            event(1, "play", 1, card, False, 0),
            refresh(1, 2)[0],
            event(1, "finish", 1, card),
            *refresh(1, 2)[1:],
        )

    g = game(chain("source"))
    g["picks"] = [[1, 1, [[17, 1], [18, 0]], 0, 10], [2, 17, [[17, 2]], 0, 20]]
    vocab = {1: ("card", "source"), 2: ("card", "item")}
    d = continuity(g, vocab)
    assert d["supply"]["early_peak"] == 1 and d["output"]["early_peak"] == 0
    assert d["output"]["peak"] == 1
    g["bosses"]["2"] = chain("other")
    assert continuity(g, vocab)["supply"]["early_peak"] == 0


def test_published_matched_experiment():
    import json
    from pathlib import Path

    from cascade_reward import KNOTS, REFERENCE
    from cascade_trial import DEV, POLICIES
    from v9_collect import digest

    results = Path(__file__).with_name("results")
    report = json.loads((results / "cascade.json").read_text())
    control = json.loads((results / "compass.json").read_text())
    assert report["panel"] == [DEV.start, DEV.stop - 1]
    assert report["cascade"] == digest(KNOTS)
    assert report["calibration"] == digest(REFERENCE)
    for label, ref in (("instinct", "instinct"), ("compass", "rules"), ("win", "win")):
        assert report["actors"][label] == control["actors"][ref]
    for label, train in report["training"].items():
        assert train["training"] == report["training"]["win"]["training"]
        assert train["actors"] == report["actors"][label]
    for role, table in report["roles"].items():
        assert set(table["policies"]) == set(POLICIES)
        for m in table["policies"].values():
            assert 0 <= m["proxy_high"] <= m["wins"] <= m["starts"] == len(DEV)
            assert {"chain", "cascade_score"} <= m["win_means"].keys()
            x = m["cascade"]
            assert 0 <= x["productive"] <= x["attempts"]
            assert x["linked"] + x["outside"] <= x["enemy_loss"]
        t = report["transfer"][role]
        assert t["win_wins"] + t["gained"] - t["lost"] == t["cascade_wins"]
        assert t["flipped"] <= t["comparable"]
