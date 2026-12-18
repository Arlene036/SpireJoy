"""Synthetic review controls. No trained policy, game data or player labels."""

import pytest

import joy15_swap
from joy15_evidence import bounds, links, scores
from joy15_replay import summarize
from joyrm.joy13 import STYLES, payment


def fight(actions):
    return {
        "boss": "sample",
        "original": [1, 3],
        "events": [[i, [1, 3, 0, e]] for i, e in enumerate([["begin"], *actions])],
    }


def flow(direct=40):
    return {
        "damage": 100,
        "flow": {"direct": direct, "passive_hits": 0, "via": 0, "assisted": 0},
        "compression_score": 0,
    }


def relay(a, b, extra=True):
    return [["play", a, "A", False], ["draw", b, "A", not extra], ["finish", a]]


HIT = [
    ["play", 3, "A", False],
    ["hit", 1, 40, 0, True, ["self", 40, []]],
    ["finish", 3],
]


def test_same_name_different_instances_and_no_double_counting():
    g = fight([*relay(1, 2), *relay(2, 3), *HIT])
    counts, x = links(g, flow())
    assert x == 0.4
    assert counts["paired_output"] == counts["active_zero_direct"] == 1
    with pytest.raises(ValueError, match="unreconciled"):
        links(g, flow(20))


def test_single_supplier_and_generated_attack_do_not_make_two_originals():
    g = fight(
        [
            ["play", 1, "A", False],
            ["gen", 4, "B", "hand", True],
            ["finish", 1],
            ["play", 4, "B", False],
            HIT[1],
            ["finish", 4],
        ]
    )
    counts, x = links(g, flow())
    assert counts["active_zero_direct"] == 1 and x == 0
    assert links(fight([*relay(1, 3, False), *HIT]), flow())[1] == 0
    assert links(fight([*relay(1, 3)]), flow(0))[1] == 0


def test_old_score_recoverable_and_new_weight_bounded():
    q = {
        "output": 0.7,
        "engine": 0.5,
        "realization": 0.4,
        "conversion": 0.2,
        "reuse": 0.6,
        "styles": dict.fromkeys(STYLES, 0.0),
    }
    q.update(payment(**q))
    r = scores(q, 0.6)
    assert r["event"] == pytest.approx(r["original"])
    assert r["high_bound"] - r["low"] == pytest.approx(0.125)
    with pytest.raises(ValueError):
        scores(q, 1.1)


def test_bounds_only_within_matched_stream_and_winners():
    def row(high, x):
        return {"high": high, "win": True, "low": x, "high_bound": x + 0.125}

    pack = [row(True, 0.5), row(False, 0.8), row(False, 0.2), row(False, 0.6)]
    out = bounds({1: [*pack, row(True, 0.3), *([{"win": False}] * 3)]})
    assert out == {"pairs": 3, "locked_correct": 1, "locked_wrong": 1, "can_change": 1}
    with pytest.raises(ValueError):
        bounds({1: pack[:-1]})


def test_swaps_pair_individual_choices_and_do_not_count_them_as_menus(monkeypatch):
    class Proxy:
        def __init__(self):
            self.reference = {"cut": 1}

        def target(self, g):
            return int(g["won"])

    monkeypatch.setattr(joy15_swap, "Pulse", lambda role: Proxy())
    monkeypatch.setattr(joy15_swap, "thin", lambda g: g)
    yes, no = {"won": True}, {"won": False}
    rows = {key: [yes, no, yes, no] for key in joy15_swap.ARMS}
    rows["combat"] = [no, yes, yes, no]
    h = joy15_swap.aggregate([("Silent", rows)])["Silent"]
    assert h["menus"] == 1 and h["continuations_per_arm"] == 4
    assert h["combat"]["win"] == {
        "total": 2,
        "gained": 1,
        "lost": 1,
        "menus_up": 0,
        "menus_down": 0,
    }


def test_replay_summary_has_no_personal_data():
    first = {"steps": 1, "events": 10, "chained": False, "ms": 10, "id": 45}
    result = summarize({"A": [[first, dict(first, chained=True, ms=20)]]})["A"]
    assert result == {
        "games": 1,
        "fights": 2,
        "steps": 2,
        "events": 20,
        "chained": 1,
        "mean_ms": 15,
        "median_ms": 15,
    }


def test_swap_effects_and_interaction_keep_four_siblings_together():
    no = [(0, 0)] * 4
    yes = [(1, 0)] * 4
    one = {"binary": no, "build": yes, "combat": no, "both": yes}
    c = joy15_swap.contrasts([one], 0)
    assert (
        c["build_effect"] == [100] * 3
        and c["combat_effect"] == c["interaction"] == [0] * 3
    )
    c = joy15_swap.contrasts([dict(one, build=no)], 0)
    assert c["interaction"] == [100] * 3 and c["build_effect"] == [50] * 3
    assert joy15_swap.contrasts([one], 1)["build_effect"] == [0] * 3


def test_discard_refund_must_survive_reconciliation_and_reach_an_outcome():
    actions = [
        ["play", 1, "A", False],
        ["discard", 2, "B"],
        ["finish", 1],
        ["play", 2, "B", True],
        ["gain", 1],
        ["finish", 2],
        ["spend", 1],
        *HIT,
    ]
    b = fight(actions)
    for j, (_, e) in enumerate(b["events"]):
        e[1] = int(j in (5, 6))
    counts, _ = links(b, flow())
    assert (
        counts["discard_refund"]
        == counts["discard_refund_spent"]
        == counts["discard_refund_converted"]
        == 1
    )
    b["events"][-2][1][-1][3] = 40
    counts, _ = links(b, flow(0))
    assert (
        counts["discard_refund_spent"] == 1 and counts["discard_refund_converted"] == 0
    )
    b["events"][7][1][1] = 4
    counts, _ = links(b, flow(0))
    assert counts["discard_refund"] == 1 and counts["discard_refund_spent"] == 0
