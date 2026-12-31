"""Paired late-act action credit, replay boundaries and causal contrasts."""

import numpy as np
import pytest

from g119_entries import RETIRED
from g119_entries import TEST as PREVIOUS
from g120_bank import FIELDS, REPS, decisions, encounter
from g120_intervention import crossed
from g120_play import ARMS, TEST, folder, prior


def test_disjoint_fresh_panel_and_common_parent():
    assert len(set(TEST)) == 1000 and not set(TEST) & set(RETIRED + PREVIOUS)
    assert folder(ARMS["parent"]) == prior.folder(prior.ARMS["parent"])
    assert (
        ARMS["off"]._replace(graph=1)
        == ARMS["boost"]._replace(graph=1)
        == ARMS["joint"]
    )
    assert ARMS["raw"]._replace(horizon="long") == ARMS["joint"]


def test_preceding_offer_and_reached_fight_only():
    gates = []
    for i, room in enumerate(
        ["monster", "monster", "monster", "monster", "elite", "boss"]
    ):
        gates.extend([(5 * i, 2, 18 + i, i, room), (5 * i + 2, 2, 18 + i, None, None)])
    g = {
        "gates54": gates,
        "restart62": 0,
        "end": 29,
        "picks": [
            (2, 18, [10, 11], 0, 2),
            (2, 20, [10, 11], 1, 13),
            (2, 20, [10, 11], 0, 14),
        ],
        "probes51": [[15, 3, 0, 1, 2], [16, 3, 0, 1, 2], [25, 5, 0, 1, 2]],
        "trace54": [[1, 0, 3]] * 29,
    }
    t = {"opening": 1, "first": 0}
    assert list(decisions(g, t)) == [(1, 16, 3), (10, 14, 3)]
    g["picks"].append((2, 22, [10, 11], 0, 23))
    assert list(decisions(g, t)) == [(1, 25, 5), (10, 23, 5)]
    assert list(decisions(dict(g, won=True), t)) == list(
        decisions(dict(g, won=False), t)
    )
    g["end"] = 25
    assert list(decisions(g, t)) == [(1, 16, 3), (10, 14, 3)]


def test_terminal_combat_can_inherit_a_known_floor_but_a_draft_cannot():
    g = {"gates54": [], "bosses": {"2": {"room": "elite", "act": 2, "boss": "abc"}}}
    assert encounter(g, 2, 21) == (2, 21, "elite", "abc")
    assert encounter(g, 2) != (2, 21, "elite", "abc")
    assert encounter(g, 3) is None


def test_crossed_weighting_and_changed_opponent():
    p, q = np.array([0.25, 0.75]), np.array([0.8, 0.2])
    a, b = (np.zeros((REPS, 2, len(FIELDS))) for _ in range(2))
    k = FIELDS.index("clear")
    a[:, :, k] = [0, 1]
    b[:, :, k] = [1, 0]
    a[:, :, -1] = b[:, :, -1] = 1
    x = crossed(p, q, a, b)
    assert x["clear/baseline"] == 0.75
    assert x["clear/draft"] == pytest.approx(-0.55)
    assert x["clear/combat"] == pytest.approx(-0.5)
    assert x["clear/rescue"] == 0.25 and x["clear/lost"] == 0.75
    assert x["clear/both"] == pytest.approx(0.05)
    assert x["clear/interaction"] == pytest.approx(1.1)
    assert x["clear/held_gap"] == pytest.approx(0.25)
    assert x["matched"] == 1
    b[0, 1, -1] = 0
    assert crossed(p, q, a, b)["matched"] == 0
    with pytest.raises(ValueError):
        crossed(p, q, a, b[:-1])
    with pytest.raises(ValueError):
        crossed(p, q * 2, a, b)


def test_subtract_paired_error_and_ignore_side_effects():
    pytest.importorskip("torch")
    from g120_train import per_stream, value

    a = np.zeros((REPS, 2, len(FIELDS)))
    for k in ["skip", "picks", "won", "matched", "clear", "stage"]:
        a[:, :, FIELDS.index(k)] = [0, 1]
    np.testing.assert_array_equal(value(a), [0, 0])
    a[:, :, FIELDS.index("local")] = [0, 1]
    np.testing.assert_allclose(value(a), [-0.125, 0.125])
    a[:, :, FIELDS.index("now")] = [1, 0]
    np.testing.assert_allclose(value(a), [0.125, -0.125])
    a[:, :, FIELDS.index("return")] = [0, 1]
    np.testing.assert_allclose(per_stream(a), 0.5)
    np.testing.assert_array_equal(value(a), [0, 0])
    a[:, :, FIELDS.index("now")] = [[1, 0], [0, 1], [1, 0]]
    np.testing.assert_allclose(value(a), [-1 / 12, 1 / 12])
    with pytest.raises(ValueError):
        value(a[:1])


def test_noise_in_two_training_streams_does_not_reward_a_false_gain():
    pytest.importorskip("torch")
    from g120_effects import crossfit

    a = np.zeros((REPS, 2, len(FIELDS)))
    p = np.array([0.5, 0.5])
    a[:, :, FIELDS.index("now")] = [1, 0]
    r = {"prob": p, "results": a}
    assert crossfit(r, 0.1)["unseen"] > 0
    a[2, :, FIELDS.index("now")] = [0, 1]
    assert crossfit(r, 0.1)["unseen"] < 0


def test_graph_benefit_depends_on_execution_without_changing_skip():
    from g120_intervention import graph_test

    k = np.array([17, 17, 18])
    off, std, boost = np.array([[0.1, 0.5, 0.4], [0.3, 0.3, 0.4], [0.6, 0, 0.4]])
    a = np.zeros((REPS, 3, len(FIELDS)))
    b = a.copy()
    b[:, 0, FIELDS.index("clear")] = 1
    m = graph_test(k, off, std, boost, a, b)
    assert m["clear/graph_old"] == 0
    assert m["clear/graph_interaction"] == pytest.approx(0.2)
    assert m["clear/boost_new"] == pytest.approx(0.3)
    with pytest.raises(ValueError):
        graph_test(k, off, std, boost[::-1], a, b)


def test_low_prior_repeatable_option_and_exact_tilt_limit():
    pytest.importorskip("torch")
    from g120_effects import bottleneck

    a = np.zeros((REPS, 2, len(FIELDS)))
    a[:, 0, FIELDS.index("now")] = 1
    p = np.array([0.0001, 0.9999])
    r = {"results": a, "prob": p}
    v = bottleneck(r, 0.01, p)
    assert v["rare"] and v["target"] == pytest.approx(v["bound"])
    assert v["target"] < 0.005
    a[2, 0, FIELDS.index("now")] = 0
    assert not bottleneck(r, 0.01, p)["repeatable"]


def test_exploratory_combat_update_is_equivariant_and_demands_replication():
    from g120_tail import mix

    p = np.array([0.1, 0.3, 0.6])
    q = np.array([0.2, 0.25, 0.55])
    y = np.array([[0.7, 0.7, 0.1], [0.8, 0.7, 0.2], [0.9, 0.7, 0.1]])
    updated = mix(p, q, y)
    np.testing.assert_allclose(updated, 0.75 * q + 0.25 * np.array([0.5, 0.5, 0]))
    ix = [2, 0, 1]
    np.testing.assert_allclose(updated[ix], mix(p[ix], q[ix], y[:, ix]))
    y[1] = 0.3
    assert mix(p, q, y) is q


def test_matched_menu_score_contains_no_exposure_reward():
    pytest.importorskip("torch")
    from g120_train import per_stream

    y = np.ones((REPS, 6, len(FIELDS)))
    np.testing.assert_allclose(per_stream(y), 1)
    y[:, :, FIELDS.index("now")] = 0
    np.testing.assert_allclose(per_stream(y), 0.5)
    y[:, :, FIELDS.index("local")] = 0
    np.testing.assert_allclose(per_stream(y), 0.25)
    y[:, :, FIELDS.index("return")] = 0
    np.testing.assert_allclose(per_stream(y), 0)


def test_without_wins_pure_joy_and_equal_mixture_rank_identically():
    pytest.importorskip("torch")
    from g120_rewards import diagnose

    y = np.zeros((REPS, 3, len(FIELDS)))
    y[:, :, FIELDS.index("J")] = [0.1, 0.2, 0.3]
    y[:, :, FIELDS.index("clear")] = [1, 1, 0]
    p = np.array([0.2, 0.5, 0.3])
    out = diagnose({"prob": p, "results": y})
    assert out["same_best"] == 1 and out["W/varies"] == 0
    assert out["J/clear"] == out["mixture/clear"] == pytest.approx(-0.7)
    y[:, 0, FIELDS.index("won")] = 1
    out = diagnose({"prob": p, "results": y})
    assert out["same_best"] == 0 and out["mixture/clear"] > 0


def test_threshold_coverage_does_not_require_a_full_win():
    pytest.importorskip("torch")
    from g120_report import reach

    r = reach(
        [
            {"complete_j": 0.7, "act2": 1, "bosses3": 0},
            {"complete_j": 0.32, "act2": 0, "bosses3": 0},
        ]
    )
    assert r["all"]["above"] == r["cleared_act2"]["runs"] == 1
    assert r["act3_boss"]["runs"] == 0 and r["act3_boss"]["max"] is None


def test_decompose_temperature_and_search_offsets_on_legal_actions():
    pytest.importorskip("torch")
    from g57_context import soft
    from g120_margin import explain

    z = np.array([-10.0, 0.0])
    y = np.zeros((REPS, 2, len(FIELDS)))
    y[:, 0, FIELDS.index("now")] = 1
    row = {
        "logits": z,
        "edge": np.array([[-3.6], [0.0]]),
        "prob": soft(z),
        "results": y,
        "cls_kind": np.array([1, 2]),
    }
    out, cases = explain(row)
    assert cases[0]["network"] == pytest.approx(-2.0)
    assert cases[0]["search"] == pytest.approx(12.0)
    assert cases[0]["total"] == pytest.approx(10.0)
    assert out["hot/top"] == 0 and out["raw/top"] == 1
    assert out["hot/rare"] > out["parent/rare"]
    with pytest.raises(ValueError):
        explain(dict(row, prob=soft(-z)))
