"""Unit checks for the nested schedule and post-fit diagnostics. No external game required."""

import numpy as np
import pytest

from g24_batches import preference, targets, weights
from g24_opportunities import summarize
from g24_probe import retain
from g24_run import EXTRA, MAIN, PREVIOUS, TEST, TRAIN
from g24_sample import choose_pair, equal, positions


def test_nested_width_and_tie_preference():
    class Random:
        def integers(self, n):
            assert n == 4
            return 1

    menus = [(12, 5, 9, 1), (23, 4, 1, 0.5), (34, 4, 1, 0.5), (45, 4, 0, 1)]
    assert choose_pair([], Random()) == []
    assert choose_pair(menus, Random()) == [23, 23]
    menus[3] = (45, 4, 2, 0)
    assert choose_pair(menus, Random()) == [23, 45]
    menus[3] = (45, 4, 1, 0.75)
    assert choose_pair(menus, Random()) == [23, 45]


def test_graph_only_locations_and_only_first_four_menus():
    reg = {
        "targets": {"1": "X", "2": "Y", "3": "Z"},
        "sources": {"X": [["Z"]], "Y": [["X"]]},
    }
    options = [(17, 2), (17, 3), (18, 0)]
    picks = [(1, j, options, 1, 11 + j) for j in range(6)]
    kg = [
        [11 + j, [] if j != 2 else ["X"], [], [], np.zeros((3, 10))] for j in range(6)
    ]
    kg[5][1] = ["X"]
    kg[5][4][0][0] = 1000
    for s in range(20):
        x, y = positions("X", picks, kg, 10, np.random.default_rng(s), reg)
        assert 1 <= x <= 4 and y == 3
        assert positions(None, picks, kg, 10, np.random.default_rng(s), reg) == [x, x]


def test_parent_average_and_no_future_opportunity():
    w, l = [1, 0, 0.9], [0, 0, 0]
    parents = [
        [w, [6, 4], {"6": [92, [w, w]], "4": [24, [w, l]]}],
        [w, [], {}],
        [l, [], {}],
    ]
    first, second = targets(parents, [0.3, 0.6], 1)
    # W of the first option is (1 + .5) / 2. Second and third have no later menu.
    assert np.isclose(first[0, 1, 0], 0.25 / 6)
    assert first[1].sum() == 0
    assert list(second) == [24]
    assert np.isclose(second[24][0, 0, 1], 1 / 6)
    other, _ = targets(parents, [0.3, 0.6], 0)
    assert other[0, 1, 0] == 0


def test_equal_survival_rank_only():
    w = preference([0.9, 0.7, 0.8], [0.1, 0.6, 0], [1, 1, 0])
    assert w[0, 0, 1] > 0 and w[1, 1, 0] > 0
    assert w[1, 2].sum() == w[1, :, 2].sum() == 0
    assert not np.diagonal(w, axis1=1, axis2=2).any()
    for fail in ([1.0, np.nan], [0, 0.5]):
        with pytest.raises(ValueError):
            preference([1, 0], [0.1, 0.8], fail)


def test_fixed_stage_and_hero_budgets():
    data = {
        ((h, 3), i): preference([0.8, 0.6], [0.1, 0.9], [1, 1])
        for h in (0, 1)
        for i in range(h + 1)
    }
    for share in [0, 0.7]:
        out, info = weights(data, share)
        for hero in (0, 1):
            m = sum(v for ((h, _), _), v in out.items() if h == hero)
            assert np.isclose(m[1, 0], 0.25 * share)
            assert np.isclose(m[0, 1], 0.25 * (1 - share))
        assert info["menus"] == 3
    with pytest.raises(ValueError):
        weights({}, 0.7)


def test_factual_checks_only_ignore_log_offsets():
    original = {
        "kg": [[1, ["x"]], [2, ["y"]]],
        "picks": [["a", 1], ["b", 2]],
        "won": True,
    }
    suffix = {"kg": [[70, ["y"]]], "picks": [["b", 70]], "won": True}
    equal(original, suffix, 0)
    with pytest.raises(ValueError):
        equal(original, {**suffix, "won": False}, 0)
    with pytest.raises(ValueError):
        equal(original, {**suffix, "picks": [["a", 70]]}, 0)


def test_opportunities_do_not_double_count_retained_or_redrawn_instances():
    events = [
        [i, [t, 0, 0, [e, 2, "X_CARD"]]]
        for i, (t, e) in enumerate(
            [(1, "draw"), (1, "discard"), (1, "draw"), (1, "play"), (2, "draw")]
        )
    ]
    g = {"bosses": {"3": {"events": events, "original": [1, 3]}}}
    trace = [
        [3, 1, 1, [2], [], 0, 2.0, 0, 20],
        [3, 1, 3, [2], [[1, [2], -1.0]], 0, 2.0, 1, 21],
        [3, 1, 3, [2], [[1, [2], 1.0]], 1, 1.0, 1, 22],
        [3, 3, 5, [2], [[1, [2], 2.0]], 1, 2.0, 2, 23],
    ]
    c, _ = summarize(g, trace, "X")
    assert (c["draws"], c["observed"], c["legal"], c["chosen"]) == (3, 2, 1, 1)


def test_retention_compares_original_card_identity():
    raw = np.array([[0, 3, 2], [4, 3, 2]])
    full = np.array([[0, 1, 2], [4, 3, 2]])
    summary = retain({"soft": full, "softOff": raw, "winOff": raw, "guide": full})
    assert summary["n"] == 1 and summary["scores"]["guide"]["unique_vs_win_off"] == 1
    assert summary["scores"]["softOff"]["mean_gap"] == -1


def test_eval_uses_fresh_paired_openings():
    assert len(set(TEST)) == 1000
    assert not set(TEST) & set(TRAIN + PREVIOUS)
    assert len(EXTRA) == 128 and set(EXTRA) < set(TEST)
    assert set(MAIN) == {"win", "guide", "random", "broad"}


def test_same_menu_interaction_keeps_skip_and_unknown_separate():
    from g24_links import aggregate, contrast

    menu = (2, 18, [[17, 1], [17, 2], [17, 3], [18, 0]], 3, 7)
    first = np.array([[1, 1, 0.9], [1, 0, 0.3], [0, 0, 0], [1, 0, 0.2]])
    base = np.array([[1, 0, 0.6], [1, 0, 0.4], [1, 0, 0.5], [1, 0, 0.3]])
    arms = {1: [("A", 9, menu, ["A"], first), ("__skip__", 9, menu, [], base)]}
    observed = contrast(arms, {"A": {"B"}}, lambda o: {1: "B", 2: "C"}.get(o[1]))
    assert np.allclose(observed["linked_minus_other"], [[0, 1, 0.6]])
    assert np.allclose(observed["edge"], [[0, 1, 0.4]])
    assert np.allclose(observed["nonedge"], [[0, 0, 0]])
    assert np.allclose(observed["edge_minus_nonedge"], [[0, 1, 0.4]])
    summary = aggregate([observed, {}])
    assert summary["edge"]["eligible"] == 1
    assert summary["edge"]["pairs"] == 1
    assert np.allclose(summary["edge"]["est"], [0, 1, 0.4])
    assert "ci95" not in summary["edge"]


def test_branch_replay_effects_are_conditional_on_parent_continuation():
    from g24_learning import summarize as ranking

    data = [
        ("A", "guide", {1}, 0, [[1, 0.2, 0.1], [0, 0.0, 0.0]]),
        ("B", "shared", set(), 1, [[1, 0.3, 0.2], [1, 0.4, 0.9]]),
    ]
    pred = {"parent": np.array([[1, 0], [0, 1]]), "after": np.array([[0, 1], [1, 0]])}
    r = ranking(data, pred)
    assert r["A"]["guide"]["after"]["linked"] == 1
    assert r["all"]["any"]["after"]["changed"] == 2
    assert r["all"]["any"]["parent"]["wins"] == 2
    assert r["all"]["any"]["after"]["wins"] == 1
    assert r["all"]["shared"]["after"]["opportunities"] == 0
    with pytest.raises(ValueError):
        ranking(data, {"parent": pred["after"]})
