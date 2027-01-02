"""Matched decision sampling and independent diagnostic invariants."""

import numpy as np
import pytest

from g135_bank import jobs, pair_indices, selections
from g135_evidence import sustained
from g135_play import TEST


def row(i, ids, kinds, picked=0):
    cat = np.zeros((len(ids), 18), dtype=int)
    cat[:, 17] = ids
    return {
        "index": i,
        "cls_kind": kinds,
        "cat": cat,
        "n_classes": len(ids),
        "dtype": 1,
        "cls_tok": np.arange(len(ids)),
        "a": picked,
    }


def test_first_legal_uses_neither_sampled_choice_nor_singleton():
    rows = [
        row(1, [4], [1]),
        row(2, [4, 5], [3, 1]),
        row(3, [7, 4], [1, 2]),
        row(6, [4, 9], [1, 2]),
    ]
    assert selections(rows, 4) == ([2, 3, 6], 3)
    for r in rows:
        r["a"] = r["n_classes"] - 1
    assert selections(rows, 4) == ([2, 3, 6], 3)
    assert selections(rows, None) == ([2, 3, 6], None)


def test_sampling_can_change_time_but_not_encounter():
    battle = {2: 0, 5: 1, 6: 1, 9: 1, 10: 2}
    pairs = {pair_indices(list(battle), 6, battle, k) for k in range(100)}
    assert pairs == {(i, 6) for i in (5, 6, 9)}


def test_missing_play_has_matched_fallback_and_no_fake_label():
    assert pair_indices([], None, {}, 5) is None
    a, b = pair_indices([1, 7], None, {1: 0, 7: 1}, 4)
    assert a == b and a in (1, 7)


def test_sustained_uses_adjacent_clears_in_one_act():
    s = [(1, True, 0.7), (2, True, 0.9), (2, False, 0.88)]
    assert sustained(s) == {
        "pair_high": 0,
        "second_pair_high": 0,
        "last_high": 1,
        "last_two_high": 1,
    }
    s[-1] = (2, True, 0.7)
    assert sustained(s)["second_pair_high"] == 1
    assert sustained([])["last_high"] == 0


def test_opening_budget_and_leakage():
    groups = jobs()
    assert len(set(groups)) == len(groups) == 1024
    assert len(set(TEST)) == len(TEST) == 1000
    assert max(s for part, _, s in groups if part == "train") < min(
        s for part, _, s in groups if part == "hold"
    )
    assert max(s for _, _, s in groups) < min(TEST)


def test_openings_are_equally_weighted_with_different_branch_counts():
    pytest.importorskip("torch")
    from g135_train import examples

    roots = [{"branches": [{"menus": [i, i + 10]} for i in range(n)]} for n in (1, 3)]
    for k in ("random", "first", "wide", "focus"):
        r = examples(roots, k, True)
        assert r[0][1] == pytest.approx(sum(w for _, w in r[1:]))
        assert (r[0][0] >= 10) == (k in ("first", "focus"))


def test_selection_identity_cannot_change_the_target():
    pytest.importorskip("torch")
    from g135_train import label

    draft = {
        "q": np.tile([0.0, 1.0], (4, 1)),
        "p": np.array([0.9999, 0.0001]),
        "role": "draft",
        "hero": "X",
    }
    a = dict(draft, role="combat", matching=[1])
    b = dict(a, matching=[])
    label(
        [{"draft": draft, "branches": [{"menus": [a, b]}]}],
        {"X/draft": 0.1, "X/combat": 0.1},
    )
    assert np.array_equal(draft["wide"], draft["small"])
    assert a["wide"][1] > a["small"][1]
    for field in ("wide", "small"):
        assert np.array_equal(a[field], b[field])


def test_value_diagnostic_scores_on_other_streams():
    pytest.importorskip("torch")
    from g135_diagnostics import conditional
    from g135_play import NAMES

    p = np.array([0.5, 0.5])
    dist = dict.fromkeys(NAMES, p)
    dist["first"] = np.array([0.7, 0.3])
    v = {
        "p": p,
        "matching": [0],
        "q": np.array([[1, 0], [1, 0], [0, 1], [0, 1]]),
        "dist": dist,
    }
    sub = dict(conditional(v))
    assert sub["positive"]["other"] < 0
    assert sub["positive"]["first/value"] == pytest.approx(-0.20)
    assert sub["negative"]["first/value"] == pytest.approx(0.20)


def test_selector_measures_unseen_return_in_both_directions():
    from g135_transfer import split_test

    a = [1.0, 0.0]
    b = [0.0, 1.0]
    p = [0.5, 0.5]
    fit, fresh = split_test([a, a, b, b], p, 0.1)
    assert fit == pytest.approx(0.12)
    assert fresh == pytest.approx(-0.12)
    assert split_test([b, b, b, b], p, 0.1) == pytest.approx((fit, fit))
    assert split_test([[0.3, 0.3]] * 4, p, 0.1) == pytest.approx((0, 0))


def test_terminal_supervision_needs_a_difference_across_actions():
    from g135_transfer import win_signal

    v = np.zeros((4, 2, 9))
    v[0, :, 6] = 1
    v[1, 0, 3] = 1
    result = win_signal(v)
    assert result["wins"] == 2 and result["rollouts"] == 8
    assert result["separable_win"] == 0 and result["separable_q"] == 1
    v[0, 1, 6] = 0
    assert win_signal(v)["separable_win"] == 1
    v[0, 1, 6] = np.nan
    with pytest.raises(ValueError):
        win_signal(v)
