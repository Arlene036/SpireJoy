from copy import deepcopy

import numpy as np
import pytest

from delta_data import returns
from prism_cache import draw, stream, verify_draws
from prism_collect import DEV, TRAIN
from prism_data import crossfit
from prism_probe import ascent, available
from prism_solver import BUDGET, Route
from stride_data import HOLD
from test_video_rules import event, fight, strike
from v9_collect import TEST


def test_trajectory_splits_and_payout():
    assert len(set(TRAIN)) == 96
    assert not set(TRAIN) & (set(DEV) | set(TEST) | set(HOLD))
    assert not set(DEV) & (set(TEST) | set(HOLD))
    assert returns([0, 0, 0], False) == 0
    assert returns([1, 0.5, 0.2], True) == 1
    assert returns([1, 0.5, 0.2], False) == pytest.approx(0.38)
    with pytest.raises(ValueError):
        returns([0, 0.2, 0], False)


def test_whole_opening_excluded():
    rng = np.random.default_rng(72)
    state = rng.standard_normal((40, 6))
    fold = np.repeat(np.arange(4), 10)
    y = rng.random((40, 2))
    first = crossfit(state, fold, y)
    y[fold == 1] = 1.0
    second = crossfit(state, fold, y)
    np.testing.assert_array_equal(first[fold == 1], second[fold == 1])
    assert np.any(first[fold == 2] != second[fold == 2])


def test_verify_sampling():
    s = 123
    seed = s ^ 0x9ABA60F
    rng = stream(seed)
    extra = stream(seed ^ 0xA27D87B6CA14233)
    rows = []
    hot = []
    for i in range(500):
        z = [-5.0, 2.0, 3.0]
        if i % 2 and next(extra) % 128 == 0:
            hot.append(i)
        rows.append(
            {
                "index": i,
                "sample": True,
                "logits": z,
                "a": draw(z, next(rng)),
                "is_combat": bool(i % 2),
                "dtype": 10 if i % 4 == 0 else 12,
            }
        )
    g = {"heated": hot, "fights_at_decision": [None] * len(rows)}
    route, temp = verify_draws("Silent", s, rows, g)
    assert hot and list(route[:4]) == [0, 2, 1, 2]
    assert temp[0] == 2.5 and temp[hot[0]] == 5
    rows[100]["a"] = (rows[100]["a"] + 1) % 3
    with pytest.raises(ValueError):
        verify_draws("Silent", s, rows, g)


def batch():
    rng = np.random.default_rng(16)
    n = rng.integers(2, 7, size=48)
    return {
        "n": n,
        "action": rng.integers(0, n),
        "weight": np.full(len(n), 1.0 / len(n)),
        "x": rng.standard_normal((sum(n), 8)),
        "logit": rng.standard_normal(sum(n)),
        "temp": rng.choice([1.0, 2.5, 5.0], size=len(n)),
        "adv": rng.standard_normal((len(n), 2)),
    }


def test_solver_conditioned_on_temperature():
    d = batch()
    before = deepcopy(d)
    r = Route(d)
    for step in [np.zeros(8), np.arange(8) * 0.07]:
        adv = r.adv[:, 0]
        obj = r.objective(step, adv)
        g = r.gradient(obj, adv)
        numerical = [
            (r.objective(step + eps, adv)[0] - r.objective(step - eps, adv)[0]) / 2e-6
            for eps in np.eye(8) * 1e-6
        ]
        np.testing.assert_allclose(g, numerical, atol=1e-7)
        raw = before["logit"] + (before["x"] @ step) / np.repeat(r.temp, r.n)
        np.testing.assert_allclose(obj[-1], r.logprobs(raw), atol=1.0e-8)
    for name, budget in BUDGET.items():
        for col in [0, 1]:
            delta, audit = r.optimize(name, col)
            assert 0 < audit["kl"] <= budget and audit["gain"] > 0
            assert np.linalg.norm(delta) > 0


def test_ascent_groups_multi_hit_and_stops_on_enemy_turn():
    a, b, c = strike(4, 1, 10), strike(4, 2, 20), strike(4, 3, 30)
    c[0][-1][-1] = False
    assert ascent(fight(*a, *b, *c)) == {"rise", "late", "resupplied"}
    assert not ascent(fight(*a, *b, event(4, "enemy", 99), *c))
    assert not ascent(fight(*a, *b, *strike(5, 3, 30)))
    assert not ascent(fight(*a[:3], b[2], c[2], a[-1]))
    assert not ascent(fight(*a, *b, *strike(4, 3, 90, 80)))


def test_later_play_window_excludes_unobserved_fights():
    g = {"suffix": [{}, {}], "fights_at_decision": [0, 0, None, 1, 1, None]}
    assert available(g, 2) == 1 and available(g, 5) == 2
    g["suffix"].append({})
    assert available(g, 2) is None


def test_same_output_does_not_require_growth():
    b = fight(*strike(7, 1, 34), *strike(7, 2, 34), *strike(7, 3, 34))
    assert ascent(b) == {"steady", "steady_late"}
    for _, (*_, e) in b["events"]:
        if e[0] in {"draw", "play", "finish"}:
            e[2] = "arbitrary"
    assert ascent(b) == {"steady", "steady_late"}


def test_first_low_probability_menu_has_no_lookahead():
    from prism_forks import first_sparse

    def positions():
        yield 1, 1, [0.0, -12.0]
        yield 2, 2, [0.0]
        yield 2, 20, [0.1, 0.2, 0.3]
        yield 2, 50, [100.0, 101.0, 92.0]
        raise AssertionError("read a future menu")

    assert first_sparse(2, positions()) == 50
    assert first_sparse(2, [(2, 100, [-8.0, 0.0, 0.1])]) == 100
    assert first_sparse(3, [(3, 1, [1.0, 1.0, 1.0, 1.0])]) is None


def test_suffix_has_no_forced_action_row():
    from prism_forks import audit_trajectory

    branch = {
        "start": 150,
        "end": 152,
        "counts": [2, 0],
        "won": False,
        "fights_at_decision": [None, None],
        "heated": [],
    }
    rows = [
        {"sample": True, "index": i, "a": 0, "logits": [1.0], "is_combat": False}
        for i in range(150, 152)
    ]
    audit_trajectory(branch, iter(rows), 12)
    rows[0]["index"] = 149
    with pytest.raises(ValueError):
        audit_trajectory(branch, iter(rows), 12)


def test_same_identity_is_not_enough_for_redraw():
    start = strike(3, 1, 11)
    again = strike(3, 1, 21)
    witness = {}
    assert ascent(fight(*start, *again), witness) == {"redraw"}
    assert witness["redraw"] == (3, [("card", 11), ("card", 21)])
    assert not ascent(fight(*start, *again[1:]))
    assert not ascent(fight(*start, *strike(3, 4, 21)))
    assert not ascent(fight(*start, *strike(4, 1, 21)))


def test_two_rollouts_distinguish_winning_but_different_payoffs():
    from prism_reliability import compare

    stats = compare([[0.2, 0.9, 0.5, 0], [0.2, 0.4, 0.8, 0]])
    assert stats["pairs"] == 6 and stats["reversed"] == 1 and stats["same_order"] == 5
    ties = compare([[1, 1, 1, 0], [1, 1, 0, 1]])
    assert ties["tie_in_either"] == 5 and ties["reversed"] == 1
    with pytest.raises(ValueError):
        compare([[1, 1]])
