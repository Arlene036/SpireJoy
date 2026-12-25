"""Counterfactual continuation and control invariants. No game data needed."""

import numpy as np
import pytest

import g23_cross as audit
from g17_fit import signed_payoff
from g23_batches import COLUMNS, allowed, blocks
from g23_data import check, voluntary
from g23_run import EXTRA, MAIN, TEST
from g23_sample import TRAIN
from prism_cache import draw, stream


def test_only_sampling_partner_supplies_ppo_actions():
    candidates = [
        {"is_combat": combat, "n_classes": n}
        for combat in (False, True)
        for n in (1, 2, 3)
    ]
    assert [r["is_combat"] for r in allowed("joint", candidates, 32)] == [False, True]
    for mode in ("build", "combat"):
        assert list(allowed(mode, candidates, 32)) == [
            r for r in allowed("joint", candidates, 32) if voluntary(mode, r)
        ]
    with pytest.raises(ValueError):
        voluntary("unknown", candidates[1])


def test_draw_consumed_even_on_greedy_decision():
    initial = next(
        x for x in range(100) if len({draw([0, 0], v) for v in first_two(x)}) == 2
    )
    ticks = first_two(initial)
    game = {"picks": [], "kg": [], "start": 10, "end": 12}
    rows = [
        {"index": 10, "a": 1, "logits": [-2, 1], "is_combat": False, "dtype": 0},
        {
            "index": 11,
            "a": draw([0, 0], ticks[1]),
            "logits": [0, 0],
            "is_combat": True,
            "dtype": 1,
        },
    ]
    assert check("combat", game, rows, initial, {})["sampled"] == 1
    with pytest.raises(ValueError, match="combat stream drift"):
        check(
            "combat",
            game,
            [rows[0], {**rows[1], "a": draw([0, 0], ticks[0])}],
            initial,
            {},
        )
    with pytest.raises(ValueError, match="greedy drift"):
        check("combat", game, [{**rows[0], "a": 0}, rows[1]], initial, {})
    flipped = [{**r, "is_combat": not r["is_combat"]} for r in rows]
    assert check("build", game, flipped, initial, {})["greedy"] == 1


def first_two(x):
    rng = stream(x)
    return [next(rng), next(rng)]


def test_pair_by_stream_and_do_not_mix_suffix_baseline():
    a = np.array([[[1, 0, 0.6]], [[0, 0, 0]]])
    b = np.array([[[1, 0, 0.4]], [[1, 0, 0.3]]])
    np.testing.assert_allclose(blocks(a, b)[:, 0, 2], [0.5, 0.15])
    np.testing.assert_allclose(signed_payoff(a, 1, 0), [1, 0, 0.6])
    np.testing.assert_allclose(signed_payoff(b, 2, 0), [0, 0, -0.1])
    for damaged in (b[:1], b + np.nan, np.concatenate([b, b], axis=1)):
        with pytest.raises(ValueError):
            blocks(a, damaged)


def test_greedy_is_never_a_training_target():
    g = np.zeros((1, 3, 4))
    v = {
        "greedy": g,
        **{
            k: np.full((2, 3, 4), i)
            for i, k in enumerate(("build", "combat", "joint", "extra"), 1)
        },
    }
    fit = audit.estimates(v)
    np.testing.assert_equal(fit["hybrid"], np.full((2, 3, 4), 1.5))
    np.testing.assert_equal(fit["joint4"], np.full((2, 3, 4), 3.5))
    np.testing.assert_equal(audit.effects(v)["interaction"], np.zeros((3, 4)))
    g[:] = 1
    for k, x in audit.estimates(v).items():
        np.testing.assert_equal(x, fit[k])
    np.testing.assert_equal(audit.effects(v)["interaction"], np.ones((3, 4)))


def test_common_wins_and_tie_averaging():
    x = np.array([[[1, 0.4, 0.25, 0], [1, 0.5, 0.3, 1], [0, 0, 0, 0]]])
    panel = {
        "greedy": x,
        **{k: np.repeat(x, 2, axis=0) for k in ("build", "combat", "joint", "extra")},
    }
    r = audit.summarize([[panel, panel]])
    assert r["greedy_menus"]["win_high_and_win_ordinary"] == 2
    assert r["transfer"]["hybrid"]["common_win_sign"]["agree"] == 2
    assert r["transfer"]["joint4"]["rank_minus_win"]["est"][-1] == pytest.approx(0.5)
    assert r["greedy"]["balanced"]["est"][0] == pytest.approx(2 / 3)


def test_conversion_requires_a_real_transfer(monkeypatch):
    monkeypatch.setattr(audit, "neighbors", lambda: {"A": {"B"}})
    monkeypatch.setattr(audit, "inputs", lambda: {"targets": {"5": "B"}})
    monkeypatch.setattr(
        audit, "played", lambda b: ({("A", "B")}, {("A", "B")} if b else set())
    )
    g = {
        "picks": [[1, 3, [[17, 5], [18, 0]], 0]],
        "kg": [[1, ["A"]]],
        "won": True,
        "deck": [["A", 0], ["B", 0]],
        "bosses": {"x": False, "y": False},
    }
    r = audit.partners(g, "A")
    assert r["together"] == 1 and not r["transfer"]
    g["bosses"]["x"] = True
    r = audit.partners(g, "A")
    assert r["transfer"] == 1 and not r["repeated"]
    g["kg"][0][1] = []
    assert not audit.partners(g, "A")["offered"]


def test_matched_panels():
    assert len(set(TEST)) == 1000 and not set(TRAIN) & set(TEST)
    assert len(set(EXTRA)) == 128 and set(EXTRA) < set(TEST)
    assert set(MAIN) == set(COLUMNS)
    assert COLUMNS == {"guide": 2, "win": 0, "joint": 2}


def test_normalization_gradient_matches_finite_differences():
    from g23_interference import scale_free

    w = np.array([2.0, 1.0, 0.2])
    n = np.array([0.25, 0.50, 0.0])
    g = np.array([-0.4, 0.3, 1.0])
    adjusted = scale_free(w, n, g)
    assert w @ adjusted == pytest.approx(0, abs=1e-9)

    def loss(x):
        return g @ x / (n @ x)

    eps = 1e-6
    expected = [
        (loss(w + eps * e) - loss(w - eps * e)) / (2 * eps) for e in np.eye(len(w))
    ]
    np.testing.assert_allclose(adjusted, expected, atol=1e-7)


def test_driver_does_not_compare_new_starts_to_themselves():
    from unittest.mock import patch

    import g23_run as trial

    with patch.multiple(trial.runner, **trial.config()):
        assert trial.runner.design()["test"] == TEST


def test_draft_only_separates_noncombat_actions():
    from g23_split import voluntary as sample

    draft = {"dtype": 10, "is_combat": False}
    other = {"dtype": 5, "is_combat": False}
    fight = {"dtype": 1, "is_combat": True}
    assert sample("build", draft) and not sample("combat", draft)
    assert not sample("build", other) and sample("combat", other)
    assert not sample("build", fight) and not sample("combat", fight)


def test_means_are_balanced_by_menu_even_with_different_option_counts():
    from g23_split import summarize

    def values(y):
        return {0: np.repeat([[y, y]], 2, axis=0), 1: np.zeros((4, 2))}

    r = summarize(
        [
            {
                "greedy": values(0),
                "build": values(1),
                "draft": values(1),
                "other": values(0),
            }
        ]
    )
    assert r["draft"]["wins"] == 2 and r["draft"]["total"] == 6
    assert r["draft_effect"]["est"] == [0.5, 0.5]
    assert r["interaction_effect"]["est"] == [0, 0]


def test_conflict_direction_and_retention():
    from g23_retention import compare, retention

    a, b, c = np.eye(3)
    r = {
        "soft": a,
        "softOff": b,
        "off": a,
        "winOff": c,
        "jointOff": b,
        "guide": a,
        "win": a,
        "joint": b,
    }
    counts = retention([r, {**r, "softOff": a}, {**r, "winOff": a}])
    assert counts["menus"] == 3 and counts["parent_switch"] == 2
    assert counts["guide_only"] == counts["shared"] == counts["winOff_other"] == 1
    assert counts["jointOff_base"] == 2
    assert compare(
        {"x": np.stack([a, b]), "y": np.stack([a, c]), "z": np.stack([b, c])}, 0, 1
    ) == {"x": "tie", "y": "on", "z": "off"}


def test_name_level_usage_keeps_redraws_and_excludes_generated_copies():
    from g23_usage import exposure

    events = [
        ["draw", 5, "A", False],
        ["play", 5, "A", True],
        ["draw", 5, "A", True],
        ["play", 6, "A", False],
        ["discard", 4, "B"],
    ]
    b = {
        "original": [4, 2],
        "events": list(enumerate((1, None, None, x) for x in events)),
    }
    assert exposure(b, {"A"}) == {"A": {"draw": 2, "play": 1, "automatic": 1}}
