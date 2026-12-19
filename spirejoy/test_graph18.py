"""Offline contracts for the paired training and semantic probe."""

import json
from pathlib import Path

import numpy as np
import pytest

from g17_collect import TRAIN as FIRST
from g17_run import TEST as PREVIOUS
from g18_audit import results
from g18_collect import ARMS, EXTRA, ROLES, START, TEST, TRAIN
from g18_fit import column
from g18_pressure import split
from g18_run import ACTORS, MAIN, PAIRS
from g18_typed import features, instances, predict, signature, vocabulary
from kg_run import GRAPH


def test_treatments_and_opening_split():
    assert len(TRAIN) == len(set(TRAIN)) == 64
    assert len(TEST) == len(set(TEST)) == 1000
    assert len(EXTRA) == 128 and set(EXTRA) < set(TEST)
    assert not set(TRAIN + TEST) & set(FIRST + PREVIOUS)
    assert set(TRAIN).isdisjoint(TEST)
    assert MAIN == ("guide", "stale", "win")
    assert ARMS["guide"] == ("guide", "guide")
    assert ARMS["stale"] == ("guide", START)
    assert column("guide") == column("stale") == 2 and column("win") == 0
    assert ACTORS["guide"] == ACTORS["off"] == ACTORS["heavy"]
    assert ("guide", "stale") in PAIRS


def test_types_and_direction_do_not_require_saved_models():
    nodes = json.loads(Path(GRAPH).read_text())["nodes"]
    n = next(
        x
        for x in nodes
        if len(x["groups"]) >= 2
        and all(
            y["need"] in json.loads(Path("knowledge/needs18.json").read_text())
            for y in x["groups"][:2]
        )
    )
    src = n["id"]
    links, codes, values = vocabulary(
        {"sources": {src: [["A"], ["B"]] + [[]] * (len(n["groups"]) - 2)}}
    )
    assert len(codes) == 2 and values
    assert signature(links, codes, src, "A") == signature(links, codes, "A", src)[::-1]
    assert signature(links, codes, src, "C") == ((), ())


def test_forced_candidate_only_and_no_outcome_leakage():
    g = {
        "picks": [[1, 3, [[17, 1], [18, 0]], 1, 5]],
        "kg": [[5, ["held", "held"], [], [-5.0, 2.0], [[0.0] * 10] * 2, []]],
    }
    b = {"fork": [5, 1, 1, 0, 2], "won": True}

    def rows():
        return instances(
            g, b, ROLES[0], {"1": "candidate"}, {("candidate", "held"): [0]}
        )

    first = rows()
    assert len(first) == 1 and first[0][0] == ("candidate", "held")
    b["won"] = False
    b["deck"] = [("other", 0)]
    assert rows() == first
    b["fork"][2] = 0
    assert not rows()
    b["fork"][2:4] = [2, 1]
    assert not rows()


def test_held_out_type_probe():
    rows = [
        (0, "a", ("a", "b"), [1.0], ([0], []), [0]),
        (1, "b", ("c", "d"), [1.0], ([], [0]), [1]),
    ]
    np.testing.assert_array_equal(features(rows, None, 1), [[1], [1]])
    x = features(rows, np.array([0]), 1)
    np.testing.assert_array_equal(x, [[1, 1, 0], [1, 0, 1]])
    assert predict(x, np.array([0, 1]), x)[0] < 0.5
    assert predict(x, np.array([0, 1]), x)[1] > 0.5


def test_signed_pressure_preserves_cancelled_pairs():
    y = np.array([[0.4, 0.8], [0.4, 0.0]])
    win = y > 0
    parts = split(np.array([0.5, 0.5]), np.array([1.0, 0]), y, win)
    assert parts["survival"] < 0 and parts["within"] > 0
    assert parts["rank"] == pytest.approx(0)
    with pytest.raises(ValueError):
        split(np.array([0.5, 0.5]), np.array([1.0, 0]), y, 1 - win)


def test_bootstrap_keeps_negative_shifts():
    from collections import Counter

    data = {
        s: Counter(
            streams=2,
            flips=0,
            disjoint_winners=0,
            repeated_flip=0,
            net=-1,
            menus=1,
            strict=1,
            stable=1,
            nconflict=1,
            delta=-0.25,
            reward=-0.8,
        )
        for s in range(4)
    }
    row = results(data)
    np.testing.assert_allclose(row["win"], [-0.5] * 3)
    np.testing.assert_allclose(row["conflict_shift"], [-0.25] * 3)


def test_graph_residual_reversal_preserves_mapped_mass_and_tracks_payoff():
    from g18_transfer import forecasts
    from g18_transfer import test as measure

    raw = np.array([1.0, 0.0, -2.0, -3.0])
    signal = np.array([0.0, 1.0, 0.0, 0.0])
    mask = np.array([True, True, False, False])
    learned = np.array([1.0, -4.0, -2.0, -3.0])
    full = np.array([1.0, -0.5, -2.0, -3.0])
    p, z = forecasts(raw, learned, full, signal, mask)
    for v in p.values():
        assert np.isclose(v.sum(), 1.0)
        np.testing.assert_allclose(v[~mask], p["off"][~mask])
    y = np.zeros((2, 4, 3))
    y[:, 0, 0] = 1
    y[:, 0, 2] = 0.5
    result = measure(p, z, y)
    assert result["reverted"] == 1
    assert result["full-prior-pay"] > 0
    assert result["full-prior-top-pay"] == 0.5
    assert result["prior-off-pay"] < 0
    with pytest.raises(ValueError):
        forecasts(raw, learned, full, signal * 2, mask)


def test_gain_diagnostic_handles_variable_menus_and_centering():
    from g18_gain import centered, design, regress

    x = centered(np.array([[0.0], [1.0], [2.0]]))
    y = centered(np.array([[1.0, 0.2], [1.0, 0.5], [0.0, 0.0]]))
    row = (1, ROLES[1], x, [([0], []), ([], [1]), ([], [])], y)
    other = (2, ROLES[0], x[:2] - x[:2].mean(0), [([], []), ([], [1])], centered(y[:2]))
    mat = design([row, other], np.arange(2), 2)
    np.testing.assert_allclose(mat[:3].sum(0), 0.0, atol=1e-10)
    np.testing.assert_allclose(mat[3:].sum(0), 0.0, atol=1e-10)
    z = regress([row], [other], np.arange(2), 2)
    np.testing.assert_allclose(z.sum(0), 0.0, atol=1e-10)
    assert z.shape == (2, 2)


def test_pairing_keeps_all_indices_and_ignores_only_json_key_conversion():
    from g18_data import paired_prefix

    row = {"files": ["x", "same"], "natural": [1, 0.2, 0.3], "roots": {2: [], 15: []}}
    ref = json.loads(json.dumps(row))
    assert paired_prefix(row, ref)
    assert not paired_prefix({**row, "roots": {2: [], 16: []}}, ref)
    assert not paired_prefix({**row, "files": ["x", "else"]}, ref)
    assert not paired_prefix({**row, "natural": [1, 0.2, 0.4]}, ref)


def test_flips_require_strict_order_on_both_streams():
    from g18_flips import stable_pairs

    a = np.array([[1.0, 0.0], [0.7, 0.6]])
    b = np.array([[0.0, 1.0], [0.5, 0.6]])
    assert list(stable_pairs(a, b)) == [(0, 1)]
    assert list(stable_pairs(b, a)) == [(1, 0)]
    b[0, 0] = 1
    assert list(stable_pairs(a, b)) == []
    with pytest.raises(ValueError):
        list(stable_pairs(a[:1], b[:1]))


def test_confirmation_requires_mean_reversal_in_both_arms():
    from g18_retest import diagnose

    old = np.array([[0.8, 0.4], [0.2, 0.4]])
    new = np.array([[0.1, 0.4], [0.4, 0.3]])
    row = diagnose(old, new, 0, 1)
    assert row["confirmed"] and row["both"] == 1
    assert not diagnose(old, old, 0, 1)["confirmed"]
    assert not diagnose(old, new, 1, 0)["confirmed"]
    with pytest.raises(ValueError):
        diagnose(old[:1], new, 0, 1)


def test_fixed_challenger_before_training():
    from g18_origin import components, contrast, report

    mapped = np.array([True, True, True, False])
    u = np.array([0.0, 0.5, 0.5, 0.0])
    before = np.array([0.0, -8.0, -6.0, -5.0])
    mode, pair = contrast(before, mapped, u)
    assert mode == "conflict" and pair[:2] == (0, 2)
    after = np.array([0.0, -2.0, -5.0, -4.0])
    learned = after + np.array([0.0, 1.0, -1.0, 0.0])
    full = learned + 3.5 * u
    row = components(before, after, learned, full, u, mapped, pair)
    assert row["pre_unreachable"] and not row["post_unreachable"]
    assert row["raw_toward"] and row["residual_away"] and row["top_full"]
    assert report([row, row])["top_full"] == 2
    assert contrast(before, mapped, np.zeros(4))[0] == "inactive"
    assert contrast(full, mapped, u)[0] == "agrees"
    assert contrast(np.array([0.0, -1.0, -1.0, 1.0]), mapped, u)[0] == "outside"
    with pytest.raises(ValueError, match="decomposition"):
        components(before, after, learned, full + u, u, mapped, pair)


def test_control_scale_does_not_use_conflicting_pairs():
    from g18_loss import describe

    parent = np.array([[0.0, -2.0, -1.0, -3.0]])
    # High-support candidate receives extra raw penalty after training.
    base = parent * 1.25 + np.array([[0.0, -1.0, 0.0, 0.0]])
    u = np.array([[0.25, 0.75, 0.0, 0.0]])
    mask = np.array([[True, True, True, False]])
    x = describe(parent, base, base, base + 3.5 * u, u, mask)
    assert x["control_scale"] == 1.25
    assert x["contrasts"]["higher"]["residual"] == 1.0
    assert x["contrasts"]["lower"]["residual"] == 0.0


def test_audit_separates_drawn_from_playable_and_chosen():
    from g18_cases import opportunities

    boss = {
        "original": (4, 10),
        "events": [
            [0, [1, 0, 0, ["draw", 7, "X", True]]],
            [1, [1, 0, 0, ["draw", 81, "X", False]]],
            [2, [2, 0, 0, ["play", 7, "X", False]]],
        ],
    }
    rows = [
        [16, 1, [7, 81], [[81, 0]], [2, 1], 0],
        [16, 2, [7, 9], [[7, 0], [7, 1]], [0, 2, 3], 2],
        [16, 2, [7], [[7, 0]], [2, 0], 0],
    ]
    v = opportunities(boss, rows, "X")
    assert v["draws"] == 1
    assert v["held_turns"] == [1, 2]
    assert v["legal_turns"] == [2]
    assert v["legal_rows"] == 2 and v["chosen"] == 1
    assert v["median_gap"] == 0.5
    assert v["played"] == [2]
