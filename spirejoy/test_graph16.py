"""Checks for the graph rollout intervention and paired labels."""

import numpy as np
import pytest

from g16_analysis import interval
from g16_collect import split
from g16_data import policy, streams, training
from g16_run import EXTRA, PREVIOUS, TEST


def test_exploration_targets_support_with_fixed_mass():
    x = np.zeros((4, 10))
    z = [10.0, -10.0, 1.0, 2.0]
    x[1, 0] = 0.9
    valid = [True, True, False, False]
    before = policy(z, x, valid, 0, 6)
    flat = policy(z, x, valid, 0.35, 0)
    guided = policy(z, x, valid, 0.35, 6)
    assert guided[1] > flat[1] > before[1] > 0
    np.testing.assert_array_equal(guided[2:], before[2:])
    np.testing.assert_allclose(guided.sum(), 1.0, atol=1e-6)
    np.testing.assert_array_equal(policy(z, 0 * x, valid, 0.35, 6), before)
    np.testing.assert_array_equal(
        policy(z, x, [False, True, False, False], 0.35, 6), before
    )


def test_stream_offsets_are_fixed_even_when_first_root_is_not_resimulated():
    roll = streams("Ironclad", 345, [6, 1])
    assert len(set(roll.values())) == 6
    assert roll == streams("Ironclad", 345, [1, 6])
    assert set(TEST).isdisjoint(PREVIOUS) and set(EXTRA) < set(TEST)
    g = {"picks": [[1, 2, [[17, 2], [18, 0]], 0, 6]]}
    seq = [{"fork": [6, 1, r, j, 2]} for r in [2, 3] for j in [0, 1]]
    assert split(g, seq, [6]) == {6: seq}
    with pytest.raises(ValueError):
        split(g, seq[:-1], [6])


def test_alternatives_change_ranking_only(monkeypatch):
    a = np.zeros((4, 3, 3))
    b = np.ones((2, 3, 3))
    monkeypatch.setattr("g16_data.records", lambda _: [(0, {}, {3: (a, b)})])
    data = ([object()], {}, {(0, 3): a.mean(0)}, {})
    rows, pay, pairs, coverage = training(data, "graph")
    assert rows is data[0] and pay is data[1] and coverage is data[3]
    assert not data[2][0, 3].any()
    np.testing.assert_allclose(pairs[0, 3], 0.5)
    with pytest.raises(ValueError):
        training((*data[:2], {**data[2], (0, 4): a.mean(0)}, {}), "graph")


def test_ratio_interval_weights_unequal_openings():
    result = interval([[10, 5, 1], [30, 12, 3]])
    np.testing.assert_allclose(result, [[17 / 40, 0.4, 0.5], [0.1, 0.1, 0.1]])


def test_context_vote_cancels_a_constant_per_card_preference():
    from g16_support import signed_margin

    x = np.array([[0.7, 0, np.nan], [0, 0.7, np.nan]])
    constant = np.array([[14, -3, 0], [14, -3, 0]], float)
    pair = [(0, 1, 0, 1)]
    assert signed_margin(constant, x, pair)["positive"] == 0
    constant[0, 0] += 1
    assert signed_margin(constant, x, pair)["positive"] == 1
    assert signed_margin(constant, x[::-1], pair)["negative"] == 1
    assert signed_margin(constant, np.zeros_like(x), pair)["eligible"] == 0


def test_shuffled_pressure_matches_numeric_derivative():
    from g16_conflict import change, ppo
    from kg_fit import MASS

    raw = np.array([0.2, 0.4, 1.0, 0.8])
    graph = np.array([0.1, 0.99, 0.3, 0.0])
    active = np.array([True, True, True, False])
    prices = np.array([-0.4, 0.9, 0.3, 1.3])
    orders = np.array([[0, 1, 2, 3], [3, 2, 1, 0]])
    norm = prices - prices.mean()
    adv = norm[orders] / np.sqrt(np.mean(norm**2))
    for strength in [0.0, 3.5]:
        before, new, d = change(raw, graph, active, strength)
        assert before[-1] == new[-1] and d[-1] == 0
        np.testing.assert_allclose([new.sum(), d.sum()], [1.0, 0.0], atol=1e-10)
        rows = np.column_stack(
            [np.arange(4), new / before, d / before, abs(new - before)]
        )
        result = ppo(rows, prices, orders)

        def objective(u, before=before):
            ratio = change(raw, graph, active, u)[1] / before
            return (
                -0.5
                * MASS[0]
                * np.minimum(ratio * adv, ratio.clip(0.8, 1.2) * adv).mean(1)
            )

        eps = 1e-5
        np.testing.assert_allclose(
            result["clipped"],
            (objective(strength + eps) - objective(strength - eps)) / (2 * eps),
            atol=1e-9,
        )
        if not strength:
            assert not result["outside"]
            np.testing.assert_allclose(
                result["clipped"], result["unclipped"], atol=1e-12
            )


def test_semantic_audit_only_counts_disjoint_groups(monkeypatch):
    import g16_semantics as audit

    monkeypatch.setattr(
        audit,
        "probe",
        lambda *args: {"direct": 1.0, "features": [1], "edges": [True, False]},
    )
    counts, _ = audit.summarize("source", 17, [["shared", "a"], ["shared", "b", "c"]])
    assert counts["distinct_roles"] == counts["same_ten_and_flags"] == 2


def test_disputes_separate_upside_from_winning_and_average_ties():
    from g16_disputes import decompose, dispute

    valid = np.array([True, True, True, False])
    raw = np.array([3, 2, 1, 0])
    support = np.array([0.1, 0.8, 0.8, 0])
    verdict, d = dispute(raw, support, valid)
    assert verdict == "strict"
    np.testing.assert_equal(d, [-1, 0.5, 0.5, 0])
    assert dispute(raw, support[::-1], valid)[0] == "strict"
    assert dispute(raw[::-1], support, valid)[0] == "outside"
    assert dispute(raw, 0 * support, valid)[0] == "tie_or_agree"
    # First stream has two joint wins. Second stream has a parent-only win
    # and a joint win. The stream weights and the tied choices each sum to one.
    rewards = np.array(
        [
            [[1, 0, 0.5], [1, 0, 0.7], [1, 0, 0.3], [0, 0, 0]],
            [[1, 0, 0.6], [0, 0, 0], [1, 0, 1], [0, 0, 0]],
        ]
    )
    np.testing.assert_allclose(decompose(rewards, d), [0.1, -0.15, 0.75])


def test_reader_for_overlapping_instances(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    from g16_overlap import PATCHES, patched

    original = {name: Path(name).read_bytes() for name in PATCHES}
    overlay = patched(original)
    for k, blob in overlay.items():
        path = tmp_path / k
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(blob)
    assert original != overlay
    # Exercise the isolated reader without changing any modules in pytest.
    src = """
import sys
import joyrm
joyrm.__path__.insert(0,sys.argv[1]+'/joyrm')
from joyrm.realized import timeline
from joyrm.wake import packets
def fight(order):
    events=[['begin'],['play',42,'A',True,0,[]],['play',46,'A',True,0,[]]]
    events.extend(['finish',i,'A',[]] for i in order)
    return {'boss':'fixture','events':[[j,[1,0,0,r]] for j,r in enumerate(events)]}
for order in [(42,46),(46,42)]:
    b=fight(order)
    seq,plays=timeline(b)
    for play in plays.values():
        assert seq[play.end][1][3][1]==play.uid
    packets(b, set())
for order in [(42,42),(46,)]:
    try:
        timeline(fight(order))
    except ValueError:
        continue
    raise AssertionError("a missing or unmatched finish must fail")
"""
    subprocess.run([sys.executable, "-c", src, str(tmp_path)], check=True)
