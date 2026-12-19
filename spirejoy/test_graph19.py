"""Behavioral contracts with no local models or private data."""

import numpy as np
import pytest

from g17_collect import TRAIN as FIRST
from g17_run import TEST as PREVIOUS
from g18_collect import TEST as OLD
from g18_collect import TRAIN
from g19_cards import barrier
from g19_fit import ARMS, agreement, centered
from g19_run import ACTORS, EXTRA, MAIN, TEST
from g19_transfer import summary


def test_unseen_openings_and_factorial():
    assert len(set(TEST)) == len(TEST) == 1000
    assert set(TEST).isdisjoint(FIRST + PREVIOUS + OLD + TRAIN)
    assert len(set(EXTRA)) == 128 and set(EXTRA) < set(TEST)
    assert ACTORS["off"] == ACTORS["guide"] and ACTORS["standard"] == "g18_guide"
    assert set(ARMS.values()) == {(True, True), (True, False), (False, True)}
    assert set(MAIN) == {"win", "standard", "guide"}


def test_reliability():
    a = np.array([0, 1, 1, 1, 1, 1])
    b = np.array([0, 1, 0, -1, -0.5, 0.5])
    x = agreement(a, b)
    np.testing.assert_allclose(x, [0, 1, 0.5, 0, 0.1, 0.9])
    np.testing.assert_allclose(agreement(-b, -a), x)
    np.testing.assert_allclose(agreement(3 * a, 3 * b), x)


def test_centering():
    t = pytest.importorskip("torch")
    m = t.tensor([[True, True, False], [False, False, False], [False, True, True]])
    y = t.tensor([[1.0, 3.0, 50.0], [0.0, 0.0, 0.0], [1.0, 1.0, -1e7]])
    b = {"temp": t.tensor([1.5, 1.0, 1.5]), "mapped": m, "legal": y > -1e6}
    r = centered(y, b)
    np.testing.assert_allclose(r.numpy(), [[-1.5, 1.5, 0], [0, 0, 0], [0, 0, 0]])
    np.testing.assert_allclose(r.numpy(), centered(y + 4, b).numpy())


def test_envelope():
    opts = [(17, 1), (17, 2), (17, 3), (18, 0)]

    def why(scores, power, chosen=0):
        return barrier(
            [1], chosen, opts, [0, 1, 2], np.array(scores), np.array(power), 3.5
        )

    assert why([1, 0, 0, 2], [0, 1, 0, 0], 3) == "skip"
    assert why([1, 0, 0, 0], [1, 1, 0, 0]) == "dominated"
    assert why([1, 0, 0, 0], [0, 1, 0, 0]) == "within_double"
    assert why([5, 0, 0, 0], [0, 1, 0, 0]) == "beyond_double"
    assert why([5, 0, -1, 0], [0, 1, 2, 0]) == "empty_interval"


def test_orientation_of_intervention():
    z = {
        "base": -1.0,
        "learned": 1.0,
        "full": 0.0,
        "chosen": 1,
        "changed": 1,
        "graph_effect": 0.2,
        "value": 0.7,
    }
    r = summary(
        [
            {
                "seed": 1,
                "gain": 0.2,
                **dict.fromkeys(("guide", "standard", "scale", "reliable"), z),
            }
        ]
    )
    assert r["guide"]["base"]["directional_gain"][0] < 0
    assert r["guide"]["learned"]["directional_gain"][0] > 0
    assert r["guide"]["full"]["same_direction"] == 0


def test_graph_path_interaction_is_split():
    from g19_paths import shapley

    table = {i: (2 if i & 1 else 0) + (6 if i & 9 == 9 else 0) for i in range(16)}
    phi = shapley(table)
    assert phi == pytest.approx(
        {"messages": 5.0, "features": 0.0, "mixer": 0.0, "prior": 3.0}
    )
    del table[3]
    with pytest.raises(ValueError):
        shapley(table)


def test_failure_stays_in_first_intervention_denominator():
    from g19_follow import chain

    g = {
        "won": False,
        "picks": [[1, 1, [[17, 9], [18, 0]], 0, 2]],
        "kg": [[2, ["held"]]],
    }
    graph = {"targets": {"9": "option"}, "sources": {"held": [["option"]]}}
    codes = ({("held", "option"): [0]}, np.array([0]), ["draw"])
    row = chain(g, 0, graph, codes)
    assert (row["switched"], row["linked"], row["held_needs"]) == (1, 1, 1)
    assert not row["offer_needs"] and not row["linked_win"] and not row["paid"]


def test_reward_difference_by_paired_wins_with_ties():
    from g19_transfer import partition

    # Two tied graph alternatives. In stream one only the parent and
    # the first alternative win. In stream two only the second wins.
    data = np.array([[0.4, 0.6, 0], [0, 0, 0.8]])
    diff = np.array([-1, 0.5, 0.5])
    r = partition(data, diff)
    assert r["both"] == pytest.approx([0.25, 0.05])
    assert r["neither"] == pytest.approx([0.25, 0])
    assert r["graph_only"] == pytest.approx([0.25, 0.2])
    assert r["parent_only"] == pytest.approx([0.25, -0.1])
    assert sum(y for _, y in r.values()) == pytest.approx((data @ diff).mean())
    with pytest.raises(ValueError):
        partition(data, -diff)
