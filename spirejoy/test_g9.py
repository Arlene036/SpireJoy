"""Properties for support, matched streams, posterior credit and evidence accounting."""

import numpy as np
import pytest

import g9_use
from g9_collect import LAST, TEST, TRAIN, buckets, schedule
from g9_data import paired_adv, ticks_for, training_data
from g9_use import inspect, linked
from prism_cache import stream


def test_ids_are_exchangeable_and_actions_not_targets():
    def inputs(permutation):
        def menu(i, v):
            row = [1, 1, [(17, permutation[v]), (18, 0)], 1, i]
            kg = [i, [], [], [], [[0] * 10, [0] * 10], [1.0, 0.0]]
            return row, kg

        p, k = zip(*(menu(i, v) for i, v in enumerate([0, 0, 0, 1, 2, 3])), strict=True)
        return {"run": (p, k, 0)}

    assert not (set(TEST) & set(TRAIN + LAST))
    for permutation in ([0, 1, 2, 3], [38, 7, 27, 8]):
        entries = inputs(permutation)
        assert schedule(entries) == {"run": [3, 4, 5]}
        p, k, _ = entries["run"]
        assert buckets(p[0], k[0]) == buckets([*p[0][:3], 0, 0], k[0])
        k[1][0] = 0
        with pytest.raises(ValueError, match="misaligned"):
            schedule(entries)


def test_stream_advantage_is_conditional_on_the_forced_action():
    y = np.array([[[1, 0.6], [1, 0.9]], [[1, 0.2], [0, 0.0]]])
    a = paired_adv(y)
    assert np.allclose(a[0], [[0, 0.4], [1, 0.9]])
    assert np.allclose(a[1], -a[0])
    y[:, 0, :] = 0
    assert np.array_equal(paired_adv(y)[:, 1], a[:, 1])
    with pytest.raises(ValueError):
        paired_adv(y[:1])


def test_rng_after_intervention():
    first = stream(301 ^ 0x9ABA60F)
    values = [next(first) for _ in range(10)]
    assert ticks_for(301, "Silent", 4, 0, 5) == values[5:]
    assert ticks_for(301, "Silent", 4, 1, 5) != values[5:]
    with pytest.raises(ValueError):
        ticks_for(301, "Silent", 4, 2, 5)


def test_suffixes_have_no_root_preference_target(monkeypatch):
    torch = pytest.importorskip("torch")
    import g9_data

    def target(batches, pay, pairs, col):
        assert len(batches) == 1
        batches[0]["adv"][0] = col + 1

    monkeypatch.setattr(g9_data, "targets", target)
    raw = {"adv": torch.zeros(1), "weight": torch.ones(1)}
    suffix = {**raw, "signal": torch.tensor([[3.0, 5.0]]), "pref": None}
    for col in (0, 1):
        a, b = training_data(([raw], None, None, None), ([suffix], None), col)
        assert b["pref"] is None and b["adv"][0] == [3.0, 5.0][col]
        assert a["weight"] + b["weight"] == 1 and a["adv"][0] == col + 1
        assert raw["adv"][0] == 0 and raw["weight"][0] == 1


def test_distinguish_joint_use_from_transfer_and_effect(monkeypatch):
    sources = {"A": [["B"]]}
    assert linked(["A", "B", "B"], "A", sources) == {("A", "B")}
    assert linked(["A"], "B", sources) == {("A", "B")}
    assert not linked(["C"], "B", sources)
    graph = {"sources": sources, "targets": {"6": "A"}}
    game = {
        "won": True,
        "deck": [["A", 0], ["B", 1]],
        "picks": [[1, 2, [(17, 6), (18, 0)], 0, 0]] * 2,
        "kg": [[0, ["B"], [], [1, 2], [], [2, 1]]] * 2,
        "bosses": {"one": 0, "two": 1},
    }
    monkeypatch.setattr(
        g9_use, "evidence", lambda b: ({"A", "B"}, {("A", "B")} if b else set(), set())
    )
    c = inspect(game, graph)
    assert c["changed_menus"] == c["changed_linked"] == 2
    assert c["changed_relay"] == c["changed_both"] == 1
    assert c["changed_paid"] == c["changed_repeat"] == 0


def test_gap_counts_a_duplicate_once_and_measures_the_lead():
    from g9_gap import analyze

    x = [("hero", [(17, 0), (17, 0), (17, 1), (18, 0)])]
    d = analyze(
        x,
        [(0, "A"), (1, "B")],
        np.array([[1.0, 3.0, 0.0, 6.0]]),
        np.array([[1.0, 5.0, 0.0, 4.0]]),
    )
    assert d["groups"]["ge3"] == {"n": 1, "changed": 1, "swap": 0}
    assert d["cards"]["A"]["n"] == 1 and d["cards"]["A"]["sum_off_gap"] == 3
    assert d["cards"]["A"]["closer"] == 1 and d["cards"]["A"]["on"] == 1
