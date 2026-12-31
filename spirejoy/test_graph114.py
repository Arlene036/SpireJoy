"""Regression tests for matched replays, abstention, and the gradient of two tasks."""

import numpy as np
import pytest

import g114_bank as bank
from g112_bank import SPLIT
from g113_bank import TEST as PREVIOUS


def test_fresh_test_and_forbidden_replay():
    assert len(set(bank.TEST)) == len(bank.TEST) == 1000
    assert not set(bank.TEST).intersection(PREVIOUS)
    assert all(not lo <= s < lo + 20000 for lo, _ in SPLIT.values() for s in bank.TEST)
    with pytest.raises(ValueError, match="training split"):
        bank.stamp("hold")


def test_same_inputs_required(monkeypatch):
    row = {"n_classes": 2, "cat": np.array([5, 2])}
    other = dict(row, cat=np.array([5, 3]))
    queues = iter([row, other])

    def fake(*args):
        yield "Silent", 0, next(queues), np.zeros((2, 2, 2))

    monkeypatch.setattr(bank.bank, "data", fake)
    with pytest.raises(ValueError, match="unmatched"):
        list(bank.data())


def decisions(y):
    pytest.importorskip("torch")
    from g114_train import tasks

    return {
        k: list(zip(*v, strict=True))
        for k, v in tasks(np.array(y, dtype=float)).items()
    }


def test_each_block_needs_own_clear_evidence():
    a = [[1, 0], [0, 1]]
    b = [[0, 1], [0, 1]]
    assert decisions([a, b, b, a]) == {"clear": [(0, 1)], "joy": []}
    assert decisions([a, a, b, b]) == {"clear": [], "joy": []}
    assert decisions([a, a, a, a[::-1]]) == {"clear": [], "joy": []}


def test_conditional_joy_requires_all_four_wins():
    a = [[1, 0.91], [1, 0.8]]
    assert decisions([a] * 4) == {"clear": [], "joy": [(0, 1)]}
    for b in [a[::-1], [[1, 0.81], [1, 0.8]], [[1, 0.91], [0, 0.8]]]:
        assert decisions([a, a, a, b]) == {"clear": [], "joy": []}
    with pytest.raises(ValueError):
        decisions([a, a])
    with pytest.raises(ValueError):
        decisions([a, a, a, [[0.5, 0.1], [0, 0.9]]])


def test_bounded_loss_and_masking():
    torch = pytest.importorskip("torch")
    from g114_train import bounded
    from g114_transfer import labels

    z = torch.tensor([-40.0, -1.0, 0.0, 1.0, 40.0], requires_grad=True)
    q = bounded(z)
    assert (0 <= q).all() and (q <= 2).all()
    q.sum().backward()
    assert (z.grad < 0).all() and abs(z.grad[0]) < abs(z.grad[2])
    y = np.array([[[1, 0.9], [1, 0.7], [0, 0.9]]] * 4)
    (i, j), mask = labels(y, np.array([0.0, 2.0, 1.0]))
    assert set(zip(i, j, strict=True)) == {(0, 1), (0, 2), (1, 2)}
    assert mask["joy"].sum() == 1 and mask["opposed"].sum() == 2
    assert np.all(mask["joy"] ^ mask["clear"])


def battle(actions):
    return {
        "boss": "test",
        "events": [[i, [1, 0, 0, a]] for i, a in enumerate([["begin"], *actions])],
    }


def test_discard_needs_same_instance_and_output():
    from g114_receipts import sequences

    actions = [
        ["discard", 2],
        ["play", 2, 0, True],
        ["hit", 1, 8, 4, True],
        ["finish", 2],
    ]
    v = sequences(battle(actions))
    assert v["auto_turns"] == v["auto_to_hit"] == 1
    actions[0][1] = 3
    v = sequences(battle(actions))
    assert v["discard_then_hit"] == 1 and v["auto_to_hit"] == v["auto_turns"] == 0


def test_burn_needs_extra_redraw_and_actual_output():
    from g114_receipts import sequences

    actions = [
        ["play", 1, 0, False],
        ["finish", 1],
        ["burn", 4],
        ["play", 2, 0, False],
        ["draw", 1, 0, False],
        ["finish", 2],
        ["play", 1, 0, False],
        ["hit", 1, 8, 4, True],
        ["finish", 1],
    ]
    v = sequences(battle(actions))
    assert v["reuse_turns"] == v["reuse_to_hit"] == 1
    actions[7][3] = 8
    v = sequences(battle(actions))
    assert v["reuse_turns"] == 1 and not v["reuse_to_hit"]
    actions[4][3] = True
    assert not sequences(battle(actions))["reuse_turns"]


def test_graph_contrast_uses_all_options_and_probability_mass():
    from g114_decisions import describe

    skip = [0, 0, 0, 0, 0]
    arm = [1, 1, 1, 1, 1]
    record = {
        "status": "ok",
        "tv": 0.5,
        "p": [[0.5, 0.25, 0.25], [0, 0.75, 0.25], [0, 0.75, 0.25]],
        "outcomes": [[skip, arm, skip], [skip, skip, skip]],
    }
    x = describe([record, {"status": "unexposed"}])
    assert x["n"] == 2 and x["eligible"] == 1 and x["forks"] == 6
    assert x["changed"] == 1 and x["contrasts"]["full-off"]["J"] == [0.25] * 3
    assert x["contrasts"]["boost-full"]["next3"] == [0] * 3


def test_winlog_counts_damage_once_and_preserves_card_instances():
    from g114_winlog import turns

    row = battle(
        [
            ["play", 1, "a", False],
            ["hit", 1, 10, 7, True],
            ["hit", 1, 7, 2, True],
            ["finish", 1],
            ["play", 2, "a", True],
            ["hit", 1, 2, -18, True],
            ["finish", 2],
        ]
    )
    t = turns(dict(row, strength=[0, 11, 0]))
    assert t["strength_peak"] == 11 and t["turns"] == [
        {"turn": 1, "actions": [["a", 1, 0, 8], ["a", 2, 1, 2]], "damage": 10}
    ]


def test_top_changes_need_direct_comparison():
    pytest.importorskip("torch")
    from g114_transfer import top_evidence

    masks = {"clear": np.array([True]), "joy": np.array([False])}
    pair = (np.array([1]), np.array([0]))
    a = top_evidence([2, 1, 0], [0, 1, 3], pair, masks)
    assert a["unresolved_switches"] == a["against_top"] == a["top_two_wrong"] == 1
    b = top_evidence([2, 1, 0], [0, 2, 1], pair, masks)
    assert b["clear_better"] == 1 and not b["joy_better"]
    c = top_evidence([0, 2, 1], [2, 1, 0], pair, masks)
    assert c["clear_worse"] == 1 and not c["top_two"]


def test_recheck_uses_joint_survivors_and_clusters_by_opening():
    pytest.importorskip("torch")
    from g114_recheck import summary

    a = np.array([[[0, 0.9], [1, 0.5]], [[1, 0.75], [1, 0.5]]])
    b = np.array([[[1, 0.5], [0, 0.8]], [[1, 0.5], [0, 0.8]]])
    first = ("Silent", 1, 1, a, 0, 1)
    other = ("Silent", 2, 2, b, 0, 1)
    x = summary([first, first, other])
    assert x["joint"] == [0, 2, 2, 2]
    assert x["clear"][0] == -0.25
    assert x["joy"] == [-0.25] * 3 and x["joint_openings"] == 1
    assert summary([other])["joy"] is None
