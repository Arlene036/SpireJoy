"""Tests of paired interventions, distillation boundaries and independent stopping."""

from pathlib import Path

import numpy as np
import pytest


def test_alternative_schedules():
    pytest.importorskip("torch")
    from g87_schedule import curriculum
    from g89_collect import tasks

    plan = curriculum()
    seen = np.zeros(16)
    for i in range(64, 128):
        a = tasks("self", Path("."), plan, i)
        b = tasks("fade", Path("."), plan, i)
        assert b == tasks("full", Path("."), plan, i)
        assert all(
            y[7] == "block" and x[:7] == y[:7] for x, y in zip(b, a, strict=True)
        )
        assert len(a) == len(b) == 32
        raw = []
        for x, y in zip(b[::2], b[1::2], strict=True):
            assert x[7] == y[7]
            assert x[1:3] == y[1:3]
            raw.append(x[7] == "raw")
        assert sum(raw[:8]) == sum(raw[8:]) == 1 + (i - 64) // 16
        seen += raw
    assert np.all(seen == 20)


def test_disjoint():
    from g86_bank import starts
    from g87_schedule import curriculum
    from g88_play import TEST as before
    from g89_panel import COUNT, START
    from g89_play import ARMS, TEST

    held = set(TEST) | set(range(START, START + COUNT))
    assert len(held) == 1000 + COUNT
    assert held.isdisjoint(before)
    assert held.isdisjoint(s for _, s in starts())
    assert held.isdisjoint(t[1] for b in curriculum() for t in b)
    for k in ("dense", "self", "fade", "full"):
        assert (
            ARMS[k]._replace(horizon="none")
            == ARMS["net" if k == "full" else k + "_net"]
        )
    assert ARMS["off"] == ARMS["full"]._replace(graph=0)
    assert ARMS["boost"] == ARMS["full"]._replace(graph=4)


def test_no_extra_reward_inputs():
    for f in ("g89_policy.py", "g89_collect.py", "g89_train.py"):
        x = Path(f).read_text().lower()
        for word in (
            "community",
            "human_label",
            "graph15",
            "master_planner",
            "deck_size",
            "hp_reward",
            "advisor",
            "rating",
            "champions",
        ):
            assert word not in x


def test_sign_uses_only_independent_terminal_rewards():
    pytest.importorskip("torch")
    from g89_policy import advantage

    def row(take, stop):
        def arm(joy):
            return {"streams": [{"won": 0, "joy": x, "hp": 1} for x in joy]}

        return {
            "n_classes": 3,
            "cls_kind": [17, 18, 17],
            "branches": [arm(take), arm(stop), arm(take)],
        }

    example = row([1, 0.1, 0.2, 0.3], [0, 0.5, 0.6, 0.7])
    assert advantage(example) == pytest.approx(0.2)
    example["branches"][1]["streams"][0].update(won=1, joy=1, hp=200)
    assert advantage(example) == pytest.approx(0.2)
    assert advantage(row([0, 0.8, 0.9, 0.6], [1, 0.6, 0.7, 0.4])) == pytest.approx(-0.1)
    assert advantage(row([0, 0.1, 0.1, 0.1], [0, 0.0, 0.0, 1])) is None
    assert advantage(row([0, 0.1, 0.1, 0.1], [0, 0.1, 0.1, 0.1])) is None
    example["branches"][1]["streams"].pop()
    with pytest.raises((ValueError, RuntimeError)):
        advantage(example)


def test_gate_order_requires_equal_width_and_is_offset_invariant():
    pytest.importorskip("torch")
    from g89_stop import ordering

    gaps = np.array([[0.3, 0.1], [-0.1, -0.2], [-0.3, -0.3], [0.1, -0.1]])
    n = np.array([4, 4, 3, 4])
    p = np.array([0.3, 0.2, 0.5, 0.1])
    out = ordering(gaps, n, p)
    assert out["pairs"] == 1 and out["auc"] == 1
    assert ordering(gaps, n, 1 - p)["auc"] == 0
    assert ordering(gaps, n, p * 0)["auc"] == 0.5
    assert ordering(gaps, n, p + 0.2)["spread"] == pytest.approx(out["spread"])
    assert ordering(gaps * 0, n, p)["auc"] is None


def test_tutor_excludes_searchless_and_build_actions():
    torch = pytest.importorskip("torch")
    from g89_policy import Tutor

    net = torch.nn.Module()
    net.base = torch.nn.Module()
    net.base.head_combat = torch.nn.Linear(3, 3)
    t = Tutor(net)
    raw = {"raw": True}
    assisted = {"raw": False}
    combat = {"is_combat": True}
    with pytest.raises(ValueError, match="empty"):
        t.learn(
            [
                (raw, [combat]),
                (raw, [combat]),
                (assisted, [{"is_combat": False}]),
                (assisted, []),
            ],
            77,
        )
    with pytest.raises(ValueError, match="different search"):
        t.learn([(raw, [combat]), (assisted, [])], 76)
    with pytest.raises(ValueError, match="wrong combat"):
        t.learn([(raw, [dict(combat, edge=0, solved89=True)]), (raw, [])], 75)


def test_conditional_combat_decomposition():
    pytest.importorskip("torch")
    from g89_actions import split

    kinds = np.array([1, 2, 3, 4])
    y = np.array([1.0, 0.0, 0.0, 1.0])
    p = np.array([0.3, 0.2, 0.3, 0.2])
    q = np.array([0.1, 0.4, 0.3, 0.2])
    within = split(p, q, y, kinds)
    assert within["play_within"] == pytest.approx(0.2) and within[
        "between"
    ] == pytest.approx(0)
    r = np.array([0.15, 0.1, 0.55, 0.2])
    between = split(p, r, y, kinds)
    assert between["between"] == pytest.approx(0.15) and between[
        "within"
    ] == pytest.approx(0)
    with pytest.raises(ValueError):
        split(p, q, y, np.array([1, 2, 3, 77]))


def test_mass_intervention_holds_both_rankings():
    pytest.importorskip("torch")
    from g89_potion import replace_mass

    keep = np.array([True, True, False, False])
    p = np.array([0.2, 0.3, 0.4, 0.1])
    q = np.array([0.15, 0.1, 0.2, 0.55])
    assert np.allclose(replace_mass(p, q, keep), [0.1, 0.15, 0.6, 0.15])
    assert np.array_equal(replace_mass(p, q, keep & ~keep), p)
