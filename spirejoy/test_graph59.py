"""Isolation and symmetry checks for scratch 59."""

import numpy as np
import pytest

from g58_play import TEST as OLD
from g59_bank import tasks
from g59_pilot import DEV
from g59_play import ARMS, settings
from g59_policy import END, FIRST, START, TEST
from joyrm.sustained59 import score, transform


def test_partitions():
    strata = [
        set(TEST),
        set(OLD),
        set(DEV),
        set(range(START, START + 8 * (END - FIRST))),
        set(range(158700000, 158700006)),
    ]
    for key in ("train", "hold"):
        rows = tasks(key)
        assert len(rows) == len(set(rows))
        strata.append({s for _, _, s, _ in rows})
    assert len(TEST) == len(set(TEST)) == 1000
    assert len(set.union(*strata)) == sum(map(len, strata))


def test_paths():
    c, e = settings("base", "Silent", 1)
    assert ARMS["off"]._replace(graph=True) == ARMS["full"]
    for k in ("full", "early", "single", "off", "delay"):
        cmd, env = settings(k, "Silent", 1)
        assert cmd[:-1] == c[:-1]
        assert cmd[-1] != c[-1]
        assert (env["SPIRE_RELATION"] == e["SPIRE_RELATION"]) == (k != "off")
        assert (env["SPIRE_EXTRA54"] == "0") == (k != "delay")
    for normal, greedy in (
        ("base", "topBase"),
        ("full", "topFull"),
        ("course", "greedy"),
        ("sustain", "topSustain"),
        ("win", "topWin"),
    ):
        a, x = settings(normal, "Ironclad", 1)
        b, y = settings(greedy, "Ironclad", 1)
        assert x == y and a[5] == "cal" and b[5] == "eval"
        assert a[:5] + a[6:] == b[:5] + b[6:]


def test_trajectory_and_forks_use_the_same_reward():
    r = {"joy": 0.4, "won": 0, "acts": 1, "cleared": 8}
    assert score(r) == pytest.approx(0.4 * 0.625 + 0.6 * 0.5)
    assert score(dict(r, won=1, hp=2, size=10, skip=1)) == score(r)
    assert score(dict(r, acts=2, cleared=21)) == pytest.approx(1)
    ((item, rows),) = transform([(r, [{"branches": [r, r]}, {}])])
    assert rows[0]["branches"] == [item, item]
    assert item["joy"] == score(r) and r["joy"] == 0.4 and rows[1] == {}


def test_target_uses_all_legal_actions_symmetrically():
    pytest.importorskip("torch")
    from g59_fit import target

    q = np.array([[0.5, 0, 0.1], [0.3, 0.2, 0.25]])
    z = np.array([0.5, 0.1, 0])
    p, w = target(z, q, True)
    assert 0 < w <= 0.35 and p.min() > 0 and p.sum() == pytest.approx(1)
    u = np.array([2, 0, 1])
    np.testing.assert_allclose(target(z[u], q[:, u], True)[0], p[u])
    np.testing.assert_allclose(target(z, q[::-1], True)[0], p)
    np.testing.assert_allclose(target(z, q + np.array([[1], [2]]), True)[0], p)
    q = np.array([[1.0, 0, 0], [0, 0, 1.0]])
    p, w = target(z, q, True)
    assert w == 0 and target(z, q, False)[1] > 0
    np.testing.assert_allclose(p, np.exp(z) / np.exp(z).sum())
