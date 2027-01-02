"""Invariants for the terminal search and paired draft fit."""

from collections import Counter
from pathlib import Path

import numpy as np
import pytest

import g143_play as play
from g143_ending import revise


@pytest.mark.parametrize("hero", ["Silent", "Ironclad"])
def test_loaded_weights(hero):
    c0, e0 = play.prev.settings("joint", hero, 123, False)
    for key in play.NEW:
        c, e = play.settings(key, hero, 123, False)
        assert [Path(w).parent for w in c[1:3]] == [play.folder(play.ARMS[key])] * 2
        if key in ("parent", "search"):
            assert c[1:] == c0[1:]
            changes = {k for k in set(e) | set(e0) if e.get(k) != e0.get(k)}
            assert changes == ({"SPIRE_BLIND51"} if key == "search" else set())
        assert e["SPIRE_BLIND51"].split(",")[6] == (
            "46" if key in ("parent", "fit") else "49"
        )


def test_world_local():
    scores = [[0, -5, -108], [0, -50, -72], [-5, 0, 0]]
    status = [[-1, 1, 0], [1, -2, -1], [1, 1, 1]]
    expected = [[-108, 0, -108], [0, -50, -72], [-5, 0, 0]]
    np.testing.assert_array_equal(revise(scores, status), expected)
    with pytest.raises(ValueError):
        revise(scores, [[2, 0, 1]] * 3)


def test_dead_window_and_disagreement():
    pytest.importorskip("torch")
    from g143_train import assign, corrected

    clear = np.array([[1, 0]] * 4)
    t = {
        "clear": clear,
        "quality": np.ones_like(clear),
        "win": np.zeros_like(clear),
        "full": np.array([[0.3, 0.06]] * 4),
        "family": "draft",
        "hero": "A",
        "opening": 5,
        "tag": 1,
        "index": 2,
    }
    np.testing.assert_allclose(corrected(t), [[0.3, 0]] * 4)
    key = ("A", 5, 1, 2)
    b = {**t, "full": np.array([[0.2, 0.56]] * 4), "clear": 1 - clear}
    extra = {key: b}
    assign(t, extra, Counter())
    assert not extra and not len(t["ordered"])
    np.testing.assert_allclose(t["full"], [[0.22, 0.28]] * 4)
