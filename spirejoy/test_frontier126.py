"""Regression tests for terminal attribution, sibling contrasts and evaluation separation."""

import pytest

from g126_collect import advance, future
from joyrm.frontier126 import advantages, evaluate, settle


def test_terminal_windows():
    v = settle([(True, 0.4), (False, 1.0)], False)
    assert v["S"] == pytest.approx(0.375)
    assert v["T"] == pytest.approx(0.55)
    assert settle([(True, 0.6)], True)["S"] == 1
    assert settle([(False, 0.95)], False)["S"] == 0
    assert settle([(False, 0.95)], False)["T"] == 0.95


def test_sibling_credit():
    rows = [settle([(False, j)], False) for j in (0.1, 0.1, 0.1, 0.9)]
    s, t = zip(*advantages(rows), strict=True)
    assert sum(s) == 0 and sum(t) == pytest.approx(0)
    assert t[-1] == pytest.approx(0.8)
    assert t[0] == pytest.approx(-0.8 / 3)
    with pytest.raises(ValueError):
        advantages(rows[:1])


def test_no_prefix_credit(monkeypatch):
    import joyrm.frontier126 as scorer

    monkeypatch.setattr(scorer, "credit", lambda b, limit: (b["axes"],))
    monkeypatch.setattr(scorer, "scalar", lambda x: x)
    x = {"0": None, "1": {"events": [], "axes": 0.25, "cleared": True}}
    assert evaluate(x, 1, True)["T"] == 0.25
    with pytest.raises(ValueError):
        evaluate(x, -1, True)
    for v in ([(True, float("nan"))], [], [(False, 1.01)], [(False, 0.0)]):
        with pytest.raises(ValueError):
            settle(v, True)


def test_no_replay_of_consumed_or_censored_branch():
    assert future({}, {"won": True}) is None
    assert future({}, {"won": False, "cap": ["turns"]}) is None
    assert (
        future({"first": 0}, {"won": False, "bosses": {"0": {"cleared": False}}})
        is None
    )
    group = [
        {"future": x}
        for x in (None, {"first": 6}, {"first": 8, "a": 1}, {"first": 8, "a": 2})
    ]
    assert advance(group) == group[2]["future"]


def test_held_two_streams_by_entry():
    from g126_transfer import ARMS, STREAMS, summarize

    def row(a, b):
        return {
            (u, k): {"first": float(k == "joint") * z}
            for k in ARMS
            for u, z in zip(STREAMS, (a, b), strict=True)
        }

    cut = row(1, 1)
    cut[STREAMS[0], "parent"] = None
    x = summarize([cut, row(1, 0), row(0, 0)])
    assert x["matched"] == 2 and x["starts"] == 3
    assert x["paired"]["joint-parent"]["first"][0] == 0.25


def test_fork_selection_and_independent_repeat():
    import numpy as np

    from g126_reliability import gains

    assert tuple(gains(np.zeros((3, 4)))) == (0, 0)
    assert tuple(gains(np.array([[1.0, 0.0]] * 3))) == (0.5, 0.5)
    a, b = gains(np.eye(3))
    assert a > 0 and b < 0
    with pytest.raises(ValueError):
        gains(np.ones((2, 4)))
