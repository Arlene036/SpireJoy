"""Scratch 70 coverage, reward masking and out-of-stream rank checks."""

from statistics import fmean

import numpy as np
import pytest

from g55_bank import FIELDS
from g69_play import TEST as PRIOR
from g70_collect import combine
from g70_panel import COUNT, START
from g70_pilot import DEV
from g70_play import ARMS, KEYS, PRE, STEPS, TEST, folder, settings
from g70_repeats import study, summarize, transfer
from g70_schedule import HEROES, assemble
from g70_signal import compare
from joyrm.scratch27 import reward


def test_restarts():
    prefix = [[10, i % 3, 4] for i in range(7)]
    old = [[] for _ in range(PRE)] + [
        [
            (h, i, k, p, "1,2")
            for h in HEROES
            for k, p in (("entry", prefix), ("fight", prefix[:1]))
        ]
        for i in [1] * (STEPS - PRE)
    ]
    plan = assemble(old)
    assert plan[:PRE] == old[:PRE]
    assert len(plan) == STEPS
    for i, batch in enumerate(plan[PRE:]):
        for h in HEROES:
            rows = [t for t in batch if t[0] == h]
            assert [t[2] for t in rows] == ["entry", "last", "earlier", "fight"] + [
                "new"
            ] * 4
            assert [len(t[3]) for t in rows[:4]] == [7, 6, 5 - i % 3, 1]
            assert all(t[-1] == "10" for t in rows[1:3])
    roots = {s for batch in plan for h, s, k, p, f in batch if k == "new"}
    assert len(roots) == 4 * (STEPS - PRE)
    assert set(TEST).isdisjoint(
        set(DEV) | set(PRIOR) | roots | set(range(START, START + COUNT))
    )
    assert len(set(TEST)) == 1000


def test_average_options_before_advantage():
    raw = [
        {"won": int(i == 5), "joy": 0.05 * i, "cleared": 3, "acts": 0}
        for i in range(10)
    ]
    avg = combine(raw, 2, True)
    assert combine(raw, 2, False) == raw[:2]
    assert avg[0]["won"] == 0 and avg[1]["won"] == 0.2
    for phase in ("win", "joint"):
        for i in (0, 1):
            assert reward(avg[i], phase) == pytest.approx(
                fmean(reward(r, phase) for r in raw[i::2])
            )
    with pytest.raises(ValueError, match="incomplete"):
        combine(raw[:-1], 2, True)


def test_reproducibility_counts():
    z = [[0, 0]] * 5
    r = {"prefix": "a", "n": 2, "chosen": 1, "joy": z, "won": [[1, 0], [0, 1]] + z[:3]}
    s = study(r)
    assert s["first"] == s["lost"] == s["reversed"] == 1
    a = summarize([r, dict(r, won=z[:4] + [[0, 1]])])
    assert a["new"] == 1 and a["prefixes"] == 1 and a["wins"] == 3
    assert transfer([1, 1], [1, 0]) == 0
    assert transfer([1, 0], [0, 1]) < 0
    with pytest.raises(ValueError):
        study(dict(r, won=z[:2]))


def test_transferred_rank():
    scores = np.zeros((2, 2, len(FIELDS)))
    scores[0, 0, FIELDS.index("joy")] = 1
    scores[1, 1, FIELDS.index("joy")] = 1
    a = compare(scores)
    assert a["joy"]["fit"] == 0.5
    assert a["joy"]["joy"] == -0.5
    assert a["boss"]["joy"] == 0
    assert compare(scores[::-1]) == a
    assert compare(scores[:, ::-1]) == a
    with pytest.raises(ValueError):
        compare(scores[:1])


def test_deployment_controls():
    c, e = settings("full", "Silent", 0)
    alt, a = settings("block", "Silent", 0)
    assert c == alt and a == {**e, "SPIRE_BLIND51": a["SPIRE_BLIND51"]}
    assert a["SPIRE_BLIND51"] != e["SPIRE_BLIND51"]
    assert folder(ARMS["full"]) == folder(ARMS["off"])
    assert not ARMS["off"].graph
    pytest.importorskip("torch")
    from g70_train import parent

    assert {k: parent(k) for k in KEYS} == {
        "win": "win",
        "full": "full",
        "bare": "bare",
        "single": "full",
    }
    with pytest.raises(ValueError):
        parent("prior")
