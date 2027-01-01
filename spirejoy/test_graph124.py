"""Act boundaries, held-out panels, policy lineage and preservation of menus."""

import numpy as np
import pytest

from g124_bank import decision
from g124_play import ARMS, TEST, folder, prior
from joyrm.tail124 import score


def test_model_lineage():
    assert len(TEST) == len(set(TEST)) == 1000 and set(TEST).isdisjoint(prior.TEST)
    assert folder(ARMS["parent"]) == prior.folder(prior.ARMS["joint"])
    assert len({folder(a) for a in ARMS.values()}) == 7
    for k in ("practice", "binary"):
        assert folder(ARMS[k]) == prior.folder(prior.ARMS[k])
    for k in ("off", "boost"):
        assert ARMS[k]._replace(graph=1) == ARMS["joint"]


def test_score_handles_order_padding_and_win():
    rows = [(1, True, float(i == 0)) for i in range(5)]
    a, b = score(rows, False), score(rows[::-1], False)
    assert a["L"] == 0 and b["L"] == pytest.approx(1 / 12)
    assert a["standard"] == b["standard"] and a["late"] < b["late"]
    assert score(rows[:4] + [(2, True, 0)], False) == b
    assert score([(1, False, 1)], False)["late"] == 0
    assert score([(1, True, 1)], True)["late"] == pytest.approx(0.5 + 1 / 24)
    assert score([(i, True, 1) for i in (1, 2, 3) for _ in range(6)], True)["late"] == 1
    with pytest.raises(ValueError):
        score([(2, True, float("nan"))], False)


def test_draft_precedes_combat():
    g = {
        "picks": [(2, 18, [1, 2], 0, 9), (2, 19, [2, 3], 0, 15)],
        "gates54": [
            (1, 1, 2, 0, "monster"),
            (8, 2, 18, None, None),
            (10, 2, 20, 1, "monster"),
            (11, 2, 20, None, None),
        ],
        "bosses": {"1": {"act": 2}},
    }
    assert decision(g, {"first": 1, "cut": range(10)}) == (9, 1)
    assert decision(g, {"first": 0, "cut": range(10)}) is None
    assert decision(g, {"first": 1, "cut": range(9)}) is None


def test_same_streams_and_unaltered_reference():
    pytest.importorskip("torch")
    from g124_train import FIELDS, late_adv, rewards, with_return

    raw = np.zeros((3, 4, len(FIELDS)))
    raw[:, :, FIELDS.index("late")] = 1
    a = with_return({"results": raw}, "late")["results"]
    assert np.all(a[:, :, FIELDS.index("return")] == 1)
    assert np.all(raw[:, :, FIELDS.index("return")] == 0)
    samples = [
        {
            "terminal": 0.2,
            "standard": 0.2,
            "cap": 0,
            "late": 0.2,
            "clear": 1,
            "joy": i / 10,
        }
        for i in range(8)
    ]
    assert np.allclose(late_adv(samples), rewards(samples))
    samples[0]["late"] = 0.4
    assert late_adv(samples)[0] > rewards(samples)[0]
    assert late_adv(samples).sum() == pytest.approx(0)
    samples[0]["standard"] = 0.3
    with pytest.raises(ValueError):
        late_adv(samples)


def test_best_window_no_clawback_and_no_cross_act_leak():
    from joyrm.streak124 import paths

    values = [(1, True, 1)] * 4 + [(1, True, 0.1), (2, True, 0.5)]
    assert list(paths(values)) == pytest.approx([k / 12 for k in (1, 2, 3, 4, 4, 4.5)])
    gap = [(1, True, 1)] * 2 + [(1, False, 1)] * 3 + [(1, True, 1)] * 2
    assert list(paths(gap))[-1] == pytest.approx(2 / 12)
    with pytest.raises(ValueError):
        list(paths(values[::-1]))
