"""Scratch 56. Fixed effects, zero-win phases, pairing and score separation."""

from types import SimpleNamespace

import numpy as np
import pytest

from g55_bank import TEST as PAST
from g56_credit import SEEDS as CREDIT
from g56_credit import prefix
from g56_cross import initial
from g56_panel import SEEDS
from g56_pilot import CONFIGS, PILOT, TEST
from g56_play import ARMS
from g56_policy import MID, START, STEPS, offset
from joyrm.scratch27 import reward


def test_pairs():
    all_ids = [
        *PILOT,
        *range(START, START + 8 * STEPS),
        *TEST,
        *PAST,
        *CREDIT,
        *SEEDS,
        *range(152700000, 152700006),
    ]
    assert len(all_ids) == len(set(all_ids))
    assert len(TEST) == 1000 and 2 * MID == STEPS
    assert ARMS["full"]._replace(graph=False) == ARMS["off"]
    assert ARMS["full"]._replace(step=MID) == ARMS["pre"]
    assert ARMS["win"]._replace(arm="deep") == ARMS["full"]
    assert ARMS["wide"]._replace(plan="both") == ARMS["toDeep"]
    for k in ("base", "guard", "dual", "both"):
        _, d, reps, *_ = CONFIGS[k]
        assert reps * (1 + bool(d)) == 4


def test_offset():
    scores = np.array([[5, 17, -999], [17, 17, 0], [17, 41, 0]])
    assert np.array_equal(offset(scores), [-1, 0, -9])
    assert np.array_equal(offset(scores + 71), offset(scores[::-1]))
    with pytest.raises(ValueError):
        offset(scores[:, :1])
    with pytest.raises(ValueError):
        offset(scores[:2])


def test_observed_prefix():
    def branch(gain):
        i = int(gain > 1)
        return ([[1, i, 2], [8, i, 1]], {0: [0, 0, 1, 1, 1, [[1, gain]] * 3, None, i]})

    assert prefix(branch(0), branch(2))["changed"] == 1
    with pytest.raises(ValueError):
        prefix(branch(2), branch(0))
    with pytest.raises(ValueError):
        prefix(branch(0), ([[2, 1, 2]], {}))


def test_weights():
    def meta(e):
        return {"weights": {"0": {"build": "b", "combat": "c", "edges": e}}}

    m = {"blind": meta("0"), "deep": meta("x"), "victory": meta("x")}
    initial(m)
    m["blind"]["weights"]["0"]["combat"] = "x"
    with pytest.raises(ValueError):
        initial(m)


def test_separate_offsets(monkeypatch):
    t = pytest.importorskip("torch")
    from g56_train import Fresh, Scratch

    edge = t.ones((1, 2, 10))
    edge[0, 1, 0] = 2
    monkeypatch.setattr(Scratch, "forward", lambda self, b, x: x.sum(-1))
    for combat, want in ((True, [[1, 2]]), (False, [[10, 11]])):
        b = SimpleNamespace(is_combat=t.tensor([combat]))
        assert Fresh.forward(Fresh.__new__(Fresh), b, edge).tolist() == want


def test_pretrain_does_not_see_win():
    pytest.importorskip("torch")
    from g31_fresh import suppress_victory

    g = {"won": 1, "joy": 0.6, "acts": 2, "cleared": 10}
    data = [(g, [{"branches": [g, dict(g, won=0)]}])]
    r, rows = suppress_victory(data)[0]
    assert reward(r, "joint") == 0.3
    assert [reward(v, "joint") for v in rows[0]["branches"]] == [0.3, 0.3]
    assert reward(g, "joint") == 0.8
    assert reward(g, "win") == 1


def test_alignment():
    pytest.importorskip("torch")
    from g56_audit import direction

    a = np.array([1.0, 2.0, 5.0])
    assert direction(a, a + 9) == pytest.approx(1)
    assert direction(a, 9 - a) == pytest.approx(-1)
    assert direction(a, a * 0) == 0
    assert direction(a * 0, a) is None


def test_transfer_evaluates_other_stream():
    pytest.importorskip("torch")
    from g56_audit import FIELDS, transfer

    table = np.zeros((2, 2, len(FIELDS)))
    table[0, 0, 1] = table[1, 1, 1] = 1
    x = transfer([{"n_classes": 2, "returns": table}])
    assert x["joy"]["out"]["joy"][0] == -0.5
    assert x["joy"]["fit"][0] == 0.5
    assert x["win"]["distinct"] == 0
    assert x["win"]["out"]["joy"][0] == 0


def test_abstention_conditions_on_legal_skip():
    pytest.importorskip("torch")
    from g56_audit import FIELDS, abstention

    v = np.zeros((2, 3, len(FIELDS)))
    v[:, :, 1] = [0, 0.4, 1]
    data = [
        {"returns": v, "cls_kind": np.asarray(k)} for k in ((17, 17, 18), (17, 17, 17))
    ]
    scores = {
        k: [np.zeros(3)] * 2 for k in ("start", "pre", "deep", "off", "blind_off")
    }
    stats = abstention(data, scores)
    assert stats["n"] == stats["better_joy"] == 1
    assert stats["skip_probability"]["deep"][0] == pytest.approx(1 / 3)
    assert stats["skip_minus_card"]["joy"][0] == pytest.approx(0.8)
