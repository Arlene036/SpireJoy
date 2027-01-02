"""Explicit prompt coverage, credit horizon, search transfer and audit boundaries."""

from collections import Counter

import numpy as np
import pytest

import g140_play as play
from g140_report import contrasts
from joyrm.reuse140 import classify


def test_schedule_and_menu_sampling():
    full = [*play.bank.PARTS["train"], *play.bank.PARTS["hold"], *play.TEST]
    assert len(set(full)) == len(full) and min(full) > max(play.prev.TEST)
    assert len(play.TEST) == 1000
    sample = {
        "probes51": [(12, 0, 0, 1, 2), (16, 0, 1, 2, 2), (17, 0, 2, 2, 3)],
        "picks": [(2, None, [0, 1], 1, 4), (2, None, [0], 0, 10)],
    }
    assert list(play.bank.select(sample, 60, 2)) == [16, 12, 4]
    assert list(play.bank.select(sample, 60, 3)) == [17]
    for a, b in (("local", "bridge"), ("context", "joint")):
        assert play.folder(play.ARMS[a]) == play.folder(play.ARMS[b])
    assert play.folder(play.ARMS["context"]) != play.folder(play.ARMS["bridge"])
    assert contrasts(1, 2, 4, 8) == (2.5, 4.5, 3)


def test_reuse_needs_same_instance_and_draw_after_resolution():
    hits = [(3, 5, 1, 7, 10), (8, 10, 1, 8, 10), (14, 18, 1, 7, 8), (20, 22, 2, 7, 4)]
    assert not classify(hits, {7: [4, 5, 14, 23]}, [6])["redraw"]
    r = classify(hits, {7: [7, 19]}, [6])
    assert r["paid_plays"] == 4 and r["redraw"] == 2 and r["same_turn"] == 1
    assert r["between"] == r["fast_between"] == 1
    assert not classify(hits, {7: [7]}, [3, 8])["between"]
    assert not classify([(1, -1, 1, 7, 5), *hits], {7: [2]}, [1])["redraw"]
    with pytest.raises(ValueError):
        classify([(1, 2, 1, 7, 0)], {}, [])


def test_two_horizons_and_stratum_balance():
    pytest.importorskip("torch")
    from g140_train import outcomes, plan

    x = np.zeros((4, 2, 9))
    x[:, :, 0] = 1
    x[:, :, 3] = 0.75
    x[:, :, 8] = 0.5
    x[:, 1, 1] = x[:, 1, 4] = x[:, 1, 7] = 1
    r = outcomes(x)
    assert np.allclose(r["single"], 0.85 * 0.85)
    assert np.allclose(r["full"], [0.17, 0.82])
    x[:, 0, 6] = 1
    with pytest.raises(ValueError):
        outcomes(x)
    data = [
        {"family": role, "hero": h, "tag": act}
        for role in ("play", "prompt", "draft")
        for h in play.bank.HEROES
        for act in (1, 2, 3)
    ]
    jobs = plan(data)
    assert len(jobs) == 256
    for j in jobs:
        c = Counter(
            (data[i]["family"], data[i]["hero"]) for i in j["combat"] + j["draft"]
        )
        for h in play.bank.HEROES:
            assert (c["play", h], c["prompt", h], c["draft", h]) == (4, 4, 8)
        assert len({data[i]["tag"] for i in j["combat"] + j["draft"]}) == 1


def test_split_selection_not_in_sample():
    pytest.importorskip("torch")
    from g140_diagnostics import independent

    x = np.array([[1.0, 0]] * 2 + [[0, 1.0]] * 2)
    t = {k: x for k in ("quality", "clear", "three", "passed", "full")}
    assert independent({**t, "p": np.array([0.5, 0.5])}, "quality")[
        "clear"
    ] == pytest.approx(-0.5)


def test_pressure_requires_an_agreed_alternative():
    torch = pytest.importorskip("torch")
    from g140_diagnostics import pressure

    p = np.asarray([0.999, 0.001])
    flip = p[::-1]
    f = np.array([[0.0, 1.0]] * 4)
    split = np.array([[0.0, 1.0]] * 2 + [[1.0, 0.0]] * 2)
    assert not pressure([{"p": p, "full": split}])["rivals"]
    c = pressure(
        [
            {
                "p": p,
                "full": f,
                "targets": {"full": torch.tensor(p)},
                "dist": {"context": p, "joint": flip},
            }
        ]
    )
    assert c["rivals"] == c["extreme_rivals"] == c["joint_flip"] == 1
    assert c["context_flip"] == c["target_flip"] == 0


def test_sustain_resets_at_room_and_act_boundaries():
    from g140_natural import runs

    a = (1, "elite", True, False, True)
    b = (2, "monster", True, False, True)
    c = (2, "boss", False, False, True)
    assert runs([a, b]) == (1, 0, 0, 0)
    assert runs([a, b, c, b]) == (1, 0, 0, 0)
    assert runs([a, b, b, b]) == (1, 1, 1, 0)
    assert runs([a, a]) == (1, 1, 0, 1)


def test_perfect_suffix_minimum_does_not_assume_route_length():
    from g140_report import needed

    assert needed([0.7, 0.7]) == 0
    assert needed([0.1]) == 2
    assert needed([0.09]) == 3
    assert needed([0, 0, 0]) == 7
    with pytest.raises(ValueError):
        needed([])
