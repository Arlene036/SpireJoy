from copy import deepcopy

import numpy as np
import pytest

from stride_collect import DEV
from stride_data import FIT, HOLD, short_menus
from stride_events import evidence, reliability, windows
from stride_forecast import cross_loss, design, metrics, transfer
from test_video_rules import event, fight, strike
from v9_collect import TEST


def productive():
    return fight(
        event(1, "play", 1, "anon", False, 0),
        event(1, "draw", 2, "anon", False),
        [1, 1, 0, ["gain", 1]],
        event(1, "finish", 1, "anon"),
        event(1, "spend", 1),
        event(1, "play", 2, "anon", False, 1),
        event(1, "hit", 99, 20, 10, True),
        event(1, "hit", 99, 10, 0, True),
        event(1, "finish", 2, "anon"),
    )


def test_link_credit():
    b = productive()
    assert list(evidence(b)[0]) == [1, 1, 0, 0, 1, 0]
    c = deepcopy(b)
    for _, (*_, e) in c["events"]:
        if e[0] in {"draw", "play", "finish"}:
            e[2] = "arbitrary"
    assert list(evidence(c)[0]) == [1, 1, 0, 0, 1, 0]
    for _, (*_, e) in c["events"]:
        if e[0] == "hit":
            e[3] = e[2]
    assert not evidence(c)[0].any()


def test_spent_block_and_discard():
    prefix = [
        event(1, "play", 1, "anon", False, 0),
        event(1, "discard", 2, "x"),
        event(1, "finish", 1, "anon"),
        event(1, "play", 2, "x", True, 0),
        [1, 0, 8, ["block", 8]],
        event(1, "finish", 2, "x"),
        event(1, "enemy"),
    ]
    assert not evidence(fight(*prefix))[0].any()
    assert evidence(fight(*prefix, event(1, "incoming", 8)))[0][0] == 1


def test_generated_and_deferred():
    lead = [
        event(1, "play", 1, "a", False, 0),
        event(1, "gen", 2, "x", "hand", True),
        event(1, "finish", 1, "a"),
    ]
    assert evidence(fight(*lead, *strike(1, 2, 2)[1:]))[0][2] == 1
    assert not evidence(fight(*lead, *strike(2, 2, 2)[1:]))[0].any()
    retained = [event(1, "draw", 2, "x", True)]
    assert evidence(fight(*retained, *strike(2, 2, 2)[1:]))[0][5] == 1
    assert not evidence(fight(*retained, *strike(2, 2, 2)))[0].any()


def test_exhaust_uses_chronology():
    before, play, hit, end = strike(1, 1, 4)
    burn = event(1, "burn", 2, "b")
    assert evidence(fight(before, play, burn, hit, end))[0][3] == 1
    assert not evidence(fight(before, play, hit, burn, end))[0].any()
    assert not evidence(fight(before, play, event(1, "burn", 1, "b"), hit, end))[
        0
    ].any()


def test_window_schedule_and_split():
    assert set(FIT).isdisjoint(HOLD)
    assert set(DEV).isdisjoint(set(TEST) | set(FIT) | set(HOLD))
    ch = [
        {"fork": [1, 1, r, a, 2], "suffix": [productive()] * (a + 1), "end": 5}
        for r in range(2)
        for a in range(2)
    ]
    rows = {1: {"n_classes": 2}}
    ((idx, x),) = short_menus({1: 1}, rows, ch)
    assert idx == 1 and x.shape == (2, 2, 1, 6)
    with pytest.raises(ValueError):
        list(short_menus({1: 1}, rows, ch[:-1]))
    with pytest.raises(ValueError):
        list(short_menus({1: 1}, rows, ch + [ch[0]]))
    ch[0]["suffix"] = []
    assert list(windows(ch, 2)) == [(1, None)]
    ch[0]["won"] = True
    with pytest.raises(ValueError):
        list(short_menus({1: 1}, rows, ch))


def test_signal_estimation():
    x = np.array([[[1.0, 2.0], [3.0, 2.0]], [[4.0, 8.0], [6.0, 8.0]]])
    result = reliability([x, x], [1, 2])
    assert result[0]["ratio"] == 1 and result[1]["ratio"] is None
    x[1] = x[1, ::-1]
    assert reliability([x, x], [1, 2])[0]["ratio"] == -1


def test_auxiliary_is_symmetric_and_differentiable():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(676)
    y = rng.normal(size=(4, 3, 4))
    rows = [(i, "a", 1, {"n_classes": 3}, a - a.mean(0)) for i, a in enumerate(y)]
    folds, w, t = design(rows)
    x = torch.tensor(rng.normal(size=(12, 5)), requires_grad=True)
    loss = cross_loss(x, t, w, folds)
    assert loss.item() == pytest.approx(cross_loss(x, -t, w, folds).item())
    loss.backward()
    assert torch.isfinite(x.grad).all() and x.grad.norm() > 0
    assert metrics(t, t, w)["energy"]["r2"] == 1
    with pytest.raises(ValueError):
        transfer(None, rows, rows)


def test_error_resamples_openings_and_equalizes_acts():
    from stride_probe import paired_error

    def row(s, act, error):
        a = np.array([[1.0, -1.0, 1.0, -1.0], [-1.0, 1.0, -1.0, 1.0]])
        return {
            "opening": s,
            "act": act,
            "target": a,
            "pred": {"stride": a * (1 + error), "joint": a * 0},
        }

    r = [row(s, a, a - 1) for s in [1, 2] for a in [1, 1, 1, 2]]
    result = paired_error(r, "joint")
    assert result["energy"]["mse_delta"] == pytest.approx(-0.5)
    assert result["energy"]["ci"] == pytest.approx([-0.5, -0.5])
    with pytest.raises(ValueError):
        paired_error(r[:3], "joint")


def test_observed_paths_are_not_policy_disagreement():
    from stride_report import overlap

    a = {"deck": [["h", 0], ["t", 1]], "suffix": [1], "picks": [[1, 3, [0, 1], 1, 16]]}
    b = deepcopy(a)
    b["deck"].reverse()
    b["picks"][0][-1] += 2
    b["suffix"] = [2]
    c = overlap(a, b)
    assert c["same_cards"] == c["same_picks"] == 1 and not c["same_fights"]
    b["picks"][0][3] = 0
    assert overlap(a, b)["different_pick"] == 1
    b["picks"][0][1] = 4
    assert overlap(a, b)["different_offers"] == 1
    b["picks"] = []
    assert overlap(a, b)["different_length"] == 1


def test_matching_names_do_not_count_multiple_hits_or_future_fights():
    from stride_coverage import occurrences

    p = {"suffix": [productive(), fight(*strike(2, 1, 10))]}
    assert occurrences([p], 1, "anon") == {"play": 2, "draw": 1, "played": 1}
    assert occurrences([p], 0, "anon")["played"] == 0
    assert occurrences([p, p], 1, "anon")["played"] == 2
    assert occurrences([p], 1, "absent")["played"] == 0


def test_exhaustive_collection_covers_multiple_menus_per_act():
    from stride_expand import verify

    main = {"picks": [[1, 1, [0, 1], 0, 12], [1, 2, [1, 0], 0, 31]]}
    children = [
        {"fork": [i, 1, r, a, 2], "suffix": [productive()], "end": 41}
        for i in (12, 31)
        for r in range(2)
        for a in range(2)
    ]
    assert verify(main, children) == {
        "menus": 2,
        "options": 4,
        "forks": 8,
        "horizon_1": 2,
    }
    for subset in [children[:-1], children[:4], children + [children[1]]]:
        with pytest.raises(ValueError):
            verify(main, subset)
