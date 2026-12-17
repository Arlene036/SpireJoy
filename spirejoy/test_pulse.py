from copy import deepcopy

import numpy as np
import pytest

from pulse_fit import EVAL, STARTS, credits
from pulse_reward import Pulse, combine, conversion, measure, norm_styles
from test_experience_vector import chain
from test_video_rules import event, fight, game, strike
from v9_collect import CAL, PANEL, TEST, train_starts
from v9_data import validate


def test_no_double_window_or_unspent_block():
    one = fight(*chain(2, 4, 50), *strike(7, 10, 50))
    p, r = conversion(one, 100)
    assert p > 0 and r == 0
    two = fight(*chain(2, 4, 50), *chain(5, 7, 50))
    assert conversion(two, 100) == pytest.approx((p, p))
    loose = [
        event(2, "play", 9, "z", False, 1),
        event(2, "draw", 10, "x", False),
        event(2, "finish", 9, "z"),
        event(2, "play", 10, "x", False, 1),
        [2, 0, 40, ["block", 40]],
        event(2, "finish", 10, "x"),
    ]
    idle = fight(*chain(2, 4, 50), *loose, *strike(7, 11, 50))
    paid = fight(*chain(2, 4, 50), *loose, event(2, "incoming", 40), *strike(7, 11, 50))
    assert conversion(idle, 100) == (p, 0)
    assert conversion(paid, 100)[0] > p


def test_zero_dead_end_and_name_independence():
    dead = [
        event(1, "play", 7, "test", False, 0),
        event(1, "burn", 5, "test"),
        event(1, "draw", 6, "X", False),
        event(1, "finish", 7, "test"),
    ]
    assert conversion(fight(*dead, *strike(2, 4, 50)), 50) == (0.0, 0.0)
    plain = strike(2, 4, 50)
    assert conversion(
        fight(*plain[:2], event(2, "burn", 4, "test"), *plain[2:]), 50
    ) == (0.0, 0.0)
    assert (
        conversion(fight(*plain[:2], event(2, "burn", 99, "test"), *plain[2:]), 50)[0]
        > 0
    )
    g = game(fight(*chain(2, 4, 50), *chain(5, 7, 50)))
    copy = deepcopy(g)
    copy.update(hp=99, removals=5, picks=[], ratings=[5], deck=[1] * 70)
    for b in copy["bosses"].values():
        for _, (_, _, _, e) in b["events"]:
            if e[0] in ("draw", "play", "finish"):
                e[1] += 50
                e[2] = "renamed"
    assert measure(g) == measure(copy)
    for role in ("Silent", "Ironclad"):
        f = Pulse(role)
        assert 0 < f.target(g) == f.target(copy) <= 1
        assert f.target({"won": False}) == 0
        with pytest.raises(ValueError):
            f.target({"won": True, "bosses": {}})


def test_monotone_calibration():
    knots = [[0.2, 0.3, 0.7]] * 3
    assert norm_styles([0.2, 0.3, 0.7], knots) == pytest.approx([0.15, 0.5, 0.85])
    assert combine([1, 1, 1]) == pytest.approx(1)
    assert combine([0, 0, 0]) == 0
    with pytest.raises(ValueError):
        norm_styles([0.0, 0.0, 0.0], [[0.2, 0.2, 0.7]] * 3)
    for k in range(3):
        series = []
        for v in np.linspace(0.0, 1.0, 19):
            x = [0.35] * 3
            x[k] = v
            series.append(combine(norm_styles(x, knots)))
        assert min(np.diff(series)) > 0


def test_credit_no_hard_gap_and_reliability():
    tiny = np.array([[[1, 0.5], [1, 0.502], [1, 0.501]]])
    assert np.allclose(credits(tiny, 0), 0.0)
    out = credits(tiny, 0.8)
    assert abs(out.sum()) < 1e-12 and out[0] < 0 < out[1]
    assert np.allclose(out[[1, 0, 2]], credits(tiny[:, [1, 0, 2]], 0.8))
    assert np.allclose(credits(np.repeat(tiny, 4, 0), 0.8), 2 * out)
    with pytest.raises(ValueError):
        credits(tiny * np.nan, 1)


def test_complete_sweep_single_root_and_repeats():
    g = game(fight(*chain(1, 1, 25)))
    root = dict(
        g,
        start=0,
        end=2,
        counts=[2, 0],
        picks=[[i + 1, 2, [[17, 1], [18, 0]], 0, i] for i in range(2)],
    )
    rows = {
        1: {
            "n_classes": 2,
            "dtype": 10,
            "a": 0,
            "is_combat": False,
            "cls_kind": [17, 18],
        }
    }
    branches = [
        dict(g, start=2, end=2, counts=[0, 0], fork=[1, 2, 0, i, 2]) for i in range(2)
    ]

    def decode(gs, sweep):
        return validate(
            gs, rows, [0, 0], "Silent", None, taste=Pulse("Silent"), sweep=sweep
        )

    assert decode([root, *branches], True)[1][1].shape == (1, 2, 2)
    for gs, mode in [
        ([root, *branches], False),
        ([root], True),
        ([root, branches[0]], True),
        ([root, *branches, branches[0]], True),
    ]:
        with pytest.raises(ValueError):
            decode(gs, mode)


def test_terminal_mc_reaches_first_action_and_resets():
    torch = pytest.importorskip("torch")
    import v9_train

    model = torch.nn.Module()
    model.values = torch.nn.ModuleList([torch.nn.Linear(256, 1) for _ in range(2)])
    for head in model.values:
        torch.nn.init.zeros_(head.bias)
    model.joy = model.values
    states = np.zeros(8, dtype=[("tower", "<u4"), ("h", "<f4", 256)])
    states["tower"][::2] = 1
    y, adv = v9_train.targets(
        model, states, [(0, 5, 1, 0.9, None), (5, 8, 0, 0, 0)], complete_return=True
    )
    assert np.allclose(y[:5], [1, 0.9]) and not y[5:].any()
    assert np.allclose(adv, y)


def test_evaluation_does_not_overlap_old_or_new_training():
    assert not set(EVAL).intersection(STARTS)
    for starts in (CAL, PANEL, TEST, train_starts(0, 0)):
        assert not set(EVAL).intersection(starts)
        assert not set(STARTS).intersection(starts)


def test_used_extra_draw_and_conditional_rate():
    from pulse_report import conditional, draw_usage

    g = fight(
        event(1, "draw", 3, "X", False),
        event(2, "play", 3, "X", False, 0),
        event(2, "finish", 3, "X"),
        *strike(2, 1, 70),
    )
    assert draw_usage(g) == (1, 2)
    win = {"win": 1, "high": 0}
    big = {"win": 1, "high": 1}
    loss = {"win": 0, "high": 0}
    assert conditional([win, big], [loss, big])["delta"] == pytest.approx(0.5)
    assert conditional([loss], [win]) is None


def test_menu_coverage_uses_only_equality():
    from pulse_schedule import schedule

    cards = [[{1, 2}, {3, 4}], [{1, 2}, {1, 4}], [{3, 4}, {5, 6}]]
    choice = schedule(cards)
    renamed = [[{100 - t for t in x} for x in row] for row in cards]
    assert schedule(renamed) == choice
    assert (
        len(set().union(*(row[i] for i, row in zip(choice, cards, strict=True)))) == 6
    )
    with pytest.raises(ValueError):
        schedule([[]])


def test_discard_and_replay_checks():
    from pulse_report import play_checks

    events = []
    for i in range(1, 3):
        events.extend(
            [
                event(i, "draw", 4, "X", False),
                event(i, "draw", 5, "Y", False),
                event(i, "discard", 4, "X"),
                event(i, "play", 4, "X", True, 0),
                event(i, "finish", 4, "X"),
                event(i, "spend", 1),
                *strike(i, 9, 20),
            ]
        )
    log = game(fight(*events))
    log["deck"] = []
    out = play_checks(log, "Silent")
    assert (
        out["repeat_draw_pay"] and out["repeat_discard_auto"] and not out["reused_uid"]
    )
