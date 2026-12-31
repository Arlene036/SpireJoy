"""Regression checks for matched counterfactuals and out-of-sample estimates."""

import numpy as np
import pytest

from g117_compare import aggregate, group
from g117_forks import REPS, SIZE, START, estimate
from g117_play import ARMS, TEST
from g117_receipts import reuse_after_burn
from g117_replay import N, measure


def test_splits_and_ablation():
    assert len(set(TEST)) == 1000
    assert not set(TEST).intersection(range(START, START + SIZE))
    assert (
        ARMS["off"]._replace(graph=1)
        == ARMS["boost"]._replace(graph=1)
        == ARMS["rescue"]
    )
    assert ARMS["off"].graph == 0 and ARMS["boost"].graph == 4
    assert ARMS["rescue_net"]._replace(horizon="long") == ARMS["rescue"]


def test_held_streams_are_not_best_of_n():
    t = {
        "clear": 0,
        "joy": 0.5,
        "axes": {"reuse": 0.3},
        "three": 0,
        "act2": 0,
        "won": 0,
        "cap": 0,
    }
    trials = [t] * (N - 1) + [dict(t, clear=1)]
    result = aggregate(trials)
    assert result["clear"] == pytest.approx(1 / N)
    assert result["varied"] == result["any"] == 1
    with pytest.raises(ValueError):
        aggregate(trials[:-1])
    with pytest.raises(ValueError):
        aggregate([dict(t, cap=1)] * N)
    case = ({"opening": 123}, {"model": trials})
    with pytest.raises(ValueError):
        group([case, case], ())


def test_cap_is_not_success(monkeypatch):
    monkeypatch.setattr(
        "g117_replay.credit",
        lambda b, limit: ({"chain": 0, "burst": 0, "flow": 0, "reuse": 0},),
    )
    b = {"act": 2, "room": "boss", "cleared": False, "events": []}
    data = measure({"first": 0}, {"bosses": {"0": b}, "cap": ["turns"], "won": False})
    assert data["cap"] and not any(data[k] for k in ("clear", "three", "act2", "won"))


def test_held_choices_can_reverse():
    x = np.zeros((REPS, 3, 5))
    x[:4, 0, 3] = 1
    x[4:, 2, 3] = 1
    r = {"p": [[0.4, 0.4, 0.2]] * 3, "stop": 2, "outcomes": x}
    d = estimate(r, 4)
    assert d["fit"] > 0 > d["test"] and d["reversed"] == 1
    assert d["agreement"] == 0
    x[:] = 0
    assert estimate(r, 1)["agreement"] == pytest.approx(1 / 3)
    assert estimate(r, 1)["skip_gain"] == 0
    r["outcomes"] = x[:-1]
    with pytest.raises(ValueError):
        estimate(r, 3)


def test_repeat_requires_correct_instance_and_order():
    events = [
        [i, [1, 0, 0, e]]
        for i, e in enumerate(
            [["play", 1, 9], ["burn", 5], ["draw", 2], ["play", 2, 9], ["hit"]]
        )
    ]
    g = {"ledger": [(4, 3, 2)]}
    assert reuse_after_burn(events, g)["after_burn_name"] == 1
    assert not reuse_after_burn(events, g)["after_burn_instance"]
    events[3][1][3][1] = 1
    assert reuse_after_burn(events, g)["after_burn_instance"] == 1
    assert not reuse_after_burn(events, g)["after_burn_redraw"]
    events[2][1][3][1] = 1
    assert reuse_after_burn(events, g)["after_burn_redraw"] == 1
    assert not reuse_after_burn(events, {"ledger": [(4, 3, 0)]})["after_burn_redraw"]


def test_sibling_advantage_and_clipping():
    torch = pytest.importorskip("torch")
    from g117_objective import clipped, relative

    a = relative([1, 0, 0, 0, 0, 0])
    np.testing.assert_allclose(a, [1] + [-0.2] * 5)
    assert relative([0.4] * 6).sum() == pytest.approx(0)
    with pytest.raises(ValueError):
        relative([np.nan] * 6)
    z = torch.tensor([[2.0, 0.0, 20.0], [0.0, 2.0, 20.0]])
    mask = torch.tensor([[True, True, False]] * 2)
    loss, rate = clipped(
        z, torch.zeros_like(z), mask, torch.tensor([0, 0]), torch.tensor([1.0, -1.0])
    )
    assert loss.item() == pytest.approx(-0.2)
    assert rate.item() == 1


def test_equal_offsets_and_no_contrast():
    pytest.importorskip("torch")
    from g117_signal import gaps

    scores = np.zeros((N, 3))
    scores[:, 1] = -0.4
    scores[0, 2] = 0.25
    assert gaps([1] * N, scores) is None
    d = gaps([1] + [0] * (N - 1), scores)
    assert d["rescue_minus_imitate"] == pytest.approx(0.25)
    assert d["imitate_minus_parent"] == pytest.approx(0)


def test_upstream_sampling_keeps_failures_and_preserves_denominator():
    from g117_rewind import DEPTHS, REPS, summary

    attempts = [
        {
            "hero": "Silent",
            "opening": 5,
            "depth": d,
            "trial": i,
            "new_pick": int(d > 0),
            "changed_win": 0,
            "reached": int(d == 0 or i < 5),
            "clear": int(d == 3 and i < 2),
        }
        for d in DEPTHS
        for i in range(REPS)
    ]
    r = summary(attempts)["Silent"]["3"]
    assert r["clear"] == 2 and r["reached"] == 5 and r["trials"] == REPS
    assert r["new"] == 1 and r["mixed"] == 1
    with pytest.raises(ValueError):
        summary(attempts[:-1])
    with pytest.raises(ValueError):
        summary(attempts + attempts[:1])


def test_uniform_wins_have_only_joy_contrast():
    from g117_bankstats import profile

    trials = [{"offsets": [1, 4], "clear": 1, "joy": i / N} for i in range(N)]
    r = profile([({"room": "boss"}, {"standard": trials})])
    assert r["joy_only_fraction"] == pytest.approx(1.0)
    assert r["totals"]["mixed"] == r["totals"]["mixed_boss"] == 0


def test_swap_contrasts_partition_total_change():
    from g117_cross import effects

    a = effects(1, 4, 5, 10)
    assert a["interaction"] == 2
    assert a["build"] + a["combat"] == a["both"] == 9
    assert a["build_old_combat"] == 3 and a["build_new_combat"] == 5


def test_do_not_count_the_boss_reward_as_preparation():
    from g117_rewind import selections

    g = {
        "gates54": [[8, 2, 31, 6, "boss"]],
        "picks": [[2, j, [[17, j]], 0, j] for j in (3, 7, 12)],
        "end": 14,
    }
    assert selections(g, 6) == [[17, 7]]
    assert selections(g, 8) == []
