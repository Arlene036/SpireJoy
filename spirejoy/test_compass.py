import json

import numpy as np
import pytest

from compass_play import run
from compass_probe import decompose
from compass_report import interaction, recycling
from compass_trial import ARMS, DEV, validate_split
from test_tempo import refresh
from test_video_rules import event, fight, strike
from v9_collect import ROLES


def test_no_implicit_order_change_or_double_scaling():
    validate_split()
    assert len(DEV) == len(set(DEV)) == 64
    x = np.array([4.0, 2.0, -1.0, 3.0])
    assert np.argmax(x) == np.argmax(0.125 * x)
    d = np.array([-1.0, 0.5, 0.0, 0.0])
    p, c = decompose(x + d + 7, 0.125 * x + d - 1, 0.125)
    assert np.allclose(p, x - x.mean())
    assert np.allclose(c, d - d.mean())
    assert np.argmax(p + c) == 0 and np.argmax(0.125 * p + c) == 1
    with pytest.raises(ValueError):
        decompose(x, x, 1)


def test_independent_probe_matches_instance_order_and_scope():
    early = strike(1, 1, 10)
    middle = [
        event(1, "play", 2, "card", False, 0),
        event(1, "burn", 3, "card"),
        event(1, "finish", 2, "card"),
    ]
    assert recycling(fight(*early, *middle, *refresh(1, 1)))["one_turn"] == 1
    for late in (refresh(1, 3), refresh(1, 1, 0), refresh(1, 1)[1:]):
        assert not recycling(fight(*early, *middle, *late))["redrawn_hits"]
    for miss in ([], [middle[1]], [middle[0], event(1, "burn", 2, "card"), middle[-1]]):
        c = recycling(fight(*early, *miss, *refresh(1, 1)))
        assert c["redrawn_hits"] and not c["after_burn"]
    later = refresh(2, 1)
    d = recycling(fight(*early, *middle, *later))
    assert d["extra_after_burn"] == 1 and not d["one_turn"]
    assert (
        recycling(fight(*early, refresh(1, 1)[0], *middle, *refresh(1, 1)[1:]))[
            "after_burn"
        ]
        == 0
    )
    normal = recycling(fight(*early, *middle, *strike(1, 1, 30)))
    assert normal["after_burn"] and not normal["extra_after_burn"]
    multi = recycling(fight(*early, *middle, *later[:3], later[2], later[3]))
    assert multi["redrawn_hits"] == 1


def test_paired_factorial():
    row = {"win": 1, "high": 0, "J": 0.3, "engine": 0.2}
    rows = {k: {r: [row] * 4 for r in ROLES} for k in ARMS}
    assert all(v["interval"] == [0.0, 0.0] for v in interaction(rows).values())
    rows["weak_rules"]["Silent"] = [dict(row, high=1)] * 4
    x = interaction(rows)
    assert x["conditional"]["mean"] == 0.5 and x["high"]["interval"] == [0.5, 0.5]
    assert x["win"]["mean"] == 0


def test_wrong_model_does_not_launch(tmp_path):
    f = tmp_path / "summary.json"
    f.write_text(
        json.dumps({"label": "weak_rules", "objective": "tempo", "retention": 1.0})
    )
    with pytest.raises(ValueError, match="unrecognized"):
        run(tmp_path, "Silent", 1)


def test_guard_is_offset_invariant_ignores_padding_and_weights_menus():
    torch = pytest.importorskip("torch")
    from compass_fit import penalty

    data = torch.tensor([[2.0, 4.0, -torch.inf], [1.0, 3.0, 5.0]])
    mask = torch.isfinite(data)
    assert penalty(data, mask).item() == pytest.approx((1.0 + 8.0 / 3) / 2)
    assert penalty(data + torch.tensor([[7.0], [-4.0]]), mask) == penalty(data, mask)


def test_residual_zero_start_direction_and_no_learned_bias():
    torch = pytest.importorskip("torch")
    from compass_fit import residual

    head = torch.nn.Module()
    head.out = torch.nn.Linear(2, 1)
    h = torch.tensor([[[1.0, 0.0], [0.0, 1.0]], [[1.0, 1.0], [1.0, 1.0]]])
    mask = torch.ones(2, 2, dtype=torch.bool)
    d, meta = residual(lambda: head.out(h).squeeze(-1), head, mask, 1, [(0, 1, 0, 1.0)])
    assert meta["initial"]["loss"] == pytest.approx(np.log(2))
    assert d[0, 1] > d[0, 0] and not head.out.bias.requires_grad
    assert head.out.bias.item() == 0 and meta["last"]["guard_variance"] == 0


def test_repeat_window_rejects_empty_autoplay_and_mixed_turns():
    from switch_window import autoplay

    def series(t, uid, hp):
        return [
            event(t, "play", 10, "a", False, 1),
            event(t, "discard", uid, "b"),
            event(t, "play", uid, "b", True, 0),
            event(t, "hit", 95, hp, 0, True),
            event(t, "finish", uid, "b"),
            event(t, "finish", 10, "a"),
        ]

    def group(t, hp):
        return autoplay(fight(*series(1, 1, 5), *series(t, 2, hp)), within_turn=True)

    assert group(1, 5)["productive_twice"] == 1
    assert group(1, 0)["automatic_twice"] == 1 and group(1, 0)["productive_twice"] == 0
    assert not group(2, 5)["automatic_twice"]


def test_continuation_curve_uses_four_streams_and_matches_exports():
    from compass_curve import curve

    y = np.zeros((4, 2, 2))
    y[:, 0, :] = 1
    z = {
        "full_win": [4.0, 1.0],
        "full_rules": [4.0, 1.0],
        "binary": [0.0, 1.0],
        "rules": [0.0, 1.0],
    }
    values = curve([("Silent", 1, y, z)])
    for arm in ("win", "rules"):
        r = values[arm]["pooled"]
        assert r["1"]["high"] == r["1"]["trials"] == 4
        assert r["1/8"]["wins"] == 0 and r["1/8"]["changed"] == 1
        assert r["0"]["wins"] == 0 and r["prior"]["wins"] == 4
    with pytest.raises(ValueError, match="four matched"):
        curve([("Silent", 1, y[:2], z)])


def test_coverage_plan_requires_distinct_opening_and_act_and_ignores_identity():
    from compass_depth import plan

    def run(f):
        old = [(1, 1, {f(1), f(2), f(3)})]
        pool = {
            (1, 5): (2, {f(1), f(2), f(3)}),
            (2, 6): (1, {f(1), f(2), f(3)}),
            (3, 7): (3, {f(2)}),
            (3, 8): (2, {f(2), f(3)}),
        }
        return plan(old, pool, 1)

    chosen, stats = run(lambda x: x)
    assert chosen == {3: 8}
    assert stats["after"]["at_least_2_acts"] == 2
    assert (chosen, stats) == run(lambda x: 42 - x)
