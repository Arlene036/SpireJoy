from copy import deepcopy

import pytest


def test_two_boss_training_relabels_both_trajectory_and_paired_returns(monkeypatch):
    import v9_data as d

    monkeypatch.setattr(d, "fights", lambda g: g["events"])
    monkeypatch.setattr(d, "score", lambda rows, *args: {"per": rows, "S": 1.0})
    row = {
        "dtype": 10,
        "a": 0,
        "n_classes": 2,
        "is_combat": False,
        "cls_kind": [17, 18],
    }
    menu = [(1, 2, [[17, 10], [18, 0]], 0, 0)]

    def game(i):
        return {
            "won": True,
            "events": [{"x": 1}, {"x": 0}],
            "start": i,
            "end": i + 1,
            "counts": [1, 0],
            "picks": menu,
        }

    games = [game(0)] + [
        dict(game(1 + i), fork=(0, 1, i // 2, i % 2, 2)) for i in range(8)
    ]
    games[-1]["won"] = False
    for mode, y in (("peak", 1.0), ("mean", 0.5)):
        traj, roots = d.validate(
            games, {0: row}, range(9), "Silent", {}, boss_pool=mode
        )
        assert traj[0][3] == traj[1][3] == y
        assert roots[0][0, 0, 1] == y
        assert roots[0][3, 1, 1] == traj[-1][3] == 0
    with pytest.raises(ValueError, match="aggregation"):
        d.validate([], {}, [], "Silent", {}, boss_pool="bad")


def test_compare_preserves_update_budget_and_actor_source():
    pytest.importorskip("torch")
    from v911_run import verify_epoch

    base = dict.fromkeys(
        (
            "source",
            "calibration",
            "alpha",
            "rank_alpha",
            "build_lam",
            "fix_spread",
            "suffix_temperature",
            "all_suffix_rewards",
            "build_head_lr_multiplier",
            "pair_selector",
            "epoch",
        ),
        1,
    )
    base.update(
        training={"available": 100, "Silent_J": 2},
        ppo={"weight": 5, "heated_draws": 4, "draws": 8},
    )
    trial = deepcopy(base)
    trial.update(boss_pool="mean", batch="A")
    trial["training"]["Silent_J"] = 1
    verify_epoch(base, trial)
    trial["ppo"]["draws"] = 7
    with pytest.raises(ValueError, match="draws"):
        verify_epoch(base, trial)


def test_conditional_card_rank_vs_take_drift():
    pytest.importorskip("torch")
    from v911_audit import movement

    kinds = [17, 18, 17]
    a = movement(kinds, [1, 2, 0], [3, 2, 1])
    assert a["skip_to_take"] == 1 and a["conditional_change"] == 0
    assert a["take_margin_up"] == 1 and a["margin_shift"] == 2
    b = movement(kinds, [0, 2, 1], [1, 2, 0])
    assert b["conditional_change"] == 1 and b["changed"] == 0
    assert b["margin_shift"] == 0
    assert movement([17, 21], [1, 2], [2, 1])["excluded"] == 1
    with pytest.raises(ValueError):
        movement([17, 18], [1, 2], [1, float("nan")])
