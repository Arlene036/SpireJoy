"""Independent checks for pre-action and post-action credit."""

import numpy as np
import pytest

from g134_bank import PARTS, locate
from g134_play import TEST
from g134_target import backup, move, policy_value, returns


def test_disjoint_actor_and_tree_evaluation():
    assert len(set(TEST)) == 1000
    assert max(PARTS["train"]) < min(PARTS["hold"]) < max(PARTS["hold"]) < min(TEST)


def test_parent_selection_is_preceding_action_only_and_does_not_require_winning():
    trail = [
        [1, 0, 4],
        [2, 0, 2],
        [2, 0, 5],
        [1, 0, 1],
        [2, 1, 2],
        [10, 1, 4],
        [1, 0, 6],
    ]
    assert locate({"trace54": trail}, 0) == {"combat": 0, "draft": 5}
    assert locate({"trace54": trail[-1:]}, 0) == {"combat": 0}


def test_tv_limit_can_move_an_extremely_rare_action():
    p = np.array([1 - 1e-7, 1e-7])
    y = move(p, [0.3, 0.7])
    assert y[1] == pytest.approx(0.1200001)
    assert np.isclose(y.sum(), 1)
    assert np.allclose(move(p, [0.91, 0.09]), [0.91, 0.09])
    with pytest.raises(ValueError):
        move(p, [0.91, 0.9])


def test_losing_a_battle_can_still_distinguish_its_executed_utility():
    z = np.zeros((4, 2, 9))
    z[:, :, 6:8] = 1
    z[:, 1, 8] = 0.8
    assert not returns(z).any()
    assert np.allclose(returns(z, True), [0, 0.2])
    with pytest.raises(ValueError):
        returns(z[:3])
    z[1, 0, 2] = np.nan
    with pytest.raises(ValueError):
        returns(z)


def test_cross_fit_penalizes_selecting_the_in_sample_best():
    v = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    p = np.array([0.5, 0.5])
    assert np.allclose(backup(v, p, 0.1, False), 0.5)
    assert np.allclose(backup(v, p, 0.1, True), 0.38)
    assert np.allclose(backup(v[[1, 0, 3, 2]], p, 0.1, True), 0.38)
    assert np.allclose(backup(v[[0, 1, 0, 1]], p, 0.1, True), 0.62)
    with pytest.raises(ValueError):
        backup(v[:3], p, 0.1, True)


def test_child_actions_do_not_count_as_extra_parent_actions():
    q = np.tile([0.1, 0.7], (4, 1))
    v = np.tile([1.0, 0.5, 0.0], (4, 1))
    assert policy_value(q, [0.4, 0.6], {0: (v, [0.5, 0.5, 0])}) == pytest.approx(
        0.4 * 0.75 + 0.6 * 0.7
    )


def test_weights_give_a_root_one_vote_even_with_multiple_followups():
    pytest.importorskip("torch")
    from g134_train import weights

    for k in ("chain", "split", "solo", "pulse"):
        for n in (0, 1, 4):
            w = weights({"children": dict.fromkeys(range(n))}, k)
            assert len(w) == n + 1 and np.allclose(np.sum(w, axis=0), 1)
            if k == "solo":
                assert w[0][0] == 1


def test_carrying_the_followup_changes_only_the_affected_parent_branch():
    pytest.importorskip("torch")
    from g134_train import make_target

    v = np.tile([1.0, 0.0], (4, 1))
    p = np.array([0.5, 0.5])
    child = {"p": p, "q": v, "hero": "X", "tag": "child"}
    t = {
        "children": {0: child},
        "q": np.full((4, 2), 0.5),
        "p": p,
        "hero": "X",
        "tag": "combat",
    }
    scales = {"X/child/q": 0.1, "X/combat/q": 0.1}
    assert np.allclose(make_target("split", t, scales), p)
    assert make_target("chain", t, scales)[0] > p[0]
    assert np.array_equal(t["q"], np.full((4, 2), 0.5))


def test_exact_value_decomposition_at_one_fixed_state():
    pytest.importorskip("torch")
    from g134_diagnostics import effects

    root = {
        "q": np.zeros((4, 2)),
        "dist": {"a": np.array([0.75, 0.25]), "b": np.array([0.25, 0.75])},
    }
    root["children"] = {
        0: {
            "q": np.tile([0.1, 0.9], (4, 1)),
            "dist": {"a": np.array([0.0, 1.0]), "b": np.array([1.0, 0.0])},
        }
    }
    x = effects(root, "a", "b")
    assert x["play"] == pytest.approx(0.05) and x["follow"] == pytest.approx(0.60)
    assert x["play"] + x["follow"] == pytest.approx(x["total"])


def test_follow_up_can_reverse_the_best_play():
    pytest.importorskip("torch")
    from g134_diagnostics import alternatives

    child = {"q": np.tile([0.0, 1.0], (4, 1)), "p": np.array([0.9, 0.1])}
    root = {
        "p": np.array([0.5, 0.5]),
        "children": {0: child},
        "q": np.tile([0.0, 0.7], (4, 1)),
    }
    x = alternatives(root)
    assert x["other/play"] == pytest.approx(0.30)
    assert x["other/follow"] == pytest.approx(0.45)
    assert x["other/both"] == pytest.approx(0.60)
    assert x["other/extra"] == pytest.approx(0.30)
    child["q"][2:] = [1.0, 0.0]
    child["p"][:] = 0.5
    x = alternatives(root)
    assert x["fit/both"] > 0 and x["other/both"] < 0
    assert x["other/extra"] == pytest.approx(-0.7)


def test_match_build_includes_shared_and_ignores_unused_combat_head():
    pytest.importorskip("torch")
    from copy import deepcopy

    from g76_train import birth
    from g134_train import same_build

    a = birth("rank")
    b = deepcopy(a)
    b.state_dict()["base.head_combat.out.weight"].add_(1)
    assert same_build(a, b)
    b.state_dict()["base.head_ooc.out.weight"].add_(1)
    assert not same_build(a, b)
    c = deepcopy(a)
    c.state_dict()["base.blocks.0.qkv.weight"].add_(1)
    assert not same_build(a, c)


def test_follow_through_counts_menus_not_targets_or_copies():
    from g134_reach import measure

    ids = {10: ("card", "EXAMPLE"), 11: ("card", "OTHER")}
    cat = np.zeros((3, 18), dtype=np.int32)
    cat[:, 17] = [10, 10, 11]
    row = {
        "dtype": 1,
        "n_classes": 3,
        "cls_kind": [1, 2, 1],
        "a": 2,
        "cat": cat,
        "cls_tok": [0, 1, 2],
    }
    r = measure([row, dict(row, a=0), dict(row, dtype=2, a=1)], ids, "EXAMPLE")
    assert r["later_menus"] == 2 and r["reachable"] == 1
    assert r["chose_first"] == 0 and r["chose_any"] == 1
