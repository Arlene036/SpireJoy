import math
from importlib import import_module

import numpy as np
import pytest

from experience_audit import menus, option, preferences
from experience_vector import Taste, evidence
from test_video_rules import event, fight, game, strike
from v9_data import pairs, validate
from vector_pilot import TASTE
from vector_report import paired, repeat_check
from video_rules import terminal


def chain(t, uid, n):
    return [
        event(t, "play", uid, "x", False, 0),
        event(t, "draw", uid + 1, "z", False),
        event(t, "finish", uid, "x"),
        *strike(t, uid + 1, n)[1:],
    ]


def test_time_profile_needs_realized_adjacent_damage():
    now = game(fight(*chain(1, 1, 25), *chain(2, 3, 75)))
    late = game(fight(*chain(9, 1, 25), *chain(10, 3, 75)))
    gap = game(fight(*chain(1, 1, 25), *chain(3, 3, 75)))
    a, b, c = [evidence(x)["vector"] for x in (now, late, gap)]
    assert [a["opening"], b["opening"], c["opening"]] == [1, 0, 0.5]
    assert a["sustain"] == b["sustain"] == pytest.approx(math.sqrt(0.5))
    assert c["sustain"] == 0
    assert a["chain"] == b["chain"] == c["chain"] == 1
    assert (
        evidence(game(fight(*strike(1, 1, 25), *strike(2, 2, 75))))["vector"]["sustain"]
        == 0
    )


def test_mixture_and_boundaries():
    g = game(fight(*strike(1, 1, 25), *strike(2, 1, 50)))
    assert Taste().target(g) == terminal(g)["J"]
    assert Taste(reuse=1).target(g) == terminal(g, focus="return")["J"]
    assert TASTE.target(dict(g, won=False)) == 0
    assert 0 <= TASTE.target(g) <= 1
    assert Taste(reuse=0.2, burst=0.4).target(g) == Taste(reuse=0.1, burst=0.2).target(
        g
    )
    with pytest.raises(ValueError):
        TASTE.score({"burst": 0.75})
    for value in (float("nan"), 1.1, -0.1, True):
        with pytest.raises(ValueError):
            Taste(chain=value)


def test_identical_joy_channel_in_ppo_and_forks():
    a = game(fight(*strike(1, 1, 50), *strike(2, 1, 50)))
    b = game(fight(*strike(1, 1, 50), *strike(2, 2, 50)))
    natural = dict(
        a, start=0, end=1, counts=[1, 0], picks=[[1, 2, [[17, 1], [18, 0]], 0, 0]]
    )
    paths = [natural] + [
        dict(g, start=1, end=1, counts=[0, 0], fork=[0, 1, i, j, 2])
        for i in range(4)
        for j, g in enumerate((a, b))
    ]
    row = {
        "n_classes": 2,
        "dtype": 10,
        "a": 0,
        "is_combat": False,
        "cls_kind": [17, 18],
    }
    taste = Taste(reuse=1)
    episodes, roots = validate(paths, {0: row}, [0], "Silent", None, taste=taste)
    assert episodes[0][3] == taste.target(a)
    assert roots[0][:, :, 1].tolist() == [[taste.target(a), taste.target(b)]] * 4
    assert not pairs(roots[0], 0)
    assert pairs(roots[0], 0.8) == [(0, 1)]
    _, grid = next(menus(paths))
    assert preferences(grid[0])["reuse"] == taste.target(a)
    assert option(grid[0])["return"] == 1.0
    with pytest.raises(ValueError):
        list(menus(paths[:-1]))


def test_paired_intention_to_treat():
    loss = {"win": 0, "high": 0, "J": 0}
    win = {"win": 1, "high": 0, "J": 0.3}
    m = paired([loss, win], [win, loss])
    assert m["gained"] == m["lost"] == 1
    assert m["on_shared_wins"] is None
    assert m["delta_per_start"]["J"]["mean"] == 0


def test_only_last_step_receives_w_and_j(monkeypatch):
    torch = pytest.importorskip("torch")
    import v9_train

    # v9_train initializes the local ppo package path via v8_model.
    algo = import_module("ppo.e2e.algo")

    model = torch.nn.Module()
    model.values = torch.nn.ModuleList([torch.nn.Linear(256, 1) for _ in range(2)])
    model.joy = model.values
    states = np.zeros(5, dtype=[("tower", "<u4"), ("h", "<f4", 256)])
    states["tower"] = [0, 1, 1, 0, 1]
    saved = []
    original = algo.compute_returns

    def capture(table, values, **kwargs):
        saved.append(table["reward"].tolist())
        return original(table, values, **kwargs)

    monkeypatch.setattr(algo, "compute_returns", capture)
    v9_train.targets(model, states, [(0, 3, 1, 0.65, None), (3, 5, 0, 0, None)])
    assert saved == [[0, 0, 1, 0, 0], [0, 0, 0.65, 0, 0]]


def test_repeat_check_uses_only_first_three_for_direction():
    assert repeat_check([1, -5, 1, 2]) == 1
    assert repeat_check([1, -5, 1, -2]) == 0
    assert repeat_check([-1, -1, 0, 0]) == 0.5
    assert repeat_check([-1, 1, 0, 2]) is None
    with pytest.raises(ValueError):
        repeat_check([1, 1, 2])
