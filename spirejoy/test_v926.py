from types import SimpleNamespace

import numpy as np
import pytest


def test_two_chains_share_only_boundary_value():
    torch = pytest.importorskip("torch")
    from v9_train import targets

    # One early fight, a Build choice, a terminal fight and an unrelated loss.
    states = np.zeros(7, dtype=[("tower", "<u4"), ("h", "<f4", 1)])
    states["tower"] = [1, 1, 0, 1, 1, 1, 1]
    states["h"][2] = 0.5
    heads = [torch.nn.Identity(), torch.nn.Identity()]
    model = SimpleNamespace(values=heads, joy=heads)
    args = (model, states, [(0, 5, 1, 0.8, None), (5, 7, 0, 0, None)])
    a, av = targets(*args, lam=1.0)
    b, bv = targets(*args, lam=1.0, combat_lam=1.0)
    # The first combat segment bootstraps on the next Build state in both arms.
    assert np.allclose(a[:2], [[0.475, 0.475], [0.5, 0.5]])
    assert np.allclose(b[:2], 0.5)
    assert np.allclose(b[2:5], [1, 0.8])
    assert np.allclose(a[3], [0.95, 0.76])
    assert np.allclose(av[2], bv[2]) and np.allclose(b[5:], 0)
    for invalid in (-0.1, 1.1, float("nan")):
        with pytest.raises(ValueError, match="Combat GAE"):
            targets(*args, combat_lam=invalid)


def test_must_match_fixed_curve_comparator():
    pytest.importorskip("torch")
    from v98_run import train
    from v926_run import matched

    with pytest.raises(ValueError, match="curve control"):
        train(combat_lam=1.0, boss_pool="mean_effect")
    with pytest.raises(ValueError, match="Combat GAE"):
        matched({"boss_pool": "mean_curve"}, {"boss_pool": "mean_curve"})


def test_credit_comparison_detects_leakage():
    from copy import deepcopy

    from v926_credit import verify

    def audit():
        return {
            block: {
                score: {
                    role: {
                        "build": {"rows": 20},
                        "combat": {
                            "rows": 10,
                            "weight": 10.0,
                            "mean_abs_delta_J_adv": 0.01,
                        },
                    }
                    for role in ("Ironclad", "Silent")
                }
                for score in ("mean_effect", "mean_curve")
            }
            for block in ("A", "B")
        }

    base = audit()
    trial = deepcopy(base)
    row = trial["B"]["mean_curve"]["Silent"]
    row["combat"]["mean_abs_delta_J_adv"] = 0.03
    verify(base, trial)
    row["build"]["rows"] = 21
    with pytest.raises(ValueError, match="Build target"):
        verify(base, trial)
    row["build"]["rows"] = 20
    row["combat"]["mean_abs_delta_J_adv"] = 0.001
    with pytest.raises(ValueError, match="terminal sensitivity"):
        verify(base, trial)


def test_observed_build_subgroup_ignores_combat_duration_but_checks_upgrades():
    from collections import Counter
    from copy import deepcopy

    from test_v922 import TABLE, encounter
    from v926_pairs import record

    a = {
        "start": 0,
        "won": True,
        "bosses": {"1": encounter(8), "2": encounter(9)},
        "deck": [["x", False], ["y", True]],
        "picks": [[1, 1, [[17, 1], [18, 0]], 0, 12]],
    }
    b = deepcopy(a)
    b["deck"].reverse()
    b["picks"][0][-1] = 19
    counts = Counter()
    record(a, b, TABLE, "r", counts)
    assert counts["same_deck_boss_and_rewards"] == 1
    b["deck"][0][1] = False
    record(a, b, TABLE, "r", counts)
    assert counts["same_reward_menus_and_choices"] == 2
    assert counts["same_deck"] == counts["same_deck_boss_and_rewards"] == 1
    b["won"] = False
    record(a, b, TABLE, "r", counts)
    assert counts["shared"] == 2 and counts["delta_sum"] == -1
    with pytest.raises(ValueError, match="natural"):
        record(a, dict(b, fork=[0]), TABLE, "r", counts)
