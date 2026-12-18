from collections import Counter
from copy import deepcopy
from itertools import permutations

import pytest

from test_v922 import TABLE, encounter
from test_v923 import FINISH, FLASH, HIT, SETUP, START, fight
from v9_data import validate
from v924_curve import measure as control
from v927_blend import blend, measure


def test_blend_is_symmetric_bounded_and_rewards_secondary_evidence():
    assert blend([1, 1, 1]) == 1
    assert blend([0, 0, 0]) == 0
    assert blend([1, 0, 0]) == pytest.approx(5 / 6)
    for vals in permutations([0.0, 0.5, 1.0]):
        assert blend([1, 0, 0]) < blend(vals) < 1
        assert blend(vals) == 0.875
    for bad in ([0, 1], [1, 1, 1.01], [0, 0, float("nan")]):
        with pytest.raises(ValueError, match="bounded"):
            blend(bad)


def test_saturated_peak_recovers_room_without_crediting_unsettled_events():
    # A maximum link score, plus a later instance with a settled hit.
    one = encounter(9)
    events = one["events"]
    extra = fight([*SETUP, START, FLASH, HIT, FINISH])
    for _, (_, en, block, x) in extra["events"][1:]:
        if x[0] in ("play", "finish"):
            x = [x[0], x[1] + 4, *x[2:]]
        events.append((len(events), (10, en, block, x)))
    other = encounter(9)
    game = {"won": True, "bosses": {"1": one, "2": other}}
    c = Counter()
    before, after = measure(game, TABLE, "r", c)
    assert before == control(game, TABLE, "r")[1] == 1
    assert c["saturated_max"] == 2 and c["recovered_bonus"] == 1
    assert c["saturated_blend"] == 0
    assert after == pytest.approx(5 / 6 + 1 / 96)
    clone = deepcopy(game)
    clone["bosses"]["1"]["events"][-2][1][3][2] = 0
    assert measure(clone, TABLE, "r")[1] == pytest.approx(5 / 6)
    clone["won"] = False
    assert measure(clone, TABLE, "r") == (0, 0)
    with pytest.raises(ValueError, match="both boss"):
        measure({"won": True, "bosses": {"1": one}}, TABLE, "r")


def test_all_branches_use_the_same_blend_as_both_towers():
    root = {
        "dtype": 10,
        "n_classes": 2,
        "a": 0,
        "is_combat": False,
        "cls_kind": [17, 18],
    }
    games = []
    for i in range(9):
        g = {
            "start": i,
            "end": i + 1,
            "counts": [1, 0],
            "won": i != 8,
            "picks": [[1, 1, [[17, 1], [18, 0]], 0, 0]],
            "bosses": {"1": encounter(8), "2": encounter(9)},
        }
        if i:
            g["fork"] = (0, 1, (i - 1) // 2, (i - 1) % 2, 2)
        games.append(g)
    eps, roots = validate(
        games, {0: root}, range(9), "r", TABLE, boss_pool="mean_blend"
    )
    assert all(ep[3] == pytest.approx(5 / 6) for ep in eps[:-1])
    for i, ep in enumerate(eps[1:]):
        assert roots[0][i // 2, i % 2, 1] == ep[3]
    assert eps[-1][3] == 0


def test_blend_rejects_simultaneous_trace_change():
    pytest.importorskip("torch")
    from v98_run import train
    from v927_run import matched

    with pytest.raises(ValueError, match="Combat GAE"):
        train(boss_pool="mean_blend", combat_lam=1.0)
    with pytest.raises(ValueError, match="Combat GAE"):
        matched(
            {"boss_pool": "mean_curve", "combat_lam": 1.0}, {"boss_pool": "mean_blend"}
        )
