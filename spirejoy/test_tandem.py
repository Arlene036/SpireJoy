"""Small constructed ledgers for JoyRM 6. No policy or response data required."""

import json
import os
import subprocess
import sys
from copy import deepcopy
from itertools import product

import pytest

from joyrm.realized import timeline
from joyrm.tandem import TandemRewardModel, components, impact
from tandem_collect import capacity
from tandem_fit import options
from tandem_rewards import build, verify
from test_echo import staged
from test_realized import DRAW, HIT, battle, play
from test_rise import fight, run


def test_independent_archive_bare_interpreter(tmp_path):
    app = tmp_path / "joy.pyz"
    build(app)
    verify(app)
    g = staged()
    cases = [{"deck": g["deck"]}, dict(g, won=False), g, staged(True)]
    actual = subprocess.check_output(
        [sys.executable, "-I", "-S", app],
        input="".join(json.dumps(x) + "\n" for x in cases),
        cwd=tmp_path,
        text=True,
        env={"PATH": os.defpath},
    )
    rows = list(map(json.loads, actual.splitlines()))
    judge = TandemRewardModel()
    assert rows == json.loads(json.dumps([judge.evaluate(x) for x in cases]))
    assert rows[0].get("reward") is None
    assert rows[1]["reward"] == 0
    assert rows[2]["version"] == "JoyRM/6"
    assert rows[2]["conversion"] > 0 and rows[2]["growth_bonus"] == 0
    assert rows[3]["rejected_returns"] and rows[3]["realized"] == 0
    assert judge(dict(g, hp=1, deck=g["deck"] * 2)) == judge(g)


def test_block_only_return_requires_measured_use():
    g = staged(True)
    judge = TandemRewardModel()
    for b in g["bosses"].values():
        pos = next(i for i, (_, _, _, a) in b["events"] if a[0] == "block")
        for _, e in b["events"][pos:]:
            e[2] = 4
        assert judge.evaluate(g)["realized"] == 0
    for b in g["bosses"].values():
        b["events"].append([len(b["events"]), [2, 0, 1, ["incoming", 3]]])
        b["strength"].append(0)
        b["observed"].append([None, [2]])
    r = judge.evaluate(g)
    assert not r["rejected_returns"] and r["realized"] == 0.5
    assert all(f["spent"] == 3 and f["damage"] == 0 for f in r["impacts"])


def test_no_double_count_or_cross_turn():
    b = battle([*play(3, "X", DRAW), *play(42, "Y", HIT), *play(1, "Z", HIT)])
    m = {"proofs": [[{"turn": 1, "result_play": 1}]], "credit": 1}
    r = impact(b, timeline(b), [m], 0, 14)
    assert r["damage"] == 7 and r["peak"] == 0.5
    assert r == impact(b, timeline(b), [m, m], 0, 14)
    for _, e in b["events"][4:]:
        e[0] = 2
    assert not impact(b, timeline(b), [m], 0, 14)["damage"]
    m["credit"] = 0
    assert not impact(b, timeline(b), [m], 0, 14)["roots"]


def test_unresolved_draws_and_usage():
    def observed(b):
        return dict(b, observed=[[None, []] for _ in b["events"]])

    judge = TandemRewardModel()
    key = "GRAND_FINALE"
    g = run(observed(fight([6, 6], extra=[["draw", 7, key, True]])))
    g["deck"].append(key)
    assert judge.evaluate(g)["gap_cost"] == 0.08
    for event in ["burn", "discard"]:
        x = deepcopy(g)
        x["bosses"]["b"] = observed(fight([6, 6], extra=play(3, "A", [event, 7, key])))
        assert judge.evaluate(x)["gap_cost"] == 0


def test_score_is_bounded_and_monotone_under_floor():
    for args in product((0, 0.25, 0.5, 1), repeat=5):
        j, bonus, cost = components(*args)
        p, _, _, s, _ = args
        assert 0 <= j <= 1 and 0 <= bonus <= 0.15 and 0 <= cost <= 0.08
        assert 0.35 * p + bonus - cost == pytest.approx(max(0.35 * p - cost, 0.15 * s))
        for k in range(5):
            x = list(args)
            x[k] = 1
            other = components(*x)[0]
            assert other <= j + 1e-9 if k == 4 else other + 1e-9 >= j


def test_capacity_depends_on_complementary_functions_and_support():
    recipe = {"engine": {"delayed": 1, "shed": 2, "draw": 2}}
    stack = [("a", {"delayed", "draw"}, 5), ("b", {"draw"}, 2)]
    offer = [("a", {"delayed"})]
    assert not capacity(stack, offer, recipe)
    assert not capacity([stack[0], ("c", {"shed"}, 2)], offer, recipe)
    assert capacity([*stack, ("c", {"shed"}, 1)], offer, recipe) == {"engine": 0.5}
    assert capacity([*stack, ("c", {"shed"}, 2)], offer, recipe) == {"engine": 1.0}
    assert capacity([*stack, ("c", {"shed"}, 2)], [("d", {"delayed"})], recipe) == {
        "engine": 1.0
    }


def test_control_is_binary_and_does_not_accept_misaligned_labels():
    m = {"key": "X", "wins": [1, 1, 0, 0] * 3}
    assert options(m, None).sum() == 12
    assert options(m, {"density": {"X": [0.125, 0.875, 0, 0] * 3}}).sum() == 9
    with pytest.raises(ValueError, match="density"):
        options(m, {"density": {"X": [0, 0.5, 0.5, 0] * 3}})
