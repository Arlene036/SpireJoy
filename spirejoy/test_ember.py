"""Ledger fixtures for retained growth, repeat attacks and off-axis abstention."""

import json
import subprocess
import sys
from itertools import product

import pytest

from ember_rewards import build, verify
from joyrm.ember import EmberRewardModel, components, fight_evidence, review
from test_realized import HIT, battle, play
from test_rise import fight, run


def observed(b):
    return dict(b, observed=[[None, []] for _ in b["events"]])


def test_standalone_and_terminal(tmp_path):
    app = tmp_path / "rm.pyz"
    build(app)
    verify(app)
    won = run(observed(fight([8, 8])))
    games = [{"deck": won["deck"]}, dict(won, won=False), won]
    out = subprocess.check_output(
        [sys.executable, "-I", "-S", app],
        cwd=tmp_path,
        text=True,
        input="".join(json.dumps(g) + "\n" for g in games),
    )
    rows = list(map(json.loads, out.splitlines()))
    judge = EmberRewardModel()
    assert rows == json.loads(json.dumps([judge.evaluate(g) for g in games]))
    assert rows[0].get("reward") is None
    assert rows[1]["reward"] == 0
    r = rows[2]
    assert r["version"] == "JoyRM/7"
    assert r["realized"] == 1 and r["growth_bonus"] > 0
    assert (
        judge(dict(won, hp=1, deck=won["deck"] * 2))
        == judge(won)
        == 0.1 + 0.9 * r["joy"] ** 2
    )


@pytest.mark.parametrize(
    "levels,end,expected",
    [
        ([11, 11], 11, 0.5),
        ([21, 21], 11, 0.5),
        ([1, 11], 11, 0.25),
        ([1, 1], 50, 0),
        ([6, 9], 1, 0),
        ([1] * 6 + [11], 11, 0.5 / 7),
    ],
)
def test_net_gain_supported_at_hit(levels, end, expected):
    b = fight(levels, end=end)
    assert fight_evidence(b, {}, 14 * len(levels))["growth_score"] == pytest.approx(
        expected
    )


def test_no_opening_reset_or_backdating():
    b = fight([1], opening=1, end=11)
    for i, (_, (_, _, _, a)) in enumerate(b["events"]):
        if a[0] == "hit":
            b["strength"][i] = 11
    assert fight_evidence(b, {}, 14)["growth_score"] == 0
    b = fight([0], opening=-10, end=0)
    assert fight_evidence(b, {}, 14)["growth_score"] == 0


def returning(mid, uid=1):
    b = battle([*play(1, "A", HIT), *mid, *play(uid, "A", HIT)])
    b.update(opening_index=0, strength=[0] * len(b["events"]))
    return fight_evidence(b, {"A", "B", "C"}, 14)


def test_redraw_requires_support_and_actual_instance():
    draw = ["draw", 1, "A", True]
    burn = play(3, "C", ["burn", 2, "B"])
    assert returning([*burn, draw])["repeated_damage"] == 7
    assert returning(play(3, "C", ["draw", 1, "A", False]))["repeated_damage"] == 7
    assert not returning([*burn, draw], 2)["returns"]
    assert not returning([*burn])["returns"]
    assert not returning([draw, *burn])["returns"]
    assert not returning([draw])["returns"]
    assert not returning([["burn", 2, "B"], draw])["returns"]
    assert not returning([*play(2, "B", ["burn", 2, "B"]), draw])["returns"]
    assert not returning([["gen", 2, "B", "hand", True], *burn, draw])["returns"]


def test_review_checks_all_roles_and_fights():
    a = {"key": "A", "draws": [[1, 1], [2, 1]]}
    recipe = {"engine": {"core": 1, "support": 1}}
    cards = [("A", {"core"})]

    def result(row=a, data=cards):
        return review([row], data, recipe)[0]["decision"]

    assert result() == "unsupported"
    assert result(dict(a, draws=[[1, 1], [1, 2]])) == "one_fight"
    assert result(data=[("A", {"other"})]) == "unknown_role"
    assert result(data=cards + [("B", {"support"})]) == "alternate_partner"
    recipe["other"] = {"other": 1, "core": 1}
    assert result(data=cards + [("B", {"other"})]) == "alternate_partner"


def test_no_penalty_for_undocumented_roles():
    g = run(observed(fight([6, 6], extra=[["draw", 7, "GRAND_FINALE", True]])))
    g["deck"].append("GRAND_FINALE")
    r = EmberRewardModel().evaluate(g)
    assert r["tandem_cost"] > 0 and r["gap_cost"] == 0
    assert r["audit"][0]["decision"] == "unknown_role"


def test_monotonicity_and_bound():
    for x in product((0, 0.5, 1), repeat=6):
        j, *_ = components(*x)
        assert 0 <= j <= 1
        for i in range(6):
            y = list(x)
            y[i] = int(i != 5)
            assert components(*y)[0] >= j - 1e-10


def test_unscoped_damage_is_reported_separately():
    from ember_report import coverage

    b = battle([*play(1, "A", HIT), HIT, ["enemy"], ["hit", 1, 8, -1, False]])
    assert coverage([b]) == {"total": 22, "player_scope": 7, "unassigned": 15}
