import json
import random
from pathlib import Path

import numpy as np
import pytest

from g34_credit import bonus, choose, identify, total
from g34_design import ARMS, BASE, PRE, STEPS, TEST
from g34_menus import FIXED
from g34_report import HEROES, identity, select
from g34_retry import STARTS
from g34_window import audit_fight
from joyrm.scratch27 import reward
from test_graph26 import attack, battle


def outcome(floor, acts=0, won=0):
    return {
        "acts": acts,
        "won": won,
        "floor": floor,
        "elite": int(floor >= 12),
        "joy": 0.36,
        "cleared": 4,
    }


def test_progress_is_bounded_and_independent():
    x = outcome(60, 2)
    assert bonus(x, "horizon") == 0.5
    assert bonus(outcome(1), "horizon") == 0
    assert total(x, "horizon") - total(outcome(60, 1), "horizon") == pytest.approx(0.2)
    for arm in ARMS:
        assert total(x, arm) == total(dict(x, size=12, hp=99, name="X", skip=True), arm)
    assert total(x, "win") == 0
    with pytest.raises(ValueError):
        bonus(x, "unknown")


def test_three_rare_wins_and_ties():
    z = np.array([6.0, 0.0])
    v = np.array([[0.0, 1.0]] * 3)
    assert identify(z, v) == (1, 0, True)
    assert identify(z[::-1], v) is None
    assert identify(z * 0, v) is None
    v[1] = 0
    assert identify(z, v) == (1, 0, False)
    v[0] = 0
    assert identify(z, v) is None
    with pytest.raises(ValueError):
        identify(z, v[:2])
    rng = random.Random(731)
    pool = [(1, True), (2, False), (3, False)]
    assert choose(pool, "confirm", rng) == pool[:1]
    assert len(choose(pool, "single", rng)) == 1
    assert not choose(pool, "horizon", rng)


@pytest.mark.parametrize("arm", ARMS)
def test_packed_returns(arm):
    pytest.importorskip("torch")
    from g34_train import prepare

    trials = [[outcome(3), outcome(17 + i, 1)] for i in range(3)]
    row = {
        "sample": True,
        "edge": [1, 2],
        "logits": np.array([7.0, 0.0]),
        "trials": trials,
    }
    g = outcome(18, 1)
    data, selected, counts = prepare([(g, [row], None, None)], arm, random.Random(5))
    phase = "win" if arm == "win" else "joint"
    run, rows = data[0]
    assert reward(run, phase) == pytest.approx(total(g, arm))
    for i, b in enumerate(rows[0]["branches"]):
        assert reward(b, phase) == pytest.approx(
            sum(total(r[i], arm) for r in trials) / 3
        )
    assert "branches" not in row and g == outcome(18, 1)
    assert counts["continuations"] == 6
    assert len(selected) == int(arm in ("confirm", "single"))


def test_future_streams_are_reserved():
    pytest.importorskip("torch")
    from g34_fixed import transfer

    v = np.zeros((5, 2, 7))
    v[:3, 0, 0] = 1
    v[:3, 1, 1] = 1
    v[3:, 0, 1] = 1
    d, flip = transfer(v)
    assert flip and d[1] == -1
    v[0:3] = 0
    assert transfer(v) is None


def test_window_can_miss_late_damage():
    b = battle(attack(1, amount=30) + attack(2, amount=80))
    b["cleared"] = True
    for _, e in b["events"][5:]:
        e[0] = 9
    r = audit_fight(b)
    assert r["late_peak"] == r["matters"] == r["late_won"] == 1
    assert r["beyond"] == 80 and r["damage"] == 110
    b["events"][3][1][-1][2] = 65
    assert audit_fight(b)["matters"] == 0


def test_nonoverlap_and_selection():
    sets = [STARTS, FIXED, range(BASE, BASE + STEPS * 8), TEST]
    assert len(set().union(*sets)) == sum(map(len, sets))
    cells = {
        k: {h: {"wins": 0, "act2": 0, "act1": 1} for h in HEROES}
        for k in ("pre", *ARMS)
    }
    cells["single"][HEROES[0]].update(act2=1, act1=0)
    assert select(cells, True) == "win"
    cells["single"][HEROES[0]].update(act1=1)
    assert select(cells, True) == "single"


def test_parent_and_inputs():
    origin = json.loads(Path("results/graph32-origin.json").read_text())
    if (PRE / "scratch.pt").is_file():
        assert identity(PRE) == origin["arms"]["bridge"]["output"]
    if not Path("results/graph34.json").exists():
        pytest.skip("pending report")
    a = json.loads(Path("results/graph34.json").read_text())
    assert a["locks"]["pre"]["model"] == origin["arms"]["bridge"]["output"]
    assert a["chosen"] == select(a["cells"], a["win_equal_pre"])
    assert a["n"] == len(TEST) == 1000
    for k in ARMS:
        assert a["training"][k]["protocol"]["parent"] == a["locks"]["pre"]["model"]
        assert len(a["training"][k]["blocks"]) == 2


def test_source_is_not_a_draft_decision():
    from g34_sources import origin

    b = battle(attack(12, "A") + attack(14, "B") + attack(15, "A"))
    b["original"] = [11, 3]
    assert origin(b, "A") == "mixed"
    assert origin(b, "B") == "outside"
    assert origin(b, "C") == "unobserved"
    b["original"] = [11, 5]
    assert origin(b, "A") == "original"


def test_exploratory_audits_have_matching_denominators():
    if not Path("results/graph34-sources.json").is_file():
        pytest.skip("local audit pending")

    def report(tag):
        return json.loads(Path(f"results/graph34{tag}.json").read_text())

    a, s, f, p = map(report, ["", "-sources", "-fixed", "-specificity"])
    for k in ARMS:
        for h in HEROES:
            assert len(p[k][h]["examples"]) == f[h]["probe"]["confirm"]["n"]
        for c, t in [
            ("MASTER_PLANNER", "planner_installs"),
            ("CORROSIVE_WAVE", "wave_installs"),
        ]:
            assert (
                sum(s[k][c]["events"].values()) == a["cells"][k]["Silent"]["review"][t]
            )
        assert (
            s[k]["short"]["short"] == a["cells"][k]["Ironclad"]["audit"]["compressed"]
        )


def test_all_second_boss_starts_are_accounted_for():
    path = Path("results/graph34-cases.json")
    if not path.exists():
        pytest.skip("awaiting replay")
    a = json.loads(Path("results/graph34.json").read_text())
    reports = json.loads(path.read_text())
    for arm in ARMS:
        x = reports[arm]
        assert x["model"] == a["locks"][arm]["model"]
        for hero in HEROES:
            cell = a["cells"][arm][hero]
            assert len(x[hero]) == round(a["n"] * cell["means"]["reached2boss"])
            assert sum(i["bosses"][1]["factual"] for i in x[hero]) == cell["act2"]
            for i in x[hero]:
                assert i["won"] <= i["act2"] <= i["act1"] <= i["retries"] == 12
                assert all(0 <= b["repeated"] <= b["extra"] == 16 for b in i["bosses"])
