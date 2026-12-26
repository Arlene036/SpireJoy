"""Checks for scratch restarts, terminal credit and on-policy boss practice."""

import json
from pathlib import Path

import pytest

from g39_bank import FIRST, N
from g39_design import ARMS, BASE, RETEST, STARTS, STEPS, TEST, weight
from g39_drill import targets
from g39_menus import FIXED
from g39_report import select
from joyrm.finish39 import adjust, horizon, truncate
from joyrm.settled30 import credit, evaluate, scalar
from test_graph30 import battle, detached, finish, play
from test_graph35 import hit, late


def test_disjoint():
    groups = [
        set(range(FIRST, FIRST + N)),
        set(TEST),
        set(RETEST),
        set(FIXED),
        set(range(BASE, BASE + STEPS * STARTS)),
        set(range(129210000, 129210000 + 1024)),
    ]
    assert len(set().union(*groups)) == sum(map(len, groups))
    assert len(TEST) == len(RETEST) == 1000
    for k in ARMS:
        assert weight(k, STEPS - 16) == 0
        assert weight(k, 1) == int(k != "win")


def test_combat_targets_are_relative_and_win_first():
    assert targets([1, 0, 0], [2, 20, 3000]) == [1, 0, 0]
    assert targets([0, 0, 0], [2, 2, 2]) == [0, 0, 0]
    assert targets([0, 0, 0], [2, 2, 15]) == [-0.25, -0.25, 0.5]
    assert targets([0, 0, 0], [2, 20, 3000]) == [-0.5, 0, 0.5]


def test_cut_only_failed_battles_and_include_delayed_damage():
    b = late(detached())
    b["cleared"] = False
    assert horizon(b) == 9
    assert truncate(b) == credit(b, limit=9)[0]
    assert scalar(truncate(b)) > 0
    b = battle([play(1), finish(1)])
    assert horizon(b) == 8
    b["cleared"] = False
    assert horizon(b) == 0 and scalar(truncate(b)) == 0
    b = late(hit(20))
    b["cleared"] = False
    b["events"].append([4, [95, 0, 0, ["draw", 3, "FAKE", True]]])
    b["observed"].append([None, []])
    assert horizon(b) == 9
    b["act"] = 1
    earlier = dict(hit(50), act=1)
    run = {"bosses": {"10": b, "2": earlier}, "won": False}
    r = evaluate(run, full=True)
    assert adjust(run, r)["joy"] == pytest.approx(
        (scalar(credit(earlier)[0]) + scalar(truncate(b))) / 2
    )
    b["cleared"] = True
    r = evaluate(run, full=True)
    assert adjust(run, r) is r


def test_selection_uses_only_act1_and_guarded_primary():
    cells = {a: {"Ironclad": {"act1": 1, "means": {"guarded": 0.5}}} for a in ARMS}
    assert select(cells) == ARMS[0]
    cells["guard"]["Ironclad"]["means"]["guarded"] = 0.6
    assert select(cells) == "guard"
    cells["boss"]["Ironclad"]["act1"] = 2
    assert select(cells) == "boss"


def test_win_does_not_enter_pretraining():
    pytest.importorskip("torch")
    from g31_fresh import suppress_victory
    from joyrm.scratch27 import reward

    x = {"won": 1, "joy": 0.7, "cleared": 1, "acts": 1}
    ((main, rows),) = suppress_victory([(x, [{"branches": [x]}])])
    assert reward(main, "joint") == 0.35
    assert reward(rows[0]["branches"][0], "joint") == 0.35
    assert reward(x, "joint") == 0.85
    assert x["won"] == 1


def test_provenance_when_available():
    f = Path("results/graph39-restart.json")
    if not f.exists():
        pytest.skip("no restart report")
    r = json.loads(f.read_text())
    assert (
        r["train"]["fresh"]["protocol"]["initial"]
        == r["train"]["victory"]["protocol"]["initial"]
    )
    for k, phases in (("fresh", ["pre", "joint"]), ("victory", ["win", "win"])):
        assert [v["phase"] for v in r["train"][k]["blocks"]] == phases
    if sum(v["steps"] for v in r["train"]["victory"]["blocks"]) == 0:
        assert (
            r["locks"]["random39"]["model"]
            == r["train"]["victory"]["protocol"]["initial"]
        )
    for data in r["cells"].values():
        assert all(c["runs"] == 2000 for c in data.values())


def test_policy_report_when_available():
    f = Path("results/graph39.json")
    if not f.exists():
        pytest.skip("no continuation report")
    r = json.loads(f.read_text())
    assert select(r["cells"]) == r["candidate"]
    for k in ARMS:
        assert r["training"][k]["protocol"]["start"] == r["locks"]["pre"]["model"]
        assert sum(b["drill"]["attempts"] for b in r["training"][k]["blocks"]) == 3072
        assert (r["parameters"][k]["context"]["changed"] > 0) == (k == "tokens")
    for n in (64, 128):
        x = json.loads(Path(f"results/graph39-fixed{n}.json").read_text())
        for h in ("Ironclad", "Silent"):
            for k in ARMS:
                a = x[h]["actors"][k]["1"]["ablation"]["1-direct"]
                assert a["swaps"] <= a["changed"] <= x[h]["menus"]
                if k != "tokens":
                    assert a["swaps"] == 0


def test_isolated_readouts_and_sham():
    torch = pytest.importorskip("torch")
    from g39_graph import graph
    from g39_scramble import rotate

    d = {"coefficients": [0.25] * 10, "context39": [[0.1] * 32] * 10}
    assert graph(d, "off") == {"coefficients": [0] * 10}
    assert graph(d, "direct") == {"coefficients": [0.25] * 10}
    assert graph(d, "heavy") == dict(d, coefficients=[1] * 10)
    assert d["coefficients"] == [0.25] * 10
    e = torch.arange(12).reshape(4, 3)
    assert torch.equal(rotate(e, [0, 1, 2], 1), e[[2, 0, 1, 3]])
    assert torch.equal(e, torch.arange(12).reshape(4, 3))


def test_whole_path_divergence():
    from g39_graph import changes

    row = {"opening": 4, "picks": [[1, 3, [[17, 1], [18, 0]], 0, 56]]}
    other = {"opening": 4, "picks": [[1, 3, [[17, 1], [18, 0]], 1, 56]]}
    assert changes([row], [other])["different_first_action"] == 1
    assert changes([row], [dict(other, picks=[])])["other_divergence"] == 1


def test_cards_require_an_original_instance_and_observed_effect():
    from g39_cards import follow

    card = "CORROSIVE_WAVE"
    events = [
        ["play", 1, card, False, 0, []],
        ["power", "CorrosiveWave", 1, True],
        ["draw", 2, "X", False, [[1, [["CorrosiveWave", 3, 1]]]]],
        ["flash", "CorrosiveWave", "self"],
        ["power", "Poison", 1, False],
    ]
    b = battle(events)
    b["original"] = [1, 2]
    assert follow(b, card)["wave_poison"] == 1
    b["events"].pop()
    assert follow(b, card)["wave_poison"] == 0
    b["original"] = [2, 1]
    assert not follow(b, card)
