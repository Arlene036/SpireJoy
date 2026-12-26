"""Independent controls for long fights, failed replays and the random root."""

import json
from collections import Counter
from pathlib import Path

import pytest

from g35_design import ARMS, BASE, STEPS, TEST
from g35_eval import RETEST
from g35_eval import battle as score
from g35_menus import FIXED
from joyrm.hard35 import damage, failures
from joyrm.settled30 import credit
from test_graph30 import battle, detached, finish, play


def late(b):
    for _, entry in b["events"][1:]:
        entry[0] = 9
    return b


def hit(d):
    return battle([play(1), ["hit", 2, d, 0, True, ["self", d, []]], finish(1)])


def test_late_sources_and_cap():
    b = late(hit(121))
    assert credit(b)[0]["burst"] == 0
    assert credit(b, limit=9)[0]["burst"] == 1
    assert damage(b) == 121
    s = score(b)
    assert s["peak"] == 121 and s["increment"] > 0 and s["double_cap"]
    assert s["log_burst"] < 1
    v = late(detached())
    assert damage(v) == 3 and score(v)["peak"] == 3
    v["events"].append([5, v["events"][-1][1]])
    v["observed"].append([None, []])
    assert damage(v) == 3
    assert not score(late(battle([play(1), finish(1)])))["increment"]


def test_only_price_distinct_losses():
    b = hit(20)
    counts = Counter()
    trials = [
        (i, 0, False, t["events"], t["observed"])
        for i, t in enumerate((b, b, hit(80), late(detached())))
    ]
    lost = [0] * 4
    assert failures(b, trials, lost, counts, apply=False) == lost
    assert counts["boss_distinct"] == 1 and not counts["boss_enabled"]
    values = failures(b, trials, lost, counts, apply=True)
    assert counts["boss_enabled"] == 1
    assert 0 < values[3] < values[0] == values[1] < values[2] < 0.35
    assert failures(b, [trials[0]] * 4, lost, counts, apply=True) == [values[0]] * 4
    assert counts["boss_enabled"] == 1
    won = [1, 0, 0, 0]
    assert failures(b, [], won, counts, apply=True) == won
    with pytest.raises(ValueError):
        failures(b, trials[:3], lost, counts, apply=True)


def test_independent_opening_blocks():
    groups = [
        TEST,
        RETEST,
        FIXED,
        range(BASE, BASE + 8 * STEPS),
        range(125210000, 125211024),
    ]
    assert len(TEST) == len(RETEST) == 1000
    assert sum(map(len, groups)) == len(set().union(*groups))


def test_release_arms():
    root = Path("results/graph35.json")
    other = Path("results/graph35-fresh.json")
    if not (root.is_file() and other.is_file()):
        pytest.skip("aggregates not written yet")
    a, b = map(json.loads, (root.read_text(), other.read_text()))
    ids = b["models"]
    assert (
        b["training"]["victory"]["protocol"]["initial"]
        == ids["random"]
        == b["training"]["fresh"]["protocol"]["initial"]
    )
    assert [x["phase"] for x in b["training"]["fresh"]["blocks"]] == ["pre", "joint"]
    for h in ("Ironclad", "Silent"):
        for data in (a, b):
            for result in data["cells"].values():
                assert not result[h]["capped"]
                m = result[h]["means"]
                assert 0 <= m["extended"] <= m["complete_j"] + 1e-8 <= 1.0000001
        assert set(ARMS) == set(a["training"])
        for arm in ARMS:
            assert a["locks"][arm]["model"]["edges"] == ids["random"]["edges"]


def test_stage_parameter_audit():
    data = Path("results/graph35-stages.json")
    if not data.is_file():
        pytest.skip("wait for tensor audit")
    s = json.loads(data.read_text())
    for k, groups in s["changes"].items():
        assert sum(x["total"] for x in groups.values()) == 209820
        assert groups["graph"]["changed"] == 0
        if k == "victory" and s["models"]["random"] == s["models"][k]:
            assert all(x["changed"] == 0 for x in groups.values())
        if k in ("pretrain", "finetune"):
            assert all(groups[g]["changed"] > 0 for g in ("build", "combat"))
    for h in ("Ironclad", "Silent"):
        for v in s[h]["actions"].values():
            assert v["0"]["swaps"] == 0
            assert v["0"]["tv"] == [0, 0, 0]
            assert v["1"]["swaps"] <= s[h]["n"]


def test_no_false_credit_for_ambiguous_payoff():
    b = late(detached())
    b["events"][-1][1][-1][5][1] += 1
    assert damage(b) == 0
    assert score(b)["peak"] == 0


def test_separate_replay_outcomes():
    from g35_challenge import paired

    with pytest.raises(ValueError, match="unpaired"):
        paired({1: []}, {2: []})
    trials = [[1, 20, 3, 0.3, 0]] * 6
    cell = paired({1: trials}, {1: trials})
    assert cell["wins"] == 6 and cell["starts"] == 1
    assert cell["vs_parent"]["clear"] == [0, 0, 0]
