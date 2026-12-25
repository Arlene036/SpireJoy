"""Independent checks for the curriculum, timing windows and frozen actor interventions."""

import json
from pathlib import Path

import pytest

from g28_build import BIN
from g28_eval import TEST as PRIOR
from g29_eval import POLICIES, PRE, SUBSET, TEST, replay
from g29_horizon import timing
from g29_measures import conflict, facts
from joyrm.curriculum29 import ARMS, local, phase
from joyrm.scratch27 import reward
from test_graph26 import attack, battle


def test_paired_arms_and_control():
    for i in range(80):
        assert phase("win", i) == "win"
        assert phase("flat", i) == "joint"
        assert phase("delayed", i) == phase("immediate", i)
    assert [phase("delayed", i) for i in (0, 31, 32, 63, 64, 79)] == [
        "fight",
        "fight",
        "boss",
        "boss",
        "joint",
        "joint",
    ]
    with pytest.raises(ValueError):
        phase("delayed", 80)
    item = {"clear": 1, "joy": 0.5, "hit": 45, "absorbed": 4, "value": 0.9}
    assert local(item, "delayed") == local(item, "flat") == 0.55
    assert local(item, "immediate") == pytest.approx(0.9)
    assert (
        local({**item, "hit": 0, "absorbed": 0, "hp": 1, "size": 13}, "delayed") == 0.55
    )
    with pytest.raises(ValueError):
        local(item, "win")
    data = {"won": 0, "joy": 0.7, "acts": 1, "cleared": 4}
    assert reward(data, "fight") == reward(data, "boss") == 0.6
    assert reward(data, "joint") == 0.35
    assert reward(data, "win") == 0


def test_late_transfer_separated_from_play_intensity():
    events = [
        ["play", 2, "Y", False],
        ["draw", 1, "X", False],
        ["finish", 2],
        *attack(1, "X")[1:],
    ]
    b = {**battle(events), "boss": "test", "room": "elite", "cleared": True}
    g = {"bosses": {"0": b}, "removals": 0}
    assert facts(g)["productive"] == 1
    for i, event in b["events"]:
        if i:
            event[0] = 9
    stat = timing(b)
    assert stat["linked_only_after_8"] == stat["extra_only_after_8"] == 1
    assert facts(g)["productive"] == 0
    assert facts(g)["elite_clear"] == 1
    assert timing(battle(attack()))["linked"] == 0


def test_conflict_uses_same_slate():
    menu = [1, 4, [[17, 5], [17, 2], [18, 0]], 1, 33]
    scores = [33, [], [0, 2, 0], [2, 1, 0], [], [2, 3, 0]]
    state = {"picks": [menu], "kg": [scores]}
    assert conflict(state) == {"at": 33, "act": 1, "n": 3, "raw": 0, "plus": 1}
    scores[-1] = scores[3]
    assert conflict(state) is None
    menu[-1] = 2
    with pytest.raises(ValueError):
        conflict(state)


def test_no_overlap():
    assert len(set(TEST)) == 1000 and len(SUBSET) == 128
    assert not set(TEST).intersection(
        [*PRIOR, *range(119100000, 119100640), *range(119006000, 119006128)]
    )


@pytest.mark.skipif(
    not BIN.exists() or not PRE.exists(), reason="requires local export"
)
def test_factual_coverage():
    row = replay(("pre", "Ironclad", 119303001))
    counts = row["encounters"]
    kinds = ("weak", "monster", "elite", "boss")
    assert sum(counts[k] for k in kinds) == row["fights"]
    assert sum(counts["won_" + k] for k in kinds) == row["cleared"]
    assert 0 <= row["productive"] <= row["links3"] <= 1
    assert row["conflict"] and POLICIES["pre"] == PRE


def test_release_stats():
    p = Path("results/graph29.json")
    if not p.exists():
        pytest.skip("not published")
    main = json.loads(p.read_text())
    hz = json.loads(Path("results/graph29-horizon.json").read_text())
    probes = json.loads(Path("results/graph29-transfer.json").read_text())
    for k in ARMS:
        assert len(main["history"][k]) == 5
        assert main["locks"][k] == hz[k]["lock"] == probes["locks"][k]
        for h, row in main["cells"][k].items():
            assert row["runs"] == 1000
            assert row["high"] <= row["wins"] <= row["act2"] <= row["act1"]
            assert probes[h]["draft"][k]["count"] > 0
            assert hz[k][h]["fights"] >= 128
    for k in ("delayed", "win"):
        panel = json.loads(Path(f"results/graph29-conflict-{k}.json").read_text())
        assert panel["lock"] == main["locks"][k]
        for cell in panel["cells"].values():
            assert cell["n"] % 2 == 0 and cell.get("branches", 0) >= 8 * cell["n"]


def test_usage_starts_after_draft(monkeypatch):
    import g29_usage as use

    monkeypatch.setattr(use, "vocab", lambda: {3: (None, "A_CARD")})
    game = {
        "bosses": {"0": battle(attack()), "1": battle(attack(2, "B"))},
        "picks": [[1, 1, [[17, 3], [18, 0]], 0, 12]],
        "completed": [1],
    }
    assert use.extract(game) == {"A": {"picked", "later_fight"}}
    game["bosses"]["1"] = battle(
        [["play", 2, "B", False], ["draw", 1, "A", False], ["finish", 2], *attack()[1:]]
    )
    assert {"transfer", "play", "draw", "contributed"} <= use.extract(game)["A"]
    game["completed"] = [2]
    assert use.extract(game) == {"A": {"picked"}}


def test_usage_release():
    root = Path("results/graph29-usage.json")
    if not root.exists():
        pytest.skip("unpublished")
    results = json.loads(Path("results/graph29.json").read_text())
    data = json.loads(root.read_text())["cells"]
    for key in ARMS:
        assert data[key]["lock"] == results["locks"][key]
        for hero in ("Silent", "Ironclad"):
            for card, counts in data[key][hero].items():
                assert (
                    counts.get("transfer", 0)
                    <= counts.get("contributed", 0)
                    <= counts.get("play", 0)
                )
                assert (
                    counts.get("repeat", 0)
                    <= counts.get("play", 0)
                    <= counts.get("later_fight", 0)
                    <= counts["picked"]
                )
                assert counts["picked"] <= results["cells"][key][hero]["picks"][card][0]
