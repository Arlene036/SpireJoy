"""Combat-fork regressions, including optional exported-model integration tests."""

import json
from pathlib import Path

import pytest

from g28_build import BIN
from g28_eval import SUBSET, TEST
from g28_rollout import PRE, collect
from joyrm.combat28 import panel, score
from test_graph26 import attack, battle


def test_after_decision_only_and_not_remaining_health_or_card_name():
    events = [*attack(), *attack(2, "B", 8), ["incoming", 7]]
    fight = {**battle(events), "cleared": True, "hp": 15}
    r = score(fight, 1, 5)
    assert r["hit"] == 8 and r["absorbed"] == 7
    assert r["value"] == pytest.approx(0.45 + 0.35 * 15 / 40 + 0.20 * r["joy"])
    assert score({**fight, "hp": 1}, 1, 5) == r
    assert (
        score(
            {
                **battle([*attack(), *attack(2, "C", 8), ["incoming", 7]]),
                "cleared": True,
            },
            1,
            5,
        )
        == r
    )
    assert score(fight, 2, 5)["value"] == pytest.approx(0.45 + 0.20 * r["joy"])
    with pytest.raises(ValueError):
        score(battle(attack()), 1, 1)


def test_no_credit_for_dead_branches_and_reject_wrong_replay():
    f = {**battle(attack()), "cleared": True}
    options = [[0, False, []], [1, True, f["events"][1:]]]
    g = {"bosses": {"3": f}, "combat_panel": [[4, 3, 1, 1, 1, options]]}
    action, alternatives = panel(g)[4]
    assert action == 1 and alternatives[0]["value"] == 0
    assert alternatives[1]["value"] > 0.45
    options[1][1] = False
    with pytest.raises(ValueError, match="replay"):
        panel(g)
    options[1][0] = 2
    with pytest.raises(ValueError, match="misaligned"):
        panel(g)


def test_disjoint_openings_and_block_balance():
    from g27_eval import TEST as prev

    assert len(set(TEST)) == 1000 and len(set(SUBSET)) == 128
    assert not set(TEST).intersection(prev)
    assert not set(TEST).intersection(range(118100000, 118100512))


@pytest.mark.skipif(not BIN.exists() or not PRE.exists(), reason="needs private run")
def test_panel_does_not_change_behavior(tmp_path):
    from g27_rollout import collect as original

    for hero in ["Ironclad", "Silent"]:
        args = (PRE, hero, 117403396, 41)
        prior, old = original(*args, tmp_path / "old", True)
        receipt, rows = collect(*args, tmp_path / "rows", True)
        regular, _ = collect(*args)
        assert receipt == regular == prior
        assert [(r["index"], r["a"]) for r in rows if r["sample"] or "edge" in r] == [
            (r["index"], r["a"]) for r in old
        ]
        forks = [r for r in rows if "tactics" in r]
        assert len(forks) == 2
        assert all(len(r["tactics"]) == r["n_classes"] >= 2 for r in forks)
        assert [r["branches"] for r in rows if "branches" in r] == [
            r["branches"] for r in old if "branches" in r
        ]


def test_published():
    path = Path("results/graph28.json")
    if not path.exists():
        pytest.skip("unpublished")
    report = json.loads(path.read_text())
    audit = json.loads(Path("results/graph28-panel.json").read_text())
    for arm, phases in report["history"].items():
        assert len(phases) == 4
        for i, x in enumerate(phases):
            assert x["practice"] == (arm == "practice" and i < 3)
            assert x["combat"]["actions"] >= 2 * x["combat"]["states"]
            assert x["maxerr"] <= 0.0005
            assert x["options"] >= 2 * x["sweeps"]
        assert audit["locks"][arm] == report["locks"][arm]
        for h, cell in report["cells"][arm].items():
            assert (
                cell["runs"] == 1000
                and cell["high"] <= cell["wins"] <= cell["act2"] <= cell["act1"]
            )
            assert audit["cells"][h]["episodes"] == 128


def test_matched_joy_and_graph_controls():
    folder = Path("results")
    paths = [
        folder / f"graph28{suffix}.json" for suffix in ("", "-joy", "-stages", "-scale")
    ]
    if not all(x.exists() for x in paths):
        pytest.skip("unpublished")
    full, joy, stages, scale = [json.loads(x.read_text()) for x in paths]
    audit = joy["training"]
    assert audit["matched_first_16"] == 16 and audit["matched_midpoint"]
    assert audit["start"] == stages["locks"]["cold"]["model"]
    assert full["locks"]["practice"] == scale["locks"]["practice"]
    for hero in ("Ironclad", "Silent"):
        assert scale["combined"][hero]["practice"] == full["cells"]["practice"][hero]
        assert scale["combined"][hero]["scale-0"]["swaps"] == 0
        for k in ("scale-0", "scale-2"):
            for tower in ("combat", "build"):
                assert (
                    scale["locks"][k]["model"][tower]
                    == full["locks"]["practice"]["model"][tower]
                )
        for cells in (full["cells"], joy["cells"], stages["cells"]):
            for row in cells.values():
                assert row[hero]["runs"] == 1000
                assert (
                    0
                    <= row[hero]["means"]["first_clear"]
                    <= row[hero]["means"]["entered"]
                    <= 1
                )
