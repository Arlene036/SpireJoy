"""Guard archived evaluation and distinguish draft, play, and human judgments."""

import json
from pathlib import Path

import pytest

from v2_env import DEV as OLD_DEV
from v2_env import ROOT, load
from v2_env import TEST as OLD_TEST
from v2_signal import V
from v3_data import DEV, TEST, D
from v3_report import report, summary


def test_panels():
    assert len(set(DEV)) == 16 and len(set(TEST)) == 32
    assert not set(DEV) & set(TEST)
    assert not set(DEV + TEST) & set(OLD_DEV + OLD_TEST)


def test_play_after_pick_only():
    k = next(i for i, v in V.items() if v == ("card", "MASTER_PLANNER"))
    p = {
        "type": 10,
        "act": 1,
        "selected": 0,
        "kinds": [17],
        "indices": [2],
        "tokens": [[2, 32, k]],
        "seen": 1,
    }
    play = [1, "boss", 1, 0, "MASTER_PLANNER", 0, "play", 10, 3]
    d = {"path": [p], "trace": [play], "outcome": "won", "deck": []}
    r = summary([d], "Silent")
    assert r["human_joy"] is None
    assert r["cards"]["MASTER_PLANNER"]["won_boss"] == 0
    d["trace"].append(play)
    assert summary([d], "Silent")["cards"]["MASTER_PLANNER"]["won_boss"] == 1


def test_frozen_summary():
    if not (D / "credit-test.json").exists():
        pytest.skip("requires paired runs")
    assert report("credit", "test") == json.loads((D / "credit-test.json").read_text())


def test_distilled_fallback_and_no_retrieval():
    pytest.importorskip("torch")
    if not (D / "distill.pt").exists():
        pytest.skip("requires model")
    from v3_ablation import restore_distilled

    agent = restore_distilled()
    assert not agent.memory
    assert agent.fight({"teacher": 1}, None) == 1
    for role in ("Silent", "Ironclad"):
        d = load(ROOT / f"test_blend/{role}-{DEV[0]}.gz")
        j = next(i for i, p in enumerate(d["path"]) if p["type"] == 10)
        p = d["path"][j]
        a = agent.draft(role, p, d["trace"][: p["seen"]], d["path"][:j])
        assert 0 <= a < len(p["actions"]) and "viability" not in p
        json.dumps(p, allow_nan=False)


def test_no_private_fields_in_summary():
    for f in Path("results").glob("*.json"):

        def verify(x):
            if isinstance(x, dict):
                assert not set(x) & {
                    "notes",
                    "ratings",
                    "choices",
                    "feedback",
                    "seed",
                    "trace",
                    "deck",
                }
                for item in x.values():
                    verify(item)
            if isinstance(x, list):
                for item in x:
                    verify(item)

        verify(json.loads(f.read_text()))


def test_confirmation():
    pytest.importorskip("torch")
    if not (D / "upside-confirm.json").exists():
        pytest.skip("requires local confirmation records")
    from v3_confirm import BASE, CAND, CONFIRM

    assert len(set(CONFIRM)) == 32 and not set(CONFIRM) & set(
        DEV + TEST + OLD_DEV + OLD_TEST
    )
    result = report("upside", "confirm", CONFIRM, (BASE, CAND))
    assert result == json.loads((D / "upside-confirm.json").read_text())
    for c, r in result.items():
        assert r["v3"]["retrieval_changes"] == 0
        assert r["v3"]["wins"] - r["v2"]["wins"] == r["gained"] - r["lost"]
        for seed in CONFIRM:
            assert all(
                "viability" not in p for p in load(CAND / f"{c}-{seed}.gz")["path"]
            )


def test_discard_opportunity_is_instance_specific():
    from v3_discard import discard_report

    def step(fight, name=None):
        return [
            fight,
            "boss",
            3,
            80,
            name,
            0,
            "play" if name else "choose",
            20,
            2,
            [],
            31,
        ]

    trace = [step(1), step(1, "MASTER_PLANNER"), step(1), step(1), step(2)]
    menu = {
        "hand": [
            {"name": "DEFEND_SILENT", "granted": True},
            {"name": "DEFEND_SILENT", "granted": False},
        ],
        "choices": [[0], [1]],
        "selected": 1,
    }
    screens = [dict(menu, discard_row=i) for i in (0, 2, 4)]
    screens.insert(2, dict(menu, discard_row=3, choices=[[1]], selected=0))
    [report] = discard_report(trace, screens)
    a, b = report["menus"]
    assert a["eligible_granted"] == ["DEFEND_SILENT"] and not a["selected_granted"]
    assert b["eligible_granted"] == []


def test_paired_results_only_use_matched_wins():
    pytest.importorskip("torch")
    if not (ROOT / "entities.npy").exists():
        pytest.skip("requires model inputs")
    from v3_compare import paired

    small = {"outcome": "won", "deck": [1]}
    big = {"outcome": "won", "deck": [1, 2, 3]}
    lost = {"outcome": "lost", "deck": []}
    r = paired([big, small, lost], [small, lost, big])
    assert r["gained"] == r["lost"] == 1
    assert r["shared_wins"] == 1 and r["mean_deck_delta_shared"] == -2
