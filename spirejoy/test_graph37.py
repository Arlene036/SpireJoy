"""Check the stage boundary, complete branches, auxiliary labels and held-out splits."""

import json
from pathlib import Path

import pytest

from g32_rollout import centered
from g37_credit import adjust, prepare, weight
from g37_design import ARMS, BASE, RETEST, STARTS, STEPS, TEST
from g37_menus import FIXED
from g37_report import choose
from joyrm.scratch27 import reward


def outcome(j=0.4, w=0):
    return {"joy": j, "won": w, "cleared": 5, "acts": 1}


def menu():
    return {
        "edge": [],
        "n_classes": 2,
        "a": 1,
        "logits": [0, 0],
        "cls_kind": [13, 18],
        "sample": True,
        "trials": [
            [outcome(a), outcome(b, w)]
            for a, b, w in [(0.3, 0.9, 0), (0, 0, 1), (0, 0.6, 0)]
        ],
    }


def test_joy_remains_independent():
    g = outcome()
    assert reward(adjust(g, 1), "joint") == pytest.approx(0.7)
    assert reward(adjust(g, 0), "joint") == pytest.approx(0.2)
    assert reward(adjust(g, 1), "win") == 0
    assert reward(adjust(dict(g, cleared=15, acts=3), 1), "joint") == pytest.approx(1.2)
    assert g == outcome()
    for k in ARMS:
        w = [weight(k, i) for i in range(1, STEPS + 1)]
        assert w == sorted(w, reverse=True) and not any(w[144:])
        assert w[:96] == [float(k == "course")] * 96
        assert w[119] == (0.5 if k == "course" else 0)


def test_pricing_and_local_credit():
    r = menu()
    tactical = {"sample": False, "tactics": [{"clear": False}, {"clear": True}]}
    run, panels, repeats, stats, price, policy = prepare(
        [(outcome(), [r, tactical], [("fight", 1)], {"boss": 1})], 0
    )
    assert panels == [tactical] and [p["value"] for p in tactical["tactics"]] == [0, 1]
    assert repeats == [("fight", 1)] and stats == {"boss": 1}
    assert policy["p_skip"] == 0.5
    opts = run[0][1][0]["branches"]
    assert price["draws"] == 6 and price["wins"] == 1
    assert [reward(t, "joint") for t in opts] == pytest.approx([0.05, 0.25 + 1 / 6])
    r["trials"][0].pop()
    with pytest.raises(ValueError, match="incomplete"):
        prepare([(outcome(), [r], [], {})], 0)
    assert centered([1, 0, 0, 0]) == pytest.approx([1, -1 / 3, -1 / 3, -1 / 3])
    assert centered([0] * 4) == [0] * 4


def test_separation():
    splits = [TEST, RETEST, FIXED, range(BASE, BASE + STEPS * STARTS)]
    assert sum(map(len, splits)) == len(set().union(*splits))
    assert len(TEST) == len(RETEST) == 1000

    def score(w, b, a, j):
        return {"h": {"wins": w, "act2": b, "act1": a, "means": {"complete_j": j}}}

    assert choose({"x": score(0, 0, 8, 0.9), "y": score(0, 1, 1, 0.1)}) == "y"
    assert choose({"x": score(1, 1, 1, 0.1), "y": score(0, 2, 2, 0.9)}) == "x"


def test_report_if_available():
    path = Path("results/graph37.json")
    if not path.exists():
        return
    r = json.loads(path.read_text())
    assert r["candidate"] == choose({k: r["cells"][k] for k in ARMS})
    for k in ARMS:
        blocks = r["training"][k]["blocks"]
        assert len(blocks) == 10 and blocks[-1]["alpha"] == 0
        assert sum(b["draft"]["draws"] for b in blocks) == 3 * sum(
            b["options"] for b in blocks
        )
        assert r["training"][k]["protocol"]["start"] == r["locks"]["pre"]["model"]


def test_signal_accounting_if_available():
    path = Path("results/graph37.json")
    if not path.exists():
        return
    d = json.loads(path.read_text())["joint_credit"]
    assert not d["pretrain"]["victory_can_contribute"]
    assert sum(c["natural_runs"] for c in d.values()) == 7680
    for phase in ("early_joint", "late_joint"):
        row = d[phase]
        assert row["victory_can_contribute"] == bool(
            row["natural_victories"] + row["all_menu_victories"]
        )
