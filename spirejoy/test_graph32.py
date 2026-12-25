"""Rehearsal and reward invariants, unrelated to card identity."""

import json
from pathlib import Path

import pytest

from g32_eval import CROSS, SUBSET, TEST, jobs
from g32_evidence import receipts
from g32_probe import CHECK, validate
from g32_rollout import BASE, STEPS, centered
from test_graph26 import battle


def test_leave_one_out():
    assert centered([0, 0, 0, 1]) == [-1 / 3, -1 / 3, -1 / 3, 1]
    assert centered([1] * 4) == [0] * 4
    assert sum(centered([1, 1, 0, 0])) == 0
    with pytest.raises(ValueError):
        centered([0])


def test_missed_replay_is_an_error():
    b = {
        "bosses": {
            "2": {"room": "elite", "cleared": True, "events": [1], "observed": [7]}
        },
        "practice": {"2": [[0, 1, True, [1], [7]]]},
    }
    validate(b, 1)
    b["practice"]["2"][0][3] = [2]
    with pytest.raises(ValueError):
        validate(b, 1)
    with pytest.raises(ValueError):
        validate(dict(b, practice={}), 1)


def example():
    return battle(
        [
            ["play", 1, "source", False],
            ["discard", 2, "card"],
            ["finish", 1],
            ["play", 3, "supply", False],
            ["draw", 4, "target", False],
            ["finish", 3],
            ["play", 4, "target", False],
            ["hit", 3, 10, 6, True],
            ["finish", 4],
        ]
    ) | {"cleared": True}


def test_timeline_excludes_order_swaps_and_empty_shuffles():
    b = example()
    assert receipts(b)["effective"] == 1
    b["events"][8][1][3][3] = 10
    assert receipts(b)["used"] == 1 and receipts(b)["effective"] == 0
    b = example()
    rows = b["events"]
    rows[5][1][3], rows[2][1][3] = rows[2][1][3], rows[5][1][3]
    assert receipts(b)["later"] == 0
    b = example()
    for _, x in b["events"][4:]:
        x[0] = 2
    assert receipts(b)["effective"] == 0
    b = example()
    b["events"][5][1][3][-1] = True
    assert receipts(b)["later"] == 0


def test_milestone_credit_on_all_options_and_no_mutation():
    pytest.importorskip("torch")
    from g32_train import bridge
    from joyrm.scratch27 import reward

    x = {"joy": 0.4, "won": 0, "cleared": 7, "acts": 0, "elite": 0}
    y = {**x, "elite": 1, "acts": 1, "hp": 2, "size": 999}
    g, rows = bridge([(x, [{"branches": [x, y]}])])[0]
    z = rows[0]["branches"][1]
    assert reward(g, "joint") == 0.2 and reward(z, "joint") == 0.7
    assert x["joy"] == y["joy"] == 0.4


def test_graph_scaling_separate_from_policy():
    torch = pytest.importorskip("torch")
    from g32_fixed import draft

    raw = torch.tensor([1.5, 0.0])
    prior = torch.tensor([0.0, 1.0])
    r = draft(raw, raw, prior, True)
    assert (
        r["conflicts"] == r["high"] == r["deployed"] == 1
        and not r["bare"]
        and not r["normal"]
    )
    assert draft(raw, raw, prior, False)["deployed"] == 0


def test_nonoverlapping_openings():
    assert len(TEST) == len(set(TEST)) == 1000
    assert not set(TEST).intersection(
        set(CHECK)
        | set(range(BASE, BASE + STEPS * 8))
        | set(range(122020000, 122020128))
    )
    assert len(SUBSET) == 128
    assert all(len(jobs(k)) == 256 for k in CROSS)


def test_published_results():
    f = Path("results/graph32.json")
    if not f.exists():
        pytest.skip("run report first")
    results = json.loads(f.read_text())
    for k, v in results["cells"].items():
        for row in v.values():
            assert row["runs"] == (128 if k in CROSS else 1000)
            assert row["high"] <= row["wins"]
            assert row["wins"] or row["conditional"] is None
    for k, parent in CROSS.items():
        for name in ("build", "combat"):
            assert (
                results["locks"][k]["model"][name]
                == results["locks"][parent]["model"][name]
            )
    for k, x in results["training"].items():
        assert sum(r["winning_options"] for r in x["blocks"]) >= 0
        assert max(r["maxerr"] for r in x["blocks"]) <= 5e-4
        assert len(x["blocks"]) == 4
        if k in ("win", "joint"):
            assert all(not r["extra"] for r in x["blocks"])


def test_recorded_random_start_and_self_play_handoffs():
    f = Path("results/graph32-origin.json")
    if not f.exists():
        pytest.skip("run the provenance check first")
    rec = json.loads(f.read_text())
    for t in ("combat", "build"):
        assert rec["root"][t] == rec["strict_root"][t]
        assert all(x["input"][t] == rec["root"][t] for x in rec["strict"])
        stamp = rec["root"][t]
        for link in rec["chain"]:
            assert link["input"][t] == stamp
            stamp = link["output"][t]
        assert all(x["input"][t] == stamp for x in rec["arms"].values())
    assert [x["batches"] for x in rec["strict"]] == [32, 64]
    assert sum(x["batches"] for x in rec["chain"]) == 336
    results = json.loads(Path("results/graph32.json").read_text())
    for name, arm in rec["arms"].items():
        assert results["locks"][name]["model"] == arm["output"]


def test_rare_strictly_better_branch_can_have_vanishing_gradient():
    from g32_support import OPENINGS, estimate

    assert not set(OPENINGS).intersection(TEST)
    assert not set(OPENINGS).intersection(CHECK)
    row = estimate([0, 0, -30], [0, 0.1, 0.4], 2)
    assert row["positive"] == row["best"] == row["best_and_low"] == 1
    assert row["skip_mass"] < 1e-10 < row["abs_mass"]
    tied = estimate([0, 0, 0], [0.1, 0.4, 0.4], 2)
    assert tied["best"] == 0 and tied["positive"] == 1
    assert estimate([0, 0, 0], [0, 0, 0], 2)["abs_mass"] == 0


def test_draft_diagnostic_provenance():
    p = Path("results/graph32-support.json")
    if not p.exists():
        pytest.skip("run the independent diagnostic first")
    recorded = json.loads(p.read_text())
    origin = json.loads(Path("results/graph32-origin.json").read_text())
    sources = [*origin["strict"], origin["arms"]["bridge"]]
    for k, row in zip(("half", "fresh", "bridge"), sources, strict=True):
        assert recorded["models"][k] == row["output"]
        for stats in recorded[k].values():
            assert stats["menus"] + stats.get("no_menu", 0) == 256
            assert stats.get("best_and_low", 0) <= stats["best"] <= stats["positive"]
            assert 0 <= stats["skip_mass"] <= stats["abs_mass"]
