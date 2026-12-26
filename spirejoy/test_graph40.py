"""Protocol, symmetry, provenance and independent reruns for scratch-only training."""

import json
from pathlib import Path

import pytest

from g40_bank import FIRST, N
from g40_design import ARMS, BASE, RETEST, STARTS, STEPS, TEST, weight
from g40_late import pairs
from g40_menus import FIXED
from g40_report import select


def test_split_and_schedule():
    splits = [
        TEST,
        RETEST,
        FIXED,
        range(FIRST, FIRST + N),
        range(BASE, BASE + STARTS * STEPS),
        range(130210000, 130210000 + 192 * 8),
    ]
    openings = [s for a in splits for s in a]
    assert len(set(openings)) == len(openings)
    assert weight("win", 1) == 0
    assert [weight("fork", i) for i in (48, 64, 80, 96)] == [1, 0.5, 0, 0]


def test_target_is_symmetric_not_driven_by_names():
    torch = pytest.importorskip("torch")
    from g40_balance import target

    one = {"joy": 0.1, "won": 0, "acts": 0, "cleared": 0}
    two = dict(one, joy=0.5)
    p = target([[one, two, one]] * 3, 0)
    assert p[0] == p[2] < p[1]
    assert torch.equal(p.flip(0), p)
    u = target([[one, one, two]] * 3, 0)
    assert torch.allclose(p[[0, 2, 1]], u)
    assert torch.allclose(target([[two, one]] * 3, 1, True), torch.tensor([0.5, 0.5]))
    assert torch.allclose(target([[one, one]] * 3, 0), torch.tensor([0.5, 0.5]))
    assert target([[one, dict(one, won=1)]] * 3, 0)[1] > 0.9
    with pytest.raises(ValueError):
        target([[one, two], [one], [one, two]], 1)


def test_ce_keeps_a_gradient_at_extremely_small_probability():
    torch = pytest.importorskip("torch")
    from g40_balance import target

    low = {"joy": 0.1, "won": 0, "acts": 0, "cleared": 0}
    p = target([[low, dict(low, joy=0.4)]] * 3, 0)
    z = torch.tensor([1.0, -40.0], requires_grad=True)
    (-p @ z.log_softmax(0)).backward()
    assert z.grad[1] < -0.9


def test_suffix_keeps_only_paired_paths():
    common = {
        "hero": "Silent",
        "opening": 3,
        "cap": 0,
        "joy": 0.3,
        "won": 0,
        "cleared": 2,
        "acts": 0,
        "cut": 99,
    }
    u = {"bosses": {}, "picks": []}
    a = (dict(common, stream=1), [], u)
    b = (dict(common, stream=2), [], u)
    rows, info = pairs([a, b], 0)
    assert len(rows) == info["paths"] == 2
    assert rows[0][0]["joy"] == 0.3
    assert pairs([a, (dict(b[0], cap=1), [], u)], 1) == ([], {"excluded": 2})
    with pytest.raises(ValueError):
        pairs([a, (dict(b[0], cut=98), [], u)], 1)
    with pytest.raises(ValueError):
        pairs([a, (b[0], [], dict(u, picks=[[1, 7]]))], 1)
    with pytest.raises(ValueError):
        pairs([a, a], 1)


def test_primary_prefers_win_and_parent_at_tie():
    cells = {
        k: {"x": {"wins": 0, "act1": 2, "act2": 0, "means": {"guarded": 0.25}}}
        for k in ("pre", *ARMS)
    }
    assert select(cells) == "pre"
    cells["fork"]["x"]["act2"] = 1
    assert select(cells) == "fork"
    cells["flat"]["x"]["wins"] = 1
    assert select(cells) == "flat"


def test_heldout_confirmation_ignores_factual_stream():
    pytest.importorskip("torch")
    from g40_transfer import probe

    def row(a, b):
        return [[0, 0, c, 0, 0, 0, 0] for c in (a, b)]

    m = {
        "logits": [0, -12],
        "n": 2,
        "opts": [[17, 4], [18, 0]],
        "values": [
            row(1, 0),
            row(0.3, 0.8),
            row(0.4, 0.7),
            row(0.8, 0.3),
            row(0.8, 0.3),
        ],
    }
    x = probe(m)
    assert x["rare"] == 1 and not x["rare_repeat"]
    assert x["pick_sign"] > 0 > x["confirm"]
    assert x["rare_value"] < 0


def summary(s):
    p = Path("results/graph40" + s + ".json")
    if not p.exists():
        pytest.skip("results pending")
    return json.loads(p.read_text())


def test_strict_restart_provenance():
    report = summary("-restart")
    stages = report["train"]["fresh"]
    control = report["train"]["victory"]
    assert stages["protocol"]["initial"] == control["protocol"]["initial"]
    assert [x["phase"] for x in stages["blocks"]] == ["pre", "joint", "joint"]
    assert [x["phase"] for x in control["blocks"]] == ["win"] * 3
    if not sum(r["steps"] for r in control["blocks"]):
        assert report["locks"]["random40"]["model"] == control["protocol"]["initial"]
    for data in report["cells"].values():
        assert all(c["runs"] == 2000 for c in data.values())


def test_training_accounting():
    report = summary("")
    assert report["candidate"] == select(report["cells"])
    for k in ARMS:
        train = report["training"][k]
        assert train["protocol"]["start"] == report["locks"]["pre"]["model"]
        for b in train["blocks"]:
            assert b["maxerr"] < 5e-4
            assert b["balance"]["menus"] == b["sweeps"]
            assert b["suffix"]["paths"] + b["suffix"].get("excluded", 0) == 64
    for split in ("cells", "replication"):
        for data in report[split].values():
            for c in data.values():
                assert c["runs"] == 1000
                assert 0 <= c["high"] <= c["wins"] <= c["act2"] <= c["act1"]


def test_fixed_sweep_and_suffix_holdout():
    f = summary("-fixed96")
    exam = summary("-exam")
    t = summary("-transfer")
    for h in ("Ironclad", "Silent"):
        assert 0 < t[h]["menus"] == f[h]["menus"]
        assert t[h]["rare_repeat"] <= t[h]["rare"]
        assert exam[h]["reserved"]["openings"] == 16
        for k in ARMS:
            a = f[h]["actors"][k]["1"]["ablation"]["1-0"]
            assert a["swaps"] <= a["changed"] <= t[h]["menus"]


def test_export_was_built_from_a_new_random_state():
    p = summary("-random")
    training = summary("-restart")
    assert p["init"] == 401729
    assert p["learned"] == 209810
    assert p["initial"] == training["train"]["fresh"]["protocol"]["initial"]
    for key, tab in p["models"].items():
        assert tab["weights"] == training["locks"][key]["model"]
        for hero in ("Ironclad", "Silent"):
            for field in ("on_off", "four_on"):
                assert tab[hero][field]["swaps"] <= tab[hero]["n"]


def test_substitution_preserves_the_graph_and_matches_hero_counts():
    data = summary("-swap")
    assert len({v["model"]["edges"] for v in data["locks"].values()}) == 1
    for hero in ("Ironclad", "Silent"):
        assert data[hero]["n"] == 500
        assert set(data[hero]["means"]) == {
            "pre-pre",
            "fork-pre",
            "pre-fork",
            "fork-fork",
        }
