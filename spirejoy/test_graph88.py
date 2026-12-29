"""Guard the matched experiment, semantic isolation and missing-outcome handling."""

import json
from pathlib import Path

import numpy as np
import pytest


def test_nested_no_reuse():
    from g88_bank import subset

    r = list(range(3072))
    for width in (2, 8):
        seen = set()
        for i in range(64):
            rows = subset(r, width, i)
            assert len(rows) == 6 * width
            assert all(sum(x % 6 == j for x in rows) == width for j in range(6))
            assert seen.isdisjoint(rows)
            assert rows[:12] == subset(r, 2, i)
            seen.update(rows)
        assert len(seen) == 384 * width
    with pytest.raises(ValueError):
        subset(r, 8, 64)


def test_position_uses_no_future_outcomes():
    from g88_bank import position

    a = {
        "opening": 0,
        "gates": [[0, 1, 0, 0, "boss"], [5, 1, 0, 1, "monster"]],
        "actions": [[1, 0, 2], [1, 0, 1], [2, 1, 3], [4, 1, 2], [1, 1, 2], [1, 0, 3]],
    }
    assert position(a, "boss") == 4
    a["actions"][4][1] = 0
    assert position(a, "boss") == 4
    a["opening"] = 2
    assert position(a, "boss") is None


def test_observations_hold_out_both_heroes():
    from g86_bank import starts
    from g87_play import TEST as prev
    from g87_schedule import curriculum
    from g88_fights import LIMIT, START
    from g88_panel import COUNT
    from g88_panel import START as PANEL
    from g88_play import ARMS, TEST

    held = (
        set(TEST) | set(range(START, START + LIMIT)) | set(range(PANEL, PANEL + COUNT))
    )
    assert len(held) == 1000 + LIMIT + COUNT
    assert held.isdisjoint(s for _, s in starts())
    assert held.isdisjoint(x[1] for b in curriculum() for x in b)
    assert held.isdisjoint(prev)
    assert ARMS["off"] == ARMS["full"]._replace(graph=0)
    assert ARMS["boost"] == ARMS["full"]._replace(graph=4)


def test_training_examples_ignore_policy_labels(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    import g88_policy as policy

    monkeypatch.setattr(policy, "ROOT", tmp_path)
    r = {"status": "live", "opening": 1, "results": [0, 1, 1], "at": 17, "n": 3}
    for i in (0, 1):
        np.savez(
            tmp_path / "1.npz",
            a=i,
            logits=np.array([i, 2 * i, 3 * i]),
            index=17,
            n_classes=3,
            is_combat=True,
        )
        row, w = policy.example(r)
        assert row["a"] == 0 and not row["logits"].any()
        assert torch.equal(
            w, torch.tensor([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.5, 0.0, 0.0]])
        )
    assert policy.example(dict(r, status="won", results=[1, 1, 1])) is None
    assert policy.example(dict(r, status="unknown", results=[0, 1, None])) is None
    with pytest.raises(ValueError):
        policy.example(dict(r, status="lost"))


def test_spare_energy_needs_real_spending(monkeypatch):
    import g88_chain as c
    from joyrm.realized import Play

    auto = Play(2, 1, 5, "A", True, 0, source=0)
    auto.events["gain"].append((3, ["gain", 2]))
    paid = Play(5, 1, 6, "B", False, 1)
    plays = {0: Play(0, 1, 1, "C", False, 0), 2: auto, 5: paid}
    events = [(3, (1, 4, 0, ["gain", 2])), (6, (1, 0, 0, ["hit"]))]
    monkeypatch.setattr(c, "timeline", lambda b: (events, plays))
    monkeypatch.setattr(c, "raw", lambda *args: {"ledger": [(6, 5, 16)]})
    b = {"events": events}
    assert c.effects(b) == {"positive_refund"}
    paid.funds.add(2)
    assert c.effects(b) == {
        "positive_refund",
        "positive_spent",
        "positive_paid",
        "positive_hit",
    }
    paid.turn = 2
    assert c.effects(b) == {"positive_refund"}
    paid.turn = 1
    events[0] = (3, (1, 2, 0, ["gain", 2]))
    assert "empty_paid" in c.effects(b)


def test_all_heldout_records_and_graph_pairing():
    from g88_play import ARMS, NEW
    from v8_collect import digest

    report = Path("results/graph88.json")
    if not report.exists():
        pytest.skip("requires G88 evaluation")
    d = json.loads(report.read_text())
    audit = Path("results/graph88-audit.json")
    assert digest(audit) == d["audit"]
    p = json.loads(audit.read_text())
    assert set(d["cells"]) == set(d["files"]) == set(ARMS)
    for k in NEW:
        m = d["training"][k]
        assert m["maxerr"] < 5e-4
        assert m["weights"]["0"] == d["training"]["binary"]["weights"]["0"]
        assert m["weights"]["64"] == d["training"]["full"]["weights"]["64"]
        assert ("practice" in m) == (k == "full")
        stats = m["availability"]["bank/lead88"]
        assert stats["menus"] == (768 if k == "broad" else 3072)
        if k == "full":
            assert stats["informative"] == m["practice"]["count"]
        assert m["phases"]["joint"]["pairs"] == 1024
        assert m["phases"]["joint"]["used_drafts"] == 640
    for h in ("Silent", "Ironclad"):
        for k in ARMS:
            x = d["cells"][k][h]
            assert x["runs"] == 1000 and x["wins"] >= d["threshold70"][k][h]
            if not x["wins"]:
                assert x["conditional"] is None
        for key in ("full-off", "boost-full"):
            delta = p["heroes"][h]["fresh"]["changes"][key]["skip"]
            assert max(abs(x) for x in delta["interval"]) < 2e-6


def test_skip_excludes_its_own_probability():
    pytest.importorskip("torch")
    from g88_restraint import contrast

    m = [True, False, True]
    y = np.zeros((2, 3, 9))
    y[:, 1, 1] = 0.8
    y[:, 2, 1] = 1
    for p in ([0.4, 0.2, 0.4], [0.1, 0.8, 0.1]):
        q = contrast(np.array(p), m, y)
        assert q["negative"] and not q["positive"]
        assert q["take_minus_skip"] == pytest.approx(-0.15)
        assert q["skip_if_negative"] == p[1]
    y[0, 1, 1] = 0.4
    q = contrast(np.array(p), m, y)
    assert not q["positive"] and not q["negative"]
    assert q["skip_if_negative"] is None
