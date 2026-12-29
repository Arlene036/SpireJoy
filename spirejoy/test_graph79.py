"""Isolation of the scratch arms, route intervention and paired return checks."""

import json
from collections import Counter

import numpy as np
import pytest


def test_paired_train_schedule(monkeypatch, tmp_path):
    import g79_schedule as s
    from g79_play import KEYS, PRE, STEPS, TEST
    from g79_route import OPENINGS

    f = tmp_path / "p"
    f.write_text(json.dumps([[] for _ in range(PRE)]))
    monkeypatch.setattr(s, "PLAN", f)
    plan = s.curriculum("strict")
    assert all(s.curriculum(k) == plan for k in KEYS)
    seen = set()
    streams = set()
    for i in range(PRE, STEPS):
        jobs = s.tasks("full", tmp_path, plan, i)
        assert len(jobs) == 32
        for h in ("Silent", "Ironclad"):
            assert Counter(t[6] for t in jobs[::2] if t[1] == h) == {
                "map": 2,
                "rest": 1,
                "combat": 2,
                "draft": 3,
            }
        for a, b in zip(jobs[::2], jobs[1::2], strict=True):
            assert a[:3] == b[:3] and a[6:] == b[6:]
            assert not a[4] and not b[4] and a[5] and b[5] is None
            assert a[2] not in seen
            seen.add(a[2])
            streams.update((a[3], b[3]))
    assert len(seen) == 1024 and len(streams) == 2048
    assert seen.isdisjoint(TEST) and seen.isdisjoint(OPENINGS)


def test_terminal_target_and_replication():
    pytest.importorskip("torch")
    from g73_policy import value
    from g79_policy import training_data

    x = {"won": 0, "acts": 1, "joy": 0.7, "cleared": 10}
    y = {"won": 1, "acts": 2, "joy": 0.1, "cleared": 18}
    b = {"won": 0.5, "acts": 1.5, "joy": 0.4, "cleared": 14, "streams": [x, y]}
    original = [(x, [{"branches": [b]}])]
    for k in ("strict", "win"):
        assert training_data(original, k) is original
    for k in ("bare", "full"):
        [(root, rows)] = training_data(original, k)
        v = rows[0]["branches"][0]
        assert value(root, "full") == pytest.approx(0.85)
        assert value(v, "full") == pytest.approx(1.2)
        assert [value(a, "full") for a in v["streams"]] == pytest.approx([0.85, 1.55])
    assert value(b, "full") == pytest.approx(0.45)
    assert value(b, "win") == 0.5
    with pytest.raises(ValueError):
        training_data(original, "unknown")


def test_gradient_sensitivity():
    pytest.importorskip("torch")
    from g79_report import credit_effect

    # Same final victory and J, different act survival.
    v = np.zeros((2, 3, 6))
    v[:, 0, 2] = 1
    assert credit_effect([1, 0, 2], v, "strict")["joint_l1"] == 0
    score = credit_effect([1, 0, 2], v, "full")
    assert score["w_sensitive"] == 0 and score["a_sensitive"] == 1
    assert score["a_shift_l1"] == score["joint_l1"] > 0


def test_reject_incomplete_menu():
    pytest.importorskip("torch")
    from g79_policy import audit

    x = {
        "hero": "Silent",
        "opening": 0,
        "kind": "map",
        "restart": 0,
        "cap": 0,
        "branch_cap": 0,
        "won": 0,
        "acts": 0,
    }
    m = {"n_classes": 2, "dtype": 9, "branches": [dict(x, streams=[x])]}
    data = [(x, [m]), (x, [])]
    with pytest.raises(ValueError):
        audit(data)
    m["branches"].append(dict(x, acts=1, streams=[dict(x, acts=1)]))
    assert audit(data)["Silent/map"]["act_diff"] == 1
    m["branches"][0]["streams"].append(x)
    with pytest.raises(ValueError):
        audit(data)


def test_single_route_contrast():
    from g79_route import summarize

    a, b = np.array([0.75, 0.25]), np.array([0.25, 0.75])
    q = np.array([[1, 0.1], [0, 0.5]])
    d = summarize({"full": [a], "strict": [b], "base": [a], "win": [b]}, [q])
    v = d["differences"]["full-strict"]
    assert v["pass1"][0] == 0.5
    assert v["joy"][0] == pytest.approx(-0.2)
    assert d["differences"]["full-base"]["tv"][0] == 0


def test_checkpoint_free_learner(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    import g79_schedule as s
    from g79_fresh import schedule

    plan = schedule()
    assert len(plan) == 128
    assert len({(h, start) for b in plan for h, start, *_ in b}) == 2048
    assert all(not v[3] for b in plan for v in b)
    f = tmp_path / "plan"
    f.write_text(json.dumps(plan[:64]))
    monkeypatch.setattr(s, "PLAN", f)
    assert plan == s.curriculum("strict")
    from g79_train import birth

    def fail(*args, **kwargs):
        raise AssertionError("unwanted checkpoint read")

    monkeypatch.setattr(torch, "load", fail)
    a = birth("strict")
    b = birth("bare")
    assert a.edges.abs().sum() > 0 and b.edges.abs().sum() == 0
    assert all(
        torch.equal(v, b.state_dict()[k])
        for k, v in a.state_dict().items()
        if k != "edges"
    )
