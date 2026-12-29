"""Training starts, credit, legal alternatives and control conditions."""

import numpy as np
import pytest


def test_held_out():
    from g81_bank import FIRST, N
    from g81_panel import COUNT, START
    from g81_play import ARMS, TEST, folder

    assert len(set(TEST)) == len(TEST) == 1000
    assert not set(TEST).intersection(range(START, START + COUNT))
    assert not set(TEST).intersection(range(FIRST, FIRST + 2 * N))
    assert folder(ARMS["full"]) == folder(ARMS["off"]) == folder(ARMS["boost"])
    assert {a.horizon for a in ARMS.values()} == {"block"}
    assert folder(ARMS["bare"]) != folder(ARMS["off"])


def test_windows_and_tasks():
    pytest.importorskip("torch")
    from g81_schedule import PRE, targets, tasks

    actions = [[9, 0, 2], [10, 1, 3], [1, 0, 3]] * 3
    gates = [
        [0, 1, 1, None, None],
        [2, 1, 16, 0, "boss"],
        [3, 2, 20, None, None],
        [5, 2, 31, 1, "boss"],
        [6, 3, 40, None, None],
        [8, 3, 45, 2, "boss"],
    ]

    def make(s, w):
        return {
            "hero": "Silent",
            "opening": s,
            "best": {"actions": actions, "gates": gates, "won": w},
        }

    a = targets([make(1, 0), make(2, 1)], "Silent")
    assert {k: len(v) for k, v in a.items()} == {
        "early": 2,
        "middle": 2,
        "late": 64,
        "boss": 64,
    }
    assert all(t[4] == 2 for k in ("late", "boss") for t in a[k][::2])
    assert all(t[2] == 7 for t in a["late"])
    assert all(t[2] == 8 for t in a["boss"])
    assert len(targets([make(1, 0)], "Silent")["boss"]) == 64
    b = [["Silent", 1, "late", actions[:7], "10"]]
    left, right = tasks("full", None, [[]] * PRE + [b], PRE)
    assert left[3] != right[3] and left[4] == right[4] == actions[:7]
    assert left[5] == "10" and right[5] is None
    with pytest.raises(ValueError):
        tasks("full", None, [b], 0)


def test_restored_legal_sweep():
    pytest.importorskip("torch")
    from g81_policy import audit

    s = {
        "hero": "Silent",
        "opening": 0,
        "restart": 10,
        "kind": "late",
        "won": 0,
        "acts": 2,
        "cap": 0,
        "branch_cap": 0,
    }
    arm = {"streams": [{"won": 1}, {"won": 0}], "won": 0.5, "acts": 2}
    row = {"dtype": 10, "branches": [arm] * 3, "n_classes": 3}
    pair = [(s, [row]), (s, [])]
    assert audit(pair)["Silent/late"]["attempts"] == 6
    with pytest.raises(ValueError):
        audit([(s, []), (s, [])])
    with pytest.raises(ValueError):
        audit([(s, [row]), (s, [row])])
    row["branches"].pop()
    with pytest.raises(ValueError):
        audit(pair)


def test_restored_repeat():
    from g81_repeat import measure

    x = np.zeros((2, 3, 6))
    x[:, 0, 0] = 1
    row = {"phase": "late", "kinds": [17, 17, 18], "options": 3, "values": x}
    r = measure(row)
    assert 0 < r[1, 0] == pytest.approx(r[1, 1])
    x[1, :, 0] = [0, 1, 0]
    assert measure(row)[1, 0] < 0
    with pytest.raises(ValueError):
        measure(dict(row, phase="boss"))


def test_handoff_is_earlier_than_action():
    from g81_handoff import cuts

    path = {
        "actions": [[1, 0, 2]] * 3
        + [[10, 0, 2], [10, 0, 1], [10, 1, 2]]
        + [[1, 0, 2]] * 2,
        "gates": [[j, 1, 1, 1, "boss"] for j in (0, 1, 6, 7)],
    }
    assert list(cuts(path).values()) == [1, 3, 5, 6, 7]


def test_selfplay_starts():
    import gzip
    import json
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from g81_play import PRE, STEPS, TEST
    from v8_collect import digest

    data = gzip.decompress(Path("results/graph81-plan.json.gz").read_bytes())
    doc = json.loads(Path("results/graph81-pool.json").read_text())
    with TemporaryDirectory() as d:
        p = Path(d) / "plan"
        p.write_bytes(data)
        assert digest(p) == doc["files"]["runs/g81/plan.json"]
    plan = json.loads(data)
    assert len(plan) == STEPS and all(len(b) == 16 for b in plan)
    assert set(TEST).isdisjoint(x[1] for b in plan for x in b)
    first = {x[1] for b in plan[:PRE] for x in b}
    assert first.isdisjoint(x[1] for b in plan[PRE:] for x in b)
    assert not any(x[3] for b in plan[:PRE] for x in b)
    for b in plan[PRE:]:
        for h in doc["heroes"]:
            by_h = [x for x in b if x[0] == h]
            assert len(by_h) == 8
            assert sum(x[4] == "10" for x in by_h) == 5
            assert {x[2] for x in by_h if x[3]} == {"early", "middle", "late", "boss"}


def test_distinct_positions_and_two_streams():
    from g81_repeat import independent

    x = np.zeros((2, 3, 6))
    x[0, 0, 0] = 1
    a = {"values": x, "opening": 9, "at": 13, "options": 3}
    assert independent([a, a])["agree"] == 0
    b = dict(a, values=x.copy())
    b["values"][1, 0, 0] = 1
    d = independent([a, b, b, dict(b, at=16)])
    assert [
        d[k]
        for k in (
            "changes",
            "changing_positions",
            "changing_starts",
            "agree",
            "agree_positions",
        )
    ] == [4, 2, 1, 3, 2]


def test_swap_preserves_both_build_paths_and_graph():
    # Represents the two stage boundary conditions, independent of run artifacts.
    from unittest.mock import patch

    from g81_play import settings
    from g81_swap import hybrid

    a = ("Silent", 987)
    for key, x, y in (("build", "strict", "base"), ("combat", "base", "strict")):
        with patch("g81_swap.digest", return_value="same"):
            cmd, env = hybrid(key, *a)
        left, leftenv = settings(x, *a)
        right, _ = settings(y, *a)
        assert env == leftenv
        assert cmd[1] == cmd[-1] == left[1] and cmd[2] == right[2]
