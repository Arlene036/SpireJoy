"""Boundary tests for rescoring, graph crossovers and the strict random-start experiment."""

import json
from pathlib import Path

import pytest

from g31_eval import CROSS, SUBSET, TEST, jobs
from g31_metrics import audit
from g31_rollout import BASE, STEPS, recover
from joyrm.scratch27 import reward


def test_only_repeated_disagreements_are_eligible():
    opts = [{"clear": 0}, {"clear": 1}, {"clear": 1}]
    keep, stat = recover(opts, [[True, True, True], [False, True, False]], 0)
    assert keep == [1] and stat["extra_actions"] == 6
    assert not recover(opts, [[True] * 3, [True] * 3], 0)[0]
    assert not recover(opts, [[False] * 3, [True] * 3], 0)[0]
    assert recover(opts[1:], [], 0)[0] == []
    with pytest.raises(ValueError):
        recover(opts, [[False] * 2, [True] * 3], 0)
    with pytest.raises(ValueError):
        recover(opts[1:], [[False] * 2, [True] * 2], 0)


def test_active_card_reuse_and_multiple_hits():
    def play(n):
        return [
            ["play", n, "X", False],
            ["hit", 1, 5, 0, True, ["self"]],
            ["hit", 1, 3, 0, True, ["self"]],
            ["finish", n],
        ]

    def score(n):
        ev = [
            ["play", 2, "Y", False],
            ["burn", 3, "Z"],
            ["finish", 2],
            *play(1),
            ["draw", n, "X", False],
            *play(n),
        ]
        b = {
            "room": "boss",
            "original": [1, 9],
            "zones": [[3, 1, [[1], [2, 4, 5, 6], [7, 8, 9], [], [3]]]],
            "events": [[i, [1, 0, 0, e]] for i, e in enumerate(ev)],
        }
        return audit({"bosses": {"0": b}})

    same, copy = score(1), score(4)
    assert same["cycle_runs"] == same["boss_redraw"] == 1
    assert copy["compressed"] == 1 and copy["cycle_runs"] == 0
    assert same["different_originals_exhausted"] == 1


def test_hinge_and_disjoint_target():
    torch = pytest.importorskip("torch")
    from g31_train import hinge

    z = torch.tensor([[1.0, 0.0, 0.2]], requires_grad=True)
    keep = torch.tensor([[False, True, True]])
    v = hinge(z, z.detach(), keep)
    assert v.item() == pytest.approx(1.3)
    v.backward()
    assert z.grad.tolist() == [[1.0, 0.0, -1.0]]
    with pytest.raises(ValueError):
        hinge(z, z.detach(), ~keep)


def test_pretraining_excludes_w_on_every_branch():
    pytest.importorskip("torch")
    from g31_fresh import suppress_victory

    x = {"joy": 0.4, "won": 1, "cleared": 10, "acts": 2}
    g, rows = suppress_victory([(x, [{"branches": [x]}])])[0]
    assert x["won"] == 1
    assert reward(g, "joint") == reward(rows[0]["branches"][0], "joint") == 0.2
    assert reward(x, "joint") == 0.7


def test_fixed_drafts_separate_graph_from_actor():
    torch = pytest.importorskip("torch")
    from g31_fixed import draft

    original = torch.tensor([1.0, 0.0])
    bonus = torch.tensor([0.0, 1.2])
    d = draft(original + bonus, original, bonus, original)
    assert (
        d["switched"] == d["revert"] == d["conflict"] == 1 and d["learned_choice"] == 0
    )


def test_partitions():
    assert len(set(TEST)) == 1000 and len(set(SUBSET)) == 128
    assert not set(TEST).intersection(range(BASE, BASE + 8 * STEPS))
    assert len(jobs("steady")) == 2000
    assert all(len(jobs(k)) == 256 for k in CROSS)


def test_verified_endpoints():
    path = Path("results/graph31.json")
    if not path.is_file():
        pytest.skip("offline report not built")
    x = json.loads(path.read_text())
    null = json.loads(Path("results/graph31-null.json").read_text())
    assert null["initial"] == x["locks"]["random"]["model"] and null["steps"] == 0
    for k, base in CROSS.items():
        for t in ("build", "combat"):
            assert x["locks"][k]["model"][t] == x["locks"][base]["model"][t]
        assert x["locks"][k]["model"]["edges"] != x["locks"][base]["model"]["edges"]
    for k, heroes in x["cells"].items():
        for row in heroes.values():
            assert row["runs"] == (128 if k in CROSS else 1000)
            if not row["wins"]:
                assert row["conditional"] is None
