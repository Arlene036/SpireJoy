"""Isolation, reproducibility, and handling unknown or contradictory outcomes."""

import gzip
import json
from pathlib import Path

import pytest


def test_only_two_combat_entrances_change():
    from g86_bank import starts
    from g86_play import TEST as old
    from g87_fights import LIMIT, START
    from g87_play import ARMS, PRE, TEST
    from g87_schedule import curriculum

    plan = curriculum()
    ref = json.loads(gzip.decompress(Path("results/graph82-plan.json.gz").read_bytes()))
    assert plan[:PRE] == ref[:PRE]
    held = (
        set(TEST) | set(range(START, START + LIMIT)) | set(range(215700000, 215700128))
    )
    assert len(held) == 1000 + LIMIT + 128
    assert held.isdisjoint(old)
    assert held.isdisjoint(x[1] for b in plan for x in b)
    reserved = set(starts())
    assert held.isdisjoint(s for _, s in reserved)
    seen = set()
    for a, b in zip(plan[PRE:], ref[PRE:], strict=True):
        assert len(a) == 16
        assert sum(bool(x[3]) for x in a) == 10
        for new, prior in zip(a, b, strict=True):
            if new[2] not in ("lead1", "lead2"):
                assert new == prior
            else:
                assert new[2] == prior[2] and new[0] == prior[0]
                assert new[3] and new[4] == prior[4] == "1,2"
                assert (new[0], new[1]) in reserved and new[1] not in seen
                seen.add(new[1])
    assert len(seen) == 256
    assert ARMS["off"] == ARMS["full"]._replace(graph=0)
    assert ARMS["boost"] == ARMS["full"]._replace(graph=4)


def test_all_heldout_records_and_graph_pairing():
    from g87_play import ARMS, NEW
    from v8_collect import digest

    report = Path("results/graph87.json")
    if not report.exists():
        pytest.skip("requires G87 evaluation")
    d = json.loads(report.read_text())
    audit = Path("results/graph87-audit.json")
    assert digest(audit) == d["audit"]
    p = json.loads(audit.read_text())
    assert set(d["cells"]) == set(d["files"]) == set(ARMS)
    for k in NEW:
        m = d["training"][k]
        assert m["maxerr"] < 5e-4
        assert m["weights"]["0"] == d["training"]["binary"]["weights"]["0"]
        if k != "binary":
            assert m["weights"]["64"] == d["training"]["full"]["weights"]["64"]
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


def test_seventh_choice_does_not_peek_ahead():
    from g87_schedule import entrance

    choices = [[1, 0, 1]] + [[2, 0, 3]] * 6 + [[1, 1, 2]]
    r = {
        "gates": [
            [i * 8, 2, i, i, room]
            for i, room in enumerate(["monster", "elite", "monster", "monster"])
        ],
        "actions": choices * 4,
    }
    assert entrance(r, 2) == 15
    assert entrance(r, 2, True) == 31
    assert entrance(r, 1) is None
    assert (
        entrance({**r, "gates": r["gates"][:2], "actions": r["actions"][:15]}, 2)
        is None
    )
    assert (
        entrance(
            {**r, "gates": r["gates"][:2], "actions": r["actions"][:16], "won": True}, 2
        )
        == 15
    )


def test_four_paired_trials_cancel_instead_of_counting_both_sides():
    torch = pytest.importorskip("torch")
    from g87_policy import weights

    assert weights([[1, 0], [0, 1], [1, 1], [0, 0]]) is None
    assert weights([[None, 0], [0, None]]) is None
    w = weights([[1, 0, 0], [1, 0, 1], [0, 1, 0], [1, 1, None]])
    assert torch.allclose(
        w, torch.tensor([[0.0, 0.5, 0.5], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    )
    assert torch.allclose(w, weights([[0, 1, 0], [1, 0, 1], [1, 0, 0]]))
    with pytest.raises(ValueError):
        weights([[1, -1]])


def test_compare_only_on_another_stream():
    pytest.importorskip("torch")
    import numpy as np

    from g87_audit import transfer_pair

    assert transfer_pair(np.array([[1, 0], [0, 1]])) == 0
    assert transfer_pair(np.array([[0, 1], [0, 1]])) == 1
    assert transfer_pair(np.array([[1, 1], [1, 0]])) == 0.75
    with pytest.raises(ValueError):
        transfer_pair(np.array([[1, 1]]))


def test_shield_top_up_is_unknown_even_if_everything_was_spent():
    from g87_trace import bounds

    seq = [
        (244, [10, 0, 5, ["play", 14, "A", True, 0]]),
        (245, [10, 0, 10, ["block", 5]]),
        (246, [10, 0, 10, ["finish", 14, "A"]]),
        (250, [10, 0, 14, ["flash", "B"]]),
        (254, [10, 0, 0, ["incoming", 14]]),
    ]
    x = bounds(seq, 1)
    assert x["unlogged_gain"] == 4 and x["observed_spend"] == 14
    assert x["additive_lower"] == x["possible_upper"] == 5
    seq[3] = (250, [10, 0, 2, ["flash", "C"]])
    seq[4] = (254, [10, 0, 0, ["incoming", 2]])
    x = bounds(seq, 1)
    assert x["additive_lower"] == 0 and x["possible_upper"] == 2
    seq[4][1][0] = 11
    with pytest.raises(ValueError):
        bounds(seq, 1)


def test_reuse_must_be_effective_same_instance_in_one_turn(monkeypatch):
    import g87_trace as audit

    monkeypatch.setattr(audit, "window", lambda *args: 4)

    def trial(uid, draw, damage=10, turn=1):
        def play(k):
            return ["play", k, "B", False, 0]

        events = [
            ["begin"],
            ["play", 1, "A", False, 0],
            ["burn", 2, "C"],
            ["finish", 1, "A"],
            play(3),
            ["hit", 7, 100, 90, True],
            ["finish", 3, "B"],
        ]
        if draw:
            events.append(["draw", uid, "B", False])
        j = len(events)
        events.extend(
            [play(uid), ["hit", 7, 90, 90 - damage, True], ["finish", uid, "B"]]
        )
        return audit.reuse(
            {
                "original": [1, 5],
                "boss": "synthetic",
                "events": [
                    [i, [1 if i < j else turn, 3, 0, a]] for i, a in enumerate(events)
                ],
            }
        )

    assert trial(3, True)["with_draw"] == 1
    assert trial(3, False)["no_draw_record"] == 1
    assert trial(4, False)["same_name"] == 1 and trial(4, False)["same_uid"] == 0
    assert trial(3, True, damage=0)["same_name"] == 0
    assert trial(3, True, turn=2)["same_name"] == 0


def test_crossgrade_preserves_all_legal_ties():
    import numpy as np

    from g87_signal import crossgrade

    y = np.zeros((2, 2, 6), float)
    y[0, 0, 0] = 1
    y[1, 1, 0] = 1
    r = crossgrade(y)
    assert r["clear_to_clear"] == -0.5
    assert r["terminal_to_clear"] == 0
    assert r["terminal_to_terminal"] == 0
    y[0, :, :] = np.nan
    with pytest.raises(ValueError):
        crossgrade(y)


def test_transfer_excludes_the_correct_action_search_bonus():
    p = Path("results/graph87-evolution.json")
    if not p.exists():
        pytest.skip("requires final checkpoints")
    d = json.loads(p.read_text())
    actors = d["actors"]
    assert actors["middle"]["64"] == actors["full"]["64"]
    assert actors["binary"]["0"] == actors["full"]["0"]
    groups = d["strata"]
    assert groups["all"]["n"] == sum(v["n"] for k, v in groups.items() if k != "all")
    for v in groups.values():
        a = v["relative_to_uniform"]
        assert a["full"]["0"] == a["binary"]["0"] == a["middle"]["0"]
        assert a["full"]["64"] == a["middle"]["64"]
