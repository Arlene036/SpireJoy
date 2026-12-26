"""Verify independence, held-out transfer and the frozen draft control."""

import json
from pathlib import Path

import pytest

from g42_bank import FIRST, N
from g42_config import BASE, STARTS, STEPS, TEST, practice, private
from g42_drill import targets
from g42_late import pairs


def test_separate_training_sets_and_control():
    from g42_eval import POLICIES, jobs

    assert len(TEST) == len(set(TEST)) == 1000
    assert (
        len(
            set(range(FIRST, FIRST + N))
            | set(range(BASE, BASE + STARTS * STEPS))
            | set(TEST)
        )
        == N + STARTS * STEPS + 1000
    )
    for k in POLICIES:
        assert [r[1:] for r in jobs(k)] == [r[1:] for r in jobs("strict42")]
    assert practice("joint") and practice("combat")
    assert not practice("win") and not practice("base")
    with pytest.raises(ValueError):
        practice("unexpected")


def test_boss_ranks_only_for_complete_failure():
    assert targets([0, 0, 0], [10, 20, 35]) == [-0.5, 0, 0.5]
    assert targets([0, 0], [7, 7]) == [0, 0]
    assert targets([0, 1], [999, 3]) == [0, 1]
    assert targets([1, 1], [400, 2]) == [1, 1]


def test_suffix_alignment_and_no_prefix_loss():
    p = {
        "hero": "h",
        "opening": 1,
        "stream": 1,
        "cut": 12,
        "joy": 0.6,
        "cap": False,
        "cleared": 3,
        "acts": 1,
        "won": 0,
    }
    q = dict(p, stream=2)
    r = {"bosses": {"1": {"act": 1}}, "picks": [[1, 1]]}

    def sample(t, u):
        return t, [{"is_combat": True}], u

    episodes, info = pairs(
        [sample(p, r), sample(q, dict(r, picks=r["picks"] + [[2, 20]]))], 0
    )
    assert info["rows"] == 2 and info["paths"] == 2
    assert episodes[0][0]["joy"] == p["joy"]
    for x, y in (
        (p, r),
        (dict(q, cut=13), r),
        (q, dict(r, picks=[])),
        (dict(q, opening=5), r),
    ):
        with pytest.raises(ValueError, match="suffix mismatch"):
            pairs([sample(p, r), sample(x, y)], 1)
    assert pairs([sample(p, r), sample(dict(q, cap=True), r)], 1) == (
        [],
        {"excluded": 2},
    )


def test_only_combat_block_norm_and_readout():
    for label in (
        "build.0",
        "base.embed.weight",
        "edges",
        "base.head_ooc.out",
        "base.blocks.0.weight",
        "norm.weight",
    ):
        assert not private(label)
    for label in (
        "base.blocks.1.weight",
        "base.norm.weight",
        "base.head_combat.weight",
    ):
        assert private(label)
    pytest.importorskip("torch")
    from g26_eval import HEROES
    from g41_resume import make
    from g42_train import practice_jobs

    net, _ = make()
    assert sum(p.numel() for k, p in net.named_parameters() if private(k)) == 15009
    data = {h: {"boss": [5, 8], "late": [15]} for h in HEROES}
    bosses, late = practice_jobs(data, Path("x"), 1)
    assert {b[2] for b in bosses} == {8}
    assert [v[3] for v in late] == [3, 4, 3, 4]


def test_parent_and_two_stage_provenance():
    main = json.loads(Path("results/graph42.json").read_text())
    fixed = json.loads(Path("results/graph42-fixed.json").read_text())
    previous = json.loads(Path("results/graph40-restart.json").read_text())
    assert fixed["learned"] == 209810
    assert fixed["init"] == 401729
    entries = main["locks"]
    assert len({v["model"]["edges"] for v in entries.values()}) == 1
    for k, old in (("random42", "random40"), ("joy42", "joy40"), ("strict42", "two40")):
        assert entries[k]["model"] == previous["locks"][old]["model"]
    assert (
        entries["parent42"]["model"]["build"] == entries["combat42"]["model"]["build"]
    )
    for arm, details in main["train"].items():
        t = details["totals"]
        assert details["protocol"]["start"] == entries["parent42"]["model"]
        assert t["maxerr"] <= 5e-4
        assert 0 < t["sweeps"] <= 2 * STEPS * STARTS and t["options"] >= t["sweeps"]
        if practice(arm):
            assert t["late"]["paths"] == 4 * STEPS
            assert t["drills"]["attempts"] == 12 * STEPS
    assert set(main["train"]["combat"]["parameters"]) == {"combat"}
    for d in main["cells"].values():
        for h in d.values():
            assert h["runs"] == 1000
            assert 0 <= h["high"] <= h["wins"] <= h["act2"] <= h["act1"] <= 1000


def test_heldout_replay_counts():
    audit = json.loads(Path("results/graph42-receipts.json").read_text())
    challenge = json.loads(Path("results/graph42-challenge.json").read_text())
    for hero, n in (("Ironclad", 80), ("Silent", 50)):
        assert challenge[hero]["boss"]["openings"] == n
        for c in challenge[hero].values():
            assert c["attempts"] == 6 * c["openings"]
    for k in audit:
        t = audit[k]["Silent"]
        assert (
            0
            <= t["paid_guard"]
            <= t["settled"]
            <= t["used"]
            <= t["refill"]
            <= t["trigger"]
            <= t["n"]
        )
        assert t["paid_guard"] <= t["paid_block"]


def test_draft_proxy_is_scored_on_disjoint_streams():
    import numpy as np

    from g42_signal import signal

    v = np.zeros((4, 2, 7))
    v[:, :, 2] = [[1, 0], [0, 1], [1, 0], [0, 1]]
    t = signal(v)
    assert t["same_J"] == 0.5 and t["other_J"] == pytest.approx(-1 / 6)
    v[:, :, 2] = 1
    v[:, 0, 6] = 12
    t = signal(v)
    assert t["other_floor"] == 0 and t["other_J"] == 0
    with pytest.raises(ValueError):
        signal(v[:-1])


def test_recovery_verifies_prefix_and_rejects_mismatched_openings(
    tmp_path, monkeypatch
):
    import g42_recover as recover
    from g26_eval import encode

    key = "test42"
    dest = tmp_path / "test42.jsonl"
    jobs = [(key, "Ironclad", i) for i in range(3)]
    rows = [{"hero": h, "opening": s, "cap": 0} for _, h, s in jobs]
    header = {"tag": "demo"}
    monkeypatch.setattr(recover, "OUT", tmp_path)
    monkeypatch.setattr(recover, "POLICIES", {key: tmp_path})
    monkeypatch.setattr(recover, "REGISTRY", {})
    monkeypatch.setattr(recover, "file", lambda k: dest)
    monkeypatch.setattr(recover, "lock", lambda k: header)
    monkeypatch.setattr(recover, "jobs", lambda k: jobs)
    monkeypatch.setattr(recover, "replay", lambda job: rows[job[2]])
    monkeypatch.setattr(recover, "read", lambda k: dest.read_text())
    backup = dest.with_suffix(".partial")
    backup.write_text(encode(header) + "\n" + encode(rows[1]) + "\n")
    with pytest.raises(ValueError, match="job order"):
        recover.resume(key, 1)
    backup.write_text(encode(header) + "\n" + encode(dict(rows[0], cap=1)) + "\n")
    with pytest.raises(ValueError, match="do not replay"):
        recover.resume(key, 1)
    assert recover.REGISTRY == {} and not dest.exists()
    prefix = encode(header) + "\n" + encode(rows[0]) + '\n{"unfinished"'
    backup.write_text(prefix)
    recover.resume(key, 1)
    assert list(map(json.loads, dest.read_text().splitlines())) == [header, *rows]
    assert backup.read_text() == prefix and recover.REGISTRY == {}


def test_secondary_inference_controls():
    from g42_probe import fraction

    assert fraction([[1, 2, [[17, 2], [18, 0]], 1, 0], [1, 3, [[17, 2]], 0, 0]]) == 1
    data = json.loads(Path("results/graph42-probe.json").read_text())
    for name in ("strict42", "joint42"):
        for h in ("Ironclad", "Silent"):
            panel = data[name][h]
            assert panel["n"] == 200
            for arm in ("off", "strong", "warm"):
                assert 0 <= panel[arm]["changed"] <= 200
                assert "won" in panel[arm]["delta"]


def test_feedback_scale_matches_the_policy_derivative():
    import numpy as np

    from g42_feedback import gradients

    def softmax(z):
        a = np.exp(z - z.max())
        return a / a.sum()

    z = np.array([-5.0, 0.0, 2.0])
    q = np.array([0.43, 0.38, 0.40])
    direct = gradients(q, softmax(z))
    eps = 1e-5
    finite = [
        (softmax(z + x * eps) @ q - softmax(z - x * eps) @ q) / (2 * eps)
        for x in np.eye(3)
    ]
    assert np.allclose(direct, finite, atol=1e-9)
    assert np.isclose(direct.sum(), 0)
    assert direct[0] > 0
    assert gradients(q, softmax(z - [10, 0, 0]))[0] < direct[0] * 1e-3
