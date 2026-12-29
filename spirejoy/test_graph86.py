"""Isolation, reproducibility, and handling unknown or contradictory outcomes."""

import gzip
import json
from pathlib import Path

import pytest


def test_only_two_combat_entrances_change():
    from g85_play import TEST as old
    from g86_bank import starts
    from g86_fights import LIMIT, START
    from g86_play import ARMS, PRE, TEST
    from g86_schedule import curriculum

    plan = curriculum()
    ref = json.loads(gzip.decompress(Path("results/graph82-plan.json.gz").read_bytes()))
    assert plan[:PRE] == ref[:PRE]
    held = (
        set(TEST) | set(range(START, START + LIMIT)) | set(range(213700000, 213700128))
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


def test_first_fight_menu_does_not_use_any_outcome():
    from g86_schedule import entrance

    x = {
        "gates": [
            [0, 1, 1, None, None],
            [1, 1, 2, 0, "elite"],
            [3, 2, 16, 1, "monster"],
        ],
        "actions": [[8, 1, 2], [1, 0, 1], [2, 1, 2], [1, 0, 1], [1, 0, 4]],
    }
    for win in (True, False):
        assert entrance(dict(x, won=win), 1) == 2
        assert entrance(dict(x, won=win), 2) == 4
    x["actions"][2][-1] = 1
    assert entrance(x, 1) is None


def test_missing_and_capped_streams_abstain():
    pytest.importorskip("torch")
    from g86_collect import battle_label
    from g86_policy import differences

    a = {"bosses": {"0": {"cleared": False}, "1": {"cleared": True}}}
    assert battle_label(a, 0) == 0 and battle_label(a, 1) == 1
    assert battle_label(a, 2) is None
    assert battle_label({**a, "cap": ["turns"]}, 0) is None
    assert differences([(None, 0, 1), (1, 1, 1), (0, 0, 0)]) is None
    with pytest.raises(ValueError):
        differences([(2, 0, 1)])


def test_pair_scale_polarity_padding_and_replica_disagreement():
    torch = pytest.importorskip("torch")
    from g86_policy import differences, pair_loss

    m = differences([(1, 0, 0), (0, 1, 0), (1, 1, 1)])
    assert torch.equal(m, torch.tensor([[0, 0.25, 0.25], [0.25, 0, 0.25], [0, 0, 0]]))
    padded = torch.zeros((2, 3, 3))
    padded[0] = m
    padded[1, :2, :2] = differences([(1, 0)])
    z = torch.zeros((2, 3), requires_grad=True)
    loss = pair_loss(z, padded)
    torch.testing.assert_close(loss, torch.tensor(2.0).log())
    loss.backward()
    assert z.grad[0, 0] == z.grad[0, 1] < 0 and z.grad[0, 2] > 0
    assert z.grad[1, 0] < 0 < z.grad[1, 1] and z.grad[1, 2] == 0


def test_skip_is_an_option_and_factual_draft_stream_excluded():
    torch = pytest.importorskip("torch")
    from g86_policy import labels

    def branch(values):
        return {"streams": [{"next_clear": x} for x in values]}

    row = {
        "dtype": 10,
        "cls_kind": [17, 17, 18],
        "n_classes": 3,
        "is_combat": False,
        "edge": [1, 2, 3],
        "branches": [
            branch([1, 0, 0, 1]),
            branch([1, 0, 1, 1]),
            branch([0, 1, None, 1]),
        ],
    }
    jobs = [({"hero": "Silent", "kind": "early"}, [row])]
    groups, counts = labels(jobs)
    ((r, w),) = groups["draft"]
    assert "edge" not in r and "branches" not in r
    assert torch.equal(w[2], torch.tensor([0.5, 0.5, 0]))
    assert counts["Silent/early"]["missing"] == 1
    row["branches"].pop()
    with pytest.raises(ValueError):
        labels(jobs)


def test_refund_spending_separate_from_realized_block(monkeypatch):
    import g86_proof
    from joyrm.realized import Play

    a = Play(0, 1, 5, "source", False, 0)
    b = Play(1, 1, 6, "discarded", True, 0, source=0)
    b.events["gain"].append((2, ["gain", 2]))
    c = Play(3, 1, 7, "payer", False, 2)
    events = {2: [1, 2, 0, ["gain", 2]], 4: [1, 0, 0, ["incoming", 2]]}
    monkeypatch.setattr(
        g86_proof, "timeline", lambda _: (events.items(), {0: a, 1: b, 3: c})
    )
    entries = []
    monkeypatch.setattr(g86_proof, "raw", lambda *_: {"ledger": entries})

    def flags():
        return g86_proof.refund_flags({"events": []})

    assert flags() == {"empty_refund"}
    c.funds = {1}
    assert flags() == {"empty_refund", "empty_spent"}
    entries.append((4, 3, 2))
    assert flags() == {"empty_refund", "empty_spent", "empty_paid", "empty_incoming"}
    events[2][1] = 3
    assert not flags()


def test_transfer_ties_reversals_and_menu_weight():
    import numpy as np

    from g86_signal import sign_transfer

    assert sign_transfer(np.array([[1, 1], [0, 0]])) is None
    np.testing.assert_allclose(
        sign_transfer(np.array([[1, 0], [1, 0]])), [1, 1, 1, 0, 0]
    )
    np.testing.assert_allclose(
        sign_transfer(np.array([[0, 1], [1, 0]])), [1, -1, 0, 1, 0]
    )
    np.testing.assert_allclose(
        sign_transfer(np.array([[0, 1], [1, 1]])), [1, 0, 0, 0, 1]
    )


def test_heldout_panels_and_conclusions():
    from g86_fights import LIMIT, PANEL, START
    from g86_play import TEST
    from v8_collect import digest

    if not Path("results/graph86-elite.json").exists():
        pytest.skip("optional supplementary diagnostic")
    primary = json.loads(PANEL.read_text())
    additional = json.loads(Path("results/graph86-elite.json").read_text())
    signal = json.loads(Path("results/graph86-signal.json").read_text())
    assert additional["fights"] == signal["fights"] == digest(PANEL)
    assert additional["actor"] == primary["actor"]
    for h, groups in primary["heroes"].items():
        seen = set()
        more = additional["heroes"][h]
        for name, rows in groups.items():
            c = more["reference"][name]
            assert c["clear"] == signal["heroes"][h][name]["clear"]
            assert sum(c[t] for t in ("all_pass", "all_fail", "mixed_draw_only")) + c[
                "clear"
            ]["live"] == len(rows["valid"])
            for menu in rows["valid"]:
                s = int(Path(menu["file"]).stem.split("-")[-1])
                assert START <= s < START + LIMIT and s not in seen
                seen.add(s)
        for sample in more["sample"]:
            s = int(Path(sample["file"]).stem.split("-")[-1])
            assert s not in seen and s in TEST
            seen.add(s)


def test_all_heldout_records_and_graph_pairing():
    from g86_play import ARMS, NEW
    from v8_collect import digest

    report = Path("results/graph86.json")
    if not report.exists():
        pytest.skip("requires G86 evaluation")
    d = json.loads(report.read_text())
    audit = Path("results/graph86-audit.json")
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


def test_ordinal_deck_size_requires_both_heroes_still_in_act_one():
    from g86_picks import common_size

    def run(opening, acts, n):
        return {
            "hero": "Silent",
            "opening": opening,
            "picks": [[t] for t in acts],
            "context57": [[0, list(range(n))] for _ in acts],
        }

    a = [run(i, [1] * 8, 20) for i in (1, 2, 3)]
    b = [run(1, [1] * 8, 18), run(2, [1] * 4, 8), run(3, [1] * 4 + [2] * 5, 30)]
    for size in common_size(a, b).values():
        assert size["n"] == 1 and size["diff"] == [2.0, 2.0, 2.0]
    with pytest.raises(ValueError):
        common_size(a, b[::-1])
