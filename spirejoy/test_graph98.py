"""Regression tests for duplicate inputs and matched combat practice."""

import json
from pathlib import Path

import numpy as np
import pytest


def test_arm_controls():
    from g97_play import TEST as old
    from g98_play import ARMS, NAV, NEW, PAIRS, TEST, corrected

    assert len(TEST) == len(set(TEST)) == 1000 and not set(TEST) & set(old)
    assert all(a in ARMS and b in ARMS for a, b in PAIRS)
    assert {NAV[k] for k in NEW} == {("terminal", "9,15")}
    for a, b in (("terminal", "patched"), ("fixed", "revert")):
        assert ARMS[a] == ARMS[b]
        assert corrected(a) != corrected(b)
    assert all(corrected(k) for k in ("off", "boost", "full_net", "fixed_net"))
    assert ARMS["off"].graph == 0 and ARMS["boost"].graph == 4


@pytest.mark.parametrize("n", [2, 3, 5])
def test_known_offers_only(n):
    pytest.importorskip("torch")
    from g98_audit import repaired, verify_counts

    r = {
        "cont": np.zeros((n + 2, 210), np.float16),
        "cat": np.zeros((n + 2, 32), int),
        "pool_tok": np.array([0, 0, 0, 1]),
        "pool_vid": np.array([25, 27, 9, 31]),
        "pool_w": np.array([2, 1, 1, 4]),
        "dtype": 10,
        "is_combat": False,
        "sec": np.array([27, 28] + [32] * n),
        "cls_kind": np.array([17] * (n - 1) + [18]),
        "cls_tok": np.arange(2, n + 2),
    }
    r["cat"][2:, 17] = [25, 9, 31, 27][: n - 1] + [27]
    out = repaired(r)
    assert not r["cont"].any()
    assert out["cont"][2, 169] == np.float16(0.4)
    assert out["cont"][-1, 169] == 0
    assert np.count_nonzero(out["cont"]) == 1 + (n == 5)
    assert verify_counts(out, True)["mismatch"] == 0
    with pytest.raises(ValueError):
        verify_counts(r, True)


def test_pair_ranking_no_capped_data_or_action_bias():
    torch = pytest.importorskip("torch")
    from g86_policy import pair_loss
    from g98_fights import outcomes
    from g98_train import weights

    x = np.zeros((3, 3, 3))
    x[:, :, 2] = 1
    assert not weights(x).any()
    x[:, 0, 0] = 1
    x[:, 1, 1] = 1
    x[0, 2] = [1, 1, 0]
    x[0, 0, :2] = 0
    t = weights(x)
    assert t[0, 1] == t[1, 0] == 0
    assert float(t[1, 2]) == pytest.approx(1 / 6)
    u = outcomes({"returns": x, "n_classes": 3})
    np.testing.assert_allclose(u[:, 2], [0.5, 0.5, 0])
    z = torch.tensor([[0.1, 0.3, 0.7]], requires_grad=True)
    perm = [2, 0, 1]
    assert torch.allclose(pair_loss(z, t), pair_loss(z[:, perm], weights(x[:, perm])))
    pair_loss(z, t).backward()
    assert z.grad[0, 2] > 0 and z.grad[0, 0] < 0
    x[:, 1, 2] = 0
    assert weights(x) is None and outcomes({"returns": x, "n_classes": 3}) is None


def test_funding_counts_once_per_gain_play():
    from g98_cases import funding
    from joyrm.realized import Play

    p = Play(1, 1, 1, "any", False, 0)
    p.events["gain"].append((2, ["gain", 2]))
    q = Play(3, 1, 3, "a", False, 1, funds={1})
    r = Play(4, 1, 4, "b", False, 1, funds={1})
    plays = {n.i: n for n in (p, q, r)}
    assert funding(plays, {3, 4}) == {
        "manual_gain": 1,
        "manual_funded": 1,
        "manual_multiple": 1,
        "manual_hit": 1,
    }
    q.auto = True
    r.turn = 2
    assert funding(plays, {3, 4})["manual_funded"] == 0


def test_public_coverage_and_lineage():
    from g98_play import ARMS, NEW
    from v8_collect import digest

    root = Path(__file__).parent / "results"
    report = json.loads((root / "graph98.json").read_text())
    from g98_stages import ARMS as STAGES

    assert set(report["locks"]) == set(ARMS) | set(STAGES)
    assert report["lineage"]["same_initial_replay"]
    assert report["lineage"]["recreated_tensors"] > 0
    assert report["lineage"]["binary"]["pre"]["steps"] == 0
    assert report["lineage"]["practice"]["pre"]["steps"] > 0
    assert report["fights"] == digest(root / "graph98-fights.json")
    fights = json.loads((root / "graph98-fights.json").read_text())
    for h in ("Ironclad", "Silent"):
        for a in ("1", "2"):
            data = fights["heroes"][h][a]
            assert data["train"]["menus"] == 216 and data["hold"]["menus"] == 72
            for part in ("train", "hold"):
                assert data[part]["rollouts"] == 3 * data[part]["arms"]
        for k in (*ARMS, *STAGES):
            assert report[h]["cells"][k]["n"] == 1000
    for k in NEW:
        info = report["training"][k]
        assert info["updates"] == 24
        assert info["extra_steps"] == (192 if k in ("early", "full") else 0)
        if k != "terminal":
            assert info["copies"]["mismatch"] == 0


def test_choices_use_only_other_streams():
    pytest.importorskip("torch")
    from g98_fights import replay_gap

    y = np.ones((3, 2, 3))
    y[:2, 1, :2] = 0
    y[2, 0, :2] = 0
    # Two tied selections (0.5 each), third picks the losing action.
    row = {"opening": 1, "returns": y}
    v = replay_gap([row])
    assert v["mean"]["joint"] == pytest.approx([1 / 3, 1 / 3])
    assert v["mean"]["uniform"] == [0.5, 0.5]
    y[0, 0, 2] = 0
    assert replay_gap([row])["menus"] == 0


def test_paired_prefix_stops_on_first_action_difference():
    pytest.importorskip("torch")
    from g98_report import prefix

    def game(i):
        return {
            "hero": "Silent",
            "opening": 3,
            "picks": [
                [2, 1, [[17, 2], [18, 0]], i, 7],
                [3, 1, [[17, 9 + i], [18, 0]], 0, 8],
            ],
            "context57": [[7, ["A"], [i, 1 - i]], [8, ["A"], [0, 1]]],
            "act1": 1 - i,
            "floor": 15,
            "won": False,
            "complete_j": 0.2,
        }

    a, b = game(0), game(1)
    v = prefix([a], [b])
    assert v["menus"] == v["top_flip"] == v["diverged"] == v["act1_delta"] == 1
    b["picks"][0][0] = 1
    with pytest.raises(ValueError):
        prefix([a], [b])


def test_stop_vs_uniform_excludes_factual_stream():
    from g98_skip import differences

    values = np.zeros((4, 3, 6))
    values[0, 0, 1] = 1
    values[1:, 1, 1] = 0.2
    values[1:, 2, 1] = 0.3
    row = {"values": values.tolist(), "kinds": [17, 17, 18]}
    np.testing.assert_allclose(differences(row)[:, 1], 0.2)
    row["values"] = values[0].tolist()
    np.testing.assert_allclose(differences(row)[:, 1], -0.5)
    row["kinds"] = [17, 17, 17]
    assert differences(row) is None
