"""Paired drafts, exploration, graph removal and post-run event validation."""

import json
from pathlib import Path

import numpy as np
import pytest

from g38_design import (
    ARMS,
    BASE,
    RETEST,
    STARTS,
    STEPS,
    TEST,
    assisted,
    ranking,
    temperature,
)
from g38_menus import FIXED
from g38_pairs import comparisons, panel_targets
from g38_receipts import receipts
from test_graph30 import battle, finish, play
from test_graph36 import attack


def test_groups_and_panels():
    assert {k for k in ARMS if ranking(k)} == {"rank", "blend"}
    assert {k for k in ARMS if assisted(k)} == {"course", "blend"}
    for k in ARMS:
        assert (
            temperature(k, 1)
            == temperature(k, 80)
            == (3 if k in ("warm", "rank", "blend") else 1)
        )
        assert temperature(k, 144) == temperature(k, 160) == 1
    assert temperature("rank", 112) == 2
    panels = [set(x) for x in (TEST, RETEST, FIXED, range(BASE, BASE + STEPS * STARTS))]
    assert len(set.union(*panels)) == sum(map(len, panels))


def test_reversed_or_single_stream_does_not_rank():
    assert list(comparisons(np.array([[1, 0], [1, 0], [0, 1]]))) == []
    assert list(comparisons(np.array([[1, 0], [0, 0], [0, 0]]))) == []
    assert list(comparisons(np.array([[0, 1], [0, 0], [0, 1]]))) == [(1, 0, 2 / 3)]
    with pytest.raises(ValueError):
        list(comparisons(np.ones((2, 4))))


def test_all_pairs_no_card_input():
    row = {
        "logits": [-21, 1, 2],
        "trials": [[{"joy": j, "won": 0} for j in (0.9, 0.2, 0.4)] for _ in range(3)],
    }
    samples, labels, stats = panel_targets([({}, [row])], 3)
    assert samples == [row]
    assert labels == [(0, 0, 1, 1.0), (0, 0, 2, 1.0), (0, 2, 1, 1.0)]
    assert stats["rare"] == stats["reversed"] == 2
    assert stats["rare_pair"] > 1e6 * stats["rare_sweep"]
    row["trials"][0][0]["won"] = 1
    row["trials"][0][1]["joy"] = 1
    assert panel_targets([({}, [row])], 1)[1] == labels[:2]


def test_low_probability_gradient_and_temperature():
    torch = pytest.importorskip("torch")
    from g38_train import ranking_loss, scaled

    vals = torch.tensor([[-30.0, 30.0], [2.0, 6.0]], requires_grad=True)
    assert torch.equal(
        scaled(vals, torch.tensor([10, 2]), 3.0),
        torch.tensor([[-10.0, 10.0], [2.0, 6.0]]),
    )
    ranking_loss(vals, [(0, 0, 1, 1.0)]).backward()
    assert vals.grad[0, 0] < -0.49
    assert vals.grad[0, 1] > 0.49
    assert vals.grad[1].abs().sum() == 0


def test_projection_invariant_to_menu_intercept():
    pytest.importorskip("torch")
    from g38_measure import projection

    def rec(v):
        return {
            0: {
                "edge": np.array([0.0, 1.0]),
                "raw": np.array(v),
                "p": np.array([0.2, 0.8]),
            }
        }

    val = projection([rec([10, 9])], [rec([1, 2])])
    assert val["slope"] == [-2.0, -2.0, -2.0]


def test_energy_settlement_requires_a_real_payoff():
    b = battle(
        [
            play(1),
            ["discard", 2, "FAKE"],
            finish(1),
            ["play", 2, "FAKE", True, 0, []],
            ["gain", 1],
            finish(2),
            ["spend", 1],
            *attack(3),
        ]
    )
    b["events"][5][1][1] = 1
    assert {"settled_zero", "settled_hard_win"} <= receipts(b)
    b["events"][-2][1][3][2] = 0
    assert receipts(b) == {"trigger", "refill", "used", "refill_zero"}
    b["events"] = b["events"][:7]
    assert receipts(b) == {"trigger", "refill", "refill_zero"}


def test_one_play_with_three_hits_is_not_three_plays():
    hit = attack(1)[1]
    assert "triple" not in receipts(battle([play(1), hit, hit, hit, finish(1)]))
    assert "free_chain_win" in receipts(battle([*attack(1), *attack(2), *attack(3)]))
    costly = play(1)
    costly[4] = 1
    assert "free_chain" not in receipts(
        battle([costly, hit, finish(1), costly, hit, finish(1), *attack(3)])
    )


def test_report_if_available():
    f = Path("results/graph38.json")
    if not f.exists():
        pytest.skip("no report")
    data = json.loads(f.read_text())
    assert data["n"] == 1000
    assert set(data["replication"]) == set(ARMS)
    assert sum(x["natural_runs"] for x in data["joint_credit"].values()) == 10240
    if not data["joint_credit"]["continued_joint"]["victory_can_contribute"]:
        assert sum(x["natural_victories"] for x in data["joint_credit"].values()) == 0
    assert data["win_equal_pre"] == (data["locks"]["win"] == data["locks"]["pre"])
    for k in ARMS:
        for b in data["training"][k]["blocks"]:
            m = b["pair_stats"]
            assert m.get("rare", 0) + m.get("common", 0) == m.get("pairs", 0)
            assert m.get("menus", 0) == b["sweeps"]


def test_fourth_stream_cannot_select_pairs():
    from g38_reliability import check

    x = np.zeros((5, 2, 7))
    x[1:4, 1, 2] = 0.5
    x[4, 0, 2] = 1.0
    observed = check({"values": x.tolist(), "n": 2})
    assert observed.tolist() == [[0.25, -0.5, 0.0, 1.0, 0.0, 0.0]]
    x[1:4, :, 2] = 0.0
    assert not check({"values": x.tolist(), "n": 2}).size


def test_graph_gap_excludes_skip_and_no_signal():
    from g38_reliability import graph_contrast

    x = np.zeros((5, 3, 7))
    x[1:, 0, 2] = 0.4
    x[1:, 2, 2] = 1.0
    edge = np.zeros((3, 10))
    edge[0, 0] = 1
    m = {
        "values": x.tolist(),
        "opts": [(17, 1), (17, 2), (18, 0)],
        "edge": edge.tolist(),
        "logits": [0.2, 0.0, 2.0],
    }
    result = graph_contrast([m])
    assert result["mean_gap"][0] == pytest.approx(0.2)
    assert result["top_overlaps"] == [0, 1, 1]
    m["edge"][0][0] = 0
    assert graph_contrast([m])["distinct"] == 0


def test_projection_filter_drops_skip():
    pytest.importorskip("torch")
    from g38_graph import card_scores

    m = {"opts": [(17, 1), (17, 2), (18, 0)]}
    policy = {
        0: {
            "raw": np.array([1.0, 2.0, 3.0]),
            "edge": np.array([1.0, 0.0, 0.0]),
            "p": np.array([0.1, 0.3, 0.6]),
        }
    }
    entry = card_scores([m], [policy])[0][0]
    np.testing.assert_allclose(entry["p"], [0.25, 0.75])
    np.testing.assert_allclose(entry["edge"], [1.0, 0.0])
