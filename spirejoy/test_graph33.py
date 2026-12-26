"""Check objectives, split hygiene and published comparisons without local game data."""

import json
from pathlib import Path

import numpy as np
import pytest

from g33_confirm import CONFIRM
from g33_design import ARMS, BASE, FIXED, STEPS, SUBSET, TEST
from g33_eval import CROSS, hits


def load(extra=""):
    return json.loads(Path(f"results/graph33{extra}.json").read_text())


def test_gradient_reaches_rare_action_without_padding_or_score_gradient():
    torch = pytest.importorskip("torch")
    from g33_ranking import pair_cost

    scores = torch.tensor([[0.0, 1.0, 8.0]], requires_grad=True)
    logits = torch.tensor([[0.0, -110.0, 100.0]], requires_grad=True)
    mask = torch.tensor([[True, True, False]])
    loss = pair_cost(logits, scores, mask)
    loss.sum().backward()
    assert scores.grad is None
    assert logits.grad.tolist() == [[1.0, -1.0, 0.0]]
    assert loss.item() == pytest.approx(110.0)
    assert torch.equal(pair_cost(logits, 2 * scores, mask), 2 * loss)
    assert pair_cost(logits, scores * 0, mask).item() == 0
    assert pair_cost(logits, scores, ~mask).item() == 0


def test_pair_orientation_permutations_and_symmetric_control():
    torch = pytest.importorskip("torch")
    from g33_ranking import pair_cost

    x = torch.tensor([[3.0, 1.0, 0.0]])
    z = torch.tensor([[1.0, 0.5, 0.0]])
    mask = torch.ones_like(x, dtype=torch.bool)
    assert pair_cost(x, z, mask) < pair_cost(x, -z, mask)
    assert torch.allclose(pair_cost(x, z, mask, True), pair_cost(x, -z, mask, True))
    assert torch.allclose(pair_cost(x, z, mask), pair_cost(x.flip(1), z.flip(1), mask))


def test_confirmation_is_independent_of_selection():
    pytest.importorskip("torch")
    from g33_noise import pick

    scores = np.zeros((5, 3, 4))
    scores[:3, 2, 0] = 1
    low = np.array([False, False, True])
    assert pick(scores, 3, low) == 2
    scores[3:, 0, 0] = 100
    assert pick(scores, 3, low) == 2
    scores[1, 1, 0] = 1
    assert pick(scores, 3, low) is None
    assert pick(scores, 1, low) == 2
    assert pick(scores, 1, ~low) is None


def test_disjoint_openings():
    blocks = [set(TEST), set(range(BASE, BASE + STEPS * 8)), set(FIXED), set(CONFIRM)]
    assert len(set.union(*blocks)) == sum(map(len, blocks))
    assert set(SUBSET) < set(TEST) and len(set(SUBSET)) == 192
    assert len(set(TEST)) == 1000


def test_empty_activity_is_not_a_burst():
    assert hits({"events": []}) == 0


def test_same_parent_and_no_updates_from_all_zero_rewards():
    data = load()
    parent = json.loads(Path("results/graph32-origin.json").read_text())["arms"][
        "bridge"
    ]["output"]
    assert data["win_equal_pre"]
    assert data["locks"]["win"]["model"] == parent
    for k in ARMS:
        train = data["training"][k]
        assert train["protocol"]["start"] == parent
        assert train["protocol"]["steps"] == STEPS
        assert (sum(b["steps"] for b in train["blocks"]) == 0) == (k == "win")
        for r in data["cells"][k].values():
            assert r["capped"] == 0 and r["wins"] <= r["act2"] <= r["act1"] <= data["n"]
            assert sum(r["stop"].values()) == 1000
    for key, (build, combat) in CROSS.items():
        assert data["locks"][key]["model"] == dict(
            data["locks"][build]["model"],
            combat=data["locks"][combat]["model"]["combat"],
        )


def test_repeat_evidence():
    fixed, confirm = load("-fixed"), load("-confirm")
    for h in ("Ironclad", "Silent"):
        assert fixed[h]["panels"]["menus"] == len(FIXED)
        assert confirm[h]["menus"] == len(CONFIRM)
        assert (
            0 < confirm[h]["agreement"]["selected"] <= confirm[h]["single"]["selected"]
        )
        assert fixed[h]["actors"]["win"] == fixed[h]["actors"]["pre"]
    case = load("-example")
    assert case["parent"] == fixed["models"]["pre"]
    for m in case["menus"]:
        assert sum(x["factual"] for x in m["options"]) == 1
        for x in m["options"]:
            assert (
                x["won"]
                <= x["act2"]
                <= x["act1"]
                <= x["boss"]
                <= x["attempts"]
                == case["repeats"]
            )


def test_case_scores_match_training_and_paired_differences():
    data = load("-example")
    for m in data["menus"]:
        (original,) = [v for v in m["options"] if v["factual"]]
        for v in m["options"]:
            n = v["attempts"]
            actual = (
                0.5 * v["joy"]
                + (0.5 * v["won"] + 0.15 * v["elite"] + 0.35 * v["act1"]) / n
            )
            assert v["reward"] == pytest.approx(actual)
            for key, (delta, lo, hi) in v["difference_from_factual"].items():
                scale = 1 if key in ("reward", "joy") else n
                assert delta == pytest.approx((v[key] - original[key]) / scale)
                assert lo <= hi
