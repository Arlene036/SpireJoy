"""Guard paired outcome direction, menu selection, and training/test separation."""

import numpy as np
import pytest

from g112_bank import SPLIT
from g112_bank import TEST as PREVIOUS
from g113_bank import TEST, pairs, select


def test_test_disjoint():
    assert len(set(TEST)) == len(TEST) == 1000
    assert not set(TEST).intersection(PREVIOUS)
    assert all(not lo <= s < lo + 20000 for lo, _ in SPLIT.values() for s in TEST)


def test_agreement_and_ties():
    a = [[1, 0.3], [0, 0.99], [1, 0.33], [1, 0.4]]
    b = [[1, 0.4], [0, 0.6], [1, 0.36], [1, 0.3]]
    y = np.array([a, b])
    i, j = pairs(y)
    assert list(zip(i, j, strict=True)) == [(0, 1), (2, 1), (3, 1)]
    assert len(pairs(y * 0)[0]) == 0
    y[1, 0] = [0, 0]
    assert list(zip(*pairs(y), strict=True)) == [(2, 1), (3, 0), (3, 1)]


def test_selection_uses_only_pre_action_scores():
    def row(j, x):
        return {
            "is_combat": True,
            "n_classes": 2,
            "index": j,
            "logits": np.array(x, dtype=np.float32) / 0.3,
            "dtype": 1,
            "a": 1,
        }

    rows = [row(8, [0.5, 0]), row(10, [1, 0]), row(11, [1, 0]), row(14, [4, 0])]
    probes = [
        [r["index"], idx, 1, 1, 2, [[24, 0]] * 3, 0, 0]
        for idx, r in zip([9, 9, 9, 12], rows, strict=True)
    ]
    out = select(rows, {"probes51": probes}, 9)
    assert set(out) == {9}
    assert out[9][1]["index"] == 10
    assert out[9][1]["a"] == 0
    with pytest.raises(ValueError, match="missing"):
        select(rows[:2], {"probes51": probes}, 9)


def test_hand_balancing_and_gradient():
    torch = pytest.importorskip("torch")
    from g113_train import ranking

    z = torch.zeros(2, 4, requires_grad=True)
    samples = [
        ({}, torch.tensor([0]), torch.tensor([1])),
        ({}, torch.tensor([0, 0]), torch.tensor([1, 2])),
    ]
    loss = ranking(z, samples)
    assert loss.item() == pytest.approx(np.log(2))
    loss.backward()
    assert z.grad.tolist() == [[-0.25, 0.25, 0, 0], [-0.25, 0.125, 0.125, 0]]
    assert ranking(z - z.grad, samples) < loss


def test_policy_and_outcomes_are_distinct():
    pytest.importorskip("torch")
    from g113_transfer import measures

    y = np.array([[[1, 0.5], [0, 0.5]]] * 2)
    a = measures(np.array([1.0, 0]), y, pairs(y))
    b = measures(np.array([2.0, 0]), y, pairs(y))
    assert a["accuracy"] == b["accuracy"] == a["top_clear"] == 1
    assert a["expected_clear"] < b["expected_clear"] < 1
    assert b["loss"] < a["loss"]


def test_rank_sources_separate_clear_and_joy():
    pytest.importorskip("torch")
    from g113_transfer import strata

    y = np.array(
        [[[1, 1], [0, 0], [1, 0], [1, 0.1]], [[1, 0.8], [0, 0.9], [0, 0.3], [1, 0.2]]]
    )
    masks = strata(y, (np.zeros(3, dtype=int), np.arange(1, 4)), np.array([1, 2, 2, 0]))
    assert masks["joy"].tolist() == [False, False, True]
    assert masks["mixed"].tolist() == [False, True, False]
    assert masks["clear"].tolist() == [True, False, False]
    assert masks["opposed"].tolist() == [True, True, False]


def test_recheck_rejects_one_stream_reversal():
    from g113_repeat_pairs import tally

    y = np.array([[[1.0, 0.9], [1.0, 0.3]]] * 2)
    v = y[:, ::-1].copy()
    a = tally(y, v, np.array([0.1, 0.9]))
    assert a["opposed"]["flipped"] == a["all"]["n"] == 1
    v[0] = y[0]
    b = tally(y, v, np.array([0.1, 0.9]))
    assert b["joy"]["unresolved"] == b["all"]["n"] == 1
    assert b["all"]["flipped"] == 0


def test_scale_preserves_sign_and_raw_loss():
    pytest.importorskip("torch")
    from g113_scale import GRID, profile

    d = np.array([-6.0, 1.0, 3.0])
    assert GRID[0] == 1 and np.all(GRID > 0)
    assert profile(d)[0] == pytest.approx(np.logaddexp(0, -d).mean())
    assert np.all(np.sign(d[:, None] / GRID) == np.sign(d[:, None]))
