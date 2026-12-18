"""The graph can affect attention and ranking, never the outcome labels."""

import numpy as np
import pytest

from g4_collect import verified
from g4_data import triples
from g4_distill import shuffle
from g4_fit import gap, install, weights
from g4_probe import movement


def test_paired_replays_require_every_branch():
    g = {"won": True}
    menu = [1, 8, [(17, 111), (17, 331), (18, 0)], 1, 3]
    rows = [{"fork": [3, 1, j, a, 3]} for j in range(2) for a in range(3)]
    assert verified(g, menu, [g, *rows]) == rows
    with pytest.raises(ValueError, match="continuation"):
        verified(g, menu, [g, *rows[:-1]])
    with pytest.raises(ValueError, match="unmatched"):
        verified(g, menu, [{}, *rows])


def test_outgoing_only_and_missing():
    rng = np.random.default_rng(1)
    deck = {"A": 5, "B": 6}
    offers = [("D", 7), ("C", 8)]
    links = {"A": {"C", "D"}, "B": {"D"}, "C": {"B"}}
    ((positions, pair),) = triples(deck, offers, links, rng)
    assert positions[:3] == (8, 5, 6)
    assert set(positions[3:]) == {5, 6}
    assert pair == ("A", "C")
    assert not list(triples({"A": 5}, offers, links, rng))


def test_permutation_preserves_scores_and_skip():
    k = np.array([0.1, 0.7, 0.4, 0.0])
    a = shuffle(k, np.array([17, 17, 17, 18]), np.random.default_rng(102))
    assert sorted(k) == sorted(a) and a[-1] == 0
    assert list(k) == [0.1, 0.7, 0.4, 0.0]


def test_separate_skip_and_between_card_switches():
    a = np.eye(4)[[0, 0, 1, 3]]
    b = np.eye(4)[[1, 3, 0, 1]]
    m = movement(a, b, np.tile([0.3, 0.7, 0, 0], (4, 1)))
    assert [m[k] for k in ("changed", "between", "toward", "away", "skip_delta")] == [
        4,
        2,
        1,
        1,
        0,
    ]


def test_only_first_q_and_k_projections_change():
    torch = pytest.importorskip("torch")
    block = torch.nn.Module()
    block.heads = 2
    block.qkv = torch.nn.Linear(4, 12, bias=False)
    net = torch.nn.Module()
    net.build_last = block
    original = block.qkv.weight.detach().clone()
    w = weights(block)
    assert w.is_leaf and w.shape == (2, 2, 4)
    install(net, w + 1.0)
    idx = (original != block.qkv.weight).any(1).nonzero().flatten().tolist()
    assert idx == [0, 1, 4, 5]
    u = torch.randn(8, 5, 4)
    raw = block.qkv(u).reshape(8, 5, 3, 2, 2)
    q = raw[:, 0, 0, 0]
    k = raw[:, :, 1, 0]
    manual = (q[:, None, :] * k).sum(-1) / 2**0.5
    torch.testing.assert_close(gap(weights(block), u), manual[:, 1] - manual[:, 2])
    torch.testing.assert_close(
        gap(weights(block), u, True), manual[:, 3] - manual[:, 4]
    )


def test_soft_teacher_on_cards_keeps_skip_and_unknown():
    torch = pytest.importorskip("torch")
    from kg_rank import ranked_logits

    b = {
        "route": 0,
        "temp": torch.tensor([1.5, 1.5]),
        "kind": torch.tensor([[17, 17, 18], [17, 17, 18]]),
        "legal": torch.ones(2, 3, dtype=torch.bool),
        "offset": torch.tensor([[0.0, 6.0, 0.0], [0.0, 0.0, 0.0]]),
    }
    z = torch.tensor([[1.0, 0.0, 1.0], [2.0, 3.0, 6.0]])
    y = ranked_logits(z, b)
    torch.testing.assert_close(y.softmax(1)[:, 2], z.softmax(1)[:, 2])
    assert y[0, 1] > y[0, 0]
    torch.testing.assert_close(z[1], y[1])


def test_same_menu_response_cancels_card_intercept():
    from g4_probe import response

    k = np.array([[0.8, 0.3, 0.0, 0.0], [0.0, 0.9, 0.2, 0.0]])
    global_bias = np.broadcast_to([3.0, 4.0, 0.3, 0.4], k.shape)
    groups = [(0, 1, 0, 1)]
    assert response(global_bias, k, groups)["projection"] == pytest.approx(0)
    assert response(global_bias + 6 * k, k, groups)["projection"] == pytest.approx(6)


def test_all_card_pairs_leave_out_skip():
    from g4_evidence import contrast

    y = np.array([[5.0, 6.0], [4.0, 5.0], [4.0, 5.0], [100.0, 200.0]])
    t = np.array([True, True, True, False])
    np.testing.assert_allclose(
        contrast(np.array([0.6, 0.2, 0.2, 0.0]), t, y), [1.0, 1.0]
    )
    assert contrast(np.array([0.5, 0.5, 0.5, 0.0]), t, y) is None


def test_large_dose_preserves_greedy_skip():
    from g4_dose import ranked

    z = np.array([[1.0, 0.0, 2.0, 3.0], [4.0, 1.0, 2.0, 3.0]])
    k = np.array([[0.0, 1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    assert ranked(z, k, 6).tolist() == [3, 1]
