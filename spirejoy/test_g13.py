"""Boundary tests for paired fork credit, graph interventions and observed energy use."""

import math

import pytest

from g13_fit import CONFIG
from g13_matched import KEY, matched
from g13_probe import scrambled
from g13_rank import contrast, initialize, objective
from g13_run import ARMS, PAIRS, PREVIOUS, TEST, TRAIN
from g13_use import energy_chain


def test_weight_controls_and_fresh_openings():
    assert len(set(TEST)) == 128 and set(TEST).isdisjoint(TRAIN + PREVIOUS)
    for a, b in (
        ("paired", "off"),
        ("amp", "aoff"),
        ("up", "paired"),
        ("boost", "boff"),
    ):
        assert (a, b) in PAIRS and ARMS[a] == ARMS[b]
    assert KEY not in ARMS and KEY not in CONFIG
    with pytest.raises(RuntimeError), matched():
        assert CONFIG[KEY] == CONFIG["binary"]
        raise RuntimeError("abort")
    assert KEY not in ARMS and KEY not in CONFIG


def test_probability_weighted_pairs_keep_lower_choices_and_frozen_odds(monkeypatch):
    t = pytest.importorskip("torch")
    import g13_rank
    import loom_net

    z = t.tensor([[8.0, 0.0, -6.0, -1e7]])
    b = {
        "legal": t.tensor([[True, True, True, False]]),
        "route": 0,
        "pref": t.zeros(1, 4, 4),
    }
    b["pref"][0, 1, 0] = 0.5
    b["pref"][0, 2, 1] = 0.5
    b["old"] = g13_rank.explore(z, b)
    monkeypatch.setattr(loom_net, "forward", lambda net, b: (z + 1.0, None))
    monkeypatch.setattr(g13_rank, "logits", lambda net, b, base: (z, None))
    tied = {**b, "pref": None}
    info = initialize(None, [b, tied], lambda x: x, True)
    assert t.equal(tied["initial"][0], z) and "rank_weight" not in tied
    assert info["old_top"] == 0.5 and info["new_top"] > 0.8
    assert b["rank_weight"][0, 2, 1] > 0
    assert b["rank_weight"].sum().item() == pytest.approx(1)
    assert t.equal(b["initial"][0], z) and t.equal(b["initial"][1], z + 1)
    b["old"] = t.zeros_like(z)
    with pytest.raises(ValueError, match="sampler"):
        initialize(None, [b], lambda x: x, True)


def test_marginal_objective_has_no_parent_gap_or_padding_gradient():
    t = pytest.importorskip("torch")
    weight = t.zeros(1, 3, 3)
    weight[0, 0, 1] = 1
    ref = t.tensor([[-20.0, 10.0, -1e7]])
    z = ref.clone().requires_grad_()
    loss = objective(z, ref, weight, True)
    loss.backward()
    assert loss.item() == pytest.approx(math.log(2))
    assert z.grad.tolist() == [[-0.5, 0.5, 0.0]]
    assert objective(z, ref, weight, False).item() == pytest.approx(30)
    assert objective(z - z.grad, ref, weight, True) < loss
    assert contrast(z.grad.flatten(), z.grad.flatten() * 3)["cosine"] == pytest.approx(
        1.0
    )


def test_both_graph_channels_move_without_reordering_cards_or_touching_skip():
    t = pytest.importorskip("torch")
    b = {
        "legal": t.ones(1, 4, dtype=t.bool),
        "kind": t.tensor([[17, 17, 17, 18]]),
        "graph": t.arange(4)[None, :, None],
        "neighbors": t.arange(8).view(1, 2, 4, 1),
        "adjacent": t.arange(8).view(1, 2, 4),
        "x": t.arange(20),
    }
    a = scrambled(([b], [0]), 1)
    x = a[0][0]
    assert x["x"] is b["x"] and x["graph"].flatten().tolist() == [1, 2, 0, 3]
    assert x["neighbors"].flatten().tolist() == [1, 2, 0, 3, 5, 6, 4, 7]
    restored = scrambled(a, -1)[0][0]
    for k, value in b.items():
        assert t.equal(restored[k], value)
    with pytest.raises(ValueError):
        scrambled(([{**b, "kind": b["kind"].flip(1)}], [0]), 1)


def test_energy_spend_needs_same_turn_provenance_and_actual_effect():
    def record(end):
        seq = [
            (0, ["play", 11, "opener", False, 0]),
            (0, ["discard", 12]),
            (0, ["finish", 11]),
            (0, ["play", 12, "provider", True, 0]),
            (2, ["gain", 2]),
            (2, ["finish", 12]),
        ]
        seq.extend(end)
        return energy_chain(
            {"events": [(j, (1, e, None, a)) for j, (e, a) in enumerate(seq)]}
        )

    assert record([])["energy_refund"] == 1 and not record([])["energy_spent"]
    use = [(1, ["spend", 1]), (1, ["play", 13, "consumer", False, 1])]
    end = [(1, ["finish", 13])]
    wasted = record(use + end)
    assert wasted["energy_spent"] == 1 and not wasted["energy_productive"]
    assert record(use + [(1, ["block", 2])] + end)["energy_block"] == 1
    assert not record([(2, ["spend", 1])] + use[1:] + end)["energy_spent"]
