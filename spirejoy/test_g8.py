"""Contracts for on-policy mixing, gate gradients, replay and independent scoring."""

import numpy as np
import pytest

from g8_collect import EPS, LAST, TEST, TRAIN, verify
from g8_data import mix, score
from g8_fit import apply, explore, factor
from g8_probe import isolate


def test_randomization_support():
    assert len(set(TRAIN + TEST + LAST)) == len(TRAIN) + len(TEST) + len(LAST)
    prob = np.exp(mix([99, 0, -99, -99]))
    assert np.allclose(prob, [1 - EPS + EPS / 4, EPS / 4, EPS / 4, EPS / 4])


def test_recompute_mixture_with_padding():
    torch = pytest.importorskip("torch")
    raw = [1.5, -3, 4.5]
    z = torch.tensor([raw + [-1e8]], requires_grad=True)
    batch = {"route": 0, "legal": torch.tensor([[True, True, True, False]])}
    y = explore(z / 1.5, batch)
    assert np.allclose(y[0, :3].detach(), mix(raw))
    assert y.exp().sum().item() == pytest.approx(1.0)
    y[0, 1].backward()
    assert z.grad[0, 1] > 0 and not z.grad[0, 3]
    assert explore(z, {**batch, "route": 2}) is z


def test_centered_gain_and_zero_features():
    torch = pytest.importorskip("torch")
    gate = torch.zeros(20, requires_grad=True)
    b = {
        "route": 0,
        "at": torch.tensor([[0, 1, 2, 3, 0]]),
        "legal": torch.tensor([[True, True, True, False]]),
        "graph": torch.tensor([[[1.0] * 10, [0.5] * 10, [0.0] * 10, [0.0] * 10]]),
        "x": torch.ones(1, 4, 256),
    }
    w = torch.full((10, 256), 0.01, requires_grad=True)
    y = apply(b, w, gate)["x"]
    assert torch.equal(y[0, 3], b["x"][0, 3])
    assert torch.equal(y[0, 0], b["x"][0, 0])
    assert y[0, 1, 0].item() == pytest.approx(1.4)
    y[0, 1, 0].backward()
    assert gate.grad[0] > gate.grad[10] > 0 and w.grad.norm() > 0
    assert apply({**b, "route": 1}, w, gate)["x"] is b["x"]
    with torch.no_grad():
        gate[10] = 2.0
        z = factor(b, gate)
        assert z[0, 1] == 1 and 1 < z[0, 0] < 2 and 0 < z[0, 2] < 1
        assert torch.equal(apply(b, w, gate, 0)["x"], b["x"])


def test_disabled_isolation():
    z = np.asarray([[1.0, 2.0, 0.0], [1.0, 2.0, 0.0]])
    pairs = [(0, 1, 0, 1)]
    assert isolate(z, pairs, True)["changed"] == 0
    z[0, 0] = 3
    assert isolate(z, pairs, False)["changed"] == 1
    with pytest.raises(ValueError, match="non-graph"):
        isolate(z, pairs, True)


def test_reject_partial_support_and_suffix_drift():
    g = {
        "picks": [[1, 3, [17, 18], 1, 5]],
        "kg": [[5]],
        "deck": [],
        "won": True,
        "floor": 49,
        "bosses": {},
    }
    branches = [
        {**g, "picks": [], "kg": [], "fork": [5, 1, r, a, 2]}
        for r in range(2)
        for a in range(2)
    ]
    verify(g, branches)
    with pytest.raises(ValueError, match="support"):
        verify(g, branches[:-1])
    branches[1]["kg"] = [[6, "different"]]
    with pytest.raises(ValueError, match="suffix"):
        verify(g, branches)


def test_no_graph_in_payment():
    class Judge:
        def evaluate(self, row):
            assert row == {"won": True}
            return {"reward": 0.42}

    assert score({"kg": [1], "fork": [2], "won": True}, Judge()) == [1, 0.42]


def test_effective_amplitude_includes_projection_and_gate():
    from g8_strength import ratios

    x = np.ones((1, 2, 10))
    x[0, 1] = 0
    r = {
        "gate": [0.0] * 10 + [0.2] * 10,
        "scale": 4.0,
        "projection": np.ones((10, 256)) * 0.1,
    }
    g, n, ratio = ratios(x, r)
    assert g[0, 0] == pytest.approx(4 * (1 + np.tanh(1)))
    assert n[0, 0] == pytest.approx(1.0)
    assert ratio[0, 1] == 0.0
    assert np.allclose(ratio * 2, ratios(x, {**r, "scale": 8.0})[2])
