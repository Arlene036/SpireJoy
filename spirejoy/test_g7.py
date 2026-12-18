"""Graph inputs, action alignment, PPO gradients and matched interventions."""

import numpy as np
import pytest

import g6_run
import g7_fit
from g7_controls import STARTS
from g7_forks import select
from g7_run import audit, legacy
from kg_run import EVAL, TRAIN


@pytest.fixture
def tiny(monkeypatch):
    def fixture():
        return {
            "targets": {"1": "a", "2": "b", "3": "c"},
            "sources": {"a": [["b", "c"]], "b": [["a"], ["c"]]},
        }

    monkeypatch.setattr(g6_run, "graph", fixture)
    monkeypatch.setattr(g7_fit, "graph", fixture)
    return [(17, 2), (17, 99), (17, 3), (18, 0)]


def test_slots(tiny):
    x = g7_fit.features(["a"], tiny, 2)
    assert x.shape == (4, 10)
    assert x[0, 0] == 1 and x[0, 5] == 0.5
    assert x[2, 0] == 1 and x[2, 5] == 0
    assert not x[[1, 3]].any()
    assert not g7_fit.features(["u"], tiny, 1).any()
    assert np.array_equal(g7_fit.features(["a"], tiny, 2, True), x[[2, 1, 0, 3]])


def test_history(tiny):
    a = g7_fit.features(["a"], tiny, 1)
    b = g7_fit.features(["c", "b", "a"], tiny, 3)
    assert a[0, 0] > b[0, 0] and a[0, 2] > b[0, 2]
    assert a[0, 8] == a[0, 9] == 0 and min(b[0, 8:]) > 0


def test_gradient_without_frequency_target(tiny):
    torch = pytest.importorskip("torch")
    x = torch.ones(1, 6, 256)
    b = {
        "x": x,
        "route": 0,
        "at": torch.tensor([[0, 2, 1, 3, 4]]),
        "legal": torch.ones(1, 4, dtype=torch.bool),
        "ids": [0],
    }
    batch = g7_fit.attach(b, [(["a"], tiny, 1)])
    w = torch.zeros(10, 256, requires_grad=True)
    y = g7_fit.augment(batch, w, 2.0)["x"]
    assert torch.equal(y, x)
    y[0, 2].sum().backward()
    assert w.grad[0, 1] == 2
    projected = g7_fit.augment(batch, torch.ones_like(w), 1.0)["x"]
    assert projected[0, 2].min() > 1 and torch.equal(
        projected[:, [0, 1, 4, 5]], x[:, [0, 1, 4, 5]]
    )
    assert torch.equal(g7_fit.augment({**batch, "route": 2}, w, 1.0)["x"], x)


def test_skip_and_first_difference(tiny):
    x = g7_fit.features(["a"], tiny, 1)
    g = {
        "picks": [[1, 4, tiny, 3, 111]],
        "kg": [[111, ["a"], [-1, 0, 0, 0], [1, 0, 0, 0.5], x.tolist(), [0, 0, 0, 0.5]]],
    }
    assert audit(g, {"rotate": False, "scale": 1})["to_skip"] == 1
    assert select(g) == (0, [0, 3])
    assert len(legacy(g)["kg"][0]) == 4 and len(g["kg"][0]) == 6
    with pytest.raises(ValueError):
        audit(g, {"rotate": False, "scale": 0})
    with pytest.raises(ValueError):
        audit(g, {"rotate": True, "scale": 1})


def test_independent_panel():
    assert len(set(STARTS)) == 40
    assert not set(STARTS).intersection([*TRAIN, *EVAL])
