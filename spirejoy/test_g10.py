"""Edge direction, one-way evidence, frozen position handling and paired ledgers."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import g10_edges
from g9_collect import TEST as PREVIOUS
from g9_collect import TRAIN
from g10_run import TEST
from g10_support import describe
from g10_use import changes


def report(suffix):
    return json.loads(
        (
            Path(__file__).with_name("results") / ("graph10-" + suffix + ".json")
        ).read_text()
    )


def test_no_action_preference(monkeypatch):
    monkeypatch.setattr(
        g10_edges, "graph", lambda: {"sources": {"x": [["y", "z"], ["z"]]}}
    )
    assert g10_edges.connected("x", "z") and g10_edges.connected("x", "y")
    assert not g10_edges.connected("y", "x")
    assert not g10_edges.connected("missing", "x")
    assert len(TEST) == len(set(TEST)) and not set(TEST) & set(TRAIN + PREVIOUS)


def test_message_and_gradient():
    torch = pytest.importorskip("torch")
    net = SimpleNamespace(base=SimpleNamespace(blocks=[None, None, lambda x, m: x]))
    h = torch.ones(1, 5, 256)
    ctx = torch.zeros(1, 2, 2, 256)
    ctx[0, 0, 0] = 1.0
    batch = {
        "route": 0,
        "keep": None,
        "h2": h,
        "x": h,
        "neighbors": ctx,
        "at": torch.tensor([[0, 1, 2]]),
        "legal": torch.tensor([[True, True]]),
        "graph": torch.zeros(1, 2, 10),
    }
    edge = torch.zeros(4, 256, requires_grad=True)
    w = torch.zeros(10, 256)
    gate = torch.zeros(20)

    def apply(s, power, reverse=False):
        return g10_edges.adapt(net, batch, w, gate, s, edge, power, reverse)["x"]

    assert torch.equal(apply(4, 16), h)
    apply(4, 16).sum().backward()
    assert (
        edge.grad[0].norm() > 0 and edge.grad[1].norm() == 0 and edge.grad[2].norm() > 0
    )
    with torch.no_grad():
        edge[0].fill_(1)
    for out in (apply(0, 32), apply(8, 0), apply(8, 32, True)):
        assert torch.equal(out, h)
    out = apply(8, 16)
    assert torch.equal(out[:, 2:], h[:, 2:]) and torch.equal(out[:, 0], h[:, 0])
    torch.testing.assert_close(out[:, 1], h[:, 1] * 17)
    torch.testing.assert_close(apply(8, 32) - h, 2 * (out - h))


def test_fork_stream_isolation():
    y = np.array([[[1, 0.7], [1, 0.8], [1, 0.2]], [[1, 0.7], [1, 0.5], [1, 0.9]]])
    table = {
        "links": np.array([[1, 1, 0]], dtype=bool),
        "test": np.array([[2.0, 4.0, 1.0]]),
    }
    r = describe(table, {0: (np.array([5.0, 1.0, 0.0]), y)})
    assert r["data"]["proposals"] == r["data"]["lost"] == 1
    assert r["data"]["agree"] == r["data"]["replicated"] == 0
    assert r["policies"]["test"]["worse"] == 1


def test_link_counts_without_skip_reward():
    table = {
        "on": np.eye(4)[[1, 3, 2]],
        "off": np.eye(4)[[3, 0, 1]],
        "neighbors": np.array([[0, 1, 0, 0], [0, 1, 0, 0], [0, 1, 1, 0]], bool),
    }
    r = changes(table, "on", "off", [0, 1, 2])
    assert r["to_skip"] == r["from_skip"] == r["between"] == r["net"] == 1


def test_intervention_accounts():
    links = report("links")
    gaps = report("gaps")
    for h, v in gaps.items():
        for name, cell in v.items():
            r = links[h].get(name)
            if not r:
                continue
            assert r["n"] == sum(g["n"] for g in cell["groups"].values())
            assert r["changes"] == r["to_skip"] + r["from_skip"] + r["between"]
            assert r["changes"] == sum(g["changed"] for g in cell["groups"].values())
            assert r["net"] == r["gained"] - r["lost"]
    data = [
        row["data"]
        for v in report("support").values()
        for h in v.values()
        for row in h.values()
    ]
    assert sum(c.get("roots", 0) for c in data) == 256
    assert sum(c.get("options", 0) for c in data) == 1030


def test_directional_component_changes_only_the_difference():
    torch = pytest.importorskip("torch")
    from g10_direction import tilt

    w = torch.arange(4 * 256, dtype=torch.float32).reshape(4, -1)
    assert torch.equal(tilt(w, 1), w)
    assert torch.equal(tilt(w, -1), w[[1, 0, 3, 2]])
    for power in [0.0, 1.0, 2.0, 4.0, 8.0]:
        x = tilt(w, power)
        assert torch.equal(x[0] + x[1], w[0] + w[1])
        assert torch.equal(x[2] - x[3], power * (w[2] - w[3]))


def test_paired_draft_requires_identical_context_until_first_change():
    import copy

    from g10_pairs import first_change

    g = {
        "picks": [[1, 4, [[17, 7], [18, 0]], 0, 12]],
        "kg": [[12, ["a"], [], [1, 0], [], [1, 0]]],
        "won": 1,
    }
    u = copy.deepcopy(g)
    u["kg"][0][-1] = [2, 0]
    assert first_change(g, u) is None
    u["won"] = 0
    with pytest.raises(ValueError, match="outcome changed"):
        first_change(g, u)
    u["picks"][0][3] = 1
    assert first_change(g, u) == 0
    u["kg"][0][1] = ["b"]
    with pytest.raises(ValueError, match="different state"):
        first_change(g, u)
