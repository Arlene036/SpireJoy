"""Replicated menu targets, experimental contrasts, and retention controls."""

import gzip
import json
from pathlib import Path

import numpy as np
import pytest


def test_new_splits_and_actor_controls():
    from g83_play import TEST as earlier
    from g84_panel import COUNT, START
    from g84_play import ARMS, PRE, STEPS, TEST, folder

    plan = json.loads(
        gzip.decompress(Path("results/graph82-plan.json.gz").read_bytes())
    )
    assert len(plan) == STEPS and PRE == 64
    train = {r[1] for b in plan for r in b}
    assert len(TEST) == len(set(TEST)) == 1000
    assert set(TEST).isdisjoint(train | set(earlier))
    assert set(range(START, START + COUNT)).isdisjoint(train | set(TEST) | set(earlier))
    for a, b in (("full", "off"), ("strict", "control")):
        assert folder(ARMS[a]) == folder(ARMS[b])
        assert ARMS[a]._replace(graph=0) == ARMS[b]
    assert folder(ARMS["full"]) != folder(ARMS["bare"])
    assert ARMS["boost"] == ARMS["full"]._replace(graph=4)
    assert ARMS["cold"] == ARMS["full"]._replace(mode="fight")
    assert ARMS["sharpen"] == ARMS["strict"]._replace(mode="fight")


def branch(x, w=0):
    return {
        "streams": [{"joy": 0, "won": 0}] + [{"joy": x, "won": w} for _ in range(3)]
    }


def test_targets_only_use_alternate_replicas():
    torch = pytest.importorskip("torch")
    from g84_policy import target

    pair = [branch(0.3), branch(0.33)]
    v = target(pair)
    assert torch.allclose(v, torch.tensor([0.0, 1.0]).softmax(0))
    pair[0]["streams"][0].update(joy=1, won=1)
    assert torch.equal(target(pair), v)
    assert torch.equal(target(pair[::-1]), v.flip(0))
    assert target([branch(0), branch(0, 1)])[1] > 0.99
    assert target([branch(0.5), branch(0.5)]) is None
    pair[0]["streams"].pop()
    with pytest.raises(ValueError):
        target(pair)
    with pytest.raises(ValueError):
        target([branch(float("nan")), branch(0.5)])


def test_menu_filter_and_label_isolation():
    pytest.importorskip("torch")
    from g84_policy import examples

    r = {
        "dtype": 10,
        "edge": [[9], [5]],
        "n_classes": 2,
        "branches": [branch(0.4), branch(0.3)],
    }
    data = [({}, [r, {"dtype": 10}, {**r, "dtype": 1}])]
    (item,) = list(examples(data))
    assert set(item[0]) == {"dtype", "n_classes"}
    assert item[1][0] > item[1][1]
    with pytest.raises(ValueError):
        list(examples([({}, [{**r, "n_classes": 3}])]))


def test_combined_step_accumulates_gradients(monkeypatch):
    torch = pytest.importorskip("torch")
    import g84_policy as study

    x = torch.nn.Parameter(torch.tensor(1.0))
    opt = torch.optim.SGD([x], lr=0.1)
    monkeypatch.setattr(study, "raw_loss", lambda n, items: n.square())
    g = study.JointGradients(x, opt, [1])
    g.zero_grad(True)
    (3 * x).backward()
    assert float(x.grad) == pytest.approx(3 + 2 * study.WEIGHT)
    g.step()
    assert x.item() == pytest.approx(1 - 0.1 * (3 + 2 * study.WEIGHT))
    assert g.losses == [1.0]


def test_marginal_vs_card_choice():
    pytest.importorskip("torch")
    from g84_transfer import contrast

    p = np.array([0.1, 0.5, 0.4])
    q = np.array([0.3, 0.3, 0.4])
    take = np.array([True, True, False])
    y = np.zeros((3, 4))
    y[1] = 1
    r = contrast(p, q, take, y)
    assert r["gate"] == pytest.approx(0)
    assert r["rank"] == pytest.approx(0.2)
    assert r["joint"] == pytest.approx(0.2)
    r = contrast(np.array([0.4, 0.4, 0.2]), q, take, y)
    assert r["rank"] == pytest.approx(0)
    assert r["gate"] == pytest.approx(0.1)
    with pytest.raises(ValueError):
        contrast(p, q, ~take, y)


def test_held_card_requires_no_visible_zone_change():
    from g84_hold import carry

    b = {
        "events": [[0, [1, 0, 0, ["discard", 4]]], [1, [2, 0, 0, ["draw", 4]]]],
        "zones": [[0, 1, [[1, 2, 4]]], [2, 2, [[1, 4, 7]]], [2, 3, [[1, 4]]]],
    }
    assert carry(b) == {2: {1}, 3: {1, 4}}


def test_constant_skip_change_has_no_timing_gain():
    pytest.importorskip("torch")
    from g84_transfer import timing_stats

    level = timing_stats([[0.1, -1.0], [0.1, 2.0]])
    assert level["timing"][0] == pytest.approx(0)
    assert level["level"][0] == pytest.approx(0.05)
    better = timing_stats([[-0.1, -1.0], [0.1, 1.0]])
    assert better["timing"][0] == pytest.approx(0.1)
    assert better["level"][0] == pytest.approx(0)


def test_identical_ranking_on_both_streams_only():
    pytest.importorskip("torch")
    from g84_rank import observations

    y = np.array([[1.0, 0.7, 0.2], [1.0, 0.1, 0.6]])
    x = observations(y, np.array([0.5, 0.1, 0.4]), np.array([True, True, False]))
    assert x["stable"] == 2 and x["all"] == 1.0 and x["pairs"] == 3
    assert x["gain"] > 0


def test_pressure_separates_high_entropy_and_returns():
    pytest.importorskip("torch")
    from g84_pressure import contribution

    y = np.zeros((4, 2, 6))
    y[1:, 0, 1] = 0.03
    record = {"options": 2, "kinds": [17, 18], "scores": [1.5, 0], "values": y.tolist()}
    active, terms = contribution(record)
    assert active
    old, uniform, target, flat, returns, net = terms
    assert old < target < uniform
    assert flat > 0 > returns
    assert net == pytest.approx(flat + returns)
    assert net == pytest.approx(target - old)


def test_camp_excludes_missing_starts():
    from g84_camp import summary

    y = [[[0.2, 1, 0], [0.3, 0, 0]]] * 3
    out = summary([{"status": "missing"}, {"status": "ok", "p": 0.6, "values": y}])
    assert out["n"] == 1
    assert out["scores"]["boss"]["policy_vs_uniform"][0] == pytest.approx(0.1)
    assert out["scores"]["joy"]["diff"][0] == pytest.approx(-0.1)
