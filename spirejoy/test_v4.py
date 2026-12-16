"""Simulator-only policy. Check provenance, conditioning and temporal boundaries."""

import json
from pathlib import Path

import numpy as np
import pytest

from v4_signal import TARGETS, fights, later, summarize


def example():
    row = [1, "boss", 1, 80, "X", 0, "play", 50, 3, ["X"]]
    step = {k: 0 for k in TARGETS}
    return {
        "trace": [row, row[:3] + [30] + row[4:]],
        "events": [dict(step, menu=True, offered=True, taken=False), step],
        "outcome": "won",
        "deck": [],
    }


def test_chain_requires_observation_and_progress():
    d = example()
    r = summarize(d)
    assert r["eligible"] == 1 and r["taken"] == 0 and r["linked"] == 0
    assert r["chain"] == 0
    d["events"][1]["linked"] = 1
    assert summarize(d)["chain"] == 1
    d["trace"][1][3] = 80
    assert summarize(d)["chain"] == 0
    d["outcome"] = "lost"
    assert summarize(d)["value"] == 0


def test_future_observations_are_bounded():
    d = example()
    d["events"][0]["linked"] = 1
    assert fights(d)[0][-1] == 0
    assert later(fights(d), 1) is None
    seq = [(n, 2, "elite", [float(n in (0, 4))] * 8) for n in range(5)]
    np.testing.assert_array_equal(later(seq, 1), np.zeros(8))
    d["events"].pop()
    with pytest.raises(ValueError):
        fights(d)


def test_annotation_and_checkpoint_barrier():
    pytest.importorskip("torch")
    from v4_train import guard

    for name in [
        "runs/v3/labels.json",
        "runs/v2/blend.pt",
        "runs/v4/paired/x.gz",
        "runs/v4/../v2/feedback.json",
        Path.home() / "Downloads/blind.json",
    ]:
        with pytest.raises(PermissionError):
            guard("open", (name,))
    guard("open", ("runs/v4/train/test/run.gz",))


def test_balanced_forks_only():
    pytest.importorskip("torch")
    from v4_train import branches

    p = {
        "type": 10,
        "actions": [0, 1],
        "teacher": 0,
        "tokens": [],
        "selected": 0,
        "seen": 0,
        "saved": True,
    }
    d = {
        "role": "Silent",
        "seed": 1,
        "path": [p],
        "producer": "a",
        "trace": [],
        "outcome": "won",
    }
    d["siblings"] = [dict(d, path=[dict(p, selected=1)])]
    assert branches(d, "Silent", 1, "a")[1] == 0
    with pytest.raises(ValueError):
        branches(d, "Silent", 1, "other")
    d["siblings"][0]["path"][0]["selected"] = 0
    with pytest.raises(ValueError):
        branches(d, "Silent", 1, "a")


def test_input_distinguishes_one_sided_supply(monkeypatch):
    pytest.importorskip("torch")
    import v4_net

    # A draw token, a discard token, a payoff token and a relic.
    tags = np.eye(8, dtype=np.float32)
    monkeypatch.setattr(v4_net, "tags", lambda: (tags, {"D": 0, "S": 1, "P": 2}))
    p = {"tokens": [[0, 32, 2], [1, 8, 6]], "deck": [("D", False), ("D", False)]}
    draw = v4_net.interactions(p)[0]
    p["deck"][1] = ("S", False)
    both = v4_net.interactions(p)[0]
    p["deck"][1] = ("P", False)
    payoff = v4_net.interactions(p)[0]
    assert draw[9] == payoff[9] == 0 and both[9] > 0
    assert both[24 + 2 * 8 + 1] > 0 and draw[24 + 2 * 8 + 1] == 0
    assert draw[24 + 2 * 8 + 6] > 0 and draw[10] == 0


def test_v4_input_and_released_network():
    torch = pytest.importorskip("torch")
    from v2_env import load
    from v4_data import FORK, TEST, TRAIN, D
    from v4_train import fingerprint, restore, sample

    assert len(set(FORK + TRAIN + TEST)) == len(FORK + TRAIN + TEST)
    if not (D / "policy.pt").exists():
        pytest.skip("requires local model")
    torch.set_num_threads(1)
    model = restore()
    assert (
        fingerprint(model)
        == json.loads((D / "training.json").read_text())["fingerprint"]
    )
    d = load(D / "fork" / f"Silent-{FORK[0]}.gz")
    p = d["path"][0]
    x = sample(d, 0)
    assert x[0].shape[-1] == 656
    assert not (x[1] == 21).any()
    logits, _, _, _, pred = model(x)
    assert pred.shape == (len(p["actions"]), 8)
    d["trace"] = d["trace"][: p["seen"]]
    d["outcome"] = "lost"
    d["path"][0].update(selected=-1, score=5, note="ignored")
    assert torch.equal(logits, model(sample(d, 0))[0])
    with torch.no_grad():
        model.engine.weight.add_(100)
        model.aux.weight.sub_(100)
    assert torch.equal(logits, model(x)[0])


def test_exploration_uses_mechanism_frequency(monkeypatch):
    pytest.importorskip("torch")
    import v4_explore

    monkeypatch.setattr(v4_explore, "signatures", lambda p: {p["mechanism"]})
    frequent = {"mechanism": 0, "selected": 1}
    rare = {"mechanism": 1, "selected": 0}
    menus = [[(0, frequent), (1, rare)], [(2, frequent)], []]
    assert v4_explore.select(menus) == [1, 2, None]
    rare.update(selected=1, teacher=0)
    assert v4_explore.select(menus) == [1, 2, None]


def test_auxiliary_forecast_ignores_future_actions():
    d = example()
    d["events"][1]["draw"] = 2
    d["events"][1]["energy"] = 1
    d["trace"][1][6] = "end_turn"
    assert summarize(d)["chain"] == 0
    d["trace"][1][6] = "play"
    assert summarize(d)["chain"] == 0.75
    assert later(fights(d), 0)[TARGETS.index("energy")] == 1


def test_forecast_is_a_candidate_afterstate(monkeypatch):
    pytest.importorskip("torch")
    import v4_forecast

    table = np.zeros((3, 8), np.float32)
    table[1, 0] = 1
    table[2, 1] = 1
    monkeypatch.setattr(v4_forecast, "tags", lambda: (table, {"DRAW": 1, "DISCARD": 2}))
    p = {
        "type": 10,
        "tokens": [[0, 32, 2], [1, 32, 0]],
        "kinds": [17, 18],
        "indices": [0, 1],
        "deck": [("DRAW", False)],
        "floor": 2,
        "act": 1,
    }
    take = v4_forecast.projection(p, 0)
    skip = v4_forecast.projection(p, 1)
    assert take.shape == skip.shape == (63,)
    assert take[4] > skip[4] and take[3] == skip[3]
    p.update(selected=1, teacher=1)
    np.testing.assert_array_equal(take, v4_forecast.projection(p, 0))


def test_paired_forecasts_remove_shared_state():
    pytest.importorskip("torch")
    from v4_contrast import contrast_loss, regression

    y = np.asarray([[0.2, 0.1], [0.6, 0.1]])
    np.testing.assert_allclose(contrast_loss(y + 0.3, y), 0, atol=1e-12)
    assert contrast_loss(np.zeros_like(y), y)[0] > 0
    no_information = {"x": y, "r": np.array([0.5, 0.5])}
    np.testing.assert_array_equal(regression([no_information]), np.zeros(2))
