"""Paired navigation, training isolation and context intervention checks."""

import json
from pathlib import Path

import numpy as np
import pytest


def test_disjoint_public_evaluation():
    from g97_play import ARMS, NAV, NEW, PAIRS, TEST

    assert len(TEST) == len(set(TEST)) == 1000
    assert all(a in ARMS and b in ARMS for a, b in PAIRS)
    assert {NAV[k][1] for k in NEW} == {"9,15"}
    assert ARMS["off"].arm == ARMS["boost"].arm == "full"
    assert ARMS["off"].graph == 0 and ARMS["boost"].graph == 4
    assert ARMS["full_net"].horizon == "none"


def test_objective_is_permutation_invariant_and_respects_ties():
    torch = pytest.importorskip("torch")
    from g97_nav import objective, signals

    x = np.zeros((3, 3, 6))
    x[:, 0, 1] = 0.2
    x[:, 1, 2] = 1
    z = torch.zeros((1, 3), requires_grad=True)

    def calc(label, score, k):
        return objective(score, torch.tensor(signals(label, k)[None]))

    for k, top in [("terminal", 0), ("bridge", 1)]:
        loss = calc(x, z, k)
        (gradient,) = torch.autograd.grad(loss, z)
        assert gradient.argmin() == top
        perm = [2, 0, 1]
        v = torch.tensor([[0.4, -0.1, 0.15]])
        assert torch.allclose(calc(x, v, k), calc(x[:, perm], v[:, perm], k))
        assert not signals(np.zeros_like(x), k).any()
        y = x.copy()
        y[:, :, 3:] = 100
        np.testing.assert_array_equal(signals(y, k), signals(x, k))
    with pytest.raises(ValueError):
        signals(x[:2], "bridge")
    with pytest.raises(ValueError):
        signals(x, "unknown")


def test_routed_actions_have_no_ppo_weight():
    pytest.importorskip("torch")
    from g97_joint import keep

    rows = [{"dtype": t} for t in (9, 15, 10, 1)]
    assert keep([("root", rows)]) == [("root", rows[2:])]
    assert len(rows) == 4


def test_uniform_shift_and_covariance():
    pytest.importorskip("torch")
    from g97_camp import analyze

    s = analyze([0.2, 0.2], [0.4, -0.2])
    assert s["covariance"][0] == pytest.approx(0.0)
    assert s["mean_shift"][0] == pytest.approx(s["total"][0])
    v = analyze([0.2, -0.2], [0.4, -0.4])
    assert v["covariance"][0] == pytest.approx(0.08)
    assert v["mean_shift"][0] == pytest.approx(0.0)


def test_copy_reconstruction_keeps_original():
    pytest.importorskip("torch")
    from g97_context import normalized

    r = {
        "cont": np.zeros((5, 210)),
        "pool_tok": np.array([0, 0]),
        "pool_vid": np.array([27, 8]),
        "pool_w": np.array([2, 1]),
        "cat": np.zeros((5, 32), int),
        "sec": np.array([27, 32, 32, 32, 38]),
        "cls_tok": np.arange(1, 5),
    }
    r["cat"][1:4, 17] = [8, 31, 27]
    out = normalized(r)
    np.testing.assert_allclose(out["cont"][:, 169], [0, 0.2, 0, 0.4, 0])
    assert not r["cont"].any()


def test_report_evidence():
    from v8_collect import digest

    base = Path(__file__).parent / "results"

    def load(k):
        return json.loads((base / f"graph97-{k}.json").read_text())

    meta = load("navigation")
    camp = load("camp")
    assert camp["nav"] == digest(base / "graph97-navigation.json")
    for h in ("Ironclad", "Silent"):
        w = meta[h + "/15"]
        assert w["panel"]["menus"] == camp[h]["total"] == 128
        assert w["train"]["menus"] == 384
        assert meta[h + "/9"]["train"]["menus"] == 768
        for k in ("bridge", "terminal"):
            for v in meta["models"][k]["objective"]:
                assert np.isfinite(v)
        for k in ("clear", "joy", "engine"):
            x = camp[h]["bridge-terminal"]["metrics"][k]
            assert x["total"][0] == pytest.approx(
                x["mean_shift"][0] + x["covariance"][0]
            )
