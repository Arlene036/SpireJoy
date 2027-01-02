"""Tests for the two search switches and the paired analysis."""

import numpy as np
import pytest

import g132_play as play
from g132_factor import contrasts
from g132_gain import with_gain


def test_fresh_starts_and_matched_comparisons():
    assert len(set(play.TEST)) == 1000 and len(set(play.HOLD)) == 512
    assert min(play.TEST) > max(play.old.TEST)
    assert min(play.HOLD) > max(play.TEST)
    assert all(x != y and x in play.ARMS and y in play.ARMS for x, y in play.PAIRS)
    assert len(play.PAIRS) == len(set(play.PAIRS))


def test_factorial_recombines_and_is_paired():
    common = np.arange(12)
    v = contrasts(common, common + 1, common + 2, common + 7)
    assert v["branch"] == [3] * 3
    assert v["replay"] == [4] * 3
    assert v["combined"] == [7] * 3
    assert v["interaction"] == [4] * 3
    with pytest.raises(ValueError):
        contrasts([], [], [], [])


def test_search_calibration_changes_no_other_setting(monkeypatch):
    import g132_gain

    env = {"SPIRE_BLIND51": "3,4,30,110,1001,150,35,4", "SPIRE_STREAM": "7"}
    monkeypatch.setattr(g132_gain, "settings", lambda *a: ("binary", env))
    cmd, e = with_gain("aligned", "Silent", 10, False, 250000)
    assert cmd == "binary" and e["SPIRE_STREAM"] == "7"
    assert e["SPIRE_BLIND51"] == env["SPIRE_BLIND51"] + ",250000,250000"
    with pytest.raises(ValueError):
        with_gain("aligned", "Silent", 10, False, 100000)


def test_bias_recovers_logged_teacher_and_masks_illegal_actions(monkeypatch):
    torch = pytest.importorskip("torch")
    import g132_train as fit

    assert set(fit.MODES.values()) == {
        (a, b) for a in (False, True) for b in (False, True)
    }
    z = torch.tensor([[0.5, 1.0, 1000.0]], requires_grad=True)
    edge = torch.tensor([[0.0, -1.0, 0.0]])
    invalid = torch.tensor([[False, False, True]])

    def student(net, args, tag, mode):
        return (z + (edge if mode == "fused" and tag == "combat" else 0)) / 0.30

    monkeypatch.setattr(fit, "student", student)
    target = ((z.detach() + edge) / 0.30).masked_fill(invalid, -1e7).softmax(1)
    aligned = fit.objective(None, None, invalid, target, "combat", True)
    direct = fit.objective(None, None, invalid, target, "combat", False)
    assert abs(aligned.item()) < 1e-6 and direct.item() > 0.1
    direct.backward()
    assert z.grad[0, 2] == 0 and z.grad[0, 0] < 0
    assert fit.objective(None, None, invalid, target, "draft", True) == direct


def test_logged_gain_curve_extremes():
    pytest.importorskip("torch")
    from g132_diagnostics import curve

    doc = curve(
        np.array([0.1, 0.9]),
        np.array([0.0, -20.0]),
        np.array([1.0, 0.0]),
        np.array([1.0, 0.0]),
    )
    assert doc["0/argmax"] == 0 and doc["1/argmax"] == 1
    assert doc["1/utility"] > 0.999 and doc["0/utility"] < 0.5
    assert doc["1/target_kl"] < doc["0/target_kl"]
