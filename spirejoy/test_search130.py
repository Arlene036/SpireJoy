"""Isolation of search from the student, menu coverage and paired cross-fitting."""

import numpy as np
import pytest

from g130_follow import best, crossover
from g130_play import TEST, prev
from g130_teacher import schedule


def test_fixed_openings_and_act_sampling():
    assert len(set(TEST)) == 1000 and min(TEST) > max(prev.TEST)
    probes = [[j, 0, 0, 1, 1 if j < 10 else 2] for j in range(13)]
    probes.append([14, 0, 0, 2, 3])
    selected = schedule(probes, 47, 6)
    assert len(selected) == 6 and selected == schedule(probes, 47, 6)
    assert {10, 11, 12}.issubset(selected)
    assert schedule(probes, 47, 12).issubset(range(13))
    assert schedule(probes, 47) == set(range(13))
    with pytest.raises(ValueError):
        schedule(probes + probes, 47, 40)


def test_selector_and_crossover():
    np.testing.assert_allclose(best(np.array([0, 0.4, 0.4])), [0, 0.5, 0.5])
    x = np.array([[[1, 0]] * 4, [[0, 1]] * 4])
    r = crossover(x)
    assert r["pooled_match"] == r["different_top"] == 1
    assert r["continuation_gain"] == r["switch_seed_half"] == 0
    assert crossover(x[:, :, ::-1]) == r
    assert crossover(np.zeros_like(x))["pooled_match"] == 0
    # If the winning action flips between halves, in-sample selection is optimistic.
    x[:, 2:] = x[::-1, :2].copy()
    assert crossover(x)["pooled_match"] == -1
    for y in (x[0], x[:, :2], x[:, :, :1], np.full_like(x, np.nan, dtype=float)):
        with pytest.raises(ValueError):
            crossover(y)


def test_search_removed_only_from_combat_student(monkeypatch):
    torch = pytest.importorskip("torch")
    import g130_train as student

    def fake(model, edge, combat):
        return edge + (2 if combat else 3)

    monkeypatch.setattr(student, "logits", fake)
    x = torch.tensor([1.0, -3.0])
    for k in ("direct", "dense", "progress"):
        assert torch.equal(
            student.student(None, (x,), "combat", k), torch.full_like(x, 2.0)
        )
        assert torch.equal(student.student(None, (x,), "draft", k), x + 3)
    assert torch.equal(student.student(None, (x,), "combat", "fused"), x + 2)
    assert x.tolist() == [1.0, -3.0]
