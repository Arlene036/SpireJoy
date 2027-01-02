"""Regression tests for the paired training conditions and independent checks."""

import numpy as np
import pytest

from g133_confirm import compare
from g133_factor import contrasts
from g133_late import required
from g133_transfer import probe


def test_protected_logits_recover_unsearched_reference_even_when_search_flips_top():
    torch = pytest.importorskip("torch")
    from g133_train import independent

    raw = torch.tensor([[1.5, 1.0, 4.0]])
    edge = torch.tensor([[[-9.0], [0.0], [0.0]]])
    invalid = torch.tensor([[False, False, True]])
    logged = ((raw + edge[..., 0]) / 0.30).masked_fill(invalid, -1e7)
    assert logged.argmax() == 1
    p = independent(logged, edge, invalid)
    assert p.argmax() == 0 and not p[0, 2]
    assert torch.allclose(p, (raw / 0.3).masked_fill(invalid, -1e7).softmax(1))


def test_tilt_bound_applies_to_odds_but_not_a_hard_action_mask():
    torch = pytest.importorskip("torch")
    from g133_train import bounded

    z = torch.tensor([[-18.0, 1.0, 0.0, 100.0]])
    mask = torch.tensor([[False, False, False, True]])
    p = z.masked_fill(mask, -1e7).softmax(1)
    t = torch.tensor([[0.4, 0.1, 0.5, 0.0]])
    q = bounded(t, z, mask)
    assert torch.allclose(q.sum(1), torch.ones(1))
    assert torch.all(q[~mask] > 0) and not q[0, -1]
    ratio = q[~mask] / p[~mask]
    assert ratio.max() / ratio.min() <= 9.00001
    assert torch.allclose(bounded(p, z, mask), p)
    assert torch.allclose(bounded(t, z, mask, 1.0), p)
    with pytest.raises(ValueError):
        bounded(t, z, mask, 0.5)
    with pytest.raises(ValueError):
        bounded(t, z, ~torch.zeros_like(mask))


def test_paired_effects_are_per_opening():
    y = contrasts([0, 0], [1, 2], [2, 4], [3, 6])
    assert y["anchor"][0] == 1.5
    assert y["limit"][0] == 3
    assert y["interaction"][0] == 0
    assert y["combined"][0] == 4.5


def test_restricted_and_original_targets_use_independent_evidence():
    # The original outcomes favor the unlikely action, but the continuation refutes it.
    prior = np.zeros((2, 4, 2, 8))
    prior[:, :, 1, 3:6] = 1
    fresh = np.zeros((4, 2, 8))
    fresh[:, 0, :6] = 1
    menu = {"prob": np.array([0.99999, 0.00001]), "values": prior, "opening": 3}
    x = compare(menu, {"rows": fresh}, 0.1)
    assert x["fit"] > 0.4 and x["target"] < -0.4
    assert x["limited"] > x["target"]
    assert x["rare"] < 0
    with pytest.raises(ValueError):
        compare(menu, {"rows": fresh[:2]}, 0.1)


def test_holdout_does_not_split_the_same_stream_across_continuation_policies():
    q = np.zeros((2, 4, 2))
    q[:, :2, 1] = 1
    q[:, 2:, 0] = 1
    # Target picks one side of an even split on two pure training pairs and
    # is indifferent on the other four pairs. Held effect reverses sign.
    x = probe([0.5, 0.5], q, 0.1)
    assert x["original_fit"] > 0
    assert x["original_fit"] == pytest.approx(-x["original_held"])


def test_future_ceiling_is_conditioned_on_fight_count():
    assert required([0.2] * 10, 2) > 1
    assert required([0.7] * 8, 3) == pytest.approx(0.7)
    assert required([0.2] * 10, 20) < 1
    with pytest.raises(ValueError):
        required([0.4], 0)


def test_rare_mass_is_partitioned_by_action_and_only_increases_count():
    pytest.importorskip("torch")
    from g133_attribution import detail

    p = np.array([0.9994, 0.0002, 0.0002, 0.0002])
    y = np.array([0.50, 0.2, 0.3, 0.0])
    q = np.array([0.0, 1.0, 0.5, 0.7])
    r = detail([3, 1, 4, 2], p, y, q, q, {"guard": y})
    assert r["play/mass"] == pytest.approx(0.1998)
    assert r["potion/mass"] == pytest.approx(0.2998)
    assert r["guard/retained"] == pytest.approx(0.4996)
    assert r["end/mass"] == 0
    assert r["guard/held"] == pytest.approx((y - p) @ q)
    with pytest.raises(ValueError):
        detail([3, 1, 4, 999], p, y, q, q, {"guard": y})


def test_choice_probe_excludes_terminal_flags_already_in_the_long_window():
    pytest.importorskip("torch")
    from g133_secondary import score_secondary

    y = np.zeros((4, 2, 8))
    y[:, :, 6:] = 1
    y[:, 1, 4] = 1
    q = score_secondary(y, 2)
    assert np.all(q[:, 0] == 0)
    assert np.all(q[:, 1, 0] == 0) and np.allclose(q[:, 1, 1], 0.4)
    with pytest.raises(ValueError):
        score_secondary(y[:, :, :6], 2)
