from itertools import permutations

import numpy as np
import pytest

from v932_focus import profile, reweight


def test_leader_mixture_preserves_mass_support_orientation_and_order_symmetry():
    z = np.array([2.0, 0.0, 1.0])
    pairs = {(0, 1): 1.0, (2, 0): 2.0, (1, 2): 3.0}
    expected = {(0, 1): 1.5, (2, 0): 3.0, (1, 2): 1.5}
    for order in permutations(range(3)):
        weights = {(order.index(i), order.index(j)): w for (i, j), w in pairs.items()}
        trial = reweight(weights, z[list(order)])
        assert {
            (order[i], order[j]): w for (i, j), w in trial.items()
        } == pytest.approx(expected)
    c = profile(expected, z)
    assert c["leader_mass"] == 4.5 and c["challenge_mass"] == 3.0
    assert c["pairs"] == 3 and c["challenges"] == 1
    assert 0 < c["leader_slope"] < c["slope"]


def test_tied_leaders_have_equal_status_and_no_evidence_is_fabricated():
    pairs = {(2, 0): 1.0, (2, 1): 1.0, (2, 3): 2.0}
    assert reweight(pairs, [1, 1, 0, 0]) == {(2, 0): 1.5, (2, 1): 1.5, (2, 3): 1.0}
    assert reweight(pairs, [1, 1, 1, 1]) == pairs
    assert reweight({(1, 2): 3.0}, [4, 1, 1]) == {(1, 2): 3.0}
    assert reweight({}, [0, 1]) == {}
    for bad in ([0.0], [0, np.nan], [0, np.inf], [[1.0], [2.0]]):
        with pytest.raises(ValueError):
            reweight({}, bad)
    with pytest.raises(ValueError):
        reweight(pairs, [1, 0, 0])
    with pytest.raises(ValueError):
        reweight({(0, 1): 0.0}, [1, 0])


def test_ranking_uses_fixed_reference_even_if_the_current_leader_changes(monkeypatch):
    torch = pytest.importorskip("torch")
    import v9_train
    from v929_weight import weighted_pairs

    model = torch.nn.Linear(1, 3, bias=False, dtype=torch.double)
    z = np.array([0.0, 2.0, 1.0])
    with torch.no_grad():
        model.weight[:, 0].copy_(torch.from_numpy(z))
    source = np.array([2.0, 0.0, 1.0])

    def forward(model, chunk, *args, **kwargs):
        scores = model(torch.ones((len(chunk), 1), dtype=torch.double))
        return scores, None, torch.tensor(np.tile(source, (len(chunk), 1)))

    monkeypatch.setattr(v9_train, "checked_forward", forward)
    grid = np.ones((8, 3, 2))
    grid[:, :, 1] = [0.0, 1.0, 0.4]
    menus = [(r, {"n_tok": 4, "logits": source}, grid) for r in v9_train.ROLES]
    grad, stats = v9_train.ranking(
        model,
        menus,
        0.8,
        select_pairs=weighted_pairs,
        weighted=True,
        fix_spread=True,
        focus_top=True,
    )
    original = weighted_pairs(grid, 0.8)
    target = reweight(original, source)
    assert target != reweight(original, z)
    assert stats["loss"] == pytest.approx(
        sum(w * np.logaddexp(0, z[j] - z[i]) for (i, j), w in target.items())
        / sum(original.values())
    )
    assert torch.isfinite(grad["weight"]).all()
    with pytest.raises(ValueError):
        v9_train.ranking(model, menus, 0.8, focus_top=True)
