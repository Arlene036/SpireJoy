from itertools import permutations

import numpy as np
import pytest

from test_v928 import panel
from v929_weight import describe, weighted_pairs


def test_continuous_weight_reduces_when_draws_disagree():
    stable = panel([0.1] * 8)
    noisy = panel([0.4, -0.2] * 4)
    assert weighted_pairs(stable, 0.8)[0, 1] == pytest.approx(0.08)
    assert 0 < weighted_pairs(noisy, 0.8)[0, 1] < 0.08
    assert not weighted_pairs(panel([-0.4, 0.4] * 4), 0.8)
    with pytest.raises(ValueError):
        weighted_pairs(stable[:7], 0.8)
    with pytest.raises(ValueError):
        describe([panel([0] * 8)])


def test_weight_orientation_is_permutation_equivariant():
    grid = np.ones((8, 3, 2))
    grid[:, :, 1] = [0.3, 0.5, 0.9]
    for perm in permutations(range(3)):
        a = weighted_pairs(grid[::-1, perm], 0.8)
        assert {(perm[i], perm[j]): v for (i, j), v in a.items()} == pytest.approx(
            {(1, 0): 0.16 / 3, (2, 0): 0.48 / 3, (2, 1): 0.32 / 3}
        )
    stats = describe([grid, panel([0.01] * 8)])
    assert stats["weighted_options"] == 5 and stats["hard_options"] == 3
    assert stats["shared"] == 3 and stats["weighted_pairs"] == 4
    assert stats["mass_on_new_menus"] == pytest.approx(0.008)
    assert 1 < stats["effective_menus"] < 2


def test_character_balanced_weighted_loss_and_gradient(monkeypatch):
    torch = pytest.importorskip("torch")
    import v9_train

    model = torch.nn.Linear(1, 2, bias=False, dtype=torch.double)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[1.0], [0.0]], dtype=torch.double))

    def forward(model, chunk, *args, **kwargs):
        scores = model(torch.ones((len(chunk), 1), dtype=torch.double))
        return scores, None, scores.detach()

    monkeypatch.setattr(v9_train, "checked_forward", forward)
    row = {"n_tok": 4}
    a, b = v9_train.ROLES

    def run(x):
        menus = [
            (a, row, panel([0.3] * 8)),
            (a, row, panel([-0.1] * 8)),
            (b, row, panel([-x] * 8)),
        ]
        return v9_train.ranking(
            model,
            menus,
            0.8,
            select_pairs=weighted_pairs,
            fix_spread=True,
            weighted=True,
        )

    grad, stats = run(0.15)
    grad2, stats2 = run(0.45)
    assert stats["loss"] == pytest.approx(
        0.375 * np.logaddexp(0, -1) + 0.625 * np.logaddexp(0, 1)
    )
    assert stats2["loss"] == pytest.approx(stats["loss"])
    assert stats["pairs"] == 3
    torch.testing.assert_close(grad["weight"], grad2["weight"])
    assert grad["weight"][0].item() > 0


def test_rank_audit_keeps_unranked_menus_and_separates_direction():
    pytest.importorskip("torch")
    from collections import Counter

    from v928_audit import count

    stats = Counter()
    labels = [(0, 1), (2, 0)]
    kinds = [17, 17, 18]
    logits = np.array([[2.0, 1.0, 0.0], [0.0, 1.0, 2.0]])
    grid = np.ones((8, 3, 2))
    grid[0, 1] = 0
    count(stats, [], kinds, logits, grid)
    count(stats, labels, kinds, logits, grid)
    assert stats["ranked"] == 1 and stats["menus"] == 2 and stats["covered"] == 3
    assert stats["all_win"] == stats["card_over_card"] == stats["skip_over_card"] == 1
    assert stats["to_correct"] == stats["to_incorrect"] == 1


def test_skip_diagnostic_pairs_the_best_candidate_and_checks_the_action_set():
    from v928_margins import contrast, summary

    logits = np.array([[2.0, 1.0, 0.0], [-1.0, 0.0, 1.0]])
    kinds = [17, 17, 18]
    fwd = contrast(kinds, logits)
    assert fwd == (-2, 1, False, True)
    assert contrast(kinds, logits + np.array([[100], [-100]])) == fwd
    assert contrast([17, 18, 18], logits) is None
    assert contrast([17, 17, 17], logits) is None
    assert contrast([17, 18, 42], logits) is None
    rev = contrast(kinds, logits[::-1])
    assert summary([fwd, rev])["median_delta"] == 0
    assert summary([fwd, rev])["to_card"] == summary([fwd, rev])["to_skip"] == 1


def test_followup_requires_a_later_draw_after_resolution_on_same_turn():
    from v928_after import after

    events = [
        (1, ["play", 1, "A", False]),
        (1, ["draw", 2, "B", False]),
        (1, ["finish", 1, "A"]),
        (2, ["play", 3, "C", False]),
        (2, ["play", 4, "D", True]),
        (2, ["finish", 4, "D"]),
        (2, ["finish", 3, "C"]),
        (2, ["draw", 5, "E", False]),
        (3, ["play", 1, "A", False]),
    ]
    rows = [(i, (turn, 0, 0, x)) for i, (turn, x) in enumerate(events)]
    g = {"start": 0, "bosses": {"x": {"events": rows}}}
    tally = after(g)
    assert set(tally) == {"A", "C"}
    assert tally["A"]["manual"] == 2 and tally["A"]["manual_runs"] == 1
    assert tally["A"]["resolved"] == 1 and tally["A"]["later_draw"] == 0
    assert tally["C"]["later_draw"] == tally["C"]["later_draw_runs"] == 1
    with pytest.raises(ValueError, match="natural"):
        after(dict(g, explore=[]))
    rows.append((len(rows), (3, 0, 0, ["finish", 5, "E"])))
    with pytest.raises(ValueError, match="completion"):
        after(g)
