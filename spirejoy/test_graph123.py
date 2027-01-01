"""Scratch lineage, conditional contrast, and menu evaluation invariants."""

import numpy as np
import pytest

from g123_bank import decisions
from g123_play import ARMS, TEST, folder, prior


def test_scratch_controls_and_split():
    assert len(TEST) == len(set(TEST)) == 1000
    assert set(TEST).isdisjoint(prior.TEST)
    for k in ("binary", "practice", "parent"):
        assert folder(ARMS[k]) == prior.folder(prior.ARMS[k])
    assert (
        len(
            {
                folder(ARMS[k])
                for k in ("parent", "sequence", "combat_only", "build_only", "joint")
            }
        )
        == 5
    )
    assert (
        ARMS["boost"]._replace(graph=1)
        == ARMS["off"]._replace(graph=1)
        == ARMS["joint"]
    )


def test_one_upstream_draft_per_entry():
    g = {
        "picks": [(1, 15, [1, 2], 0, 2), (2, 18, [3, 4], 0, 9), (2, 20, [5, 6], 0, 12)],
        "gates54": [
            (3, 2, 18, 0, "monster"),
            (8, 2, 18, None, None),
            (10, 2, 20, 1, "monster"),
            (11, 2, 20, None, None),
        ],
        "restart62": 3,
        "bosses": {"1": {"act": 2}, "2": {"act": 2}},
    }
    assert list(decisions(g, {"first": 0}, "train")) == [(10, 9, 1)]
    g["bosses"]["1"]["act"] = 3
    del g["bosses"]["2"]
    assert not list(decisions(g, {"first": 0}, "train"))


def test_centering_changes_only_cleared_siblings():
    pytest.importorskip("torch")
    from g123_train import contrast, rewards

    samples = [
        {"terminal": 0.2, "cap": 0, "clear": int(i > 3), "joy": 0.1 * i}
        for i in range(8)
    ]
    a, b = rewards(samples), contrast(samples)
    assert np.allclose(a[:4], b[:4])
    assert np.isclose(a[4:].mean(), b[4:].mean())
    assert np.allclose(np.diff(b[4:]), 10 * np.diff(a[4:]))
    for t in samples[:-1]:
        t["clear"] = 0
    assert np.array_equal(contrast(samples), rewards(samples))


def test_selector_never_scores_its_own_choice_in_sample():
    pytest.importorskip("torch")
    from g123_transfer import leave_one_out

    assert leave_one_out(np.eye(3)) == 0
    assert leave_one_out(np.ones((3, 4))) == 1
    assert leave_one_out(np.array([[1, 0], [0, 1], [0.5, 0.5]])) == pytest.approx(1 / 6)
    with pytest.raises(ValueError):
        leave_one_out(np.ones((1, 4)))


def test_final_four_cannot_always_reach_threshold():
    from g123_ceiling import ceiling

    assert ceiling([0.4] * 16 + [0.6] * 4, 4) == pytest.approx(0.52)
    assert ceiling([0.5] * 8, 8) == 1
    with pytest.raises(ValueError):
        ceiling([0.25], 2)


def test_exploration_supports_rare_winners_without_action_identity():
    pytest.importorskip("torch")
    from g123_probe import alternative

    p = np.array([0.995, 0.004, 0.001])
    y = np.array([[0.1, 0.1, 0.8], [0.1, 0.1, 0.7], [0.1, 0.1, 0.0]])
    z = alternative(p, p, y, 0.1)
    assert np.isclose(z.sum(), 1) and z[2] > 0.2
    assert np.allclose(z[::-1], alternative(p[::-1], p[::-1], y[:, ::-1], 0.1))
    assert np.allclose(p, alternative(p, p, np.ones_like(y), 0.1))
