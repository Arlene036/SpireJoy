"""Matched agreement, loss gradients, independent treatment and budget checks."""

import numpy as np
import pytest

import g141_play as play
from g141_report import contrasts


def test_same_search_untouched_action_space():
    assert min(play.TEST) > max(play.prev.TEST) and len(set(play.TEST)) == 1000
    assert contrasts(1, 2, 4, 8) == (2.5, 4.5, 3)
    assert len({play.folder(play.ARMS[k]) for k in play.NEW}) == 4
    assert play.folder(play.ARMS["control"]) == play.prev.folder(
        play.prev.ARMS["joint"]
    )
    for hero in ("Ironclad", "Silent"):
        for k in play.NEW:
            _, env = play.settings(k, hero, play.TEST[0])
            assert env["SPIRE_BLIND51"] == "3,4,30,110,1001,150,46,4"


def test_agreement_and_invariance():
    pytest.importorskip("torch")
    from g141_rank import pairs

    q = np.array([[0.6, 0.1, 0.55, 0.9]] * 2 + [[0.7, 0.2, 0.65, 0.1]] * 2)
    assert pairs(q).tolist() == [[0, 1], [2, 1]]
    order = np.array([1, 3, 0, 2])
    assert order[pairs(q[::-1, order])].tolist() == [[0, 1], [2, 1]]
    assert pairs(q * 0 + 0.8).shape == (0, 2)
    for invalid in [q[:3], q[:, :1], q * 2, q + np.nan, -q]:
        with pytest.raises(ValueError):
            pairs(invalid)


def test_menu_and_empty_gradient():
    torch = pytest.importorskip("torch")
    from g141_rank import WEIGHT, rank_loss

    assert WEIGHT == {"draft": 0.1, "combat": 0.25}
    raw = torch.zeros(3, 3, requires_grad=True)
    L = rank_loss(raw, [[(0, 1)], [(2, 1), (2, 0)], []])
    assert L.item() == pytest.approx(2 * np.log1p(np.e) / 3)
    L.backward()
    assert raw.grad[0, 0] < 0 and raw.grad[0, 1] > 0
    torch.testing.assert_close(raw.grad[0, 0], raw.grad[1, 2])
    assert not raw.grad[2].any()
    raw.grad = None
    rank_loss(raw, [[]] * 3).backward()
    assert not raw.grad.any()
    with pytest.raises(ValueError):
        rank_loss(raw, [])


def test_paired_graph_effects_only_compare_true_choices():
    from g141_graphcheck import KEYS, diffs

    options = dict.fromkeys(KEYS, 0)
    options["input"] = 1
    outcomes = {
        k + "_" + v: 0.23 * options[k]
        for k in KEYS
        for v in ("quality", "clear", "passed", "win", "full")
    }
    deltas = diffs(outcomes, options)
    assert deltas["joint-input_switch"] == 1
    assert deltas["joint-input_full"] == pytest.approx(-0.23)
    assert deltas["input-bare_full"] == pytest.approx(0.23)
    assert deltas["joint-bare_full"] == 0
    assert deltas["louder-joint_switch"] == 0
