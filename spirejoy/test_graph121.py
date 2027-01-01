"""Scratch 121. Outcomes are labels only. No player choices enter the objective."""

import numpy as np
import pytest

from g26_eval import HEROES
from g119_entries import RETIRED
from g121_bank import FIELDS, decisions
from g121_entries import SOURCES
from g121_late import ARMS, TEST, credit, folder, mix, shrink
from g121_play import prior


def test_same_checkpoints_and_disjoint_groups():
    used = set(RETIRED)
    for modules in SOURCES.values():
        for m in modules:
            assert not used.intersection(m.TEST)
            used.update(m.TEST)
    assert len(set(TEST)) == 1000 and not set(TEST) & used
    assert folder(ARMS["kl"]) == prior.folder(prior.ARMS["joint"])
    assert folder(ARMS["parent"]) == prior.folder(prior.ARMS["parent"])
    assert (
        ARMS["off"]._replace(graph=1)
        == ARMS["joint"]
        == ARMS["boost"]._replace(graph=1)
    )
    assert len({folder(ARMS[k]) for k in ("joint", "kl", "no_win", "finals")}) == 4


def test_late_entry_uses_first_eligible_not_first_win():
    g = {
        "trace54": [[1, 0, 3], [1, 0, 1], [1, 0, 2], [1, 0, 4]],
        "probes51": [
            (0, 4, 0, 1, 2),
            (1, 5, 0, 1, 3),
            (2, 5, 0, 1, 3),
            (3, 5, 0, 1, 3),
        ],
    }
    t = {"first": 5}
    for won in (False, True):
        assert list(decisions(dict(g, won=won), t, "late")) == [(1, 2, 5)]
        assert list(decisions(dict(g, won=won), t, "boss")) == [(1, 2, 5)]


def test_only_terminal_signal_is_switched_on_late_slots():
    y = np.zeros((3, 2, len(FIELDS)))
    y[:, :, FIELDS.index("J")] = 0.6
    y[:, 0, FIELDS.index("clear")] = 1
    assert np.array_equal(credit(y, False), credit(y, True))
    y[:, 1, FIELDS.index("won")] = 1
    np.testing.assert_allclose(credit(y, False), 0.3)
    np.testing.assert_allclose(credit(y, True), [[0.3, 0.8]] * 3)
    np.testing.assert_allclose(shrink(credit(y, True)), [-0.25, 0.25])
    np.testing.assert_allclose(shrink(credit(y, False)), 0)
    with pytest.raises(ValueError):
        shrink(np.full((3, 2), np.nan))


def test_curriculum_is_paired_balanced_and_outcome_blind():
    base = [{"hero": h, "late": False} for h in HEROES for _ in range(16)]
    pools = [[{"hero": h, "late": True, "index": i} for i in range(9)] for h in HEROES]
    mixed = mix(base, pools, 13)
    assert mixed == mix(base, pools, 13)
    for i, h in enumerate(HEROES):
        block = mixed[16 * i : 16 * (i + 1)]
        assert all(v["hero"] == h for v in block)
        assert [v["late"] for v in block] == [False] * 14 + [True] * 2
        assert block[-1] != block[-2]
    assert all(not v["late"] for v in base)
    with pytest.raises(ValueError):
        mix(base, pools[::-1], 13)


def test_gap_replicates_and_permutation_equivariance():
    pytest.importorskip("torch")
    from g121_train import pairs

    y = np.array([[1.0, 0.0, 1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    assert not pairs(y).any()
    assert not pairs(np.array([[0.005, 0]] * 3)).any()
    y = np.array([[0.5, 0.2, 0.1], [0.9, 0.2, 0.5], [0.6, 0.2, 0.3]])
    w = pairs(y)
    assert w.sum() == pytest.approx(1)
    assert w[0, 1] > 0 and w[1, 0] == 0
    order = [2, 0, 1]
    np.testing.assert_allclose(pairs(y[:, order]), w[order][:, order])
    np.testing.assert_allclose(pairs(y + np.arange(3)[:, None]), w)
    assert not pairs(np.array([[0.1, 0], [0.1, 0], [0, 1]])).any()
    with pytest.raises(ValueError):
        pairs(y[:1])


def test_direction_padding_and_flat_menu():
    torch = pytest.importorskip("torch")
    from g121_train import pairs, rank_loss

    scores = torch.zeros(2, 3, requires_grad=True)
    group = [{"rank": pairs(np.array([[1.0, 0.0]] * 3))}, {"rank": np.zeros((3, 3))}]
    v = rank_loss(scores, group)
    assert v.item() == pytest.approx(np.log(2) / 2)
    v.backward()
    np.testing.assert_allclose(
        scores.grad.numpy(), [[-0.25, 0.25, 0.0], [0.0, 0.0, 0.0]]
    )
    assert rank_loss(scores - scores.grad, group).item() < v.item()


def test_raw_ranking_and_decision_ranking_can_disagree():
    pytest.importorskip("torch")
    from g121_fit import measure

    w = np.array([[0.0, 1.0], [0.0, 0.0]])
    v = measure(np.array([1.0, 0.0]), np.array([0.3, 0.7]), w, np.array([1.0, 0.0]))
    assert v["raw"] == 1 and v["used"] == 0 and v["score"] == pytest.approx(0.3)


def test_temperature_and_search_affect_different_quantities():
    pytest.importorskip("torch")
    from g121_bias import distribution, variants

    logits = np.array([2.0, 0.0])
    offset = np.array([-3.0, 0.0])
    ref = distribution(logits + offset, 0.3)
    d = variants(logits, offset, ref)
    assert d["standard"].argmax() == d["warm"].argmax() == 1
    assert d["warm"].max() < d["standard"].max()
    assert d["bare"].argmax() == 0
    with pytest.raises(ValueError):
        variants(logits, offset, d["bare"])


def test_portable_artifacts_are_relative_and_reject_collisions(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from g121_publish import portable

    monkeypatch.chdir(tmp_path)
    absolute = str(tmp_path / "one.py")
    assert portable([{"sources": {absolute: "abc"}}]) == [
        {"sources": {"one.py": "abc"}}
    ]
    with pytest.raises(ValueError):
        portable({absolute: "foo", "one.py": "other"})
    with pytest.raises(ValueError):
        portable({str(tmp_path.parent / "other.py"): "abc"})
