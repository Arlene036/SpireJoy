"""Scratch start, whole-episode rewards and post-hoc paired analyses."""

from collections import Counter

import numpy as np
import pytest

from g114_play import TEST as PREVIOUS
from g115_activation import conditional
from g115_eval import TEST
from g115_receipts import recurrence, windows
from joyrm import late115


def test_temporal_kernel():
    assert late115.recent([]) == 0
    for n in (1, 5, 21):
        assert late115.recent([0.4] * n) == pytest.approx(0.4)
    first = late115.recent([1, 0, 0, 0, 0])
    assert late115.recent([0, 0, 0, 0, 1]) == pytest.approx(2 * first)
    assert first > 0
    for x in (np.nan, -1, 1.01, np.inf):
        with pytest.raises(ValueError):
            late115.recent([0.5, x])


def test_keeps_defeat_and_numerical_order(monkeypatch):
    def credit(b, limit):
        assert limit == 8
        return ({k: b["v"] for k in late115.WEIGHTS},)

    monkeypatch.setattr(late115, "credit", credit)
    monkeypatch.setattr(late115, "baseline", lambda _: {"won": False, "joy": 0})
    fights = {
        str(i): {"v": float(i == 10), "cleared": i != 10, "events": []}
        for i in reversed(range(11))
    }
    sample = {"bosses": fights, "hp": 1, "deck": []}
    result = late115.evaluate(sample, full=True)
    assert not result["won"]
    assert result["average"] == pytest.approx(1 / 11)
    assert result["joy"] == pytest.approx(late115.recent([0] * 10 + [1]))
    assert result["joy"] > result["average"]
    assert result == late115.evaluate(dict(sample, hp=99, deck=["x"] * 50), full=True)


def test_windows_and_recurrence_separate_success():
    v = windows([(1, True, 0.3)] * 3 + [(2, True, 0.4)] * 2 + [(2, False, 0.9)])
    assert v["six"] == v["loss_n"] == v["final_loss_lift"] == 1
    assert v["recent"] > v["mean_j"]
    assert v["first3"] == pytest.approx(0.3)
    a = Counter(burn_turns=3, reuse_to_hit=1, cleared=True)
    b = Counter(burn_turns=1, cleared=True)
    z = recurrence([a, b, a, Counter(dict(a, cleared=False))])
    assert z["burn_turns_pairs"] == 3
    assert z["burn_turns_paired_runs"] == z["burn_turns_paired_clears"] == 1
    assert z["reuse_to_hit_paired_runs"] == 1
    assert not z["reuse_to_hit_paired_clears"]
    assert not z["discard_turns_pairs"]


def test_within_arm_probabilities_even_at_extreme_logits():
    z = np.array([-1000.0, -1000.0 + np.log(3), 1.0, 1.0])
    v = conditional(z, np.array([1, 1, 0, 0], bool))
    np.testing.assert_allclose(v, [[0.25, 0.75, 0, 0], [0, 0, 0.5, 0.5]])
    with pytest.raises(ValueError):
        conditional(z, np.ones(4, bool))


def test_new_openings_and_reset_schedule():
    assert len(set(TEST)) == len(TEST) == 1000
    assert not set(TEST).intersection(PREVIOUS)
    torch = pytest.importorskip("torch")
    from g115_start import compare

    x = torch.ones(3)
    assert compare({0: [x, 0.1]}, {0: [x.clone(), 0.1]})
    assert not compare((x,), (x.double(),))
    assert not compare([1], [True])
    assert not compare(x, x + 1)


def test_cross_stream_ranking_inverts_when_payoffs_reverse():
    from g115_consistency import held

    a, b = [0, 1, 1, 0.5, 1], [0, 0, 0, 0, 0]
    out = held(np.array([[a, b], [b, a]]))
    assert out["mean"]["observed_gain"] == 0.25
    assert out["mean"]["held_gain"] == -0.25
    assert out["late"]["held_three"] == -0.5
    assert out["contrast"]["tv"] == 0
    tied = held(np.array([[a, a], [a, b]]))
    assert tied["late"]["agreement"] == tied["late"]["chance"] == 0.5
    assert tied["late"]["held_gain"] == 0
    with pytest.raises(ValueError):
        held(np.ones((1, 2, 5)))


def test_context_contrasts_cluster_repeated_openings():
    from g115_context import aggregate

    def row(s, v):
        return {"opening": s, "status": "ok", "expectation": [[v] * 7, [0] * 7]}

    x = aggregate([row(1, 0), row(2, 1), row(2, 1), {"status": "cap"}])
    assert x["openings"] == 2 and x["valid"] == 3
    assert x["delta"]["clear"][0] == 0.5
    assert aggregate([])["openings"] == 0
