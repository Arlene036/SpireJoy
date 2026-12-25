"""Behavioral checks for the directional pair experiment. No local games required."""

import numpy as np
import pytest

import g20_analysis as audit
from g19_run import OLD
from g19_run import TEST as PREVIOUS
from g20_aux import balance, objective, semantics
from g20_data import TASKS, observed
from g20_predict import interval, losses, report
from g20_run import ACTORS, EXTRA, FIRST, HOLD, MAIN, TEST, TRAIN


def test_panels():
    assert len(set(HOLD + TEST)) == 1032
    assert set(HOLD + TEST).isdisjoint(OLD + PREVIOUS + TRAIN + FIRST)
    assert len(set(EXTRA)) == len(EXTRA) == 128
    assert set(EXTRA) < set(TEST)
    assert ACTORS["off"] == ACTORS["guide"]
    assert set(MAIN) == {"guide", "standard", "win"}


def test_presence_is_not_payment():
    a, b = "A", "B"
    f = {(a, b)}
    g = {(b, a)}
    empty = ({a}, set(), set())
    send = ({a, b}, f, f)
    other = ({a, b}, g, g)
    assert observed(a, b, [empty, empty]) == [0] * 7
    assert observed(a, b, [empty, ({a, b}, f, set())]) == [1, 1, 0, 0, 0, 0, 0]
    assert observed(a, b, [empty, send]) == [1, 1, 0, 1, 0, 1, 0]
    assert observed(b, a, [send, empty]) == [1, 0, 1, 0, 1, 1, 0]
    assert observed(a, b, [send, other]) == [1] * 7
    with pytest.raises(ValueError):
        observed(a, b, [empty])
    with pytest.raises(ValueError):
        observed(a, b, [empty, ({a, b}, g, f)])


def test_multilabel_and_direction():
    rows = [[0, "A", "B", [2], [0, 1, 2], [], []]]
    y = semantics(rows, np.array([2, 2, 0]), 3)
    np.testing.assert_allclose(y[0], [[0.5, 0, 0.5, 0], [0, 0, 0, 1]])


def test_mask_and_gradient_cap():
    t = pytest.importorskip("torch")
    p = {
        "mask": t.tensor([0.0, 2.0]),
        "y": t.zeros((2, 1)),
        "role": t.ones((2, 2, 2)) * 0.5,
    }
    logit = t.ones((2, 1), requires_grad=True)
    role = t.tensor([[[1.0, 2.0], [1.0, 2.0]]] * 2, requires_grad=True)
    a, b = objective((logit, role), p, (2, 2))
    (a + b).backward()
    assert not logit.grad[0].item() and logit.grad[1].item() > 0
    assert role.grad[0].abs().sum() > 0
    prior = {logit: t.ones_like(logit)}
    logit.grad.fill_(-5)
    out = balance({"x": [logit]}, prior)["x"]
    assert out["cosine"] == pytest.approx(-1)
    np.testing.assert_allclose(logit.grad, 0.5, atol=1e-6)


def test_stream_average_and_cluster():
    p = np.array([0.3, 0.3])
    a, b = losses(p, np.array([0.0, 1.0]))
    c, d = losses(p[:1], np.array([0.5]))
    assert c.item() == pytest.approx(a.mean())
    assert d.item() == pytest.approx(b.mean())
    assert interval(np.array([1.0, 0.0]), [1, 1], np.array([1.0, 2.0])) == [1 / 3] * 3


def test_no_fake_negatives():
    keys = [("h", s, 0, 1, "A", "B") for s in (1, 2)]
    w = np.array([0.0, 2.0])
    y = np.zeros((2, len(TASKS)))
    y[1] = 1.0
    out = report(
        np.ones(2, bool), keys, {"typed": y * 0.8}, {}, y, np.ones((2, 2, 2)), w
    )
    assert out["clusters"] == 1 and out["streams"] == 2
    assert out["positives"] == [2] * len(TASKS)
    np.testing.assert_allclose(out["models"]["typed"]["brier"], 0.04)


def test_intersection_and_ranking():
    np.testing.assert_equal(audit.ranks([3, 5, 3]), [1.5, 3, 1.5])
    rows = [
        dict.fromkeys(audit.KEYS, 0.0) | {"joy": i, "pulse": p, "seed": i}
        for i, p in enumerate([3, 1, 2, 4])
    ]
    out = audit.audit(rows, 3)
    assert out["intersection"] == 1 and out["high"] == 2
    assert out["examples"]["pulse_only"]["seed"] == 0
    with pytest.raises(ValueError):
        audit.audit(rows, 6)


def test_generated_hits_require_distinct_instances(monkeypatch):
    def stub(ids):
        return {
            "ids": {"a": ids},
            "turns": {"a": {1, 2}},
            "total": 20,
            "hits": audit.Counter(a=10),
        }

    monkeypatch.setattr(audit, "generation", stub)
    r = audit.recurrence([{1}, {2, 3}])
    assert (
        r["generated_hit_share"] == 0.5
        and r["recurs_generated"]
        and not r["new_instances"]
    )
    assert audit.recurrence([{1, 2}, {3, 4}])["new_instances"]


def test_different_payoffs_cannot_be_spliced():
    from g20_generation import counts, sustained

    a = {"A": (0.60, 0.55, 3), "B": (0.10, 0.90, 2)}
    b = {"A": (0.20, 0.95, 2), "B": (0.70, 0.70, 2)}
    assert sustained(a, b) == (0.20, 0.20)
    assert sustained(a, {"A": (0.80, 0.80, 1)}) == (0.0, 0.0)
    assert sustained(a, {"A": (0.80, 0.80, 2)}) == (0.60, 0.55)
    out = counts([[0] * 5, [1, 1, 0, 0.60, 0.55]])
    assert out["sustained"] == out["joy_only"] == 1 and out["runs"] == 2
    assert out["continuous_over_starts"] == pytest.approx(0.275)


def test_higher_weight_respects_skip_and_mapping():
    from g20_cards import increase

    u = np.array([0, 1, 50, 0])
    z = np.array([1, 0, 0, -1])
    assert increase(z, u, 0, [0, 1], 3.5) == 1
    z[3] = 2
    assert increase(z, u, 3, [0, 1], 30) == 3
