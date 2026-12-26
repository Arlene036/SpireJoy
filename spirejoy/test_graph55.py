"""Regression tests for temporal cutoffs and the controlled interventions."""

import numpy as np
import pytest

from g54_prefix import TEST as PREVIOUS
from g55_bank import FIELDS, SPLITS, TEST, future, offset
from g55_play import ARMS


def test_no_eval_or_cross_panel_overlap():
    ids = [*TEST, *PREVIOUS]
    for start, n, _ in SPLITS.values():
        ids.extend(range(start, start + n))
    assert len(TEST) == 1000 and len(ids) == len(set(ids))
    for policy, online in [
        ("return", "rplan"),
        ("predict", "pplan"),
        ("joint", "full"),
        ("off", "poff"),
    ]:
        assert ARMS[online]._replace(parent="raw") == ARMS[policy]
        assert ARMS[online].planner and not ARMS[policy].planner


def test_outcome_window():
    gates = {
        "gates54": [
            [0, 1, 0, None, None],
            [1, 1, 16, 0, "boss"],
            [8, 1, 16, None, None],
            [11, 2, 17, 1, "monster"],
        ]
    }
    assert offset(gates, 5, True) == 0
    assert offset(gates, 8, False) == 1
    assert offset(gates, 12, True) == 1
    with pytest.raises(ValueError):
        offset(gates, 8, True)
    b = [
        {"cleared": x, "room": room}
        for x, room in ((True, "boss"), (True, "monster"), (False, "boss"))
    ]
    assert future(b, False) == [1, 1, 0, 1]
    assert future(b[1:], False) == [1, 0, 0, 0]
    assert future(b[:1], True) == [1, 1, 1, 1]
    assert future([], False) == [0, 0, 0, 0]


def test_primary_vs_auxiliary():
    pytest.importorskip("torch")
    from g55_train import score, targets

    v = np.zeros((2, 3, len(FIELDS)))
    v[:, 1, 2:6] = 1
    v[:, 0, 6:] = 1
    row = {"returns": v, "logits": np.zeros(3), "is_combat": False}
    base, aux = targets(row, "terminal")
    y, other = targets(row, "predict")
    shaped, _ = targets(row, "joint")
    assert np.allclose(base, y) and np.array_equal(aux, other)
    assert np.allclose(base, 1 / 3)
    assert shaped.argmax() == 1 and shaped[0] == shaped[2]
    assert np.allclose(score(v, True), [[0, 0.2, 0]] * 2)
    with pytest.raises(ValueError):
        targets(row, "wrong")


def test_forecast_gradient_and_padding():
    t = pytest.importorskip("torch")
    from types import SimpleNamespace

    from g55_train import Forecast, center

    class Net(t.nn.Module):
        def __init__(self):
            super().__init__()
            self.x = t.nn.Parameter(t.randn(1, 3, 32))
            self.base = SimpleNamespace(head_combat=Head())

        def forward(self, b, e):
            return self.base.head_combat(self.x, self.x[:, 0], e)

    class Head(t.nn.Module):
        def forward(self, a, b, c):
            return a.sum(-1)

    actor = Net()
    probe = Forecast()
    x = SimpleNamespace(is_combat=t.tensor([True]))
    z, f = probe(actor, x, t.zeros_like(actor.x), detach=True)
    f.sum().backward()
    assert actor.x.grad is None
    z1, f1 = probe(actor, x, t.zeros_like(actor.x))
    assert t.equal(z, z1) and t.equal(f, f1)
    f1.sum().backward()
    assert actor.x.grad.abs().sum() > 0
    assert not actor.base.head_combat._forward_pre_hooks
    c = center(t.tensor([[[1.0], [3.0], [98.0]]]), t.tensor([[True, True, False]]))
    assert t.equal(c[0, :2, 0], t.tensor([-1.0, 1.0]))


def test_without_combat_prior_only():
    pytest.importorskip("torch")
    from g55_train import targets

    v = np.zeros((2, 3, len(FIELDS)))
    r = {
        "returns": v,
        "logits": np.array([1.0, 2.0, -2.0]),
        "local": np.zeros(3),
        "is_combat": False,
    }
    assert np.array_equal(targets(r, "joint")[0], targets(r, "open")[0])
    r["is_combat"] = True
    assert np.allclose(targets(r, "open")[0], 1 / 3)
    assert not np.allclose(targets(r, "joint")[0], 1 / 3)


def test_rank_does_not_use_outcomes_to_choose():
    pytest.importorskip("torch")
    from g55_audit import rank_future

    q = np.zeros((3, 2, len(FIELDS)))
    q[:, 1, 2:6] = 1.0
    f = np.zeros((2, 7))
    f[0, 3] = 0.8
    z = np.array([0.0, 2.0])
    result = rank_future([{"returns": q}], [f], [z])
    assert result["disagree"] == 1
    assert result["vs_policy"]["progress"][0] < -0.85
    assert result["vs_uniform"]["combined"][0] == pytest.approx(-0.1)
    f[1] = f[0]
    tied = rank_future([{"returns": q}], [f], [z])
    assert tied["disagree"] == 0
    assert tied["vs_uniform"]["progress"][0] == 0.0


def test_offer_window_excludes_earlier_fights(monkeypatch):
    import g55_offers as audit

    def fight(events):
        return {"events": [[i, (1, 0, 0, e)] for i, e in enumerate(events)]}

    draw = ["draw", 3, audit.CARD, True]
    discard = ["discard", 1]
    g = {
        "bosses": {
            "0": fight([draw, discard]),
            "1": fight([draw]),
            "2": fight([discard]),
        }
    }
    monkeypatch.setattr(audit, "pay", lambda g, start: [0.0] * 9)
    monkeypatch.setattr(audit, "events_after", lambda b, n: None)
    x = audit.settle(g, 1)
    assert x["drawn"] and x["discard"] and not x["discard_in_draw_fight"]
    assert not x["played"] and not x["marked"]
    assert audit.settle(g, 0)["discard_in_draw_fight"]


def test_decision_count_includes_targets_only_once():
    from g55_offers import opportunities

    windows = [
        [11, [10, 10, 12], [1, 2, 1], [2, 1, 0], 2],
        [12, [10, 12], [3, 1], [2, 0], 0],
        [13, [10, 12], [1, 1], [2, 1], 0],
    ]
    game = {
        "probes51": [
            [11, 0, 1, 1, 1, [[0, 1, 2]], 0, 2],
            [13, 0, 1, 1, 1, [[1, 1]], 0, 0],
        ]
    }
    x = opportunities(game, windows, 10)
    assert x["could"] and x["legal"] == x["policy_top"] == 2
    assert x["selected"] == x["trial_top"] == x["trial_below"] == 1


def test_planner_switch_is_scoped_to_continuations():
    # The generated runner itself is exercised against the original binary
    # on every recorded suffix in g55_offers.
    from g39_build import WORK
    from g55_windows import patch

    p = WORK / "examples/scratch39.rs"
    if not p.exists():
        pytest.skip("requires private runner sources")
    s = patch(p.read_text())
    assert s.index("if path.first.is_some(){\n            match") < s.index(
        "SPIRE_SUFFIX55"
    )
    assert s.count("SPIRE_SUFFIX55") == 1
