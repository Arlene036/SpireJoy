"""Check both ablations, hidden-state isolation and delayed resource settlement."""

import numpy as np
import pytest

import g139_play as play
from g139_report import contrasts
from joyrm.conversion139 import chains


def test_matched_policies():
    assert len(set(play.TEST)) == len(play.TEST) == 1000
    assert min(play.TEST) > max(play.prev.TEST)
    for x, y in (("local", "bridge"), ("context", "joint")):
        assert play.folder(play.ARMS[x]) == play.folder(play.ARMS[y])
    assert play.folder(play.ARMS["joint"]) != play.folder(play.ARMS["local"])
    assert contrasts(1, 3, 4, 6) == (2, 3, 0)
    assert 4 + 4 * 3 == 4 + 4 * 2 + 2 * 2


def test_delayed_transitive_and_duplicate_paths():
    parents = {1: [], 3: [], 4: [3], 5: [3, 4], 7: []}
    flows = [(1, 3, "marked"), (1, 4, "generated"), (1, 7, "generated")]
    z = chains(parents, flows, [(10, 5, 3), (11, 5, 2), (11, 7, 0)], {10: 3, 11: 3})
    assert z["immediate"] == 0 and z["triggers"] == 3
    assert z["converted"] == z["indirect_only"] == 2
    assert z["paid_turns"] == z["output_plays"] == 1
    assert z["recurrence"] == pytest.approx(1 / 3)
    assert chains(parents, flows, [(10, None, 4)], {10: 3})["converted"] == 0
    with pytest.raises(ValueError):
        chains(parents, [(3, 1, "marked")], [], {})
    with pytest.raises(ValueError):
        chains(parents, [], [(11, 12, 7)], {11: 2})


def test_project_conditional_not_skip():
    pytest.importorskip("torch")
    from g139_train import rotations

    gen = np.random.default_rng(139)
    for _ in range(50):
        p = gen.dirichlet([0.4, 0.3, 2, 1])
        cards = np.array([True, True, False, True])
        q = gen.random((4, 4))
        y, z, scale = rotations(q, p, cards, 0.08)
        assert (z >= 0).all() and np.allclose(z.sum(axis=1), 1) and 0 <= scale <= 1
        assert np.array_equal(y[:, ~cards], z[:, ~cards])
        base = p[cards] / p[cards].sum()
        cond = z[:, cards] / z[:, cards].sum(1, keepdims=True)
        assert np.allclose(cond.mean(axis=0), base, atol=1e-10, rtol=0)
        assert (np.abs(cond - base).sum(1) <= 0.24 + 1e-10).all()
        q[:, cards] = q[:, cards][:, 0:1]
        _, z, _ = rotations(q, p, cards, 0.08)
        assert np.allclose(z[:, cards] / z[:, cards].sum(1, keepdims=True), base)
    with pytest.raises(ValueError):
        rotations(q[:2], p, cards, 0.08)


def test_discard_contrast_excludes_no_alternative():
    from diagnose_discards139 import stats

    def arm(flag, mass, clear):
        return {"flag": flag, "mass": mass, "raw": mass, "means": [clear, 0, 0]}

    opts = [arm(False, 0.6, 0.25), arm(True, 0.1, 1), arm(True, 0.3, 0.5)]
    a = {"stream": 2, "action": 0, "arms": opts}
    b = {"stream": 3, "action": 1, "arms": opts}
    d = stats([a, b, dict(b, arms=opts[1:])])
    assert d["flagged"]["n"] == 2 and d["flagged"]["mixed"] == 1
    assert d["flagged"]["lower_clear"] == 1
    assert d["unflagged"]["higher_clear"] == 1
    assert d["unflagged"]["actual_then_alternative"][1][0] == 0.75
    assert d["unflagged"]["mean_flagged_mass"] == pytest.approx([0.4, 0.4])
