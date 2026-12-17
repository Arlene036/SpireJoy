import numpy as np
import pytest

from accord_audit import audit_pair
from accord_fit import score
from accord_flow import support
from accord_report import first_change
from accord_review import columns
from accord_trial import DEV, validate_split
from tempo_fit import comparisons
from test_video_rules import event, fight, strike


def test_frozen_panel_and_stream_cancellation():
    validate_split()
    assert len(DEV) == 64
    x = np.array([[[1, 1, 1], [1, 0, 0]]], dtype=float)
    y = np.concatenate([x, x[:, ::-1, :]])
    assert list(comparisons(y, 2)) == []
    d = audit_pair(x, y, x, 2)
    assert d["opposed"] == d["erased"] == d["single_right"] == d["pool_tie"] == 1
    assert d["pool_right"] == d["reversed"] == 0
    assert not list(comparisons(y, 0))
    z = y.copy()
    z[0, 1] = 0
    assert list(comparisons(z, 2)) == [(1, 0, 0.5)]
    assert list(comparisons(z, 0)) == [(0, 1, 0.5)]
    headings, values = columns(x, y)
    assert len(headings) == 6 and values[-1] == [[2, 2, 0.6], [2, 2, 0.6]]


def test_repeated_actions_require_full_coverage_and_correct_policy_stream():
    class Rule:
        def target(self, g):
            return float(g["won"])

    rule = Rule()
    rule.base = rule
    a, b = ({"fork": [8, 2, 4, j, 2], "won": True} for j in (0, 1))
    assert np.all(score([a, b], 8, 2, rule, (1, 2, 3), first=4) == 1)
    for xs in [[a], [b, b], [a, b, {**b, "fork": [8, 3, 4, 1, 2]}]]:
        with pytest.raises(ValueError):
            score(xs, 8, 2, rule, (1, 2, 3), first=4)
    with pytest.raises(ValueError):
        score([a, b], 8, 2, rule, (1, 2, 3))


def test_same_hit_needs_both_draw_and_spending_not_just_same_turn():
    source = [
        event(1, "play", 1, "sender", False, 0),
        [1, 1, 0, ["gain", 1]],
        event(1, "draw", 2, "card", False),
        event(1, "finish", 1, "sender"),
        event(1, "spend", 1),
    ]
    paid = strike(1, 2, 5)[1:]
    assert support(fight(*source, *paid))["joint_hits"] == 1
    assert not support(fight(*source, *strike(1, 3, 5), *paid))["joint_hits"]
    assert not support(fight(*source, event(1, "enemy"), *paid))["joint_hits"]
    assert not support(fight(*source, *strike(2, 2, 5)[1:]))["joint_hits"]
    # Spend out of the opening balance. The newly generated energy is still unused.
    with_opening = [
        source[0],
        [1, 2, 0, ["gain", 1]],
        *source[2:4],
        [1, 1, 0, ["spend", 1]],
    ]
    assert not support(fight(*with_opening, *paid))["joint_hits"]


def test_first_change_requires_same_offer_and_prefix():
    a = {"picks": [[1, 4, [[17, 123], [18, 0]], 0, 98]]}
    b = {"picks": [[1, 4, [[17, 123], [18, 0]], 1, 98]]}
    assert first_change([a, a], [a, b]) == {
        "changed": 1,
        "same": 1,
        "to_skip": 1,
        "act_1": 1,
        "from_skip": 0,
    }
    with pytest.raises(ValueError):
        first_change([a], [{**a, "won": True}])
    b["picks"][0][2][0][1] = 456
    with pytest.raises(ValueError):
        first_change([a], [b])


def test_projection_diagnostic_is_offset_invariant(monkeypatch):
    import accord_margin

    monkeypatch.setattr(accord_margin, "load_vocab", lambda: {5: (None, "JUGGLING")})
    rows = [{"opts": [(17, 5), (18, 0)]}]
    d = accord_margin.decompose("Ironclad", rows, [[1, 6]], [[9, 12]])
    assert d["JUGGLING"]["gap"] == 5 and d["JUGGLING"]["lift"] == 2
    assert d["JUGGLING"]["correction"] == 1 and d["JUGGLING"]["full"] == 0
    assert d == accord_margin.decompose("Ironclad", rows, [[0, 5]], [[0, 3]])
