from collections import Counter

import pytest

from v93_profiles import events
from v93_schedule import bins, optimize, stats


def test_profile_uses_only_the_current_play_and_not_self_exhaust():
    actions = [
        ["discard", 2, "B"],
        ["play", 1, "A", False],
        ["play", 3, "C", True],
        ["burn", 3, "C"],
        ["gain", 1],
        ["finish", 3, "C"],
        ["draw", 4, "D", True],
        ["discard", 4, "D"],
        ["finish", 1, "A"],
    ]
    log = {"events": [[i, [1, 0, 0, x]] for i, x in enumerate(actions)]}
    assert list(events(log)) == [("C", {"gain"}), ("A", {"discard"})]
    log["events"].pop()
    with pytest.raises(ValueError, match="partial"):
        list(events(log))


def test_density_counts_deck_copies_and_includes_unknowns():
    assert bins(
        [("X", 2), ("Y", 1), ("Z", 17)], {"X": ["draw", "gain"], "Y": ["draw", "burn"]}
    ) == (3, 0, 2, 1)
    with pytest.raises(ValueError):
        bins([], {})


def test_pair_requires_same_act_and_different_support_preserving_new_count():
    lookup = {
        (1, 10): ({1, 2}, (0, 0, 0, 0)),
        (2, 20): ({3, 4}, (1, 1, 0, 0)),
        (2, 21): ({1, 4}, (1, 1, 0, 0)),
    }
    selected = {(1, 1): 10, (2, 1): 20}
    pool = {(1, 1): [10], (2, 1): [20, 21]}
    changed, best = optimize(pool, selected, lookup, Counter({3: 1}))
    assert changed[2, 1] == 21
    assert best["contrasts"] == 1
    assert stats({(1, 1): 10, (2, 2): 21}, lookup, {})["contrasts"] == 0
    assert optimize(pool, selected, lookup, {})[0] == selected
    assert selected[2, 1] == 20


def test_context_audit_needs_two_matching_comparisons_against_skip():
    from v93_audit import contrasts, relation

    opts = [(17, 1), (17, 1), (17, 2), (18, 0)]
    positive = relation(opts, [(1, 3)], 1)
    negative = relation(opts, [(3, 0)], 1)
    mixed = relation(opts, [(1, 3), (3, 0)], 1)
    partial = relation(opts, [(0, 2)], 1)
    assert mixed == (True, True, 0)
    assert relation(opts, [(0, 1)], 1) == (False, False, 0)
    cases = {
        1: [((0, 0), positive), ((1, 1), negative), ((1, 2), negative)],
        2: [((0, 0), positive), ((0, 2), partial)],
        3: [((0, 1), positive), ((0, 2), negative)],
        4: [((0, 0), positive), ((0, 2), (False, False, 0))],
    }
    assert contrasts(cases) == {
        "contrasts": 3,
        "both_ranked": 2,
        "both_vs_skip": 1,
        "opposite_vs_skip": 1,
    }
