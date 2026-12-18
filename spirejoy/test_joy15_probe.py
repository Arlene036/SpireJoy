"""Synthetic and aggregate controls for offline interventions. No player records."""

from copy import deepcopy
from itertools import product

import pytest

from joy15_measure import contrast, measure, stable, validate, verify_prefix
from joy15_panel import target
from joy15_probe import replace


def sequence(actions):
    return {
        "boss": "sample",
        "original": [1, 3],
        "events": [
            [i, [turn, 3, 0, a]]
            for i, (turn, a) in enumerate([(0, ["begin"]), *actions])
        ],
    }


def sample():
    return sequence(
        [
            (2, ["play", 1, "A", False]),
            (2, ["draw", 2, "A", False]),
            (2, ["finish", 1]),
            (2, ["play", 2, "A", False]),
            (2, ["hit", 3, 13, 6, True, ["self", 7, []]]),
            (2, ["hit", 3, 6, -900, True, ["self", 906, []]]),
            (2, ["finish", 2]),
            (5, ["hit", 4, 33, 10, False, [None, 23, []]]),
            (9, ["hit", 4, 10, 0, False, [None, 10, []]]),
        ]
    )


def test_damage_caps_at_kill_and_delayed_effects_are_retained():
    test = sample()
    assert measure(test, False) == (0, 13, 36, 46, 1, 1)
    # Ordinary draw provides no witnessed edge. Duplicate IDs are separate objects.
    assert target(test, "refund") == ([1, 2], "other", "transfer")
    test["events"][2][1][3][3] = True
    assert measure(test, True) == (1, 13, 36, 46, 0, 0)
    assert target(test, "refund") == ([1, 2], "other", "control")
    with pytest.raises(ValueError):
        measure(test, None)


def test_interaction_sign_and_artifacts():
    # Effects are additive in output but non-additive in thresholded victory.
    rows = {
        0: (1, 100),
        1: (0, 70),
        2: (0, 80),
        3: (0, 50),
        9: (1, 90),
        10: (1, 95),
        11: (0, 80),
    }
    assert contrast(rows, 1) == (1, 30)
    assert contrast(rows, 1, 2) == (1, 0)
    assert contrast(rows, 2, 1, True) == (-1, -5)
    assert stable([contrast(rows, 1, 2), contrast(rows, 1, 2, True)], 1) == "mixed"
    with pytest.raises(ValueError):
        contrast(rows, 1, 1)
    with pytest.raises(KeyError):
        contrast(rows, 1, 4)


def test_generation_rejects_drift():
    assert replace("on", [("on", "off")]) == "off"
    for s in ("", "onon"):
        with pytest.raises(ValueError):
            replace(s, [("on", "off")])


def arm(k, stream):
    return {
        "u": [1, 2],
        "stream": stream,
        "arm": k,
        "attempted": [1, 2],
        "blocked": [i for i in (1, 2) if k & i],
        "step": 2,
        "slot": 0,
        "mechanism": "other",
        "path": "transfer",
        "name": "",
        "eligible": 0,
        "slots": 4,
        "chained": False,
        "denied": 0,
        "won": True,
        "battle": sample(),
    }


def test_noop_and_missing_switch_are_distinct():
    full = arm(0, 0)
    suppressed = arm(1, 0)
    verify_prefix(full, suppressed, {1})
    verify_prefix(full, full, {3})
    with pytest.raises(ValueError, match="before disabled"):
        verify_prefix(full, full, {1})
    with pytest.raises(ValueError, match="unseen"):
        verify_prefix(full, suppressed, {3})
    suppressed["battle"]["events"][0][1][1] = 4
    with pytest.raises(ValueError, match="before disabled"):
        verify_prefix(full, suppressed, {1})


def test_all_matched_arms_required_and_null_must_be_exact():
    arms = [arm(k, s) for k, s in product((0, 1, 2, 3, 8, 9, 10, 11), range(2))] + [
        arm(16, 0)
    ]

    def check(data):
        return validate(data, sample(), [1, 2], [0, 1])

    assert len(check(arms)) == 2
    with pytest.raises(ValueError, match="incomplete"):
        check(arms[:-1])
    with pytest.raises(ValueError, match="duplicate"):
        check(arms + arms[:1])
    for field, value, error in [
        ("won", False, "null replay"),
        ("eligible", 1, "unpaired"),
        ("blocked", [1], "mismatched"),
    ]:
        bad = deepcopy(arms)
        bad[-1][field] = value
        with pytest.raises(ValueError, match=error):
            check(bad)


def test_reward_shadow_requires_verified_coverage_on_every_game():
    from joy15_shadow import shadow
    from joyrm.joy13 import STYLES, payment

    q = {
        "output": 0.5,
        "engine": 0.5,
        "realization": 0.5,
        "conversion": 0.4,
        "reuse": 0.3,
        "styles": dict.fromkeys(STYLES, 0),
    }
    q.update(payment(**q))
    complete = (q, 0.5, [0.7, 0.9])
    lack = (q, 0.5, [None, 0.3])
    assert shadow([complete, lack], 1) == shadow([complete, complete], 0)
    assert shadow([complete], 0.5)[0]["J"] == pytest.approx(q["joy"] + 0.125 * 0.15)
    with pytest.raises(ValueError):
        shadow([(q, 0.5, [None])], 1)
    with pytest.raises(ValueError):
        shadow([complete], 2)


def test_pair_screen_does_not_pay_for_disconnected_or_unstable_deltas():
    from joy15_shadow import eligible, paid_path

    assert paid_path(sample(), [1, 2])
    assert not paid_path(sample(), [1, 3])
    rec = {
        "j": 2,
        "paid": True,
        "exposure6": 6,
        "n": 6,
        "max_d6": 900,
        "d": [[(0, 0, 200, 0, 0, 0)] * 6, [(0, 0, 100, 0, 0, 0)] * 6],
    }
    assert eligible(rec) == pytest.approx(0.05)
    for change in (
        {"j": 4},
        {"j": 0},
        {"paid": False},
        {"exposure6": 5},
        {"n": 3},
        {"max_d6": 1001},
    ):
        assert eligible(rec | change) is None
    rec["d"][0][5] = (1, 0, -1, 0, 0, 0)
    assert eligible(rec) is None


def test_loss_of_access_is_visible_separately_from_initial_exposure():
    from joy15_measure import analyze

    arms = [arm(k, 0) for k in (0, 1, 2, 3, 8, 9, 10, 11, 16)]
    for r in arms:
        if r["arm"] & 1:
            r["battle"]["events"] = r["battle"]["events"][:2] + [
                [2, [2, 3, 0, ["finish", 1]]]
            ]
            r["attempted"] = [1]
            r["blocked"] = [1]
    entries = analyze(arms, sample(), [1, 2], [0])
    joint = next(r for r in entries if r["j"])
    assert joint["exposure6"] == 1
    assert joint["cross6"] == 0
    assert joint["paid"]


def test_committed_component_audit_is_matched():
    import json
    from pathlib import Path

    data = json.loads(Path("results/joy15-probe.json").read_text())
    for label in ("Ironclad", "Silent"):
        summary = data[label]
        counts = summary["counts"]
        assert counts["fights"] == counts["sentinel"] == counts["exact"] == 8
        assert counts["replays"] == counts["fights"] * (6 * 13 + 1)
        assert counts["paired_null"] == 48
        assert (
            counts["blind_attempted"] <= counts["blind_card"] == counts["avoid"] == 240
        )
        assert (
            summary["interaction"]["total"]
            == summary["with_relic"]["total"] + summary["cards"]["total"]
            == 24
        )
    assert data["shadow"]["coverage"] == data["shadow"]["training_c"] == 0
    assert data["native_control"]["turn_energy_by_mask"] == [2, 1, 1, 1]
    assert data["nested_energy"]["turn_energy_by_mask"] == [1, 1, 1, 1]
