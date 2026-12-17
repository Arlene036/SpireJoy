"""Evidence and split invariants for the paired coverage test."""

import numpy as np
import pytest

from orbit_evidence import observe, tier
from orbit_report import interaction
from orbit_trace import isolated, measure
from orbit_trial import DEV, validate_split
from reprise_expand import OPENINGS
from test_cover import delayed
from v9_collect import ROLES, TEST


def test_reserved_panel():
    validate_split()
    assert len(OPENINGS) == 32 and len(DEV) == 64
    assert not set(OPENINGS).intersection(DEV)
    assert not (set(OPENINGS) | set(DEV)).intersection(TEST)


def test_interaction_pairs_by_opening():
    def panel(n):
        return {r: [{"win": 1, "high": int(i < n)} for i in range(4)] for r in ROLES}

    rows = {
        "orbit": panel(4),
        "orbit_win": panel(2),
        "reprise": panel(3),
        "paired_win": panel(1),
    }
    report = interaction(rows)
    assert report["high"]["mean"] == 0
    rows["orbit_win"] = panel(1)
    report = interaction(rows)
    assert report["win"]["interval"] == [0, 0]
    assert report["high"]["mean"] == report["conditional"]["mean"] == 0.25
    rows["orbit_win"] = rows["paired_win"] = rows["reprise"]
    rows["orbit"] = rows["reprise"]
    assert interaction(rows)["conditional"]["interval"] == [0, 0]


def test_tier_counts_prior_exposure_and_includes_skip_in_returns_only():
    assert [tier(i) for i in range(7)] == ["0", "1", "2-4", "2-4", "2-4", "5+", "5+"]
    known = {7: {11, 22}}
    menu = (
        "Silent",
        2,
        "new",
        {},
        np.array([[[1, 0.9, 0.8], [0, 0, 0], [1, 0.2, 0.4]]]),
        [(17, 7), (17, 8), (18, 0)],
    )
    vocab = {7: ("", "X_CARD"), 8: ("", "Y_CARD")}
    scores = {"a": [[0.1, 0.2, 0.7]], "b": [[0.6, 0.2, 0.2]]}
    facts = observe("Silent", [menu], scores, known, vocab)
    assert facts["total"]["high_and_ordinary"] == 1
    assert facts["actors"]["a"]["skip"] == 1
    assert facts["actors"]["b"]["high"] == 1
    assert facts["actors"]["uniform"]["wins"] == pytest.approx(2 / 3)
    assert set(facts["prior_exposure"]) == {"2-4", "0"}
    assert facts["prior_exposure"]["2-4"]["unique_best"] == 1
    assert facts["prior_exposure"]["0"]["offers"] == 1
    assert not facts["observed_only"]
    with pytest.raises(ValueError, match="misaligned"):
        observe("Silent", [menu], {"a": [[0.1, 0.2]]}, known, vocab)


def test_isolated_terminal_packet_capped_and_separate_from_recurrence():
    d = measure(delayed())
    assert d["isolated_count"] == 0 and d["recurrent"] == 10
    d = measure(delayed(uid=77))
    assert d["isolated_loss"] == d["testable_loss"] == 3
    assert d["isolated_rotated"] == 0
    assert d["recurrent"] == 0
    for r in [delayed(target=5), delayed(repeated=False)]:
        assert measure(r)["isolated_loss"] == 0
    packet = (1, 258, 339, [(1, "X", 2, 339, True)])
    assert isolated([packet], [True])["isolated_loss"] == 258
    assert isolated([packet], [False])["isolated_loss"] == 0
    packet[-1].append((1, "Y", 4, 339, True))
    assert isolated([packet], [True])["isolated_loss"] == 0
    with pytest.raises(ValueError):
        isolated([packet], [])


def test_supplement_quotas_use_distinct_openings_and_skip_existing_positions():
    from orbit_balance import plan

    past = {(1, 0, 1): {1, 2}}
    available = {
        (1, 0, 1): {99, 98, 97},
        (1, 1, 1): {1, 2},
        (2, 8, 1): {1, 3},
        (2, 9, 2): {1, 4},
        (3, 2, 2): {2, 4},
        (4, 1, 3): {1, 5},
    }
    # Without another opening for act 1, prioritizing the unseen act 2
    # context leaves only a repeat within the original act and opening.
    with pytest.raises(ValueError, match="productive"):
        plan(past, available, 1)
    available[5, 6, 1] = {2, 3}
    chosen, counts = plan(past, available, 1)
    assert chosen == {2: 9, 5: 6, 4: 1}
    assert counts["quota"] == {1: 1, 2: 1, 3: 1}
    assert counts["before"]["types"][0] == 2 and counts["planned"]["types"][0] == 5
    renamed = {k: {t + 80 for t in v} for k, v in available.items()}
    assert plan({(1, 0, 1): {81, 82}}, renamed, 1) == (chosen, counts)
    with pytest.raises(ValueError, match="quota"):
        plan(past, available, 2)


def test_transfer_tracks_switches_separately_from_common_wins():
    from orbit_transfer import contrast
    from reprise_audit import COLUMNS

    y = np.ones((4, 3, len(COLUMNS)))
    y[:, 0, COLUMNS.index("reprise")] = 0.6
    assert contrast(y, 0, 1)["all_better"] == 1
    assert contrast(y, 0, 0)["changed"] == 0
    y[0, 1] = 0
    t = contrast(y, 0, 1)
    assert t["better"] == t["shared_wins"] == 3
    assert t["win_difference"] == -1 and t["high_difference"] == -1
    assert t["all_better"] == 0 and t["clean"] == 0
    with pytest.raises(ValueError):
        contrast(y[:3], 0, 1)


def test_review_recomputes_both_terminal_returns():
    from orbit_review import explain
    from reprise_reward import Reprise
    from test_reprise import chain
    from test_video_rules import fight, game

    won = game(fight(*chain(1, 10, 20), *chain(2, 10, 20)))
    rule = Reprise("Silent")
    sample = {"score": rule.base.target(won), "engine": rule.parent.target(won)}
    explain(sample, won, "Silent")
    check = sample["explanation"]
    assert check["terminal"] == pytest.approx(0.2 + 0.8 * rule.target(won), abs=1e-5)
    assert len(check["axes"]) == 3 and len(check["coverage"]) == 2
    lost = {"score": 0, "engine": 0}
    explain(lost, {"won": False}, "Silent")
    assert lost["explanation"]["terminal"] == 0


def test_cross_routes_draft_and_build_together_and_attributes_by_both_orders():
    from orbit_cross import CROSS, compare, views

    files = {"orbit_win": ["a", "b", "c"], "orbit": ["d", "e", "f"]}
    assert views(CROSS["rules_build"], files) == ["d", "b", "f"]
    assert views(CROSS["rules_combat"], files) == ["a", "e", "c"]
    d = {tag: np.zeros((2, 3)) for tag in CROSS}
    d["orbit"][:] = 1
    d["rules_build"][:, 0] = 1
    v = compare(d)
    assert v["total"]["wins"]["mean"] == v["build"]["wins"]["mean"] == 1
    assert v["combat"]["wins"]["mean"] == 0
    assert v["combat"]["high"]["mean"] == v["build"]["high"]["mean"] == 0.5
    assert v["interaction"]["joint"]["interval"] == [1, 1]
    d["orbit_win"][0, 1] = 1
    with pytest.raises(ValueError, match="invalid"):
        compare(d)


def test_cross_excludes_forced_runs_and_handles_deaths():
    from orbit_cross import outcomes

    assert outcomes({"won": False}, None) == (0, 0, 0)
    with pytest.raises(ValueError, match="autonomous"):
        outcomes({"won": True, "fork": []}, None)


def test_mixture_envelope_counts_interior_ties_but_not_dominated_actions():
    from orbit_envelope import attainable

    assert attainable([1, 0, 0.6, 0.4, 0.5], [0, 1, 0.6, 0.4, 0.5]) == [
        True,
        True,
        True,
        False,
        False,
    ]
    assert attainable([1, 0, 0.5], [0, 1, 0.5]) == [True, True, True]
    assert attainable([1, 1, 0], [0, 0, -1]) == [True, True, False]
    with pytest.raises(ValueError):
        attainable([1], [1, 2])
