"""Regression tests for the scratch curriculum and the terminal rule comparison."""

import pytest

from g105_bank import TEST, jobs, train
from g105_receipts import axes
from g105_signal import conflicts, draft
from joyrm.banked105 import banked, evaluate


def test_only_cleared_battles_can_change_accumulated_joy():
    assert banked([], []) == 0
    assert banked([0.5, 0.4, 1], [True, True, False]) == pytest.approx(0.9 / 28)
    assert banked([1] * 32, [True] * 32) == 1
    with pytest.raises(ValueError):
        evaluate({}, full=False)
    for scores, outcomes in [
        ([1], [None]),
        ([], [True]),
        ([1], []),
        ([1], [1]),
        ([1.1], [False]),
        ([-0.1], [True]),
        ([float("nan")], [True]),
    ]:
        with pytest.raises(ValueError):
            banked(scores, outcomes)


def test_disjoint_holdouts():
    roots = jobs()
    assert len({s for h, s in roots}) == 96
    assert len(set(TEST)) == 1000
    assert set(TEST).isdisjoint(s for h, s in roots)
    for hero in ("Ironclad", "Silent"):
        assert sum(train(s) for h, s in roots if h == hero) == 36
    with pytest.raises(ValueError):
        train(TEST[0])


def test_conflicts_separate_losses_and_ties():
    def entry(a, b, won=0):
        return {
            "transfer": {
                "combat_roots": {
                    "Silent/early": {"outcomes": [[0, a, 0, None], [won, b, 1, None]]}
                }
            }
        }

    z = conflicts([entry(0.8, 0.5), entry(0.8, 0.8), entry(0.8, 0.2, 1)], "Silent")[
        "early"
    ]
    assert z["loss_better"] == z["clear_better"] == z["tie"] == 1
    assert z["split"] == 3
    assert z["all_fail"] == 2


def test_draft_compares_skip_on_unseen_stream_with_all_takes():
    def menu(opening):
        return {
            "hero": "Silent",
            "opening": opening,
            "phase": "late",
            "options": 3,
            "chosen": 1,
            "kinds": [17, 18, 17],
            "values": [[0, x, 0, 0, 0, 0] for x in [0.2, 0.8, 0.4]] * 4,
        }

    z = draft([{"outcomes": [menu(1), menu(1), menu(2)]}], "Silent")["late"]
    assert z["skip_consistent"] == z["menus"] == 3
    assert z["unique"] == 2
    assert z["leave_out"]["skip_signed_gain"][0] == pytest.approx(0.25)
    assert z["leave_out"]["joy"][0] == pytest.approx(0.8 - 1.4 / 3)


def test_high_battle_score_is_not_proof_of_reuse():
    a = axes({"burst": 1, "chain": 1, "flow": 1, "reuse": 0}, False)
    assert a["high_zero"] == a["high_loss"] == a["triple_zero"] == 1
    assert a["clear"] == a["reuse_cap"] == 0


def test_reverse_positions_keep_the_target_action_out_of_the_prefix():
    pytest.importorskip("torch")
    from g105_train import choose

    rows = {
        s: {
            "actions": [[1, j, 2] for j in range(24)] + [[10, j, 2] for j in range(24)],
            "gates": [(0, 2, 0, 0, True), (6, 3, 0, 0, True)],
            "won": 0,
            "acts": 2,
            "floor": 40,
        }
        for s in range(6)
    }
    for kind in ("lead2", "late"):
        chosen = choose(rows, kind, {})
        assert len({(s, len(cut)) for s, cut in chosen}) == 24
        for s, cut in chosen:
            assert cut == rows[s]["actions"][: len(cut)]
            assert rows[s]["actions"][len(cut)][0] == (1 if kind == "lead2" else 10)
        assert len(chosen[0][1]) > len(chosen[-1][1])


def test_boss_counters_reconcile_with_disjoint_outcomes():
    from g105_receipts import audit_totals

    t = {
        "boss_high": 2,
        "boss_high_loss": 1,
        "boss_high_won": 1,
        "boss_battles": 6,
        "last_boss_turns": 6,
        "boss_total": 6,
    }
    audit_totals({"Silent": t})
    with pytest.raises(ValueError):
        audit_totals({"Silent": {**t, "boss_high": 4}})
