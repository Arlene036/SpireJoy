import numpy as np
import pytest

from g22_reward import scores
from g24_batches import targets as previous
from g25_credit import continuation, targets
from g25_signal import decision

LOSS = [0, 0, 0]
HIGH = [1, 0.95, 0.95]
LOW = [1, 0.2, 0.2]
REF = [0.1, 0.2, 0.4, 0.6, 0.8]


def option(base, *alts):
    if not alts:
        return [base, [], {}]
    return [base, [1, 2], {"1": [988, [base, LOW]], "2": [989, [base, *alts]]}]


def test_credit_can_reach_failed_investment_without_best_branch_selection():
    lines = [option(LOSS, HIGH, LOSS, LOSS), option(LOSS)]
    np.testing.assert_allclose(
        continuation(lines, REF), [[0, 0, 0.125, 0.125], [0, 0, 0, 0]]
    )
    control, old_child = previous(lines, REF, 1)
    changes, new_child = targets(lines, REF, 1)
    assert control[1].sum() == 0 and changes[1, 0, 1] == 0.0625
    np.testing.assert_array_equal(control[0], changes[0])
    assert old_child.keys() == new_child.keys() == {989}
    np.testing.assert_array_equal(old_child[989], new_child[989])


def test_terminal_only_and_uniform_ties():
    rows = [option(HIGH), option(HIGH), option(LOW)]
    np.testing.assert_array_equal(previous(rows, REF, 1)[0], targets(rows, REF, 1)[0])
    assert decision(targets(rows, REF, 1)[0][1]).tolist() == [0.5, 0.5, 0.0]
    np.testing.assert_array_equal(decision(np.zeros((3, 3))), np.full(3, 1 / 3))


def test_action_order_does_not_matter_and_zero_losses_count():
    a = [option(LOW, HIGH, LOW, LOSS), option(HIGH)]
    b = [option(HIGH), option(LOW, LOSS, HIGH, LOW)]
    z = continuation(a, REF)
    assert z[0, 2] == 0.875
    assert z[0, 3] == pytest.approx(0.75 * scores(LOW, REF)[2] + 0.125)
    np.testing.assert_allclose(z, continuation(b, REF)[::-1])


def test_invalid_or_wrong_location_is_rejected():
    with pytest.raises(ValueError, match="graph-selected"):
        targets([option(LOW, HIGH), option(LOSS)], REF, 0)
    incorrect = option(LOSS, HIGH)
    incorrect[2]["2"][1] = [HIGH, HIGH]
    with pytest.raises(ValueError, match="greedy"):
        continuation([incorrect, option(LOSS)], REF)


def test_frozen_credit_location_uses_no_names_or_test_outcomes():
    line = option(HIGH, LOSS, LOW)
    other = option(HIGH, LOSS, LOW)
    other[2]["1"][1] = [LOSS, LOSS]
    np.testing.assert_array_equal(continuation([line], REF), continuation([other], REF))


def test_repeat_checks_separate_function_name_trigger_and_actual_output():
    from types import SimpleNamespace

    from g25_evidence import evidence, indicators

    plays = {
        i: SimpleNamespace(uid=i + 11, generated=False, key=k, turn=2)
        for i, k in enumerate(("first", "middle", "last", "other"))
    }
    up = {
        0: set(),
        1: {("play", 0)},
        2: {("play", 1), ("relic", 112)},
        3: {("play", 1), ("relic", 113)},
    }
    events = [
        (0, (2, 0, 0, ["hit", 0, 5, 0, 1, ["self"]])),
        (1, (2, 0, 0, ["incoming"])),
    ]

    def read(ledger):
        return evidence(up, events, plays, ledger, (11, 4))

    a = read([(0, 2, 4), (0, 2, 3)])
    b = read([(0, 3, 5)])
    assert len(a[0]) == 2
    assert indicators(a, a)["same_relic_pair"] == 1
    assert indicators(a, a)["same_chain"] == 1
    assert indicators(a, b)["same_chain"] == 0
    assert indicators(a, b)["same_function"] == 1
    assert indicators(a, b)["same_relic"] == 0
    c = read([(1, 2, 3)])
    assert indicators(a, c)["same_function"] == 0
    assert indicators(a, c)["same_relic"] == 1
    assert not any(indicators(read([(0, 2, 0)]), read([])).values())
    plays[2].generated = True
    assert not read([(0, 2, 5)])[0]


def test_direction_of_gap_and_choice_are_distinct():
    from g25_conflict import compare

    scores = {
        k: np.array([[0.0, 1.0], [0.0, 1.0]])
        for k in ("parent", "win", "guide", "credit")
    }
    scores.update(
        {
            k + "Off": np.array([[2.0, 0.0], [0.0, 1.0]])
            for k in ("parent", "win", "guide", "credit")
        }
    )
    scores["creditOff"][0, 1] = 1.0
    obs = [np.array([[1.0, 0.1], [0.0, 0.5]]), np.zeros((2, 2))]
    r = compare(scores, [{1}, set()], obs, ["w", "u"])
    assert r["counts"]["switches"] == r["counts"]["with_partner"] == 1
    assert r["counts"]["credit_kept_off"] == 0
    assert r["w"]["away"] == r["u"]["toward"] == 1
    assert r["credit_update"]["mean"] == r["vs_win"]["mean"] == 1


def test_off_turn_providers_are_present_for_lineage():
    from g25_evidence import play_index

    plays = play_index(
        [
            (0, (1, 0, 0, ["enemy"])),
            (1, (1, 0, 0, ["play", 11, "original", True])),
            (2, (1, 0, 0, ["gen", 23, "copy", "hand", True])),
            (3, (2, 0, 0, ["play", 23, "copy", False])),
        ]
    )
    assert not plays[1].generated
    assert plays[3].generated
