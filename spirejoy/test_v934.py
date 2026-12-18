from collections import Counter

import pytest

from test_v923 import HIT, TABLE, fight
from test_v928 import panel
from test_v931 import draw, path, play
from v9_data import validate
from v9_score import raw
from v928_eight import prepare_eight
from v931_chain import measure as control
from v934_profile import contrast
from v934_reuse import OUT, measure, returns


def paid(actions):
    boss = fight(actions)
    trace = raw(boss, k=None, detail=True)
    return [trace["nodes"][i] for i in sorted(returns(boss, trace))]


def test_redraw_requires_same_instance_two_paid_turns_and_distinct_source():
    first = play(1, HIT)
    last = play(2, draw(1)) + play(1, HIT)
    assert paid(first + [10] + last) == [1]
    assert not paid(first + last)
    assert not paid(play(1) + [10] + last)
    assert not paid(play(3, HIT) + [10] + last)
    assert not paid(first + [10] + play(2, draw(1)) + play(1))
    assert not paid(first + [10] + play(1, draw(1)) + play(1, HIT))
    assert not paid(first + [10, draw(1)] + play(1, HIT))
    assert not paid(first + [10] + play(2, ["draw", 1, "1", True]) + play(1, HIT))
    assert not paid(first + [10] + play(2, draw(1)) + [11] + play(1, HIT))
    assert not paid(first + [["burn", 1, "1"], 10] + last)


def test_support_can_pay_off_but_unspent_resources_cannot():
    actions = play(1, draw(2)) + play(2, HIT) + [10] + play(3, draw(1))
    assert paid(actions + play(1, ["block", 1]) + [["incoming", 1]]) == [1]
    assert not paid(actions + play(1, ["block", 1]))
    assert paid(actions + play(1, ["discard", 4, "4"]) + play(4, HIT, auto=True)) == [1]
    assert not paid(actions + play(1, draw(5)) + [11] + play(5, HIT))


def test_repeat_credit_bounded_and_merged_with_existing_turn():
    def score(actions):
        boss = fight(actions)
        game = {"won": True, "bosses": {"1": boss, "2": boss}}
        stats = Counter()
        before, after = measure(game, TABLE, "R", stats)
        assert before == control(game, TABLE, "R")[1]
        return after - before, stats

    seq = play(1, HIT, HIT) + [10] + play(2, draw(1)) + play(1, HIT, HIT)
    gap, stats = score(seq)
    assert gap == pytest.approx(0.05)
    assert stats["return_turns"] == stats["return_plays"] == 2
    assert score(seq + path(4))[0] == 0
    assert score(seq + [11] + play(6))[0] < gap
    short = [1] + play(1, HIT) + [2] + play(2, draw(1)) + play(1, HIT)
    assert score(short)[0] == pytest.approx(0.125)
    assert measure({"won": False}, TABLE, "R") == (0.0, 0.0)
    with pytest.raises(ValueError, match="both boss"):
        measure({"won": True, "bosses": {}}, TABLE, "R")


def test_joint_and_ranking_rows_match_including_losses():
    row = {
        "dtype": 10,
        "a": 0,
        "n_classes": 2,
        "is_combat": False,
        "cls_kind": [17, 18],
    }
    b = fight(play(1, HIT) + [10] + play(3, draw(1)) + play(1, HIT))
    games = []
    for i in range(9):
        game = {
            "start": i,
            "end": i + 1,
            "counts": [1, 0],
            "won": i != 8,
            "picks": [[1, 1, [[17, 1], [18, 0]], 0, 0]],
            "bosses": {"1": b, "2": b},
        }
        if i:
            game["fork"] = (0, 1, (i - 1) // 2, (i - 1) % 2, 2)
        games.append(game)
    episodes, grid = validate(
        games, {0: row}, range(9), "R", TABLE, boss_pool="mean_reuse"
    )
    value = measure(games[0], TABLE, "R")[1]
    assert value > control(games[0], TABLE, "R")[1]
    assert all(e[3] == value for e in episodes[:-1])
    assert grid[0][0, 0, 1] == value
    assert episodes[-1][3] == grid[0][3, 1, 1] == 0


def test_grid_guards():
    assert contrast(panel([-0.05] * 8), panel([0.05] * 8))["reversed"] == 1
    with pytest.raises(ValueError, match="credit"):
        contrast(panel([0.0] * 8), panel([0.13] * 8))
    with pytest.raises(ValueError, match="credit"):
        contrast(panel([0.0] * 8), panel([-0.01] * 8))
    wrong = panel([0.0] * 8)
    wrong[0, 0] = 0
    with pytest.raises(ValueError, match="matched"):
        contrast(panel([0.0] * 8), wrong)
    with pytest.raises(ValueError, match="mismatched"):
        prepare_eight(output=OUT, boss_pool="mean_chain")
    with pytest.raises(ValueError, match="mismatched"):
        prepare_eight(boss_pool="mean_reuse")


def test_frozen_audit_separates_return_from_chain_and_counts_once():
    from collections import defaultdict

    from v934_audit import encounter

    cards = defaultdict(Counter)
    seq = play(1, HIT) + [10] + play(2, draw(1)) + play(1, HIT, HIT)
    result = encounter(fight(seq), cards)
    assert result["return_only_turns"] == result["raised"] == 1
    assert cards["1"]["manual_return"] == 1
    assert cards["1"]["manual"] == 2
    assert cards["2"]["return_plays"] == 0
    both = encounter(fight(seq + path(4)), defaultdict(Counter))
    assert both["return_plays"] == both["active_turns"] == 1
    assert both["return_only_turns"] == both["raised"] == 0
