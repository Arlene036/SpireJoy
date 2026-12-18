from collections import Counter
from copy import deepcopy

import pytest

from test_v923 import HIT, TABLE, fight
from test_v928 import panel
from v9_data import validate
from v9_score import raw
from v927_blend import measure as common
from v931_chain import connected_turns, measure
from v931_profile import contrast


def play(uid, *events, auto=False):
    name = str(uid)
    return [["play", uid, name, auto, 0], *events, ["finish", uid, name]]


def draw(uid):
    return ["draw", uid, str(uid), False]


def connected(actions):
    b = fight(actions)
    return connected_turns(b, raw(b, k=None, detail=True))


def path(start):
    return (
        play(start, draw(start + 1))
        + play(start + 1, draw(start + 2))
        + play(start + 2, HIT)
    )


def test_connected_paths_require_a_settled_two_step_chain():
    assert connected(path(1)) == 1
    assert connected(path(1) + path(4)) == 1
    assert connected(path(1) + [10] + path(1)) == 2
    assert connected(play(1, draw(2), draw(3)) + play(2, HIT) + play(3, HIT)) == 0
    assert connected(play(1, draw(2)) + play(2, draw(3)) + play(3)) == 0
    assert connected(play(1, draw(2)) + [10] + play(2, draw(3)) + play(3, HIT)) == 0
    assert connected(play(1, draw(2)) + play(2, draw(1)) + play(1, HIT)) == 0


def test_automatic_payoff_and_consumed_block():
    setup = play(1, draw(2)) + play(2, ["discard", 3, "3"])
    assert connected(setup + play(3, HIT, auto=True)) == 1
    assert connected(setup + play(3, HIT)) == 0
    block = play(1, draw(2)) + play(2, draw(3)) + play(3, ["block", 1])
    assert connected(block) == 0
    assert connected(block + [["incoming", 1]]) == 1


def test_chain_changes_neither_control_nor_win_targets():
    b = fight(path(1))
    g = {"won": True, "bosses": {"1": b, "2": b}}
    original = deepcopy(g)
    stats = Counter()
    before, after = measure(g, TABLE, "R", stats)
    assert g == original
    assert before == common(g, TABLE, "R")[1]
    assert after == pytest.approx(0.75 * before + 1 / 9)
    assert stats["connected_turns"] == 2
    fast = fight([1] + path(1))
    base, trial = measure(dict(g, bosses={"a": fast, "b": fast}), TABLE, "R")
    assert trial == pytest.approx(0.75 * base + 0.25)
    assert measure({"won": False}, TABLE, "R") == (0.0, 0.0)
    with pytest.raises(ValueError, match="both boss"):
        measure({"won": True, "bosses": {}}, TABLE, "R")


def test_joint_and_fork_labels_are_identical():
    opts = [[17, 1], [18, 0]]
    row = {
        "dtype": 10,
        "a": 0,
        "n_classes": 2,
        "is_combat": False,
        "cls_kind": [17, 18],
    }
    games = []
    for i in range(9):
        g = {
            "start": i,
            "end": i + 1,
            "counts": [1, 0],
            "won": i != 8,
            "picks": [[1, 1, opts, 0, 0]],
            "bosses": {"1": fight(path(1)), "2": fight([])},
        }
        if i:
            g["fork"] = (0, 1, (i - 1) // 2, (i - 1) % 2, 2)
        games.append(g)
    eps, grids = validate(games, {0: row}, range(9), "R", TABLE, boss_pool="mean_chain")
    value = measure(games[0], TABLE, "R")[1]
    assert all(e[3] == value for e in eps[:-1])
    assert grids[0][0, 0, 1] == value
    assert eps[-1][3] == grids[0][3, 1, 1] == 0


def test_guard_legal_options_and_paired_rewards():
    control = panel([0.1] * 8)
    new = panel([-0.01] * 8)
    assert contrast(control, new)["reversed"] == 1
    with pytest.raises(ValueError, match="weight"):
        contrast(control, panel([-0.4] * 8))
    new[1, 0] = 0
    with pytest.raises(ValueError, match="changed"):
        contrast(control, new)


def test_archive_rejects_inconsistent_scoring_before_disk_access():
    from v928_eight import prepare_eight
    from v931_chain import OUT

    with pytest.raises(ValueError, match="mismatched treatment"):
        prepare_eight(output=OUT)
    with pytest.raises(ValueError, match="mismatched treatment"):
        prepare_eight(boss_pool="mean_chain")


def test_audit_counts_distinct_plays_with_overlapping_paths():
    from v931_audit import participation

    b = fight(
        play(1, draw(2))
        + play(2, draw(3), draw(4))
        + play(3, HIT, HIT)
        + play(4, HIT, auto=True)
        + play(5, HIT)
    )
    _, turns, cards = participation(b)
    assert turns == 1 and sum(c["participating"] for c in cards.values()) == 4
    assert cards["1"]["first"] == cards["2"]["middle"] == cards["3"]["last"] == 1
    assert cards["4"]["manual_participating"] == cards["5"]["participating"] == 0


def test_observations_do_not_count_transformation_or_plays_as_picks(tmp_path):
    import csv
    import json

    from v931_audit import summarize_silent

    info = {
        "policy": "candidate",
        "role": "Silent",
        "starts": 96,
        "cards": {
            "C": {
                "additions_runs": 1,
                "additions": 1,
                "after_transform_deck_card": 1,
                "manual_plays_runs": 1,
                "manual_plays": 7,
            }
        },
    }
    (tmp_path / "Silent-decks.json").write_text(json.dumps(info))
    (tmp_path / "usage.csv").write_text(
        "policy,role,card,offers_runs,offers,taken_runs,taken,taken_and_manual_runs\ncandidate,Silent,C,3,4,0,0,0\n"
    )
    (tmp_path / "after.csv").write_text(
        "policy,role,card,manual,later_draw\ncandidate,Silent,C,2,0\n"
    )
    (tmp_path / "participation.csv").write_text(
        "policy,role,card,manual,manual_participating\ncandidate,Silent,C,2,0\n"
    )
    summarize_silent(tmp_path, "candidate")
    with (tmp_path / "Silent-windows.csv").open() as f:
        (row,) = csv.DictReader(f)
    assert row["reward_taken"] == "0" and row["run_after_transform_deck_card"] == "1"
    assert row["run_manual_plays"] == "7" and row["boss_manual"] == "2"
    info["cards"]["C"]["manual_plays"] = 1
    (tmp_path / "Silent-decks.json").write_text(json.dumps(info))
    with pytest.raises(ValueError, match="inconsistent counts"):
        summarize_silent(tmp_path, "candidate")
