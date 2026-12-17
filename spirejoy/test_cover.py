from copy import deepcopy

import pytest

from pulse_schedule import candidates, verify_replay
from pulse_trace import account, identify, observations, without_extra
from test_video_rules import event, fight, game, strike
from v9_collect import collect


def replay(index):
    picks = [
        [act, 0, [[17, x] for x in opts] + [[18, 0]], 0, i]
        for i, (act, opts) in enumerate(
            [(1, [1, 2]), (1, [2, 3]), (2, [1, 3]), (2, [4])]
        )
    ]
    n = len(picks[index][2])
    return [{"picks": picks}] + [
        {"fork": [index, picks[index][0], 0, i, n]} for i in range(n)
    ]


def test_whole_menu_replay():
    original = replay(1)
    assert candidates(original) == {0: {1, 2}, 1: {2, 3}, 2: {1, 3}}
    assert candidates(original, match_act=True) == {0: {1, 2}, 1: {2, 3}}
    verify_replay(original, replay(2), 2)
    for changed, idx in [(replay(3), 3), (replay(2)[:-1], 2), (replay(0), 2)]:
        with pytest.raises(ValueError):
            verify_replay(original, changed, idx)
    g = deepcopy(original)
    g[1]["won"] = True
    with pytest.raises(ValueError, match="same intervention"):
        verify_replay(original, g, 1)
    g = replay(2)
    g[0]["picks"][0][3] = 1
    with pytest.raises(ValueError, match="natural path"):
        verify_replay(original, g, 2)


def test_different_collect_plan_fails_closed(tmp_path):
    folder = tmp_path / "out"
    actor = tmp_path / "binary"
    actor.write_bytes(b"fixture")
    folder.mkdir()
    (folder / "roots.json").write_text("{}")
    for roots in [None, {"Ironclad-10": 1}, {"Ironclad-10": 1, "Silent-10": 2}]:
        with pytest.raises(ValueError, match="schedule"):
            collect(
                folder, [actor, actor], range(10, 11), "sweep", actor=actor, roots=roots
            )


def delayed(uid=12, *, target=3, alias="opaque", repeated=True):
    return fight(
        event(1, "play", 2, "A", False, 0),
        event(1, "power", alias, 7, False, [target, None]),
        event(1, "finish", 2, "A"),
        event(1, "hit", 3, 10, 3, False, [None, 7, [[alias, 12, 7]]]),
        event(
            2, "hit", 3, 3, 0, False, [None, 6, [[alias, uid, 6 if repeated else 7]]]
        ),
    )


def test_unknown_amounts_do_not_get_free_credit():
    r = delayed()
    assert account(r)["traced"] == 0
    assert account(r)["unmarked"] == 10
    # Effective HP caps the second packet. Status amounts use unclamped damage.
    assert identify(observations(r))["recurrent"] == 10
    assert identify(observations(r), shift=1)["recurrent"] == 0
    assert identify(observations(r, require_player=True))["recurrent"] == 0
    next(e for _, (_, _, _, e) in r["events"] if e[0] == "power")[4][1] = "self"
    assert identify(observations(r, require_player=True))["recurrent"] == 10
    assert identify(observations(delayed(alias="renamed")))["recurrent"] == 10
    for b in (delayed(13), delayed(target=4), delayed(repeated=False)):
        assert identify(observations(b))["recurrent"] == 0
    r["events"][-1][1][3][5][2].append(["another", 13, 6])
    assert identify(observations(r))["recurrent"] == 0


def test_scope_trace_and_partition():
    r = delayed()
    r["events"][-1][1][3][5][0] = "self"
    assert identify(observations(r))["recurrent"] == 0
    reduced = without_extra(game(r))
    assert len(reduced["bosses"]["1"]["events"][-1][1][3]) == 5
    with pytest.raises(ValueError, match="missing telemetry"):
        without_extra(reduced)
    p = account(
        fight(
            *strike(2, 22, 30),
            event(2, "hit", 4, 10, 0, True),
            event(2, "hit", 5, 5, 0, False),
        )
    )
    assert (p["total"], p["traced"], p["outside"], p["unmarked"]) == (45, 30, 10, 5)


def test_rare_does_not_imply_good():
    import numpy as np

    from cover_audit import generalizes, ranks

    grid = np.array([[0.2, 1], [0.8, 0], [0.6, 0.5], [1, 0.7]])
    prior = np.array([10.0, 0.0])
    evidence = generalizes(grid, prior)
    assert len(evidence) == 1
    assert evidence[0] == pytest.approx((0.8, -0.4, 0))
    assert generalizes(grid, np.zeros(2)) == []
    assert not generalizes(np.ones_like(grid), prior)
    with pytest.raises(ValueError):
        generalizes(grid[:3], prior)
    record = ranks(
        [{"logits": prior, "scores": [0.1, 0.5], "new": 0, "new_p": [0.8, 0.2]}]
    )
    assert record["counts"] == {
        "rare": 1,
        "won": 1,
        "best": 1,
        "now_first": 0,
        "higher": 1,
    }


def test_greedy_checks_keep_replay_error_separate():
    from cover_moves import compare

    r = {
        "n_classes": 2,
        "a": 0,
        "sample": True,
        "logits": [1, 0],
        "win": 0,
        "pulse": 1,
        "win_p": [0.7, 0.3],
        "pulse_p": [0.2, 0.8],
    }
    out = compare([r, dict(r, a=1, logits=[0, 1])])
    assert out["mean_tv"] == pytest.approx(0.5)
    assert (out["changed"], out["replay_drift"], out["different_on_stable_rows"]) == (
        2,
        1,
        1,
    )
    for bad in (dict(r, a=1), dict(r, sample=False), dict(r, win_p=[0.3, 0.3])):
        with pytest.raises(ValueError):
            compare([bad])
