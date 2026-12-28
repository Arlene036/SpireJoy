"""Guard against terminal-label leakage and over-counting repeated practice starts."""

import pytest


def test_reverse_curriculum_stops_before_the_target():
    from g78_schedule import root

    history = [[10, 1, 4], [1, 0, 1], [10, 2, 3], [2, 0, 1]] + [[1, 0, 2]] * 8
    r = {"actions": history, "hero": "Silent", "opening": 42, "start": 3}
    for i in range(32):
        _, _, kind, cut, sweep = root(r, i, "finish")
        assert (kind, sweep) == ("finish", "1,2")
        assert cut == history[: 10 - 2 * (i // 8)]
        assert root(r, i, "late")[3] == history[: 2 if i < 16 else 0]
    with pytest.raises(ValueError):
        root(r, 0, "unknown")


def test_joy_only_hides_both_replicas_and_keeps_audit_intact():
    pytest.importorskip("torch")
    from g73_policy import value
    from g78_policy import without_win

    a = {"cleared": 1, "acts": 0, "joy": 0.6, "won": 1}
    b = {"cleared": 1, "acts": 0, "joy": 0.6, "won": 0}
    branch = {"cleared": 1, "acts": 0, "won": 0.5, "joy": 0.6, "streams": [a, b]}
    data = [(a, [{"dtype": 10, "branches": [branch]}, {"dtype": 2}])]
    [(m, rows)] = without_win(data)
    x = rows[0]["branches"][0]
    assert rows[1] == {"dtype": 2}
    assert all(value(v, "full") == pytest.approx(0.3) for v in [x, m, *x["streams"]])
    assert value(a, "full") == pytest.approx(0.8)
    assert value(branch, "win") == pytest.approx(0.5)
    assert a["won"] == 1 and branch["streams"] == [a, b]


def test_paired_resets_and_changed_actions():
    from g78_distance import reduce

    a = ["Ironclad", "last", 23, 7900000, 1, [10, 0, 4]]
    b = [*a[:4], 0, [10, 2, 4]]
    summary = reduce({"full": [a], "other": [b]})["other"]["Ironclad/last"]
    assert summary["only_full"] == summary["different_action"] == 1
    with pytest.raises(ValueError):
        reduce({"full": [a], "other": [[*b[:5], [10, 2, 3]]]})


def test_separate_held_out_starts_and_temperatures():
    from g77_play import TEST as old
    from g78_panel import COUNT, START
    from g78_play import TEST, settings

    assert len(set(TEST)) == 1000
    assert not set(TEST).intersection(old + list(range(START, START + COUNT)))
    for cold, parent in [("cold", "full"), ("sharpen", "strict")]:
        cmd, env = settings(cold, "Silent", TEST[0])
        ref, base = settings(parent, "Silent", TEST[0])
        assert cmd == ref
        assert list(map(float, env.pop("SPIRE_FAMILIES60").split(","))) == [0.3, 1, 1]
        assert list(map(float, base.pop("SPIRE_FAMILIES60").split(","))) == [1, 1, 1]
        assert env == base


def test_repeated_drafts_use_new_streams_and_track_revisited_options():
    from g78_repeat import REPS, results

    rows = [[0, i, 40, [[17, 4], [18, 0]], [1, 0]] for i in range(REPS)]
    obs = [{"options": 2, "values": [[0], [1], [0], [0]]}]
    assert results(rows, obs) == {
        "training_reps": 2,
        "training": [0, 1],
        "fresh": [REPS, 0],
    }
    with pytest.raises(ValueError):
        results(rows[:-1], obs)
    rows[0][3].reverse()
    with pytest.raises(ValueError):
        results(rows, obs)
