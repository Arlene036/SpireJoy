from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest


def test_prefix_is_strict_and_balanced(monkeypatch):
    import g102_schedule as s

    gates = [
        (0, 1, 0, 1, "monster"),
        (3, 1, 0, 2, "boss"),
        (5, 2, 0, 3, "monster"),
        (7, 2, 0, 4, "elite"),
        (9, 3, 0, 5, "boss"),
    ]
    actions = [[1, i, 3] for i in range(14)]
    actions[0][2] = 1
    actions[3][0] = 10
    path = {"gates": gates, "actions": actions}
    assert s.decisions(path, 1, "monster") == [1, 2]
    assert s.decisions(path, 1, "boss") == [4]
    assert s.decisions(path, 2, "elite") == [7, 8]
    assert s.decisions(path, 3, "monster") == []

    def histories():
        return [
            {
                "hero": h,
                "opening": j + i * 100,
                "best": path if j < 6 else dict(path, gates=gates[:-1]),
            }
            for i, h in enumerate(s.HEROES)
            for j in range(60)
        ]

    def groups():
        return [[] for _ in range(104)] + [
            [
                [h, -1, tag, [0] if i < 2 else [], False]
                for h in s.HEROES
                for i, tag in enumerate(["lead1", "lead2"] + ["fresh"] * 6)
            ]
            for _ in range(24)
        ]

    monkeypatch.setattr(s, "curriculum", groups)
    monkeypatch.setattr(s, "read", histories)
    a, b, c = [s.schedule(k)[104:] for k in s.NEW]
    for h in s.HEROES:

        def jobs(plan, h=h):
            return [r for batch in plan for r in batch if r[0] == h and r[3]]

        early, hard, late = map(jobs, (a, b, c))
        assert len({r[1] for r in early}) == 48
        assert [r[1] for r in early] == [r[1] for r in hard]
        assert Counter(len(r[3]) for r in early) == {1: 24, 5: 24}
        assert Counter(len(r[3]) for r in hard) == {4: 24, 7: 24}
        assert hard[::2] == late[::2]
        assert len({(r[1], len(r[3])) for r in late[1::2]}) == 24
        assert all(r[3] == actions[: len(r[3])] for r in early + hard + late)
    monkeypatch.setattr(s, "TEST", [a[0][0][1]])
    with pytest.raises(ValueError):
        s.schedule("ordinary")


def test_swaps_and_cold_variants():
    from g101_play import TEST as previous
    from g102_bank import START
    from g102_play import ARMS, PAIRS, SWAPS, TEST, settings

    assert len(set(TEST)) == len(TEST) == 1000
    assert not set(TEST) & set(previous) and max(TEST) < START
    assert all(x in ARMS and y in ARMS for x, y in PAIRS)
    for k, (b, c) in SWAPS.items():
        args, e = settings(k, "Silent", 51)
        build, e_b = settings(b, "Silent", 51)
        combat, e_c = settings(c, "Silent", 51)
        assert e == e_b == dict(e_c, SPIRE_RELATION=e["SPIRE_RELATION"])
        assert args[1] == build[1] != combat[1] and args[2] == combat[2] != build[2]
    for k in ("chill", "saving"):
        c, e = settings(k, "Ironclad", 10)
        assert c == settings("full", "Ironclad", 10)[0]
        assert e["SPIRE_FAMILIES60"] == "0.30,1,1"
        assert ("1001" in e["SPIRE_BLIND51"]) == (k == "saving")


def test_reward_changes_choice_only_if_best_sets_disjoint():
    from g102_frontier import summarize

    y = np.zeros((4, 3, 7))
    y[:, :, 6] = 1
    y[:, 1, 1] = 0.25
    y[0, 2, 0] = 1
    assert summarize(y)["flip"] == 0
    y[1, 2, 0] = 1
    x = summarize(y)
    assert x["flip"] == x["won_split"] == 1 and x["attempts"] == 12
    y[1, 0, 6] = 0
    assert summarize(y) == {"menus": 1, "invalid": 1}
    with pytest.raises(ValueError):
        summarize(y[:3])


def test_active_exhaust_requires_live_snapshot_and_distinct_manual_hits(monkeypatch):
    import g102_cases as a

    events = {"burn": [(0, ["burn", 11])]}
    plays = {
        n: SimpleNamespace(
            i=n, uid=n, events=events if n == 0 else {"burn": []}, turn=2, auto=False
        )
        for n in (0, 2, 3)
    }
    turns = [(0, [0, 0, 0, ["hit"]])] * 5
    monkeypatch.setattr(a, "timeline", lambda b: (turns, plays))
    monkeypatch.setattr(
        a, "raw", lambda *args: {"ledger": [(2, 2, 12), (3, 2, 10), (4, 3, 3)]}
    )
    monkeypatch.setattr(a, "window", lambda *_: 4)
    z = [[12], [13], [], [], [10, 11]]
    battle = {"zones": [(1, 2, z)], "original": [10, 4], "cleared": True}
    assert "half_multi_win" in a.closing(battle)
    plays[3].auto = True
    assert "half_hit" in a.closing(battle) and "half_multi" not in a.closing(battle)
    z[3] = [99]
    assert a.closing(battle) == {"missing"}
    z[3] = []
    z[4] = []
    assert a.closing(battle) == {"missing"}
    plays[0].uid = 11
    assert not a.closing(battle)


def test_no_evaluation_stream_votes_for_its_own_action():
    from g102_alignment import summarize
    from g102_signal import N, confirm

    y = np.zeros((3, 2, 7))
    y[:, :, 6] = 1
    y[:, 0, 1] = 0.1
    y[:, 1, 2] = 1
    s = summarize([{"returns": y}])
    assert (s["no_overlap"], s["roots"]) == (3, 1)
    assert s["when_disjoint"]["clear"][0] == 1
    assert s["when_disjoint"]["J"][0] == pytest.approx(-0.1)
    y[:, 1, 0] = 1
    hold = np.zeros((N, 2, 7))
    hold[:, :, 6] = 1
    hold[:, 0, 0] = 1
    a = confirm(y, hold)
    assert a["selected"]["joint"] == [1] and a["again"]["joint"] == [0]
    assert a["held"]["joint"][0] == 0
    with pytest.raises(ValueError):
        confirm(y, hold[1:])


def test_fixed_length_ceiling_has_no_lookahead_in_reward():
    from g102_ceiling import bounds

    r = bounds([1, 1, 2, 3], [0.1, 0.2, 0.5, 1])
    assert r["1"]["ceiling"] == pytest.approx(0.575)
    assert r["2"]["required"] == pytest.approx(2)
    assert r == bounds([1, 1, 2, 3], [0.1, 0.2, 0.5, 0])
    assert bounds([1, 1], [0, 1]) == {}
    with pytest.raises(ValueError):
        bounds([1], [2])


def test_actual_instance_must_be_redrawn_after_play_has_ended():
    from g102_instances import follow

    seq = [(j, (j, 0, 0, ["play"])) for j in range(7)]
    plays = {j: SimpleNamespace(end=j + 1, uid=14, auto=False, key="K") for j in (0, 4)}
    hit = {0: 12, 4: 14}

    def run():
        return follow(seq, plays, hit, range(10, 20), 0)

    seq[1] = (1, (1, 0, 0, ["draw", 14]))
    seq[2] = (2, (2, 0, 0, ["draw", 17]))
    assert run() == []
    seq[3] = (3, (3, 0, 0, ["draw", 14]))
    assert run() == [[[["K", 0, 12], ["K", 4, 14]]]]
    plays[4].uid = 17
    assert run() == []
