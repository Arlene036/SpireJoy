import numpy as np
import pytest

from g104_cases import closing
from g104_play import ARMS, CELLS, TEST, folder
from g104_rooms import KEYS, STREAMS, summarize


def test_closing_hits_are_not_replayed_actions():
    def fight(second, automatic=False):
        events = [
            ["begin"],
            ["play", 1, "alpha", False],
            ["hit", 7, 80, 60, True],
            ["hit", 7, 60, 40, True],
            ["finish", 1],
            ["play", second, "alpha", automatic],
            ["hit", 7, 40, -30, True],
            ["finish", second],
        ]
        return {
            "events": [[j, [int(j > 0), 0, 0, a]] for j, a in enumerate(events)],
            "cleared": True,
            "boss": "test",
        }

    double = closing(fight(2))
    assert double["last_direct"] == 80
    assert double["last_repeat60"] and not double["last_reuse"]
    assert closing(fight(1))["last_reuse"]
    auto = closing(fight(2, True))
    assert (
        auto["last_multi_hit"]
        and not auto["last_repeat"]
        and not auto["last_multi_play"]
    )


def test_pair_by_start_before_bootstrapping():
    x = np.zeros((2, len(KEYS), STREAMS, 3))
    x[0, KEYS.index("full"), :, 0] = 1
    d = summarize(x)
    assert d["differences"]["full-hard"] == [0.5, 0.0, 1.0]
    assert d["actors"]["full"]["clear"] == STREAMS
    with pytest.raises(ValueError):
        summarize(x[:, :, :-1])


def test_interventions_hold_weights_fixed():
    assert len(set(TEST)) == len(TEST) == 1000
    for k in CELLS:
        assert folder(ARMS[k]) == folder(ARMS[k + "_net"])
    assert len({folder(ARMS[k]) for k in ("full", "off", "boost", "saving")}) == 1


def test_sampling_only_changes_intended_starts(monkeypatch):
    pytest.importorskip("torch")
    import g104_train as m
    from g26_eval import HEROES

    def fake(_):
        return [[] for _ in range(104)] + [
            [[h, i, k, [], 1] for h in HEROES for k in ("lead1", "lead2")]
            for i in range(2)
        ]

    c = [(h, 100 + i, "elite", 1, [i]) for h in HEROES for i in range(4)]
    rows = [[h, s, r, t, 3, i, 1, 0, int(i == 3)] for h, s, r, t, (i,) in c]
    monkeypatch.setattr(m, "original", fake)
    monkeypatch.setattr(m, "records", lambda: rows)
    monkeypatch.setattr(m, "candidates", lambda: c)
    assert m.schedule("private") == m.schedule("control")
    assert m.schedule("full") == m.schedule("hard")
    for h in HEROES:
        v = [r for b in m.schedule("full") for r in b if r[0] == h]
        assert [r[1] for r in v if r[2] == "lead1"] == [0, 1]
        assert sorted(r[1] for r in v if r[2] == "lead2") == [101, 102]


def test_factor_interaction_is_paired():
    pytest.importorskip("torch")
    from g104_report import TARGETS, interaction

    x = {
        k: [dict.fromkeys(TARGETS, v)]
        for k, v in zip(CELLS, [0.1, 0.4, 0.2, 0.6], strict=True)
    }
    assert interaction(x)["act1"] == pytest.approx([0.1] * 3)


def test_initial_hand_excludes_actions_before_first_play():
    from g104_rooms import opening

    b = {
        "events": [[0, ["begin"]], [1, ["draw"]], [2, ["drink"]], [3, ["draw"]]],
        "zones": [[2, 1, [[1], [2], [], [], []]]],
    }
    a = opening(b)
    assert a[1] == b["events"][:2]
    assert opening({**b, "events": b["events"][:2]}) == a
    with pytest.raises(ValueError):
        opening({"zones": []})


def test_support_counts_only_pre_pick_menus_and_followup():
    from g104_context import measures

    game = {
        "picks": [
            [1, i, [[17, 1], [17, 2], [18, 0]], c, i] for i, c in enumerate((2, 0, 1))
        ],
        "context57": [
            [i, d, [], [0, 0, 0], np.zeros((3, 5)), []]
            for i, d in enumerate(([], ["a"], ["a", "b"]))
        ],
        "usage": {"b": ["draw", "play"]},
    }
    from g27_graph import COEFS

    for row in game["context57"]:
        row[4] = np.zeros((3, len(COEFS["strong"])))
    res = measures([game], "b", {"a"}, {1: "b", 2: "a"})
    assert res["before"]["0"]["offers"] == 1
    assert res["before"]["1"]["played"] == 1
    assert res["after"]["added_target"] == 1
    assert not res["before"]["2"]
