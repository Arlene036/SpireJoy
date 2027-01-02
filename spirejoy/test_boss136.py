"""Validate stage assignment, opportunity sampling and identical exposure."""

from collections import Counter

import numpy as np
import pytest

import g136_bank as bank
import g136_open as census
import g136_play as play
from g136_evidence import sustained


def test_partitions_are_disjoint_and_both_heroes_are_observed():
    all_ids = [*census.PARTS["train"], *census.PARTS["hold"], *play.TEST]
    assert len(set(all_ids)) == 8192 + 2048 + 1000
    assert min(all_ids) > max(census.start.TEST)
    assert Counter(h for _, h, _ in census.jobs("hold")) == {
        "Ironclad": 2048,
        "Silent": 2048,
    }


def test_turns_exclude_other_battles_singletons_and_noncombat():
    obs = [
        [0, 2, 2, 1],
        [1, 1, 2, 1],
        [2, 2, 2, 10],
        [3, 2, 2, 1],
        [4, 2, 2, 1],
        [5, 2, 3, 1],
    ]
    g = {"trace54": [[1, 0, n] for n in [1, 3, 3, 2, 4, 3]], "probes51": obs}
    assert bank.turns(g, 2) == [obs[3], obs[5]]


def test_draft_before_selected_boss_same_act(monkeypatch):
    monkeypatch.setattr(bank, "offset", lambda g, i, _: i // 10)
    g = {
        "bosses": {"7": {"act": 2}},
        "picks": [
            [a, None, list(range(n)), None, i]
            for a, i, n in [(1, 69, 4), (2, 41, 3), (2, 63, 4), (2, 72, 1), (2, 80, 2)]
        ],
    }
    assert bank.draft(g, 7) == 63
    g["picks"] = []
    assert bank.draft(g, 7) is None


def test_missed_boss_and_lost_boss_are_distinct(monkeypatch):
    g = {"bosses": {"0": {"room": "elite"}, "1": {"room": "boss", "cleared": False}}}
    monkeypatch.setattr(bank, "credit", lambda *args, **kwargs: [0.5])
    monkeypatch.setattr(bank, "scalar", float)
    monkeypatch.setattr(bank, "window", lambda *args: 3)
    assert bank.boss_credit(g, 0) == bank.boss_credit(g, None) == [0, 0, 0]
    assert bank.boss_credit(g, 1) == [1, 0, 0.5]


def test_both_wins_are_needed_for_consecutive_high_clears():
    assert sustained([(1, True, 0.9), (2, True, 1), (2, False, 1)])["pair_high"] == 0
    assert sustained([(2, True, 0.7), (2, True, 1)])["second_pair_high"] == 1


def test_search_controls_hold_model_key_fixed():
    for k in (*play.HALF, *play.RAW):
        a = k.split("_")[0]
        assert play.ARMS[a].arm == play.ARMS[k].arm
        assert play.gains(k) == [500000 if k in play.HALF else 1000000] * 2


@pytest.fixture
def train():
    pytest.importorskip("torch")
    import g136_train

    return g136_train


def test_only_boss_window_and_win_define_return(train):
    x = np.ones((4, 3, 9))
    b = np.ones((4, 3, 3))
    v = train.outcomes(x, b)
    np.testing.assert_allclose(v["full"], 1)
    np.testing.assert_allclose(v["local"], 0.75)
    x[:, :, [0, 1, 2, 3, 5, 7, 8]] = 0
    np.testing.assert_array_equal(v["full"], train.outcomes(x, b)["full"])
    x[:, :, 6] = 0
    b[:, :, 1] = 0
    np.testing.assert_allclose(train.outcomes(x, b)["full"], 0.40)


@pytest.mark.parametrize(
    "case", ["missing", "contradiction", "nonfinite", "short", "not_binary"]
)
def test_reject_invalid_branches(train, case):
    x = np.ones((4, 3, 9))
    b = np.ones((4, 3, 3))
    if case == "missing":
        b[1, 0, 0] = 0
    if case == "contradiction":
        b[1, 0, 1] = 0
    if case == "nonfinite":
        b[1, 0, 2] = np.nan
    if case == "short":
        x = x[:-1]
    if case == "not_binary":
        x[1, 0, 6] = 0.5
    with pytest.raises(ValueError):
        train.outcomes(x, b)


def test_schedule_permutation_preserves_each_batch_and_hero(train):
    data = [
        {"role": role, "hero": h, "opening": i, "tag": t}
        for role in ("draft", "combat")
        for t in bank.ORDER
        if (role, t) != ("draft", "final")
        for h in ("Ironclad", "Silent")
        for i in (0, 1)
    ]
    order, perm = train.plan(data)
    assert sorted(perm) == list(range(256)) and perm != sorted(perm)
    assert train.plan(data) == (order, perm)
    for role in ("draft", "combat"):
        for b in order:
            assert Counter(data[i]["hero"] for i in b[role]) == {
                "Ironclad": 8,
                "Silent": 8,
            }
        assert [data[b[role][0]]["tag"] for b in order] == [
            "a3" if stage == "final" and role == "draft" else stage
            for stage, n in train.PHASES.items()
            for _ in range(n)
        ]


def test_schedule_cannot_substitute_future_for_early_stage(train):
    with pytest.raises(ValueError, match="no earlier stage"):
        train.plan(
            [
                {"role": r, "hero": "Silent", "opening": 0, "tag": "a2"}
                for r in ("draft", "combat")
            ]
        )


def test_sequential_boss_choice_does_not_invalidate_previous_play(monkeypatch):
    import json
    from types import SimpleNamespace

    final = {"room": "boss", "act": 3, "cleared": False}
    before = dict(final, cleared=True)
    obs = [0, 0, 5, 1, 3, [0, 0]]
    base = {
        "trace54": [[1, 0, 2], [2, 0, 5]],
        "restart62": 0,
        "bosses": {"0": before, "1": final},
        "floor": 49,
        "won": False,
        "deck": [],
        "probes51": [obs],
    }
    arms = [
        dict(
            base,
            trace54=[[2, 0, 5]],
            practice=0,
            retry=0,
            probes51=[[1, 1, 1, 2, 3]],
            fork=[0, 3, r, a, 2],
        )
        for r in range(5)
        for a in range(2)
    ]
    proc = SimpleNamespace(stdout="\n".join(map(json.dumps, [base, *arms])))
    monkeypatch.setattr(bank, "execute", lambda *_: proc)
    monkeypatch.setattr(
        bank.fork,
        "decode",
        lambda *_: [
            {
                "a": 0,
                "index": 0,
                "n_classes": 2,
                "dtype": 1,
                "is_combat": True,
                "sample": True,
            }
        ],
    )
    monkeypatch.setattr(bank.fork, "adjust", lambda x: x)
    monkeypatch.setattr(bank.fork, "outcome", lambda *args: [0] * 9)
    menu, rows = bank.sweep([], {}, [], 1, 2, 0, base, obs)
    assert len(rows) == 8 and len(menu["values"]) == 4
    arms[0]["won"] = True
    bad = SimpleNamespace(stdout="\n".join(map(json.dumps, [base, *arms])))
    monkeypatch.setattr(bank, "execute", lambda *_: bad)
    with pytest.raises(ValueError, match="bad fork"):
        bank.sweep([], {}, [], 1, 2, 0, base, obs)


def test_restarts_do_not_pool_distinct_prefixes():
    import g136_replay as replay

    rows = [
        {
            "key": a,
            "part": "hold",
            "tag": "a3",
            "hero": "Silent",
            "opening": 1,
            "prefix": "x",
            "counts": {"boss": 0},
            "paths": 1,
            "quality": 0.2,
        }
        for a in replay.KEYS
    ]
    assert replay.aggregate(rows)["hold/Silent/a3"]["guard"]["openings"] == 1
    rows[1]["prefix"] = "y"
    with pytest.raises(ValueError, match="unpaired"):
        replay.aggregate(rows)


def test_kl_decomposition_including_zero_target(train):
    from g136_pressure import components

    a = np.array([0.5, 0.5, 0.0])
    b = np.array([0.1, 0.7, 0.2])
    d = components(a, b)
    assert (d >= 0).all()
    assert d.sum() == pytest.approx(0.5 * np.log(0.5 / 0.1) + 0.5 * np.log(0.5 / 0.7))
    np.testing.assert_array_equal(components(b, b), np.zeros(3))
    with pytest.raises(ValueError):
        components(b, a)


def test_boundary_replays_include_all_controls_even_losers(train):
    from g136_boundary import selected

    rows = [
        {"hero": "Silent", "opening": 1, "role": role, "index": i, "wins": [0] * wins}
        for i, role, wins in [
            (3, "combat", 2),
            (3, "combat", 0),
            (4, "combat", 1),
            (5, "draft", 2),
        ]
    ]
    assert selected({"cases": rows, "streams": [8, 9]}) == {("Silent", 1, 3): rows[:2]}
