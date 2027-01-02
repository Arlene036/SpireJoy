"""Consecutive-fight credit, boundary integrity and balanced experiment controls."""

from collections import Counter
from copy import deepcopy

import numpy as np
import pytest

import g137_bank as bank
import g137_play as play
import g137_rescue as rescue


def test_mutually_exclusive_seeds_and_controlled_exposures():
    seeds = [*bank.natural.PARTS["train"], *bank.natural.PARTS["hold"], *play.TEST]
    assert len(set(seeds)) == len(seeds) == 8192 + 2048 + 1000
    assert min(seeds) > max(play.prev.TEST)
    assert play.NAMES == ("guard", "immediate", "span", "rawone", "tandem")
    for key in (*play.RAW, *play.HALF):
        assert play.ARMS[key].arm == play.ARMS[key.split("_")[0]].arm
        assert play.gains(key) == [500000 if key in play.HALF else 1000000] * 2


def test_boundary_joins_only_past_observations():
    g = {
        "trace54": [[10, 0, 4], [1, 1, 3]],
        "bosses": {"0": {"cleared": True}, "1": {"boss": 15, "cleared": False}},
        "probes51": [[0, 0], [1, 1]],
        "gates54": [[0], [1]],
        "picks": [[1, 2, 3, 4, 0]],
    }
    assert rescue.boundary(g) == (1, 1)
    t = deepcopy(g)
    t["bosses"]["1"]["cleared"] = True
    t["trace54"][1][1] = 2
    t.update(picks=[], gates54=[[1, 2]], probes51=[[1, 1, 2]])
    out = rescue.restore(g, t, 1, 1)
    assert out["picks"] == g["picks"]
    assert out["gates54"] == [[0], [1, 2]] and out["probes51"] == [[0, 0], [1, 1, 2]]
    assert rescue.boundary(out) is None
    with pytest.raises(ValueError, match="history"):
        out["bosses"]["0"]["cleared"] = False
        rescue.restore(g, out, 1, 1)


@pytest.fixture
def simple(monkeypatch):
    for mod in (bank, bank.old):
        monkeypatch.setattr(mod, "scalar", float)
        monkeypatch.setattr(mod, "credit", lambda b, **kwargs: [b["score"]])
        monkeypatch.setattr(mod, "window", lambda *args: 1)

    def fight(act, room, win, score):
        return {"act": act, "room": room, "cleared": win, "score": score}

    return {
        "bosses": {
            "0": fight(2, "elite", True, 1),
            "1": fight(2, "boss", True, 0.6),
            "2": fight(3, "monster", True, 0.8),
            "3": fight(3, "boss", True, 0.5),
            "4": fight(3, "boss", False, 0.75),
        },
        "won": False,
    }


def test_pair_starts_at_boss_skips_intervening_fights(simple):
    assert bank.two_fights(simple, 0, 2, False) == [1, 1, 0.6, 1, 1, 0.8, 0]
    assert bank.two_fights(simple, 3, 3, True) == [1, 1, 0.5, 1, 0, 0.75, 0]
    assert bank.two_fights(simple, 2, 3, False) == bank.two_fights(simple, 3, 3, True)
    simple["won"] = True
    with pytest.raises(ValueError, match="inconsistent"):
        bank.two_fights(simple, 3, 3, True)


def test_missing_encounter_cannot_score(simple):
    simple["bosses"].pop("4")
    simple["bosses"].pop("3")
    assert bank.two_fights(simple, 2, 3, False) == [0] * 7
    simple["bosses"].pop("2")
    assert bank.two_fights(simple, 1, 2, True) == [1, 1, 0.6, 0, 0, 0, 0]


@pytest.fixture
def train():
    pytest.importorskip("torch")
    import g137_train

    return g137_train


def test_second_encounter_can_break_a_tie_without_a_win(train):
    x = np.array([[[1, 1, 0.75, 1, 1, 0.5, 0], [1, 1, 0.75, 1, 0, 0.5, 0]]] * 4)
    r = train.outcomes(x, "a2")
    np.testing.assert_allclose(r["single"], 0.925)
    np.testing.assert_allclose(r["full"][:, 0] - r["full"][:, 1], 0.35)
    with pytest.raises(ValueError):
        train.outcomes(x, "a3")
    x[:, :, 6] = x[:, :, 4]
    np.testing.assert_allclose(train.outcomes(x, "a3")["full"], r["full"])


@pytest.mark.parametrize("idx", [0, 1, 3, 4, 6])
def test_reject_impossible_histories(train, idx):
    x = np.ones((4, 3, 7))
    x[0, 0, idx] = 0
    with pytest.raises(ValueError):
        train.outcomes(x, "a3")


def test_schedule_and_raw_targets(train):
    data = [
        {"tag": s, "opening": i, "hero": h, "role": r}
        for s in bank.ORDER
        for i in range(3)
        for h in ("a", "b")
        for r in ("draft", "combat")
    ]
    schedule = train.plan(data)
    assert schedule == train.plan(data)
    assert Counter(data[b["draft"][0]]["tag"] for b in schedule) == dict.fromkeys(
        bank.ORDER, 64
    )
    for b in schedule:
        assert len({data[i]["tag"] for ids in b.values() for i in ids}) == 1
        for ids in b.values():
            assert Counter(data[i]["hero"] for i in ids) == {"a": 8, "b": 8}
    with pytest.raises(ValueError, match="missing stage"):
        train.plan([d for d in data if d["tag"] != "a3"])
    edge = train.torch.tensor([[0.6], [0.0]])
    z = train.torch.tensor([2.0, 0.0])
    row = {
        "case": [edge, z],
        "role": "combat",
        "p": z.softmax(0).numpy(),
        "full": np.tile([0.0, 1.0], (4, 1)),
        "single": np.ones((4, 2)),
    }
    train.label([row], {"combat": 0.1})
    np.testing.assert_allclose(row["raw"], [0.5, 0.5], atol=1e-7)
    assert row["targets"]["full_raw"][1] > 0.5
    assert row["targets"]["single_raw"][1] == pytest.approx(0.5)


def test_factorial_contrasts_on_paired_openings():
    from g137_report import contrasts

    assert contrasts(0, 1, 0, 1) == (1, 0, 0)
    assert contrasts(0, 0, 1, 1) == (0, 1, 0)
    assert contrasts(0, 0, 0, 1) == (0.5, 0.5, 1)
    assert contrasts(1, 1, 1, 1) == (0, 0, 0)


def test_replication_selection_keeps_all_options_for_a_winning_menu():
    from g137_follow import selected

    root = {
        "role": "draft",
        "selection": "terminal",
        "split": "train",
        "hero": "Ironclad",
        "tag": "a3",
        "opening": 123,
        "index": 3,
        "wins": [],
    }
    win = root | {"wins": [[1, 0.4]]}
    cases = [
        root,
        win,
        win | {"role": "combat"},
        root | {"index": 4},
        win | {"selection": "conditional"},
    ]
    assert list(selected({"cases": cases}).values()) == [[root, win]]
