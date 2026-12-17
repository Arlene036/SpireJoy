from collections import Counter

import numpy as np
import pytest

from balance_fit import join_trials, rebalance
from v9_collect import ROLES


def piece(root, *, prefix=1, entry=3, length=2):
    array = np.array([prefix, 2, 3] + [root + 4] * length)
    rows = {
        i: {"index": i, "is_combat": False, "logits": np.array([3, 2]), "sample": True}
        for i in [root, 3]
    }
    episodes = [(0, 3, 1.0, 0.5, None), (entry, 3 + length, 1.0, 0.7, root)]
    return array, rows, episodes, {root: np.ones((1, 2, 2))}


def test_one_natural_prefix_and_unique_continuations():
    a = piece(0)
    b = piece(1, length=3)
    c = piece(2, length=1)
    a[1][2] = c[1][2].copy()
    h, rows, eps, menus = join_trials(iter([a, b, c]))
    assert list(h) == [1, 2, 3, 4, 4, 5, 5, 5, 6]
    assert [r[:2] for r in eps] == [(0, 3), (3, 5), (5, 8), (8, 9)]
    assert [r[-1] for r in eps] == [None, 0, 1, 2]
    assert all(i == r["index"] for i, r in rows.items())
    assert set(rows) == {0, 1, 2, 3, 5, 8}
    assert rows[2]["sample"] and not rows[1]["sample"]
    assert set(menus) == {0, 1, 2}


def test_incompatible_records_rejected():
    for bad in (piece(0), piece(1, prefix=0), piece(1, entry=4)):
        with pytest.raises(ValueError):
            join_trials(iter([piece(0), bad]))
    with pytest.raises(ValueError, match="missing fork"):
        a = piece(0)
        a[3].clear()
        join_trials(iter([a]))


def test_weights_per_start():
    menus = [(k, {"opening": i}, None) for k in ROLES for i in [1, 1, 1, 2]]
    result = rebalance(menus)
    totals = Counter()
    for k, r, _ in result:
        totals[k, r["opening"]] += r["menu_mass"]
    assert len(totals) == 4 and set(totals.values()) == {0.5}
    assert all("menu_mass" not in r for _, r, _ in menus)
    with pytest.raises(ValueError):
        rebalance(menus[:-1])


def test_copies_are_not_redraws_and_late_is_not_early():
    from balance_tempo import tempo
    from test_video_rules import event, fight, game, strike

    pair = game(fight(*strike(2, 1, 15), *strike(2, 2, 15)))
    assert tempo(pair)["copies_without_redraw_pair"] == 1
    assert not tempo(pair)["redrawn"]
    assert not tempo(dict(pair, won=False))
    late = game(fight(*strike(9, 1, 10), *strike(9, 1, 10)))
    assert not tempo(late)["copies"]
    assert tempo(late)["first_after_6"] == 1
    early = game(fight(*strike(3, 1, 10), *strike(3, 1, 10)))
    late["bosses"]["2"] = early["bosses"]["1"]
    assert tempo(late)["first_1_to_3"] == 1 and not tempo(late)["first_after_6"]
    auto = strike(2, 2, 10)
    auto[1][3][3] = True
    double = strike(2, 1, 10)
    multi = game(fight(*double[:-1], double[2], double[-1], *auto))
    assert not tempo(multi)["copies"]
    separated = game(fight(*strike(2, 1, 10), event(2, "enemy"), *strike(2, 2, 15)))
    assert not tempo(separated)["copies"]


def test_published_comparisons():
    import json
    from pathlib import Path

    d = json.loads(Path("results/balance.json").read_text())
    training = d["training"]
    assert training["win"]["training"] == training["pulse"]["training"]
    info = training["pulse"]["training"]
    assert sum(x * y for x, y in info["menu_count_histogram"]) == 167
    assert sum(y for x, y in info["menu_count_histogram"]) == 80
    assert sum(info[k]["suffixes"] for k in ["old", "sweep"]) == 1244
    assert (
        d["calibration"]
        == training["win"]["reference"]
        == training["pulse"]["reference"]
    )
    for k in ("pulse", "win"):
        assert d["actors"][k] == training[k]["actors"]
        assert all(row["ppo"]["draws"] == 3840 for row in training[k]["epochs"])
    assert d["probe"]["actors"]["rules"] == d["actors"]["pulse"][0]
    assert d["probe"]["actors"]["binary"] == d["actors"]["win"][0]
    for k in ROLES:
        for r in d["roles"][k]["policies"].values():
            assert (
                0 <= r["proxy_high"] <= r["wins"] <= r["starts"] == d["starts_per_role"]
            )
            for key, field in [("high", "proxy_high"), ("wins", "wins")]:
                t = r["tempo"][key]
                assert t["redrawn"] == sum(
                    t[s] for s in ("first_1_to_3", "first_4_to_6", "first_after_6")
                )
                assert t["redrawn"] + t["copies_without_redraw_pair"] <= r[field]
                assert t["copies_without_redraw_pair"] <= t["copies"] <= r[field]

    def total(arm, field):
        return sum(d["roles"][k]["policies"][arm][field] for k in ROLES)

    for arm in d["vs"]:
        diff = (total("pulse", "proxy_high") - total(arm, "proxy_high")) / (
            len(ROLES) * d["starts_per_role"]
        )
        assert d["vs"][arm]["pooled"]["high"]["mean"] == pytest.approx(diff)
