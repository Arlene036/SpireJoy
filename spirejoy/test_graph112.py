"""Check prefix matching, clustered analysis, and the paired offline intervention."""

import pytest

from g112_bank import SPLIT, TEST, start_key
from g112_entries import tune
from g112_panel import FIELDS, panel, vector


def test_first_turn_matching_ignores_outcome():
    a = {
        "boss": "B",
        "room": "x",
        "act": 2,
        "original": [1, 2],
        "zones": [[2, 1]],
        "cleared": True,
    }
    assert start_key(a) == start_key(dict(a, cleared=False, zones=[[2, 1], [1]]))
    assert start_key(a) != start_key(dict(a, zones=[[1, 2]]))
    assert len(TEST) == len(set(TEST)) == 1000
    assert not any(s <= j < s + 20000 for j in TEST for s, _ in SPLIT.values())


def runs(three=0):
    return [
        {
            **dict.fromkeys(FIELDS, 0),
            "loss": "none",
            "first": 1,
            "opening": s,
            "rep": i,
            "three": int(i < three),
        }
        for s in (13, 89)
        for i in range(4)
    ]


def test_opening_is_the_unit_of_analysis():
    data = {"control": runs(1), "full": runs(4), "combat": runs(2), "build": runs(1)}
    out = panel(data, 4, [("full", "control")])
    assert out["openings"] == 2
    assert out["differences"]["full-control"]["three"] == [0.75] * 3
    assert out["differences"]["interaction"]["three"] == [0.50] * 3
    data["build"][0]["first"] = 0
    with pytest.raises(ValueError, match="first combat"):
        panel(data, 4, [])
    with pytest.raises(ValueError):
        vector(runs()[:-1], 4)
    with pytest.raises(ValueError):
        panel({"a": runs(), "b": runs()[::-1]}, 4, [])


def test_same_temperature_and_width_contrast():
    base = {"SPIRE_RELATION": "unchanged"}
    a, b = base.copy(), base.copy()
    tune(a, "saving")
    tune(b, "wide")
    assert a["SPIRE_BLIND51"].replace("3,4,", "3,12,") == b["SPIRE_BLIND51"]
    assert a["SPIRE_FAMILIES60"] == b["SPIRE_FAMILIES60"] == "0.30,1,1"
    assert a["SPIRE_RELATION"] == b["SPIRE_RELATION"] == base["SPIRE_RELATION"]
    with pytest.raises(ValueError):
        tune({}, "missing")


def test_alignment_weights_each_start_once():
    pytest.importorskip("torch")
    from g112_transfer import CELLS, summary

    x = {k: [[0.1, 1, float("nan")]] * 5 for k in CELLS}
    y = {k: [[0.2, 0, 1]] for k in CELLS}
    d = summary([x, y])
    assert d["top"]["means"]["local"] == 0.5
    assert d["card_top"]["openings"] == 1
    assert d["card_top"]["menus"] == 1
    assert d["corrected"]["menus"] == 1
    assert d["preserved"]["menus"] == 5
    assert summary([x])["corrected"] == {"openings": 0, "menus": 0}


def test_all_options_follow_two_policies_on_the_same_hand():
    pytest.importorskip("torch")
    import numpy as np

    from g112_switch import FOLLOW, changed, summarize

    assert changed(0, 0, 1) is None
    assert changed(0, 1, 1) == "adopt"
    assert changed(0, 1, 0) == "depart"
    assert changed(0, 1, 2) == "other"
    no = np.zeros(3)
    yes = np.ones(3)
    records = [
        ("adopt", 1, FOLLOW[0], 4, no, yes, no),
        ("adopt", 1, FOLLOW[1], 4, yes, no, no),
    ]
    z = summarize(records)["adopt"]
    assert (z["menus"], z["branches"]) == (1, 16)
    assert z["both"]["clear"]["delta"] == [0.0, 0.0, 0.0]
    assert z[FOLLOW[0]]["clear"]["delta"] == [1.0, 1.0, 1.0]
    with pytest.raises(ValueError):
        summarize(records[:1])


def test_supply_is_measured_before_the_first_offer_taken():
    from g112_opportunities import support

    menu = [[17, 12], [18, 0]]
    g = {
        "picks": [[1, 0, menu, a, j] for j, a in enumerate([1, 0, 0])],
        "context57": [[0, []], [1, ["A_CARD", "B", "A"]], [2, []]],
    }
    assert support(g, {12: "C"}, {"C": {"A"}}) == {"C": 2}
    g["context57"][0][0] = 1
    with pytest.raises(ValueError):
        support(g, {12: "C"}, {"C": {"A"}})
