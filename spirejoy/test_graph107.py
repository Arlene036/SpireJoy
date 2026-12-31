"""Regression checks for paired rollouts and the evaluation-only opportunity observer."""

import json
from pathlib import Path

import numpy as np
import pytest

import g107_play as actors
import g107_setup as audit
from g107_dev import START, TEST, N, variant
from g107_runner import BIN


def test_policy_and_search_cross():
    assert len(set(TEST)) == len(TEST) == 1000
    assert not set(TEST).intersection(range(START, START + N))
    for k, source, mode in (
        ("front", "control", "48"),
        ("back", "full", "35"),
        ("control", "control", "35"),
        ("full", "full", "48"),
        ("local", "local", "47"),
    ):
        c, e = actors.settings(k, "Silent", TEST[0], False)
        other, _ = actors.settings(source, "Silent", TEST[0], False)
        assert c[0] == BIN
        assert c[1:3] == other[1:3]
        assert e["SPIRE_BLIND51"].split(",")[6:] == [mode, "4"]
        assert e["SPIRE_EXTRA54"] == "65"
        assert "SPIRE_PREFIX62" not in e
    for k in actors.CELLS:
        _, e = actors.settings(k + "_net", "Ironclad", TEST[0], False)
        assert e["SPIRE_BLIND51"].split(",")[0] == "0"
    with pytest.raises(ValueError):
        variant([None], {"SPIRE_BLIND51": "3,4,30,110,130,150,47,4"}, 48, 65)


def test_witness_is_another_instance_after_draw(monkeypatch):
    monkeypatch.setattr(audit, "suppliers", lambda: {23})
    own = [4, [6], [], [(23, 6)]]
    other = [5, [6, 7], [], [(23, 7)]]
    prompt = [6, [6], [6], []]
    assert audit.availability([own], {6: 3}) == [0, 1, 1, 0]
    assert audit.availability([other], {6: 5}) == [0, 0, 0, 0]
    assert audit.availability([other], {6: 4}) == [0, 1, 1, 1]
    assert audit.availability([prompt], {6: 3}) == [1, 0, 1, 0]
    with pytest.raises(ValueError):
        audit.availability([[4, [6], [], [(23, None)]]], {6: 1})


def test_only_legal_plays():
    row = {
        "cat": np.zeros((3, 32), int),
        "cls_tok": np.array([1, 2, 0]),
        "cls_kind": np.array([1, 3, 2]),
    }
    row["cat"][:, 17] = [12, 34, 34]
    assert audit.target(row, [34]).tolist() == [True, False, False]


def test_held_out_probe_counts():
    record = json.loads(Path("results/graph107-setup.json").read_text())
    rows = record["samples"]
    assert sum(x["menus"] for x in rows) == 60
    assert all(
        x["target_options"] == 1 and set(x["modes"]) == {"35", "47", "48"} for x in rows
    )
    for x in rows:
        for key in ["now", "others"]:
            v = dict(zip(record["fields"], x[key], strict=True))
            assert (
                0
                <= v["productive_link"]
                <= v["marked_link"]
                <= v["new_auto"]
                <= v["new_discard"]
                <= v["new_sly"]
            )
            assert (
                v["choice_after_redraw"]
                <= v["opportunity_after_redraw"]
                <= v["new_draw"]
            )
            assert v["other_outlet_after_redraw"] <= v["outlet_after_redraw"]
            assert v["valid"] == 1


def test_nested_probe_accounts_for_realized_use():
    follow = json.loads(Path("results/graph107-follow.json").read_text())
    assert len(follow["samples"]) == 2
    for x in follow["samples"]:
        for k in ("play", "other"):
            n = x["matching"] if k == "play" else x["options"] - x["matching"]
            e = x[k + "_events"]
            assert e["events"]["runs"] == follow["streams"] * n
            assert 0 <= e["defense"].get("credited", 0) <= e["defense"].get("gained", 0)
            assert (
                0 <= e["defense"].get("any_blocked", 0) <= e["defense"].get("grants", 0)
            )


def test_policy_and_rm_not_conditioned_on_probe():
    for src in (
        "g107_train.py",
        "g107_runner.py",
        "g107_play.py",
        "joyrm/settled30.py",
    ):
        text = Path(src).read_text()
        assert all(
            w not in text
            for w in (
                "g107_follow",
                "g107_setup",
                "g107_legal",
                "MASTER_PLANNER",
                "JUGGLING",
            )
        )
