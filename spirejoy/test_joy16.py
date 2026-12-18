"""Synthetic simulator records isolate each resource path from policy decisions."""

import json
from copy import deepcopy

import pytest

import joy16_rewards as rm
from joyrm.joy16 import Joy16RewardModel, credit, payout
from joyrm.lineage import resolve, transfers
from test_joy13 import fixture
from test_joy14 import DISCARD, HIT
from v9_score import raw


def record(site, turns=1, consume=True, draw=False):
    events = [[0, [1, 0, 0, ["begin"]]]]
    resources = []
    for t in range(1, turns + 1):
        for event in DISCARD:
            events.append([len(events), [t, 0, 0, event]])
        resources.append([len(events), site])
        if draw:
            events.append([len(events), [t, 0, 0, ["draw", 3, "C", False]]])
        else:
            events.append([len(events), [t, 1, 0, ["gain", 1]]])
        events.append([len(events), [t, 1, 0, ["finish", 2]]])
        if consume:
            if not draw:
                events.append([len(events), [t, 0, 0, ["spend", 1]]])
            for a in [["play", 3, "C", False], HIT, ["finish", 3]]:
                events.append([len(events), [t, 0, 0, a]])
    return {
        "events": events,
        "resources": resources,
        "boss": "test",
        "original": [1, 3],
        "strength": [0] * len(events),
        "observed": [[None, []] for _ in events],
    }


def result(b):
    n = len(b["resources"])
    h = sum(40 for _, (_, _, _, a) in b["events"] if a[0] == "hit")
    before = {
        "damage": 100,
        "attributed": h,
        "compression_score": 0,
        "active": 0,
        "sly": {"eligible": n},
    }
    return credit(
        b, before, {"hits": []}, {"packets": []}, {"rapid": []}, {"B": [["on_discard"]]}
    )


@pytest.mark.parametrize("draw", [True, False])
def test_nested_relic_and_genuine_card(draw):
    covered = record(["relic_effects/fixture.rs", 17, 2, 11], draw=draw)
    direct = record(["cards/sample.rs", 18, 2, None], draw=draw)
    missing = record(["unresolved", 0, 2, None], draw=draw)
    for b in [covered, direct, missing]:
        assert b["events"] == covered["events"]
    calls = result(covered)
    assert calls["provenance"]["nested_relic"] == 1 and calls["relic_damage"] == 40
    assert calls["flow"]["paid"] == 0 and calls["styles"]["sly_cycle"] == 0
    assert result(direct)["styles"]["sly_cycle"] > 0
    assert result(missing)["conversion"] == 0
    assert (
        result(record(["cards/sample.rs", 18, 3, None], draw=draw))["conversion"] == 0
    )


def test_repeated_distinct_instances_only():
    provider = ["relic_effects/fixture.rs", 17, 2, 11]
    assert result(record(provider))["synergy"] == 0
    r = result(record(provider, 2))
    assert r["joint_damage"] == 80 and r["synergy"] == pytest.approx(0.8**0.5)
    assert result(record(provider, consume=False))["conversion"] == 0
    b = record(provider, 2)
    b["resources"][1][1] = [*provider[:3], 12]
    assert result(b)["synergy"] == 0


def test_reject_missing_duplicate():
    b = record(["cards/x.rs", 1, 2, None])
    graph = raw(b, detail=True)
    for bad in [[], 2 * b["resources"]]:
        with pytest.raises(ValueError, match="ledger"):
            transfers(dict(b, resources=bad), graph)


def test_passive_has_no_fictitious_single_owner():
    p = ["hooks.rs", 18886, 2, None]
    assert resolve(p, 7, {7: 2}, {"DarkEmbrace": {9}}) == ("power", 9)
    assert resolve(p, 7, {7: 2}, {"DarkEmbrace": {9, 10}})[0] == "power_group"
    assert resolve(p, 7, {7: 2}, {"DarkEmbrace": {None, 10}})[0] == "unknown"


def test_weight_and_bonus():
    q = {
        "output": 0.5,
        "engine": 0.7,
        "realization": 0.2,
        "conversion": 0.1,
        "reuse": 0.9,
        "bonus": 0.15,
    }
    r = payout(q, 0.6)
    assert r["P"] == pytest.approx(0.515)
    assert r["reward"] == pytest.approx(0.1 + 0.9 * (0.515 * 0.5 + 0.25 + 0.15) ** 2)


def test_held_fields_do_not_pay(tmp_path, monkeypatch):
    monkeypatch.setattr(rm, "ROOT", tmp_path)
    monkeypatch.setattr(rm, "PACKAGE", tmp_path / "judge.pyz")
    rm.build()
    g = fixture()
    for b in g["bosses"].values():
        b["resources"] = [
            [j, ["unresolved", 0, 0, None]]
            for j, (_, _, _, a) in b["events"]
            if a[0] in ("gain", "draw")
        ]
    data = [dict(g, won=False), g, dict(g, deck=g["deck"] * 2, hp=1, skips=99)]
    copy = deepcopy(data)
    rows = rm.isolated(data)
    judge = Joy16RewardModel()
    assert rows == json.loads(json.dumps([judge.evaluate(x) for x in data]))
    assert rows[0]["reward"] == 0
    assert rows[1]["reward"] == rows[2]["reward"] == rows[1]["rule16"]["reward"]
    assert data == copy


def test_readout_can_keep_a_reversed_preference():
    import numpy as np

    from joy16_margin import compare

    old = np.tile([1.0, 0.0, 0.0, 0.0], (3, 1))
    new = np.tile([0.0, 1.0, 0.0, 0.0], (3, 1))
    z = np.array([6.0, 1.0, 0.0, 0.0])
    c = compare(z, z, old, new)
    assert c["preference_reversal"] == 1
    assert c["beyond"] == c["target_still_parent"] == c["stays"] == 1
    assert c["target_reversal"] == c["fixed"] == 0


def test_pair_reuses_openings_across_roles(monkeypatch):
    from joy16_report import LABELS, paired, trial

    monkeypatch.setattr(trial, "PANELS", {"a": [1, 2], "b": [3, 4]})
    rows = {
        (p, k, h): [(1, 0), (1, 1)]
        for p in trial.PANELS
        for k in LABELS
        for h in ("a", "b")
    }
    for p in trial.PANELS:
        rows[p, "joy16", "a"] = [(1, 1), (1, 0)]
        rows[p, "binary", "b"] = [(1, 1), (1, 0)]
    assert paired(rows, ["a", "b"])["binary"]["overall"] == [0, 0, 0]
    monkeypatch.setattr(trial, "PANELS", {"a": [1, 2], "b": [2, 3]})
    with pytest.raises(ValueError, match="overlapping"):
        paired(rows, ["a", "b"])


def test_temperature_uses_only_legal_options_and_keeps_argmax():
    import numpy as np

    from joy16_temperature import summarize

    z = np.array([[10.0, 0.0, 200.0], [0.0, 0.0, 1.0]])
    w = np.array([2, 3])
    unit = summarize(z, w, 1.0)
    hot = summarize(z, w, 2.5)
    assert unit[0, 2:5].tolist() == [1, 1, 1]
    assert hot[0, 2:5].tolist() == [0, 0, 0]
    assert np.all(hot[:, 5] > unit[:, 5])
    assert np.all(unit[:, 6] == 0.0) and np.all(hot[:, 6] > 0.0)
    with pytest.raises(ValueError):
        summarize(z, w, 0.0)
