"""Synthetic fixtures for the independent reward handoff and the new sample."""

from collections import Counter
from zipfile import ZipFile

import numpy as np
import pytest

from canopy_audit import rank_agreement
from canopy_collect import choose, features
from canopy_data import suffix_indices
from canopy_fit import suffix_targets, weighted
from canopy_rewards import infer
from joyrm.guard import protection
from joyrm.reuse import ReuseRewardModel
from v9_collect import ROLES


def test_distinct_complements_and_no_offer_identity():
    recipe = {"axis": {"source": 1, "fuel": 2, "trigger": 1}}
    a = ("A", {"source", "fuel"})
    b = ("B", {"trigger"})
    c = ("C", {"fuel"})
    assert "core/axis/1" in features([a, b], [a], recipe)
    assert "core/axis/0" in features([a, b, c], [a], recipe)
    assert "support/axis/fuel" in features([a], [c], recipe)
    assert features([b, c], [a], recipe) == features(
        [("1", b[1]), ("2", c[1])], [("3", a[1])], recipe
    )


def test_disjoint_balanced_schedule_ignores_winners():
    rows = [
        {
            "role": r,
            "act": t,
            "key": f"{r}-{t}-{i}",
            "idx": 3,
            "cells": ["x" if i < 2 else "y"],
        }
        for r in ROLES
        for t in (1, 2, 3)
        for i in range(3)
    ]
    old = {row["key"]: 3 for row in rows[::3]}
    previous, new = choose(rows, old, limit=1)
    assert len(previous) == len(new) == 6
    assert all(a["key"] not in old and a["cells"] == ["y"] for a in new)
    for x in rows:
        x["won"] = x["cells"] == ["x"]
    assert [x["key"] for x in choose(rows, old, limit=1)[1]] == [x["key"] for x in new]


def test_suffix_omits_prefix_intervention_and_held_rows():
    rows = [
        {
            "index": i,
            "dtype": 10,
            "sample": i not in (0, 3),
            "n_classes": 4,
            "is_combat": False,
        }
        for i in range(8)
    ]
    games = [{"start": i, "end": i + 2, "heated": []} for i in [1, 4]]
    i, g, _, _ = suffix_indices(rows, games, 22, 0)
    assert i.tolist() == [1, 2, 4, 5] and g.tolist() == [0, 0, 1, 1]
    rows[2]["sample"] = False
    with pytest.raises(ValueError):
        suffix_indices(rows, games, 22, 0)


def test_training_reads_scalar_from_external_model():
    m = {"key": "x", "payoffs": [[1, 0.2], [0, 0]]}
    assert suffix_targets(m, {"expanded": {"x": [0.7, 0]}}).tolist() == [
        [1, 0.7],
        [0, 0],
    ]
    with pytest.raises(ValueError):
        suffix_targets(m, {"expanded": {"x": [0, 0.1]}})


def test_external_process_sees_terminal_evidence_only(tmp_path, monkeypatch):
    import canopy_rewards as jobs
    from joyrm.bundle import build, verify

    monkeypatch.setattr(jobs, "DISTRIBUTION", tmp_path / "release.pyz")
    second = tmp_path / "second.pyz"
    assert build(jobs.DISTRIBUTION) == build(second)
    with ZipFile(second, "a") as zipfile:
        zipfile.writestr("unused.py", "")
    with pytest.raises(ValueError):
        verify(second)
    game = {
        "deck": ["INFLAME", "TWIN_STRIKE"],
        "bosses": {},
        "won": False,
        "policy": object(),
    }
    split, key, out = next(infer(tmp_path, [("session", "key", game, 0)]))
    assert (
        split == "session" and key == "key" and out == ReuseRewardModel().evaluate(game)
    )
    with pytest.raises(ValueError):
        list(infer(tmp_path, [("session", "key", game, 1)]))


def test_protection_must_be_linked_spent_and_same_turn():
    seq = [
        ["begin"],
        ["play", 1, "X", False],
        ["draw", 2, "G", False],
        ["finish", 1],
        ["play", 2, "G", False],
        ["block", 12],
        ["finish", 2],
        ["enemy"],
        ["incoming", 7],
    ]
    b = {
        "boss": "fixture",
        "events": [
            [i, [int(i > 0), 0, 12 if 5 <= i < 8 else 5 if i == 8 else 0, a]]
            for i, a in enumerate(seq)
        ],
    }
    assert protection(b, [])["linked"] == 7
    assert protection(b, [{"result_play": 4}])["outside_proofs"] == 0
    assert protection(dict(b, events=b["events"][:-1]), [])["linked"] == 0
    b["events"][-1][1][0] = 2
    assert protection(b, [])["linked"] == 0
    b["events"][-1][1][0] = 1
    seq[2][1] = 3
    assert protection(b, [])["linked"] == 0


def test_equal_mass_per_route_hero_and_source():
    rows = np.array([(i, j, k) for i in range(2) for j in range(3) for k in range(5)])
    hero, route, fold = rows.T
    x = {
        "hero": hero,
        "route": route,
        "fold": fold % 4,
        "state": rows,
        "target": np.stack([fold % 2, fold / 4], 1),
    }
    adv, w, _ = weighted(x, fold != 4)
    assert np.isfinite(adv).all() and np.all(w[fold == 4] == 0)
    for i in range(2):
        for j in range(3):
            assert w[(hero == i) & (route == j)].sum() == pytest.approx(0.25)


def test_ties_not_reported_as_correct():
    assert rank_agreement([(1, 1), (2, 1), (2, 2), (3, 0)]) == Counter(
        pairs=6, comparable=4, correct=1, equal_training=1, equal_check=1
    )


def test_revisit_requires_same_instance_later_turn_and_fresh_trigger():
    from joyrm.revisit import audit

    events = [
        ["begin"],
        ["play", 1, "X", False],
        ["power", "MasterPlanner", 1, True],
        ["finish", 1],
        ["play", 2, "Y", False],
        ["finish", 2],
        ["flash", "MasterPlanner", "self"],
        ["play", 3, "Z", False],
        ["discard", 2, "Y"],
        ["play", 2, "Y", True],
        ["block", 3],
        ["finish", 2],
        ["finish", 3],
    ]
    records = [
        [i, [0 if not i else 1 + int(i > 6), 0, 0, a]] for i, a in enumerate(events)
    ]
    game = {"won": True, "bosses": {"1": {"events": records}}}
    sheet = {
        "matches": [
            {"anchor": "X", "potential": 1.0, "family": "skill_reuse", "proofs": [[]]}
        ]
    }
    (row,) = audit(game, sheet)
    assert (row["initial"], row["return"], row["covered"]) == (4, 9, False)
    sheet["matches"][0]["proofs"][0].append({"result_play": 9})
    assert audit(game, sheet)[0]["covered"]
    events[4][1] = events[5][1] = 5
    assert not audit(game, sheet)
    events[4][1] = events[5][1] = 2
    events[6].pop()
    assert not audit(game, sheet)
    events[6].append("self")
    events[6][1] = "Other"
    assert not audit(game, sheet)
    events[6][1] = "MasterPlanner"
    for record in records[7:]:
        record[1][0] = 1
    assert not audit(game, sheet)
