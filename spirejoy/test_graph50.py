"""Offline proposals, phase targets and deployment separation."""

import json

import numpy as np
import pytest

from g49_bank import BANK
from g49_bank import TEST as PAST
from g49_followup import EXTRA
from g50_bank import SPLIT, TEST, check, digest_bytes
from g50_eval import records
from g50_extend import course, rank
from g50_play import config, source


def test_independent_samples_and_active_window():
    groups = [set(TEST), set(PAST), set(EXTRA)] + [
        set(range(i, i + n)) for i, n in (*BANK.values(), *SPLIT.values())
    ]
    assert len(groups[0]) == 1000 and len(set.union(*groups)) == sum(map(len, groups))
    with pytest.raises(KeyError):
        source("pretrained")
    cfg = config("sequence50")
    assert cfg["window"] == "always" and cfg["draft"] and cfg["temperature"] == 0.45
    for key, scale in (("heavy50", 16.0), ("blind50", 0.0)):
        assert config(key) == dict(cfg, scale=scale)
    assert config("turn50") == dict(cfg, draft=False)
    assert config("scale50") == dict(cfg, amplitude=4.0)


def test_reject_wrong_turn_or_missing_anchor():
    g = {
        "bosses": {"5": {"act": 2}},
        "end": 3,
        "probes50": [[1, 5, 2, [1, 0], [0, 2], 0]],
    }
    rows = [
        {"index": i, "a": int(i == 1), "is_combat": i > 0, "n_classes": 2}
        for i in range(3)
    ]
    check(g, rows)
    with pytest.raises(ValueError, match="incomplete"):
        check(g, rows[:-1])
    for plan in (
        [[1, 5, 2, [1, 0], [0], 0]],
        [[1, 5, 2, [1, 0], [3, 2], 0]],
        [[1, 5, 1, [1, 0], [0, 2], 0]],
        [[1, 5, 2, [1], [0, 2], 0]],
        g["probes50"] * 2,
    ):
        with pytest.raises(ValueError):
            check(dict(g, probes50=plan), rows)


def test_course_rejects_unmatched_source_and_prefix(tmp_path, monkeypatch):
    import g50_extend as ex

    monkeypatch.setattr(ex, "BASE", tmp_path)
    g = {
        "bosses": {
            "1": {"act": 1, "cleared": True, "room": "boss"},
            "2": {"act": 2, "cleared": False, "room": "monster"},
        },
        "won": 0,
        "picks": [],
        "deck": [],
        "floor": 19,
        "tape": [1, 0],
    }
    r = {
        "hero": "Silent",
        "opening": 10,
        "log": digest_bytes(g),
        "tape": g["tape"],
        "plans": [[1, 2, 2]],
    }
    monkeypatch.setattr(ex, "rollout", lambda *_: dict(g, picks=[1]))
    with pytest.raises(ValueError, match="source"):
        course(r)
    monkeypatch.setattr(
        ex, "rollout", lambda *a: g if len(a) == 2 else dict(g, bosses={})
    )
    with pytest.raises(ValueError, match="prefix"):
        course(r)
    assert rank(g) > rank(dict(g, bosses={}, floor=24))
    assert rank(g) == rank(dict(g, deck=[0, 1, 2], hp=3))


def test_records_check_provenance_and_completeness(tmp_path):
    p = tmp_path / "temp"
    p.write_text("{}\n" + json.dumps({"hero": "Ironclad", "opening": TEST[0]}) + "\n")
    assert len(records("ref50", p, {}, partial=True)) == 1
    with pytest.raises(ValueError, match="different"):
        records("ref50", p, {"changed": True}, partial=True)
    with pytest.raises(ValueError, match="incomplete"):
        records("ref50", p, {})


def test_centered_trials_and_short_horizon():
    pytest.importorskip("torch")
    from g50_train import centered_gap, supervise

    a = supervise({"trial": [1, 46, 46]}, "sequence")
    np.testing.assert_allclose(a, [-2 / 3, 1 / 3, 1 / 3])
    np.testing.assert_allclose(a, supervise({"trial": [101, 146, 146]}, "sequence"))
    assert not centered_gap(np.array([[0, 1], [1, 0]])).any()
    v = np.zeros((2, 2, 7))
    r = {"dtype": 1, "n_classes": 2, "returns": v}
    v[:, 0, 0] = 1
    assert not supervise(r, "local").any()
    assert supervise(r, "reach")[0] > 0
    v[:, 1, 4] = 1
    assert supervise(r, "local")[1] > 0
    with pytest.raises(ValueError, match="invalid continuation"):
        supervise(dict(r, dtype=10), "local")
    assert supervise(dict(r, dtype=10, returns=v[:, :, :4]), "local")[0] > 0


def test_later_choices_exclude_forced_actions():
    pytest.importorskip("torch")
    from g50_suffix import eligible

    rng = np.random.default_rng(10)
    rows = [
        {"index": j, "a": 0, "is_combat": True, "n_classes": m, "dtype": d}
        for j, (m, d) in enumerate(((2, 1), (1, 1), (2, 3), (2, 1)))
    ]
    g = {
        "bosses": {"2": {"act": 1}},
        "end": 4,
        "probes50": [[0, 2, 1, [0] * 4, [9, 1], 0]],
    }
    assert eligible(g, rows, rng) == [(rows[0], rows[3])]
    rows[3]["n_classes"] = 1
    assert not eligible(g, rows, rng)


def test_replication_has_separate_roots():
    from g50_followup import EXTRA as fresh

    assert len(set(fresh)) == 1000
    assert min(fresh) > max(TEST) and min(fresh) > max(EXTRA)


def test_graph_margin_separates_changes_from_baseline():
    pytest.importorskip("torch")
    from g50_conflict import decompose

    r = {
        "dtype": 10,
        "edge": [[0.0] * 10] * 3,
        "candidates": [[17, 10], [17, 15], [18, 0]],
    }
    a = np.array([1.0, 3.0, 4.0])
    b = np.array([1.1, 3.0, 4.0])
    c = np.array([-0.2, 0.0, 0.0])
    d = np.array([0.5, 0.0, 0.0])
    v = decompose(r, 0, a, b, c, d, d)
    assert v["runner_up"] == 1 and v["top"] == 2
    assert v["link"] == pytest.approx(0.7)
    assert sum(
        v[k] for k in ("margin_off", "upstream", "residual", "link")
    ) == pytest.approx(v["margin"])


def test_unassigned_ticks_never_award_specific_card(monkeypatch):
    import g50_use as use

    monkeypatch.setattr(use, "trace", lambda *_, **__: ([(1, None, 7)], []))
    assert use.delayed(
        {"picks": [], "completed": [], "bosses": {"1": {"events": []}}}
    ) == ({}, {"ticks": 1, "damage": 7})
