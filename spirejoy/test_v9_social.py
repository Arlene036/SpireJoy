"""Offline probes and synthetic numerical tests, without a fitted production model."""

import csv

import numpy as np
import pytest

from v9_social_probe import REPORT, WIDTHS, fork_counts, read_rows, summarize
from v9_social_rm import FIELDS, Contrast, fit, vector


def test_mentions_are_not_sentiment_or_votes():
    rows = [
        (0, 0, "不爽"),
        (14, 0, "爽"),
        (15, 1, "丝滑"),
        (15, 2, "解压"),
        (45, 2, "过瘾"),
        (60, 1, "x"),
        (61, 2, "y"),
        (62, 5, "z"),
        (float("nan"), 3, "爽"),
    ]
    result = summarize(rows, 62, 15)
    assert result["excluded"] == 2 and result["intervals"] == 5
    assert result["cue_intervals"] == 3 and result["two_plus"] == 1
    assert result["peak_start"] == 15 and result["peak_mentions"] == 2
    assert result["after60_start"] == 60 and result["after60_mentions"] == 0


def test_xml_source(tmp_path):
    source = {"bv": "BV0000000000", "cid": "123", "seconds": "300"}
    (tmp_path / "123.xml").write_text(
        '<i><chatid>123</chatid><d p="16.2,1,2,3,4,5,abc,0">爽！</d></i>'
    )
    rows = read_rows(tmp_path, source)
    assert summarize(rows, 300, 15)["peak_start"] == 15
    (tmp_path / "123.xml").write_text("<i><chatid>124</chatid></i>")
    with pytest.raises(ValueError):
        read_rows(tmp_path, source)


def test_frozen_coverage_table():
    with REPORT.open(encoding="utf-8") as f:
        table = list(csv.DictReader(f))
    assert len(table) == 24 * len(WIDTHS)
    for width in WIDTHS:
        rows = [r for r in table if int(r["width"]) == width]
        assert len({r["bv"] for r in rows}) == 24
        assert sum(int(r["comments"]) - int(r["excluded"]) for r in rows) == 10676
    assert sum(int(r["two_plus"]) for r in table if r["width"] == "15") == 15


def test_double_wins_are_not_strict_pairs():
    y = np.array([[1, 1, 1, 0], [1, 1, 0, 0]])
    result = fork_counts([{"outcomes": y}])
    assert result["strict_pairs"] == 2
    assert result["tied_pairs"] == 1 and result["tied_menus"] == 1


def test_synthetic_ranker_symmetry_and_group_cap():
    a = dict.fromkeys(FIELDS, 0.5)
    b = a | {"peak_progress": 0.9}
    p = Contrast(a, b, 0.8, 1.0, "a")
    q = Contrast(a, b, 0.3, 1.0, "b")
    model = fit([p, q])
    assert model.compare(a, b) > 0.5
    assert model.compare(a, b) + model.compare(b, a) == pytest.approx(1)
    assert model.compare(b, b) == 0.5
    assert model.weights == pytest.approx(fit([p] * 20 + [q]).weights)
    reverse = Contrast(b, a, 0.2, 1.0, "a")
    assert fit([reverse]).weights == pytest.approx(fit([p]).weights)
    with pytest.raises(ValueError):
        fit([])


def test_reject_missing_and_side_channels():
    x = dict.fromkeys(FIELDS, 0.4)
    for field in ["card_id", "pick", "hp", "creator", "text", "deck_size", "likes"]:
        with pytest.raises(ValueError):
            vector(x | {field: 1})
    for bad in [np.nan, -1, 1.01, np.inf]:
        with pytest.raises(ValueError):
            vector(x | {FIELDS[0]: bad})
    del x[FIELDS[0]]
    with pytest.raises(ValueError):
        vector(x)


def test_cooccurrence_is_not_an_effect_link():
    from v9_social_events import audit_turns

    entries = [
        (0, ["begin"]),
        (1, ["discard", 1, "item"]),
        (1, ["play", 2, "item", True]),
        (1, ["gain", 2]),
        (1, ["finish", 2]),
        (2, ["play", 1, "item", True]),
        (2, ["gain", 1]),
        (2, ["finish", 1]),
        (3, ["discard", 3, "item"]),
        (3, ["play", 3, "item", True]),
        (3, ["draw", 4, "item", False]),
        (3, ["finish", 3]),
        (4, ["discard", 3, "item"]),
        (4, ["draw", 3, "item", False]),
        (4, ["play", 3, "item", True]),
        (4, ["finish", 3]),
    ]
    events = [(i, (turn, 0, 0, e)) for i, (turn, e) in enumerate(entries)]
    counts = audit_turns(events)
    assert counts == {"turns": 4, "discard": 3, "cooccur": 3, "match": 1, "return": 1}
    with pytest.raises(ValueError):
        audit_turns(events[:-1])
