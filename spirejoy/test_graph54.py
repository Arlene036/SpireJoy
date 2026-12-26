"""The win flag, graph switch, planner and future floor are separate interventions."""

import numpy as np
import pytest

from g53_screen import TEST as LAST
from g54_play import ARMS, settings
from g54_prefix import START, TEST, TRAIN, N
from g54_roll import match


def test_splits_and_settings(monkeypatch):
    dev = list(range(START, START + N))
    assert N - TRAIN == 512 and len(TEST) == 1000
    assert len(set(LAST + dev + TEST)) == len(LAST) + N + len(TEST)
    for k in (
        "SPIRE_SCHEDULE54",
        "SPIRE_LAST54",
        "SPIRE_EXTRA54",
        "SPIRE_FROM54",
        "SPIRE_TRAIL54",
    ):
        monkeypatch.setenv(k, "bad")
    for k, cfg in ARMS.items():
        _, env = settings(k, "Silent", 10)
        assert env["SPIRE_EXTRA54"] == ("50" if cfg.planner == 2 else "0")
        assert ("SPIRE_BLIND51" in env) == bool(cfg.planner)
        assert all(v != "bad" for k, v in env.items() if k.startswith("SPIRE_"))
    for x, y, diff in [
        ("joint", "off", {"SPIRE_RELATION"}),
        ("dual", "team", {"SPIRE_EXTRA54"}),
        ("joint", "full", {"SPIRE_BLIND51", "SPIRE_EXTRA54"}),
    ]:
        a, p = settings(x, "Ironclad", 100)
        b, q = settings(y, "Ironclad", 100)
        assert a == b
        assert {k for k in p.keys() | q.keys() if p.get(k) != q.get(k)} == diff


def test_checkpoints_validate_actions_and_offers():
    base = {"trace54": [[1, 0, 2], [10, 0, 2]], "gates54": [[0, 1]], "picks": [[0, 0]]}
    match(base, dict(base, trace54=[[1, 0, 2], [10, 1, 2]]), 1)
    for new in [
        {"picks": []},
        {"trace54": [[1, 1, 2], [10, 0, 2]]},
        {"trace54": [[1, 0, 2], [10, 0, 3]]},
        {"gates54": []},
    ]:
        with pytest.raises(ValueError):
            match(base, base | new, 1)


def test_only_mixed_uses_win():
    pytest.importorskip("torch")
    from g54_train import labels

    q = np.zeros((4, 2, 2))
    q[:, 1, 1] = 0.15
    r = {"pay": q, "logits": np.zeros(2), "root": 9, "is_combat": True}
    for combat in [True, False]:
        r["is_combat"] = combat
        q[:, 0, 0] = 0
        before = labels(r, "long")
        assert before.argmax() == 1
        assert np.allclose(before, labels(r, "mixed"))
        q[:, 0, 0] = 1
        assert np.allclose(before, labels(r, "long"))
        assert np.allclose(before, labels(r, "short"))
        assert labels(r, "mixed").argmax() == 0
    x = {"is_combat": True, "pay": np.asarray([[0, 50, 0], [0, 0, 1]])}
    assert labels(x, "short").argmax() == 1
    assert labels(x, "long").argmax() == 2
    assert np.allclose(labels(x, "long"), labels(x, "mixed"))


def test_posthoc_marks_require_provenance():
    from g54_choices import events_after

    events = [
        ["play", 1, "A_CARD", False, 0, []],
        ["finish", 1, "A_CARD", []],
        ["discard", 2, "B"],
        ["play", 2, "B", True, 0, []],
        ["finish", 2, "B", []],
    ]
    b = {
        "events": [[i, [1, 0, 0, e]] for i, e in enumerate(events)],
        "observed": [[[], []]] * len(events),
    }
    assert events_after(b, "B") is None
    assert events_after(b, "A") == {
        "proven_mark": 0,
        "autoplay_events": 1,
        "discard_events": 1,
        "discard_to_auto": 1,
    }
