"""Regression checks for independent terminal scoring and conditional returns."""

import json
from copy import deepcopy

import numpy as np
import pytest

import cohort_rewards as rm
from cohort_fit import siblings
from joyrm.cohort import CohortRewardModel, verify_gap
from test_braid import growth_game


def test_independent_terminal_judge(tmp_path, monkeypatch):
    monkeypatch.setattr(rm, "PACKAGE", tmp_path / "score.pyz")
    monkeypatch.setattr(rm, "ROOT", tmp_path)
    rm.build()
    g = growth_game()
    batch = [
        {"deck": g["deck"]},
        dict(g, won=False),
        g,
        dict(g, hp=1, size=1, deck=2 * g["deck"]),
    ]
    before = deepcopy(batch)
    got = rm.isolated(batch)
    assert got == json.loads(
        json.dumps([CohortRewardModel().evaluate(x) for x in before])
    )
    assert before == batch
    assert "reward" not in got[0] and got[1]["reward"] == 0
    assert got[2]["scaling"] == pytest.approx(4 / 14)
    assert got[2]["reward"] == got[3]["reward"]
    assert all(x["version"] == "JoyRM/10" for x in got)
    with rm.PACKAGE.open("wb") as f:
        f.write(b"invalid")
    from zipfile import BadZipFile

    with pytest.raises(BadZipFile):
        rm.verify(rm.PACKAGE)


def test_no_debit_for_abstention_or_single_fight():
    d = {
        "decision": "unsupported",
        "missing_roles": {"engine": ["draw"]},
        "draws": [[1, 2], [2, 3]],
        "severity": 1,
    }
    weak = [
        dict(d, decision="one_fight", draws=[[1, 1], [1, 2]], severity=0.5),
        dict(
            d,
            decision="unknown_role",
            missing_roles={},
            draws=[[1, 1], [1, 2], [2, 1]],
            severity=0.25,
        ),
        dict(d, decision="alternate_partner", severity=0),
        dict(d, missing_roles={}),
        dict(d, draws=[[1, 1], [1, 2]]),
    ]
    original = deepcopy(weak)
    audit, value = verify_gap(weak)
    assert weak == original and value == 0 and not any(a["severity"] for a in audit)
    assert [a["observed_severity"] for a in audit[:2]] == [0.5, 0.25]
    assert verify_gap(weak + [d, d])[1] == 1
    assert verify_gap([]) == ([], 0.0)


def test_conditional_advantage():
    y = np.array(
        [
            [[1, 0.1], [0, 0], [1, 0.6], [0, 0]],
            [[1, 0.4], [1, 0.8], [1, 0.6], [0, 0]],
            [[1, 0.7], [0, 0], [1, 0.6], [0, 0]],
        ]
    )
    a = siblings(y)
    np.testing.assert_allclose(a[:, 0, 1], [-0.45, 0, 0.45], atol=1e-10)
    np.testing.assert_allclose(a[:, 1, 0], [-0.5, 1, -0.5])
    np.testing.assert_allclose(a[:, 0, 0], 0)
    np.testing.assert_allclose(a[:, 2:], 0)
    np.testing.assert_allclose(a.sum(axis=0), 0, atol=1e-10)
    np.testing.assert_allclose(siblings(y[:, ::-1]), a[:, ::-1])
    y[:, 2] = 0
    np.testing.assert_allclose(a[:, :2], siblings(y)[:, :2])
    with pytest.raises(ValueError):
        siblings(y[:2])
    y[0, 0, 0] = 0
    with pytest.raises(ValueError):
        siblings(y)


def test_later_play_is_linked_by_instance_and_resets():
    from cohort_report import follow

    def rows(middle):
        events = [
            (0, ["begin"]),
            (1, ["draw", 1, "TWIN_STRIKE", True]),
            *middle,
            (2, ["play", 1, "TWIN_STRIKE", False, 0, []]),
            (2, ["hit", 7, 10, 3, True, ["self", 7, []]]),
            (2, ["finish", 1, "A", []]),
        ]
        return {
            "boss": "demo",
            "events": [[i, [turn, 0, 0, a]] for i, (turn, a) in enumerate(events)],
        }

    assert follow(rows([]))[0][1:] == [1, 2, True]
    assert len(follow(rows([(1, ["discard", 2, "TWIN_STRIKE"])]))) == 1
    for kind in ("discard", "burn", "draw"):
        assert not follow(rows([(2, [kind, 1, "TWIN_STRIKE", True])]))


def test_interaction_clustered_by_opening():
    from cohort_audit import CROSS, interaction

    x = np.zeros((len(CROSS), 2, 4, 3))
    x[:, 0, 1, 1] = 1
    x[:, 1, 2, 1] = 1
    x[:, :, 3, 0] = 1
    y = interaction(x)
    assert y["high"] == [-1] * 3 and y["win"] == [1] * 3 and y["reward"] == [0] * 3
    with pytest.raises(ValueError):
        interaction(x[:3])


def test_ablation_preserves_win_and_priced_gaps():
    from cohort_signals import AXES, rescored
    from joyrm.ember import components

    vals = [1.0, 0.3, 0.2, 0.4, 0.0, 1.0]
    j = components(*vals)[0]
    x = dict(zip(AXES, vals, strict=True), reward=0.1 + 0.9 * j * j)
    full, _, _, _, no_growth, no_return, no_gap = rescored(x)
    assert 0 < no_growth < full == no_return < no_gap <= 1
    assert not any(rescored({"reward": 0.0}))


def test_probability_can_rise_as_margin_to_skip_falls():
    from cohort_audit import against_skip

    scores = np.array([[1, 10, 0, 0], [0, 0, 0, 0]])
    prob = np.exp(scores) / np.exp(scores).sum(1, keepdims=True)
    assert prob[1, 0] > prob[0, 0]
    x = against_skip(scores, [("test", 0, 0, 0)])["test"]
    assert x["higher_vs_skip"] == 0 and x["mean"] == [1.0, 0.0]


def test_shadow_growth_requires_two_turns_and_early_gain():
    from cohort_late import coverage

    events = [[i, [t]] for i, t in enumerate([2, 4, 7, 8, 9])]
    flow = {
        "grants": [{"index": 0, "key": "a", "kept": 3}],
        "hits": [
            {"play": i, "hit": i + 10, "damage": 12, "sources": {"0": 3}, "amount": 3}
            for i in [1, 3]
        ],
    }
    assert not coverage(flow, events, 100, 6)
    assert coverage(flow, events, 100, 8)["a"] == pytest.approx((0.24 * 3 / 13) ** 0.5)
    flow["hits"][1]["play"] = 1
    assert not coverage(flow, events, 100, 8)
    events[0][1][0] = 7
    for i, h in enumerate(flow["hits"]):
        h["play"] = 3 + i
    assert not coverage(flow, events, 100, 10)
    with pytest.raises(ValueError):
        coverage(dict(flow, hits=flow["hits"] * 2), events, 100, 10)
