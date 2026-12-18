"""Independent scorer properties. All events in these tests are synthetic."""

import json
from copy import deepcopy

import pytest

from joyrm import MODEL, RECIPES, RewardModel, structure


def fight(link=True):
    events = [
        ["begin"],
        ["play", 1, "S", False],
        ["draw", 2, "T", False],
        ["finish", 1],
        ["play", 2 if link else 3, "T", False],
        ["hit", 1, 32, -9, True],
        ["finish", 2 if link else 3],
    ]
    return {
        "boss": "synthetic",
        "events": [[i, [int(i > 0), 0, 0, e]] for i, e in enumerate(events)],
    }


def test_only_effects_no_identity_or_position():
    rows = [("a", {"draw_payload"}), ("b", {"draw"}), ("b", {"draw"})]

    def score(cards):
        return structure(cards, RECIPES)["draw_trigger"]["score"]

    assert (
        score(rows)
        == score(rows[::-1])
        == score([(str(ord(k) + 1), t) for k, t in rows])
    )
    assert (
        score(rows + [rows[0]]) == score(rows) > score(rows[:2]) > score(rows[:1]) == 0
    )
    assert score([("a", {"draw_payload", "draw"})] * 4) == 0


def test_independent_deck_and_linked_damage():
    m = RewardModel()
    d = ["INFLAME", "TWIN_STRIKE"]
    receipt = m.build(d)
    assert receipt == m.build(d + ["STRIKE_IRONCLAD"] * 20)
    assert receipt["strongest"] == "scaling_hits"
    g = {"deck": d, "won": True, "bosses": {"1": fight(), "2": fight(False)}}
    s = m.evaluate(g)
    assert s["build"] == receipt["build"]
    assert s["fights"][0]["linked_damage"] == 32
    assert s["fights"][1]["linked_damage"] == 0
    assert s["combat"] == pytest.approx(0.875 / 2)
    assert m(g) == pytest.approx(0.1 + 0.45 * (s["build"] + s["combat"]))
    assert m(dict(g, won=False)) == 0
    assert m(dict(g, hp=1, skips=15, human_score=1)) == m(g)
    h = deepcopy(g)
    h["bosses"]["1"] = fight(False)
    assert m(h) < m(g)
    h["deck"] = ["INFLAME"]
    assert m.evaluate(h)["combat"] == 0
    assert m(h) == 0.1


def test_load_sorted_json_keeps_typed_anchor(tmp_path):
    m = RewardModel()
    deck = ["MASTER_PLANNER", "PREPARED", "SURVIVOR"]
    weak = m.build(deck)["profiles"]["skill_reuse"]
    assert weak["anchor"] == "MASTER_PLANNER" and weak["missing"] == ["energy"]
    strong = m.build([*deck, "TACTICIAN", "ACROBATICS", "REFLEX"])
    assert strong["profiles"]["skill_reuse"]["score"] > weak["score"]
    data = json.loads(MODEL.read_text())
    data["anchors"]["skill_reuse"] = "draw"
    p = tmp_path / "wrong.json"
    p.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        RewardModel(p)


def test_bad_logs_are_not_negative_examples():
    m = RewardModel()
    for bad in [
        {"deck": ["NONE"]},
        {"deck": []},
        {"deck": ["INFLAME"], "won": True},
        {"deck": ["INFLAME"], "won": 1},
    ]:
        with pytest.raises(ValueError):
            m.evaluate(bad)
    with pytest.raises(ValueError):
        m({"deck": ["INFLAME"]})
    assert "reward" not in m.evaluate({"deck": ["INFLAME"]})


def test_independent_evidence_does_not_rewrite_reward():
    from joyrm.evidence import audit

    m = RewardModel()
    g = {
        "deck": ["INFLAME", "TWIN_STRIKE"],
        "won": True,
        "bosses": {"1": fight(), "2": fight()},
    }
    s = m.evaluate(g)
    previous = deepcopy(s)
    check = audit(m, g, s)
    assert s == previous
    assert check["warnings"] == ["strongest_anchor_not_played"]
    assert all(a["build"] == 0 for a in check["without_one"])
    data = g["bosses"]["1"]["events"]
    data[1][1][-1][2] = "INFLAME"
    data[2][1][-1][2] = "TWIN_STRIKE"
    data[4][1][-1][2] = "TWIN_STRIKE"
    r = m.evaluate(g)
    assert r["reward"] == s["reward"]
    check = audit(m, g, r)
    assert not check["warnings"]
    assert check["profiles"]["scaling_hits"] == {
        "anchor_fights": 1,
        "all_roles_fights": 1,
    }


def test_no_cross_turn_damage_or_fake_rewards():
    from joyrm import execution

    b = fight()
    for _, payload in b["events"][4:]:
        payload[0] = 2
    assert execution(b)["linked_damage"] == 0
    b = fight()
    b["events"][4][0] = 77
    with pytest.raises(ValueError):
        execution(b)
    m = RewardModel()
    assert m.evaluate({"deck": ["INFLAME"], "won": False})["joy"] is None
