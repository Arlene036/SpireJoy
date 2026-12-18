"""Synthetic ledger tests for the separate terminal model."""

import pytest

from joyrm import RECIPES, RewardModel
from joyrm.realized import RealizedRewardModel, timeline, witness

HIT = ["hit", 7, 10, 3, True]
DRAW = ["draw", 42, "Y", False]
DEBUFF = ["power", "X", 1, False]


def play(uid, key, *events, auto=False):
    return [["play", uid, key, auto, 0], *events, ["finish", uid]]


def battle(events):
    e = [["begin"], *events]
    return {
        "boss": "fixture",
        "events": [
            [i, [int(i > 0), int(a[0] == "gain"), 0, a]] for i, a in enumerate(e)
        ],
    }


def power(tag):
    return play(1, "A", ["power", tag, 1, True])


def prove(family, events):
    profile = {
        "anchor": "A",
        "score": 1,
        "partners": {k: {"B", "D"} for k in RECIPES[family]},
    }
    return witness(family, profile, timeline(battle(events)))


@pytest.mark.parametrize(
    "family,tag,payload",
    [
        ("scaling_hits", "Strength", play(2, "B", HIT, HIT, HIT)),
        (
            "guard_engine",
            "Juggernaut",
            play(2, "B", ["block", 3], ["flash", "Juggernaut"], HIT),
        ),
        ("burn_engine", "DarkEmbrace", play(2, "B", ["burn", 4], DRAW)),
        ("burn_engine", "FeelNoPain", play(2, "B", ["burn", 4], ["block", 4])),
        (
            "tokens",
            "Accuracy",
            play(2, "B", ["gen", 4, "Z", 0, True]) + play(4, "Z", HIT),
        ),
        ("hit_trigger", "Envenom", play(2, "B", HIT, DEBUFF)),
        ("draw_trigger", "CorrosiveWave", play(2, "B", DRAW, DEBUFF)),
        ("repeat_plays", "Afterimage", play(2, "B", DRAW) + [["block", 5]]),
        (
            "attack_chain",
            "Juggling",
            play(2, "B", DRAW, ["flash", "Juggling"], HIT) + play(3, "B", HIT),
        ),
        (
            "skill_reuse",
            "MasterPlanner",
            play(2, "B", DRAW, ["gain", 1], ["discard", 4])
            + play(4, "D", HIT, auto=True),
        ),
    ],
)
def test_status_must_be_installed_before_matched_play(family, tag, payload):
    engine = power(tag)
    assert len(prove(family, engine + payload)) == 1
    assert not prove(family, payload + engine)
    assert not prove(family, power("Unrelated") + payload)
    assert not prove(family, [["gen", 1, "A", 0, True]] + engine + payload)
    assert not prove(family, engine + [["enemy"]] + payload)


def test_burn_and_discard_check_instance_ids():
    assert not prove(
        "burn_engine", power("DarkEmbrace") + play(2, "B", ["burn", 2], DRAW)
    )
    before = play(2, "B", DRAW, ["discard", 1])
    assert prove("discard_returns", before + play(1, "A", HIT, auto=True))
    assert not prove("discard_returns", before + play(3, "A", HIT, auto=True))
    assert not prove("discard_returns", before + play(1, "A", HIT))
    assert not prove("discard_returns", before + play(1, "A", auto=True))


def test_funding_requires_actual_energy_spend():
    before = play(1, "A", ["gain", 1]) + play(2, "B", DRAW)
    after = play(3, "D", HIT)
    assert not prove("turnover", before + after)
    paid = before + [["spend", 1]] + after
    assert prove("turnover", paid)
    assert list(timeline(battle(paid))[1].values())[-1].cost == 1
    assert not prove(
        "repeat_plays",
        power("Afterimage")
        + play(2, "B", DRAW)
        + [["spend", 1]]
        + after
        + [["block", 1]],
    )


def test_score_uses_realized_anchor_not_first_or_highest_static():
    rm = RealizedRewardModel()
    rm.catalog = {
        k: [tags, tags]
        for k, tags in {
            "A": ["strength"],
            "B": ["multihit"],
            "0": ["strength"],
            "C": ["guard_payoff"],
            "G": ["guard"],
        }.items()
    }
    deck = ["A", "B", "0", "C"] + ["G"] * 9
    hits = play(2, "B", HIT, HIT)
    g = {
        "won": True,
        "deck": deck,
        "bosses": {"a": battle(power("Strength") + hits), "b": battle(hits)},
    }
    s = rm.evaluate(g)
    assert s["strongest"] == "guard_engine"
    assert s["profiles"]["scaling_hits"]["anchor"] == "0"
    assert s["matches"][0]["anchor"] == "A"
    assert s["credited"] == "scaling_hits"
    assert s["realized"] == pytest.approx(
        s["profiles"]["scaling_hits"]["score"] * 0.375
    )
    assert rm(g) == pytest.approx(0.1 + 0.45 * (s["realized"] + s["combat"]))
    assert rm(dict(g, won=False)) == 0
    assert rm(dict(g, hp=1, skips=55, deck=deck[::-1])) == rm(g)
    g["bosses"]["a"] = battle(power("Strength") + hits + hits)
    assert rm.evaluate(g)["matches"][0]["gate"] == 0.5
    assert rm(g) > s["reward"]


def test_paper_only_and_missing_boss_fail_closed():
    rm = RealizedRewardModel()
    b = battle(play(7, "U", HIT))
    g = {"deck": ["INFLAME", "TWIN_STRIKE"], "won": True, "bosses": {"a": b, "b": b}}
    assert RewardModel()(g) > rm(g) == 0.1
    assert rm.evaluate(g)["realized"] == 0
    assert rm.evaluate(dict(g, won=False, bosses={}))["joy"] is None
    with pytest.raises(ValueError):
        rm(dict(g, bosses={}))
    with pytest.raises(ValueError):
        timeline(battle([["finish", 9]]))
    with pytest.raises(ValueError):
        timeline(battle([["play", 9, "U", False]]))
    assert "reward" not in rm.evaluate({"deck": g["deck"]})


def test_unplayed_support_never_counts_as_observed():
    from proof_audit import summary

    m = RealizedRewardModel()
    g = {"deck": ["INFLAME", "TWIN_STRIKE", "SWORD_BOOMERANG"], "won": True}
    active = play(1, "INFLAME", ["power", "Strength", 1, True])
    hits = play(2, "TWIN_STRIKE", HIT, HIT)
    g["bosses"] = {"a": battle(active + hits), "b": battle(active + hits + hits)}
    receipt = m.evaluate(g)
    x = summary([(g, receipt)])
    assert x["unplayed"]["affected"] == 1
    assert x["two_fights"] == x["zero_multihit"] == x["zero_replay"] == 1
    assert receipt == m.evaluate(g)
    receipt["matches"][0]["proofs"][0][0]["anchor_play"] = 4
    with pytest.raises(ValueError):
        summary([(g, receipt)])


def test_zero_energy_multihit_is_not_repeated_play():
    from proof_audit import summary

    m = RealizedRewardModel()
    b = battle(
        play(1, "INFLAME", ["power", "Strength", 1, True])
        + play(2, "TWIN_STRIKE", HIT, HIT)
    )
    g = {"deck": ["INFLAME", "TWIN_STRIKE"], "won": True, "bosses": {"a": b, "b": b}}
    x = summary([(g, m.evaluate(g))])
    assert x["zero_multihit_without_replay"] == 1
    assert x["zero_replay"] == 0
    assert x["unplayed"]["affected"] == 0


def test_isolated_distribution_without_actor_or_site_packages(tmp_path, monkeypatch):
    import gzip
    import json
    from zipfile import ZipFile

    import judge_pack

    logs = tmp_path / "eval-binary"
    logs.mkdir()
    for role in ("Silent", "Ironclad"):
        power_card = (
            play(1, "INFLAME", ["power", "Strength", 1, True])
            if role == "Ironclad"
            else []
        )
        b = battle(power_card + play(2, "TWIN_STRIKE", HIT, HIT))
        g = {
            "deck": ["INFLAME", "TWIN_STRIKE"],
            "won": True,
            "bosses": {"a": b, "b": b},
        }
        with gzip.open(logs / f"{role}-0.gz", "wt") as f:
            json.dump(g, f)
    monkeypatch.setattr(judge_pack, "PROOF", tmp_path)
    monkeypatch.setattr(judge_pack, "ROOT", tmp_path)
    monkeypatch.setattr(judge_pack, "RECUR", tmp_path)
    for version in (1, 2, 3):
        judge_pack.pack(version)
        with ZipFile(tmp_path / f"JoyRM-{version}.zip") as z:
            assert not any(k.endswith((".pt", ".e2ew")) for k in z.namelist())
            sheet = json.loads(z.read("example_run_score.json"))
            assert (sheet["reward"] == 0.1) == (version >= 2)
            if version >= 2:
                assert json.loads(z.read("example_paid_score.json"))["reward"] > 0.1


def test_detect_spare_copy_incentive_without_rewriting_payment():
    from proof_audit import duplicate_check

    m = RealizedRewardModel()
    setup = play(1, "INFLAME", ["power", "Strength", 1, True])
    repeat = play(2, "TWIN_STRIKE", HIT, HIT)
    b = battle(setup + repeat + repeat)
    g = {"deck": ["INFLAME", "TWIN_STRIKE"], "won": True, "bosses": {"a": b, "b": b}}
    sheet = m.evaluate(g)
    change, shadow = duplicate_check(g, sheet, m)
    assert shadow == 0
    assert change > 0
    assert sheet == m.evaluate(g)
    edit = dict(g, deck=[*g["deck"], "TWIN_STRIKE"])
    assert m(edit) - m(g) == pytest.approx(0.45 * change)
