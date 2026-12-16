import random

from arena import ONLINE, TEST, TRAIN
from metrics import measure
from policy import features, pick, top_two
from study import update


def decision():
    return {
        "teacher": 1,
        "actions": [{"idx": 0}, {"idx": 1}, {"idx": None}],
        "logits": [0, 100, 1],
        "cards": ["CARD.THRASH", "CARD.OFFERING"],
        "act": 1,
        "deck": [["StrikeIronclad", False]],
    }


def test_disjoint():
    assert len(set(TRAIN) | set(ONLINE) | set(TEST)) == 76


def test_filter_and_override():
    p = decision()
    assert top_two(p) == [1, 2]
    assert pick({"牌/THRASH": 100}, p, "joint", None) == 1
    assert pick({"牌/SKIP": 1.5}, p, "joint", None) == 1
    assert pick({"牌/SKIP": 1.5}, p, "strong", None) == 2
    assert pick({"牌/SKIP": 2}, p, "joint", None) == 2
    assert pick({"牌/THRASH": 100}, p, "cb4", None) == 0


def test_singleton():
    p = decision()
    p.update(actions=[{"idx": None}], teacher=0, logits=[0])
    assert pick({}, p, "sample", random.Random(3)) == 0


def test_no_raw_state_channel():
    p = decision()
    b = dict(p, deck=[["StrikeIronclad", False]] * 2, teacher=0, logits=[7, 3, 1])
    assert list(features(p, 4)) == list(features(b, 4))
    assert list(features(p, 8)) == list(features(b, 8))
    assert list(features(p, 4)) != list(features(p, 8))


def test_reward_requires_win_and_boss():
    d = {
        "char": "Silent",
        "outcome": "lost",
        "trace": [[0, "boss", 5, h, "SHIV", 9, "play", 10, 2] for h in (250, 5)],
    }
    assert not measure(d)["fun"]
    d["outcome"] = "won"
    assert measure(d)["tags"] == ["爆发"]
    for row in d["trace"]:
        row[1] = "monster"
    assert not measure(d)["fun"]


def test_update_direction():
    def rollout(win, idx):
        return {
            "outcome": "won" if win else "lost",
            "trace": [],
            "picks": [dict(decision(), selected=idx)],
        }

    w, stats = update({}, [rollout(True, 2), rollout(False, 1)])
    assert w["牌/SKIP"] > 0 > w["牌/OFFERING"]
    assert stats["mean_return"] == 0.5


def test_explanation_signed_terms():
    from explain import explain

    w = {"牌/SKIP": 3, "牌/OFFERING": 1}
    terms = explain(decision(), w)
    assert sum(terms.values()) == 0.5
    assert terms["牌/OFFERING"] == -1
