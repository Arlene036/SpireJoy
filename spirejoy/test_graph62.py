"""Training state boundaries, matched controls and independent reward checks."""

import pytest

from g26_eval import HEROES
from g61_policy import TEST as PREVIOUS
from g62_bank import COUNT, FIRST
from g62_panel import tasks as heldout
from g62_play import ARMS, settings
from g62_policy import FRESH, REGIMES, STEPS, TEST, parent
from g62_schedule import buckets, choose, schedule, tasks
from g62_transfer import panel
from joyrm.scratch27 import reward


def test_disjoint():
    splits = [
        set(TEST),
        set(PREVIOUS),
        set(range(FIRST, FIRST + COUNT)),
        set(range(FRESH, FRESH + 4 * STEPS)),
        set(range(164900000, 164900006)),
        {j[2] for j in heldout("hold")},
    ]
    assert len(TEST) == len(set(TEST)) == 1000
    assert len(set.union(*splits)) == sum(map(len, splits))
    assert (
        parent("pure")
        == parent("win")
        != parent("full")
        == parent("open")
        == parent("joy")
    )


def test_deployment_never_replays_training_actions():
    cmd, env = settings("full", "Silent", 4)
    assert "SPIRE_PREFIX62" not in env
    for key in ("boost", "off"):
        c, e = settings(key, "Silent", 4)
        assert env["SPIRE_RELATION"] != e["SPIRE_RELATION"]
        assert c == cmd and dict(e, SPIRE_RELATION=env["SPIRE_RELATION"]) == env
        assert ARMS[key]._replace(graph=1) == ARMS["full"]


def fixture(h, s, won):
    return {
        "hero": h,
        "opening": s,
        "act": 3,
        "won": won,
        "gates": [
            [1, 2, 17, None, None],
            [2, 3, 32, None, None],
            [4, 3, 45, 11, "boss"],
            [6, 3, 46, 12, "boss"],
        ],
        "actions": [[1, i % 2, 2] for i in range(12)],
    }


def test_curriculum_stops_before_future_actions():
    examples = [fixture(h, 12, int(i == 0)) for i, h in enumerate(HEROES)]
    b = buckets(examples, [], [])
    assert choose(b, HEROES[0], "inside", 0)[1] == examples[0]["actions"][:9]
    assert choose(b, HEROES[0], "entry", 0)[1] == examples[0]["actions"][:6]
    assert choose(b, HEROES[1], "boss", 0)[1] == examples[1]["actions"][:4]
    with pytest.raises(ValueError):
        choose(b, HEROES[1], "inside", 0)
    other = fixture(HEROES[0], 12, 1)
    other["actions"][-1][1] = 0
    assert buckets([other], [], []) == buckets(examples[:1], [], [])
    broken = fixture(HEROES[1], 12, 1)
    broken["gates"].pop()
    with pytest.raises(ValueError):
        buckets([broken], [], [])


def test_matched_schedule_and_reuse():
    examples = [fixture(h, 12, int(i == 0)) for i, h in enumerate(HEROES)]
    plan = schedule(buckets(examples, [], []))
    streams = set()
    for i in range(STEPS):
        ref = tasks("full", "dir", plan, i)
        assert len(ref) == 32
        streams.update(t[3] for t in ref)
        assert sum(t[5] == "1,2" for t in ref) == sum(t[5] == "10" for t in ref) == 4
        for arm in REGIMES:
            rows = tasks(arm, "dir", plan, i)
            assert sum(bool(r[4]) for r in rows) == (
                0 if arm in ("open", "pure") else 16
            )
            assert all(
                a[:4] + a[5:] == b[:4] + b[5:] for a, b in zip(rows, ref, strict=True)
            )
    assert len(streams) == STEPS * 32


def test_distinguish_state_from_opening():
    a = HEROES[0]
    plan = [[(a, 55, "inside", [[1, 1, 2], [1, 0, 2]], None)]]
    rows = list(
        panel(plan, [(a, 55, [[1, 1, 2]]), (a, 55, [[1, 0, 2]]), (a, 25, [[1, 1, 2]])])
    )
    assert [r[-1] for r in rows[::4]] == ["exact", "other_route", "other_start"]


def test_signal_only_from_terminal_reward():
    pytest.importorskip("torch")
    from g31_fresh import suppress_victory
    from g62_train import account

    x = {
        "hero": "Silent",
        "opening": 11,
        "kind": "boss",
        "won": 1,
        "cleared": 23,
        "joy": 0.36,
        "acts": 2,
        "restart": 9,
        "cap": 0,
        "fork_varies": True,
        "branch_cap": 0,
        "fork_wins": 1,
    }
    y = dict(x, won=0)
    batch = [(x, [{"index": 9, "branches": [x, y], "is_combat": True}]), (y, [])]
    assert reward(x, "joint") == pytest.approx(0.68) and reward(y, "win") == 0
    masked = suppress_victory(batch)
    assert all(
        reward(v, "joint") == pytest.approx(0.18)
        for v in [masked[0][0], *masked[0][1][0]["branches"]]
    )
    assert account(batch)["Silent/boss"]["different"] == 1
    batch[0][1][0]["index"] = 8
    with pytest.raises(ValueError, match="forced"):
        account(batch)


def test_gradient_decomposition():
    torch = pytest.importorskip("torch")
    from g62_gradient import group, summarize

    assert group("base.blocks.0.k") == "shared"
    assert group("base.blocks.1.k") == "combat"
    assert group("base.head_ooc.x") == "build"
    a = torch.tensor([1.0, 0.0])
    assert summarize(a, -a, 0 * a)["cos"] == pytest.approx(-1)
    assert summarize(a, 0 * a, a)["cos"] is None
    with pytest.raises(ValueError):
        summarize(a, a, a)


def test_search_card_probability_sums_legal_targets():
    import numpy as np

    from g62_search import score

    logits = np.array([1000.0, 999.0, 1000.0])
    mask = np.array([True, False, True])
    p, first = score(logits, mask)
    assert p == pytest.approx(2 / (2 + np.exp(-1)))
    assert first == 1
    q, after = score(logits + np.array([-9, 0, -9]), mask)
    assert q < 0.001 and after == 0


def test_search_turns_do_not_inflate_opportunity_counts():
    from g62_search import aggregate

    a = ("hero", "card", True, 0.50, 1, 0.25, 0, 0)
    b = ("hero", "card", False, 0.25, 0, 0.75, 1, 1)
    assert aggregate([a, b])["joint_p"] == 0.50
    turns = aggregate([x for x in (a, b) if x[2]])
    assert turns["n"] == 1 and turns["played"] == 0
