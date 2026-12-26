"""Tests for scratch ranking, branch identity and held-out event counting."""

from collections import defaultdict

import numpy as np
import pytest

from g43_design import ARMS, BASE, STARTS, STEPS, TEST, assisted, multiplier, parent
from g43_evidence import production
from g43_play import verify
from joyrm.realized import Play


def test_locked_seeds_and_matched_starts():
    assert len(TEST) == len(set(TEST)) == 1000
    assert set(range(BASE, BASE + STARTS * STEPS)).isdisjoint(TEST)
    assert {a for a in ARMS if multiplier(a)} == {"rank", "combine"}
    for a, b in [("strict", "rank"), ("practice", "combine")]:
        assert parent(a) == parent(b)
        assert assisted(a) == assisted(b)
    assert parent("practice") == parent("victory")
    with pytest.raises(ValueError):
        parent("other")


def test_branch_identity_and_full_coverage():
    base = {"deck": [1], "won": False, "floor": 9, "removals": 1, "bosses": {"1": True}}
    g = dict(base, picks=[[1, 5, [[17, 23], [18, 0]], 1, 42]])
    forks = [
        dict(base, picks=[], fork=[42, 1, t, a, 2]) for t in range(5) for a in range(2)
    ]
    assert verify(g, forks) == (42, 2, 1)
    with pytest.raises(ValueError):
        verify(g, forks[:-1])
    forks[1]["removals"] = 0
    with pytest.raises(ValueError):
        verify(g, forks)
    forks[1]["removals"] = 1
    forks[1]["deck"] = []
    with pytest.raises(ValueError):
        verify(g, forks)


def test_generation_groups_are_distinct_actions():
    plays = {}

    def add(i, uid, turn=1, auto=False):
        p = Play(i, turn, uid, "any", auto, 0)
        plays[i] = p
        return p

    def make(p, uid):
        p.events["gen"].append((p.i + 1, ["gen", uid, "any", "hand", True]))

    def hit(p):
        p.generated = True
        p.events["hit"].append((p.i + 1, ["hit", 1, 10, 2, True, ["self"]]))

    src = add(1, 301)
    make(src, 400)
    make(src, 401)
    hit(add(5, 400))
    hit(add(8, 401))
    assert production(plays) == (True, 1)
    make(add(11, 302), 402)
    played = add(14, 402, turn=2)
    hit(played)
    assert production(plays) == (True, 1)
    played.turn = 1
    played.auto = True
    assert production(plays) == (True, 1)
    played.auto = False
    assert production(plays) == (True, 2)
    played.events = defaultdict(list)
    assert production(plays) == (True, 1)
    make(src, 402)
    with pytest.raises(ValueError):
        production(plays)


def test_unanimity_permutation_and_rare_gradient():
    t = pytest.importorskip("torch")
    from g43_rank import compare, loss

    q = t.tensor([[1.0, 0.0, 0.5], [1.0, 0.0, 0.5], [1.0, 0.0, 0.5], [1.0, 0.0, 1.0]])
    assert compare(q).tolist() == [[0, 1], [2, 1]]
    assert compare(q[:, [1, 2, 0]]).tolist() == [[1, 0], [2, 0]]
    q[3, 0] = 0
    assert compare(q).tolist() == [[2, 1]]
    with pytest.raises(ValueError):
        compare(q[:3])
    q[0, 0] = float("nan")
    with pytest.raises(ValueError):
        compare(q)
    scores = t.tensor([[-80.0, 80.0, 0.0]], requires_grad=True)
    loss(scores, t.tensor([[0], [0], [1]]), t.ones(1)).backward()
    assert scores.grad.tolist() == [[-1.0, 1.0, 0.0]]


def test_pair_weights_and_target_separation(monkeypatch):
    t = pytest.importorskip("torch")
    from g43_rank import targets

    monkeypatch.setattr("g43_rank.batch", lambda x: (None,) * 4)

    def game(joy):
        return {"joy": joy, "won": 0, "cleared": 2, "acts": 0}

    def choice(js):
        return {
            "n_classes": len(js),
            "edge": [],
            "logits": np.zeros(len(js)),
            "trials": [[game(j) for j in js] for _ in range(4)],
        }

    rows = [choice([0.1, 0.5, 0.3]), choice([0.1, 0.5]), choice([0.2, 0.2])]
    d = [((game(0.5), rows), [], [], {})]
    a, rank, counts = targets(d, "rank")
    b, _, _ = targets(d, "strict")
    assert a[0][1][0]["branches"] == b[0][1][0]["branches"]
    assert a[0][0]["joy"] == 0.5
    assert counts["pairs"] == 4 and counts["rank_menus"] == 2
    i, weights = rank[-2:]
    for idx in range(2):
        assert t.isclose(weights[i[0] == idx].sum(), t.tensor(0.5))
    assert targets(d, "victory")[1] is None
    rows[0]["trials"][2].pop()
    with pytest.raises(ValueError):
        targets(d, "combine")


def test_temperature_is_label_free_and_recovers_scale():
    pytest.importorskip("torch")
    from g43_temperature import entropy, fit, prob

    z = [np.array([1.0, 0.0, -10.0]), np.array([2.0, 0.0])]
    assert fit(z, np.mean([entropy(prob(x / 4)) for x in z])) == pytest.approx(4)
    with pytest.raises(ValueError):
        fit(z, 2)


def test_confirmation_prices_only_independent_continuations():
    pytest.importorskip("torch")
    from g43_recheck import comparison

    a = np.zeros((4, 3, 7))
    a[:, 1, 2] = 0.8
    a[:, 2, 2] = 0.8
    b = 1 - a
    n, d = comparison(a, b)
    assert n == 2 and d["negative"] == 1 and d["positive"] == 0
    assert d["initial"] > 0 > d["confirmed"]
    assert comparison(a, a)[1]["unanimous"] == 1
    with pytest.raises(ValueError):
        comparison(a, b[:3])


def test_fixed_menu_groups_remain_frozen():
    pytest.importorskip("torch")
    from g43_fixed import strata

    v = np.zeros((5, 3, 7))
    v[1:, :, 2] = np.array([0.5, 0.8, 0.1])
    v[0, :, 2] = np.array([0.5, 0.0, 1.0])
    menu = {"opts": [[17, 0], [17, 1], [18, 0]], "values": v}

    def pred(q):
        return {1: {"p": np.array(q), "skip": q[2], "top": int(np.argmax(q))}}

    anchor = [pred([0.99, 0.005, 0.005])]
    row = strata([menu], anchor, [pred([0.1, 0.7, 0.2])])
    assert row["strata"]["rare_better_card"]["top"] == 1
    assert row["strata"]["rare_worse_skip"]["n"] == 1
    assert row["value_delta"][0] > 0


def test_sly_shadow_excludes_merged_or_repeated_selection():
    from g43_choices import aggregate, events

    game = {
        "bosses": {
            "0": {
                "events": [
                    [0, [1, 0, 0, ["discard", 12, "A"]]],
                    [1, [1, 0, 0, ["play", 12, "A", True]]],
                ],
                "observed": [[0, [12]]],
            }
        }
    }
    one = [0, 0, [12, 15], [1.0, 0.0], 0, [[0], [1]], [1, 0], [0.0, 0.0]]
    rows = events([one], game)
    stats = aggregate([rows, []])
    assert (
        stats["runs"] == 2
        and stats["with_choice"] == stats["selected"] == stats["immediate"] == 1
    )
    assert stats["prob"] > stats["shadow"] == stats["uniform"] == 0.5
    assert events([one, one], game) == []
    assert events([one[:5] + [[[0, 1], [2]]] + one[6:]], game) == []
    assert aggregate([])["prob"] is None
