from copy import deepcopy

import pytest

from duet_reward import Duet, evidence, linked
from test_video_rules import event, fight, game, strike


def setup_events():
    return [
        event(1, "play", 1, "sender", False, 0),
        [1, 1, 0, ["gain", 1]],
        event(1, "draw", 2, "a", False),
        event(1, "finish", 1, "sender"),
        event(1, "spend", 1),
    ]


def test_resource_link_requires_one_path_not_just_one_turn():
    sender = setup_events()
    pay = strike(1, 2, 5, -4)[1:]
    score, stats = linked(fight(*sender, *pay))
    assert score == 1 and stats["draw+energy"] == stats["linked"] == 5
    assert linked(fight(*sender, *strike(1, 3, 9), *pay))[0] == 0
    assert linked(fight(*sender, event(1, "enemy"), *pay))[0] == 0
    assert linked(fight(*sender, *strike(2, 2, 9)[1:]))[0] == 0
    sender[1][1] = 2
    sender[-1][1] = 1
    assert linked(fight(*sender, *pay))[0] == 0


def test_burn_cannot_retroactively_upgrade_earlier_damage():
    seq = setup_events()[0:1] + setup_events()[2:4] + strike(1, 2, 10)[1:-1]
    for uid, expected in [(2, 0), (3, 10)]:
        score, facts = linked(
            fight(
                *seq, event(1, "burn", uid, "any"), seq[-1], event(1, "finish", 2, "a")
            )
        )
        assert facts["linked"] == facts["burn+draw"] == expected
        assert score == pytest.approx((expected / 20) ** 0.5)


def test_discard_and_draw_propagate_once_to_each_packet():
    seq = setup_events()[:-1] + [
        event(1, "play", 2, "a", False, 0),
        event(1, "discard", 3, "b"),
        event(1, "play", 3, "b", True, 0),
        event(1, "hit", 95, 14, 0, True),
        event(1, "finish", 3, "b"),
        event(1, "finish", 2, "a"),
    ]
    g = game(fight(*seq))
    e, c = evidence(g)
    assert e == 1 and c["auto+draw"] == 28 and c["linked"] == 28
    swapped = deepcopy(g)
    for b in swapped["bosses"].values():
        for _, (*_, a) in b["events"]:
            if a[0] in ("play", "draw", "finish", "discard"):
                a[2] = "anon" + str(a[1])
    rule = Duet("Silent")
    assert rule.target(g) == rule.target(
        dict(swapped, hp=100, decks=0, ratings=1, picks=[1])
    )
    assert rule.target({"won": False}) == 0
    with pytest.raises(ValueError):
        evidence(dict(g, bosses={}))


def test_rank_folds_state_and_option_adapters_without_breaking_legality():
    torch = pytest.importorskip("torch")
    from duet_fit import RANK, TV, learn

    nn = torch.nn
    torch.manual_seed(842)
    head = nn.Module()
    head.opt = nn.Linear(8, 8)
    head.state = nn.Linear(8, 8)
    head.out = nn.Linear(8, 1)
    x = torch.randn(6, 3, 8)
    s = torch.randn(6, 1, 8)
    mask = torch.ones(6, 3, dtype=torch.bool)
    mask[0, 2] = False

    def forward():
        h = nn.functional.silu(head.opt(x) + head.state(s))
        return head.out(h).squeeze(-1).masked_fill(~mask, -torch.inf)

    z0 = forward().detach()
    with pytest.raises(ValueError):
        learn(forward, head, z0, mask, 2, [(0, 1, 2, 1.0)])
    with pytest.raises(ValueError):
        learn(forward, head, z0, mask, 2, [(2, 0, 1, 1.0)])
    w = [layer.weight.detach().clone() for layer in (head.state, head.opt)]
    r = learn(forward, head, z0, mask, 2, [(0, 1, 0, 0.5), (1, 2, 1, 0.5)])
    assert r["learnable"] == 8 + 32 * RANK
    assert r["selected"]["loss"] < r["initial"]["loss"]
    assert r["selected"]["tv"] <= TV
    assert forward().isfinite().equal(mask)
    for old, layer in zip(w, (head.state, head.opt), strict=True):
        assert not hasattr(layer, "parametrizations") and not torch.equal(
            old, layer.weight
        )


def test_later_play_not_counted_after_a_redraw_or_discard():
    from duet_report import later

    b = fight(
        *(event(1, "draw", i, "a", False) for i in (1, 2, 3, 4)),
        event(1, "discard", 2, "a"),
        event(2, "draw", 3, "a", False),
        *(event(2, "play", i, "a", False, 0) for i in (1, 2, 3)),
        event(3, "burn", 4, "a"),
    )
    d = later(b)
    assert d["drawn"] == 5 and d["same"] == 2 and d["unused"] == 3
    assert d["later_play"] == 1 and d["later_burn"] == 1


def test_review_reconstructs_duet_return():
    from duet_review import explain
    from test_reprise import chain

    g = game(fight(*chain(1, 10, 20), *chain(2, 10, 20)))
    rule = Duet("Silent")
    for row in (g, {"won": False}):
        r = {"score": rule.base.target(row), "engine": rule.parent.target(row)}
        explain(r, row, "Silent")
        detail = r["explanation"]
        assert detail["terminal"] == pytest.approx(
            0.2 * row["won"] + 0.8 * rule.target(row), abs=1e-5
        )
        assert 0 <= detail["link_damage"] <= detail["total"]


def test_coincident_resources_dont_earn_complement_points():
    from duet_report import opportunity

    b = fight(
        *setup_events()[:-1],
        event(1, "play", 2, "a", False, 0),
        event(1, "finish", 2, "a"),
        *strike(1, 3, 10),
    )
    d = opportunity(b)
    assert d["loose"] == 10 and d["traced"] == 10
    assert linked(b)[0] == 0


def test_matched_alternatives_dont_treat_a_loss_as_a_lower_quality_win():
    from duet_holdout import compare, observations
    from test_reprise import chain

    g = game(fight(*chain(1, 10, 20), *chain(2, 10, 20)))
    branches = [
        dict(g if j == 1 or x == 0 else {"won": False}, fork=[17, 1, x, j, 2])
        for x in range(4)
        for j in range(2)
    ]
    r = Duet("Silent")
    d = compare(observations(r, branches)[17], 0, 1)
    assert d["shared"] == 1 and d["win_sum"] == 3 and d["better"] == 0
    with pytest.raises(ValueError):
        observations(r, branches[:-1])
    with pytest.raises(ValueError):
        observations(r, branches + [branches[-1]])


def test_intercept_and_score_shrinkage_do_not_count_as_specific_lifts():
    from duet_margin import compression

    x = [[3, 1, -1], [4, 0]]
    assert compression(x, [[5, 4, 3], [2, 0]]) == pytest.approx(
        {"slope": 0.5, "fraction": 1}
    )
    assert compression(x, [[3, 4, 5], [0, 2]]) == pytest.approx(
        {"slope": 0, "fraction": 0}
    )
    with pytest.raises(ValueError):
        compression([[0, 0]], [[2, 3]])
