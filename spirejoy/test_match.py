from copy import deepcopy

import numpy as np
import pytest

from match_audit import confirmation_grid, summarize
from match_flow import observe
from match_rank import choose, comparisons
from match_report import change_by_act, cluster, high_turnover
from test_video_rules import event, fight
from v9_collect import ROLES


def test_confirmation_is_complete_and_separate():
    class Score:
        def target(self, g):
            return g["won"] * 0.6

    original = [{"key": 888}] + [
        {"fork": [6, 2, i, j, 2]} for i in range(4) for j in range(2)
    ]
    check = [original[0]] + [
        {"fork": [6, 2, i, j, 2], "won": j == 1} for i in range(4, 6) for j in range(2)
    ]
    actual = confirmation_grid(original, check, Score())
    assert actual[6].shape == (2, 2, 2)
    assert np.allclose(actual[6][1, :, 1], [0, 0.6])
    for change in (check[:-1], check + [check[-1]], [{"key": 887}, *check[1:]]):
        with pytest.raises(ValueError):
            confirmation_grid(original, change, Score())
    for attr, value in enumerate([7, 1, 3, 2, 3]):
        row = deepcopy(check)
        row[1]["fork"][attr] = value
        with pytest.raises(ValueError):
            confirmation_grid(original, row, Score())


def test_replication_can_reject_a_preference():
    y = np.array([[[1, 0.8], [1, 0.2]]] * 4)
    v = y[:2, ::-1]
    data = summarize([(y, v, [0, 2], [2, 0])], 0.8)
    assert data["counts"]["reversed"] == 1
    assert data["counts"]["worse"] == 1
    both = data["by_discovery_wins"]["all_won"]
    assert both["negative"] == 1 and both["lower_style"] == both["paired_wins"] == 2
    lost = v.copy()
    lost[1, 0] = [0, 0]
    result = summarize([(y, lost, [0, 2], [2, 0])], 0.8)
    assert result["by_discovery_wins"]["all_won"]["paired_wins"] == 1
    assert data["confirmation_delta_per_menu"] == pytest.approx(-0.48)
    assert summarize([(y, v, [0, 2], [2, 0])], 0)["counts"].get("pairs", 0) == 0


def test_balanced_simulated_orders_only():
    y = np.array([[[1, 0.7], [1, 0.53], [0, 0]]] * 4)
    grid = [(role, 0, None, y) for role in (ROLES[0], ROLES[0], ROLES[1])]
    evidence = comparisons(grid, 0.8)
    assert len(evidence) == 9
    assert sum(w for *_, w in evidence) == pytest.approx(1)
    assert sum(w for i, _, _, w in evidence if i == 2) == pytest.approx(0.5)
    assert all(a < b for _, a, b, _ in evidence)
    assert len(comparisons(grid, 0)) == 6
    y[2:, :, :] = y[2:, ::-1, :]
    with pytest.raises(ValueError):
        comparisons(grid, 0.8)


def test_trust_limits_use_both_state_groups():
    a = {"loss": 0.6, "tv": [0.04, 0.03]}
    b = {"loss": 0.2, "tv": [0.11, 0.02]}
    c = {"loss": 0.3, "tv": [0.05, 0.04]}
    assert choose([a, b, c]) == a


def test_bootstrap_clusters_roles():
    x = {"win": 1, "high": 0}
    y = {"win": 1, "high": 1}
    a = {ROLES[0]: [x, y], ROLES[1]: [y, x]}
    b = {ROLES[0]: [y, x], ROLES[1]: [x, y]}
    delta = cluster(a, b)
    assert delta["high"]["interval"] == [0, 0]
    assert delta["conditional"]["interval"] == [0, 0]
    assert cluster(a, {k: [y, y] for k in ROLES})["conditional"]["mean"] == 0.5


def test_energy_payoff_requires_observed_spending_and_later_productive_play():
    def gain():
        e = event(1, "gain", 1)
        e[1] = 1
        return e

    spend = event(1, "spend", 1)
    play = event(1, "play", 2, "anonymous", False, 0)
    hit = event(1, "hit", 66, 41, 11, True)
    finish = event(1, "finish", 2, "anonymous")
    assert observe(fight(spend, gain()))["gain"] == 1
    assert observe(fight(spend, gain(), spend, play, finish))["converted"] == 0
    assert observe(fight(spend, gain(), spend, play, hit, finish))["converted"] == 1
    assert (
        observe(fight(spend, gain(), event(1, "enemy"), spend, play, hit, finish))[
            "converted"
        ]
        == 0
    )
    draw = event(1, "draw", 2, "anonymous", False)
    assert (
        observe(fight(spend, gain(), draw, spend, play, hit, finish))["converted"] == 0
    )
    draw[1] = 1
    assert (
        observe(
            fight(
                spend,
                gain(),
                draw,
                spend,
                play,
                hit,
                finish,
            )
        )["with_draw"]
        == 1
    )
    new_turn = [event(2, *e[-1]) for e in (spend, play, hit, finish)]
    assert observe(fight(spend, gain(), *new_turn))["converted"] == 0


def test_policy_cache_matches_direct_forward_and_isolates_the_head():
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace
    from unittest.mock import patch

    from match_rank import cache

    class Probe(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.out = torch.nn.Linear(3, 1)

        def forward(self, option, state, kinds):
            return self.out(option + state[:, None] + kinds).squeeze(-1)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.base = torch.nn.Module()
            self.base.head_ooc = Probe()
            self.source = torch.nn.Linear(3, 3)

        def forward(self, b, combat):
            assert not combat
            x = self.source(b.x)
            return (self.base.head_ooc(x, x[:, 0], x),)

    def pack(rows):
        weights = torch.tensor([r["n_classes"] for r in rows])
        return SimpleNamespace(
            x=torch.tensor([r["values"] for r in rows]).unsqueeze(-1).expand(-1, -1, 3),
            opt_mask=torch.arange(3) < weights[:, None],
        )

    data = [
        {"values": [1.0, 2.0, 3.0], "n_classes": 2, "n_tok": 8},
        {"values": [5.0, 4.0, 1.0], "n_classes": 3, "n_tok": 3},
    ]
    m = Model()
    with patch("v8_model.pack", side_effect=pack):
        forward, z, mask = cache(m, data)
    baseline = m(pack(data), False)[0]
    assert torch.allclose(z[mask], baseline[mask])
    assert torch.isneginf(z[0, 2])
    forward()[mask].sum().backward()
    assert m.source.weight.grad is None
    assert m.base.head_ooc.out.weight.grad.norm() > 0


def test_readout_switches_are_classified_on_identical_states():
    options = [(17, 1), (17, 2), (18, 0)]
    rows = [
        {"act": act, "opts": options, "binary": i, "rules": j}
        for act, i, j in [(1, 0, 0), (2, 1, 2), (2, 2, 0), (3, 0, 1)]
    ]
    assert change_by_act(None, rows, None) == {
        "1": {"offers": 1},
        "2": {"offers": 2, "to_skip": 1, "from_skip": 1},
        "3": {"offers": 1, "other_changes": 1},
    }


def test_high_turnover_distinguishes_not_winning_from_lower_scores():
    low = {"win": 1, "high": 0, "J": 0.5}
    high = {"win": 1, "high": 1, "J": 0.9}
    loss = {"win": 0, "high": 0, "J": 0.0}
    d = high_turnover([high, high, high, loss, low], [loss, low, high, high, high])
    assert d["high_changes"] == {
        "lost_game": 1,
        "lost_score": 1,
        "gained_game": 1,
        "gained_score": 1,
        "retained": 1,
    }
    assert d["common_quartiles"][1] == [0.9, 0.9]
    assert high_turnover([loss], [high])["common_quartiles"] is None
    with pytest.raises(ValueError):
        high_turnover([high], [dict(loss, high=1)])
    with pytest.raises(ValueError):
        high_turnover([high], [])
