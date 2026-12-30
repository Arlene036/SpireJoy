"""Synthetic search, transfer, and score tests. No simulator or saved weights."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from g94_burst import delay, tally
from g94_first import decision
from g94_play import ARMS, PAIRS, STUDENTS, TEST
from g94_width import widen


def test_only_width_changes():
    for n, expected in ((3, 10), (0, 4)):
        e = {"SPIRE_BLIND51": f"{n},4,30,110,130,150,35,4", "SPIRE_EXTRA54": "65"}
        widen(e)
        assert e["SPIRE_BLIND51"] == f"{n},{expected},30,110,130,150,35,4"
        e["SPIRE_EXTRA54"] = "85"
        with pytest.raises(ValueError):
            widen(e)
    assert len(TEST) == len(set(TEST)) == 1000
    assert len(set(PAIRS)) == len(PAIRS)
    for k in STUDENTS:
        assert ARMS[k]._replace(horizon="none") == ARMS[k + "_net"]
        assert ARMS[k]._replace(horizon="long") == ARMS[k + "_four"]
    assert ARMS["full"]._replace(graph=0) == ARMS["off"]
    assert ARMS["full"]._replace(graph=4) == ARMS["boost"]


def test_one_hand_uses_mean_of_policies():
    p = np.array([0.75, 0.25])
    values = np.array([[0, 1, 0], [1, 0, 0]])
    edges = [[0, 0], [0, np.log(9)], [-1, -1]]
    y, choices = decision(p, values, edges)
    assert np.allclose(y[:, 0], [0.25, 0.75, 0.25])
    assert choices.tolist() == [0, 1, 0]
    with pytest.raises(ValueError):
        decision(p, values, edges[:2])
    with pytest.raises(ValueError):
        decision(p, values * float("nan"), edges)


def test_visible_finish_is_observation_only():
    action = ["hit", 2, 35, 0, True, ["self", 72, []]]
    seq = [[0, [4, 0, 0, action]]]
    t, score = tally(seq, [(0, 2, 35)], [])
    assert score == 35 / 60
    assert t["newly_capped"] == 1 and t["excess"] == 37
    with pytest.raises(ValueError):
        tally(seq, [(0, 2, 35)], [(0, 2, 35)])
    action.pop()
    t, _ = tally(seq, [(0, 2, 35)], [])
    assert t["unknown"] == 1 and not t["comparable"]


def test_unobserved_and_delayed_are_distinct():
    def play(t, i, auto=False):
        return [i, [t, 0, 0, ["play", i, "example", auto]]]

    seq = [
        play(1, 0),
        play(1, 1),
        play(3, 2),
        play(3, 3, True),
        [4, [3, 0, 0, ["hit"]]],
    ]
    path = {"parents": {0: [], 1: [], 2: [], 3: [2]}, "ledger": [(4, 3, 9)]}
    stats = delay(seq, path, [], [(0, 2, "generated")])
    assert stats == {
        "manual": 3,
        "later_only": 1,
        "later_2plus": 1,
        "unresolved": 1,
        "same_turn_chain": 1,
    }
    with pytest.raises(ValueError):
        delay(seq, path, [], [(3, 2, "bad")])


def test_transfer_includes_lost_fights_and_excludes_raw():
    torch = pytest.importorskip("torch")
    from torch import nn

    import g94_policy

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.base = nn.Module()
            self.base.ids = nn.Embedding(1, 1)
            block = nn.Module()
            block.qkv = nn.Linear(1, 1, bias=False)
            self.base.blocks = nn.ModuleList([block])
            self.build = nn.Linear(1, 1)
            nn.init.zeros_(self.base.ids.weight)
            nn.init.zeros_(block.qkv.weight)

        def forward(self, b, e):
            x = self.base.ids.weight + self.base.blocks[0].qkv.weight
            return torch.cat((x, -x), dim=1).expand(len(e), 2)

    seen = []

    def batch(rows):
        seen.extend(r["case"] for r in rows)
        assert all("edge" not in r and "branches" not in r for r in rows)
        n = len(rows)
        b = SimpleNamespace(
            cls_kind=torch.ones(n, 2, dtype=torch.int64),
            is_combat=torch.ones(n, dtype=torch.bool),
        )
        return (
            b,
            torch.zeros(n),
            torch.tensor([[1.0, 0.0]] * n),
            torch.ones(n, 2, dtype=torch.bool),
        )

    net = Net()
    tutor = g94_policy.AllFights(net)
    hidden = net.build.weight.detach().clone()
    data = [
        (
            {"raw": False},
            [
                {
                    "is_combat": True,
                    "edge": 1,
                    "branches": [],
                    "solved89": won,
                    "case": int(won),
                }
            ],
        )
        for won in (True, False)
    ]
    data.extend([({"raw": True}, [{"is_combat": True, "case": 2}])] * 2)
    with patch.multiple(g94_policy, batch=batch, REPEATS=1):
        t = tutor.learn(data, 64)
    assert t["eligible"] == 2 and t["lost_menus"] == 1 and sorted(seen) == [0, 1]
    assert torch.equal(hidden, net.build.weight) and data[1][1][0]["solved89"] is False


def test_shop_counts_one_first_opportunity_per_game():
    from g94_cases import shop

    first = {
        "cls_kind": np.array([25, 27]),
        "logits": np.array([0.0, 0.0]),
        "dtype": 14,
        "a": 0,
    }
    later = {**first, "a": 1}
    counts = shop([first, later], 1)
    assert (
        counts["first_choice"] == 0
        and counts["offers"] == 2
        and counts["selected"] == 1
    )
    assert counts["eligible_games"] == counts["paid_games"] == 1
    assert counts["first_mass"] == 0.5
    with pytest.raises(ValueError):
        shop([first], 1)


def test_graph_slope_is_derivative_with_fixed_take_mass():
    pytest.importorskip("torch")
    from g94_audit import slope

    g = np.array([-0.3, 0.2, 1.2])
    v = np.array([0.9, 0.4, 0.1])

    def policy(scale):
        p = np.exp((np.array([-0.1, 0.0, 0.04]) + scale * g) / 0.35)
        return 0.61 * p / p.sum()

    for scale in [0.0, 1.0]:
        eps = 1e-6
        exact = slope(policy(scale), g, v)
        diff = (policy(scale + eps) - policy(scale - eps)) @ v / (2 * eps)
        assert exact == pytest.approx(diff)
        assert exact < 0
        assert slope(policy(scale), g, np.ones(3)) == pytest.approx(0.0)


def test_decompose_two_weight_exports():
    from g94_swap import effects

    # PP=0, PF=2, FP=1, FF=6. Equal allocation of the interaction.
    x = effects([[v] * 6 for v in (0, 2, 1, 6)])
    assert x["combat"][0] == 3.5 and x["build"][0] == 2.5
    assert x["interaction"][0] == 3 and x["full_minus_practice"][0] == 6


def test_factual_wins_are_never_merged_with_exploration():
    pytest.importorskip("torch")
    from g94_report import fork_signal

    m = {
        "hero": "h",
        "phase": "first",
        "options": 2,
        "chosen": 0,
        "values": [[v, 0, 0, 0, 0, 0] for v in [0, 1, 1, 1, 0, 0, 0, 1]],
    }
    x = fork_signal([{"outcomes": [m]}])["h/first"]
    assert x["actual_wins"] == 0 and x["other_wins"] == 1
    assert x["held_wins"] == 3 and x["held_selected_wins"] == 1
    assert x["rollouts"] == 8 and x["win_difference"] == 1


def test_split_stream_ignores_factual_balances_repeated_roots_and_ties():
    pytest.importorskip("torch")
    from g94_report import split_evidence

    def menu(seed, pairs):
        return {
            "hero": "I",
            "opening": seed,
            "options": 2,
            "values": [[0, v, 0, 0, 0, 0] for ab in [(0, 1), *pairs] for v in ab],
        }

    a = menu(4, [(1, 0)] * 3)
    flat = menu(8, [(1, 1)] * 3)
    z = split_evidence([{"outcomes": [a, a, flat]}], "I")
    assert z["openings"] == 2 and z["menus"] == 3
    assert z["effects"]["out_return"][0] == pytest.approx(0.125)
    z = split_evidence([{"outcomes": [menu(1, [(1, 0), (0, 1), (1, 0)])]}], "I")
    assert z["effects"]["in_return"][0] == pytest.approx(1 / 12)
    assert z["effects"]["out_return"][0] == pytest.approx(-1 / 12)


def test_setup_does_not_claim_earlier_or_end_turn_discards():
    from g94_examples import KEY, count

    events = [
        ("draw", 7, KEY, False),
        ("play", 5, "A", False),
        ("discard", 6, "Y"),
        ("finish", 5),
        ("play", 7, KEY, False),
        ("finish", 7),
        ("play", 8, "B", False),
        ("discard", 9, "Z"),
        ("finish", 8),
        ("discard", 10, "Q"),
    ]
    assert count({"events": list(enumerate((1, 3, 0, e) for e in events))}) == (
        {"A": 1, "B": 1},
        1,
        1,
        1,
    )
