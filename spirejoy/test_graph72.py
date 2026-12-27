"""Coverage, distribution identities and no target or split leakage."""

from copy import deepcopy

import pytest

from g71_play import TEST as PREVIOUS
from g72_play import KEYS, PRE, STEPS, TEST
from g72_schedule import assemble, validate
from joyrm.scratch27 import reward


def test_split_and_prefix():
    actions = [[10, 0, 3], [1, 0, 2], [10, 2, 4], [1, 0, 2], [10, 1, 3]]
    history = [
        {
            "hero": "Silent",
            "opening": 12,
            "act": 2,
            "gates": [[0, 1], [1, 2]],
            "actions": actions,
        }
    ]
    plan = [
        [
            [
                "Silent" if j < 8 else "Ironclad",
                20 + i * 16 + j,
                "new" if j % 8 else "entry",
                [],
                "10",
            ]
            for j in range(16)
        ]
        for i in range(STEPS)
    ]
    plan[PRE][3] = ["Silent", 12, "second", actions[:4], "10"]
    before = deepcopy(plan)
    early = assemble(plan, history)
    assert early[PRE][3][3] == actions[:2]
    assert plan == before
    with pytest.raises(ValueError, match="missing earlier"):
        assemble(plan, [])
    assert len(set(TEST)) == 1000 and not set(TEST).intersection(PREVIOUS)
    for s in [TEST[0], 184700122, 184900003]:
        early[-1][0][1] = s
        with pytest.raises(ValueError, match="held-out"):
            validate(early)


def test_partition_and_gradient():
    torch = pytest.importorskip("torch")
    from g69_policy import anchor_loss
    from g72_policy import charge, draft_kl

    torch.manual_seed(217)
    ref = torch.randn((4, 5), dtype=torch.float64)
    z = torch.randn_like(ref, requires_grad=True)
    card = torch.tensor(
        [[1, 0, 1, 0, 1], [1, 0, 0, 0, 0], [0, 0, 0, 0, 0], [1, 1, 1, 1, 1]],
        dtype=torch.bool,
    )
    valid = torch.ones_like(card)
    valid[:, 4] = False
    a, b = draft_kl(z, ref, valid, card)
    assert abs(float(a[3].detach())) < 1e-12
    assert torch.equal(b[1:3], torch.zeros_like(b[1:3]))
    all_drift = anchor_loss(z, ref, valid)
    torch.testing.assert_close(a.sum() + b.sum(), all_drift)
    u = torch.autograd.grad(all_drift, z)[0]
    v = torch.autograd.grad(a.sum() + b.sum(), z)[0]
    torch.testing.assert_close(u, v)
    assert v[:, 4].abs().max() == 0
    for k in KEYS:
        if k != "spread":
            expected = {"free": a * 0, "gate": a, "rank": b}.get(k, a + b)
            torch.testing.assert_close(charge(a, b, k), 0.1 * expected)
    with pytest.raises(ValueError):
        charge(a, b, "spread")


def test_gate_independent_of_permutation():
    torch = pytest.importorskip("torch")
    from g72_policy import draft_kl

    x = torch.tensor([[0.0, 2.0, 1.0]])
    y = torch.tensor([[2.0, 0.0, 1.0]])
    m = torch.ones_like(x, dtype=torch.bool)
    c = torch.tensor([[True, True, False]])
    gate, rank = draft_kl(x, y, m, c)
    assert gate.abs().max() < 1e-6 and rank > 0
    gate, rank = draft_kl(x, x + c.float() * 3, m, c)
    assert gate > 0 and rank.abs().max() < 1e-6


@pytest.mark.parametrize("k", KEYS)
def test_joint_return(k):
    pytest.importorskip("torch")
    from g72_policy import returns

    m = {"won": 0, "acts": 1, "joy": 0.4, "cleared": 3}
    w = {**m, "won": 1, "acts": 2}
    data = [(m, [{"dtype": 10, "branches": [m, w]}, {"dtype": 1, "branches": [m, w]}])]
    saved = deepcopy(data)
    [(v, rows)] = returns(data, k)
    phase = "win" if k == "win" else "joint"
    target = 0 if k == "win" else 0.325 if k == "bridge" else 0.2
    assert reward(v, phase) == pytest.approx(target)
    for r in rows:
        x, y = r["branches"]
        assert reward(x, phase) == pytest.approx(target)
        assert reward(y, phase) == pytest.approx(1 if k == "win" else 0.7)
        assert x["won"] == 0 and y["won"] == 1
    assert data == saved


def test_factorial_paired_openings():
    pytest.importorskip("torch")
    from g72_report import factorial

    metrics = [
        "act1",
        "act2",
        "won",
        "complete_j",
        "met_boss",
        "skip_fraction",
        "floor",
    ]
    data = {
        k: {
            h: [{"opening": 4, **dict.fromkeys(metrics, n)}]
            for h in ("Ironclad", "Silent")
        }
        for n, k in enumerate(("free", "gate", "rank", "full"))
    }
    effects = factorial(data)
    for hero in effects.values():
        for label, value in (("gate", 1), ("rank", 2), ("interaction", 0)):
            assert hero[label]["act1"] == [value] * 3
    data["full"]["Silent"][0]["opening"] = 7
    with pytest.raises(ValueError, match="factorial openings"):
        factorial(data)


def test_held_out_derivatives():
    import numpy as np

    from g72_pressure import components, soft

    p = np.array([0.1, 0.6, 0.3])
    take = [False, True, True]
    y = np.array([[0.6, 0.2, 0.5], [0.0, 0.5, 0.5]])
    adv, gate, rank = components(p, take, y)
    assert adv == pytest.approx([0.3, -0.5])

    def outcome(delta):
        skip = 1 / (1 + np.exp(-np.log(p[0] / (1 - p[0])) - delta[0]))
        q = soft(np.log(p[1:]) + delta[1:])
        return y @ np.r_[skip, (1 - skip) * q]

    target = np.column_stack((gate, rank))
    for j, d in enumerate(np.eye(3) * 1e-5):
        assert (outcome(d) - outcome(-d)) / 2e-5 == pytest.approx(
            target[:, j], abs=1e-9
        )
    with pytest.raises(ValueError):
        components(p, [True, True, True], y)


def test_unpicked_filter_is_hero_wide_and_post_hoc():
    from g72_unpicked import jobs

    vocab = {1: ("card", "A"), 2: ("card", "B")}

    def row(option):
        return {
            "hero": "Silent",
            "opening": option + 1,
            "picks": [(1, 2, [(17, 1), (17, 2), (18, 0)], option, 7)],
            "context57": [(7, [], None, [], [], None)],
        }

    assert [x[0] for x in jobs([row(0), row(2)], ["A", "B"], vocab)] == ["B", "B"]
    assert jobs([row(0), row(1)], ["A", "B"], vocab) == []
