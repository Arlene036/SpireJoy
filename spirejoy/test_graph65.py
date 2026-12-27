"""Guard against leakage between training regimes, diagnostic panels and the new test."""

import numpy as np
import pytest

from g26_eval import HEROES
from g62_panel import tasks as older
from g64_policy import TEST as PRIOR
from g64_schedule import buckets
from g65_panel import ROOTS, table
from g65_pilot import DEV
from g65_policy import FRESH, PRE, REGIMES, STEPS, TEST, path
from g65_schedule import schedule, tasks


def fixture(h):
    return {
        "hero": h,
        "opening": 5,
        "act": 3,
        "won": 1,
        "actions": [[d, 0, 3] for d in [1, 1, 10, 1, 1, 10, 10, 1, 1, 1, 1]],
        "gates": [
            [1, 2, 19, None, None],
            [4, 3, 36, None, None],
            [7, 3, 44, None, "boss"],
            [8, 3, 45, None, "boss"],
        ],
    }


def test_pairing_and_isolation():
    sets = [
        set(TEST),
        set(PRIOR),
        set(DEV),
        set(ROOTS),
        set(range(FRESH, FRESH + STEPS * 8)),
        {j[2] for j in older("hold")},
    ]
    assert len(TEST) == len(set(TEST)) == 1000
    assert len(set.union(*sets)) == sum(map(len, sets))
    plan = schedule(buckets([fixture(h) for h in HEROES], []))
    streams = set()
    for i in range(STEPS):
        batch = tasks("full", "f", plan, i)
        assert all(batch == tasks(k, "f", plan, i) for k in REGIMES)
        assert len(batch) == 32
        assert sum(bool(t[4]) for t in batch) == (0 if i < PRE else 16)
        assert sum(t[5] == "10" for t in batch) == 10
        assert sum(t[5] == "1,2" for t in batch) == 6
        for a, b in zip(batch[::2], batch[1::2], strict=True):
            assert a[:3] == b[:3] and a[4] == b[4] and a[3] != b[3]
            assert a[-2:] == b[-2:] == ("one", "unit")
            streams.update([a[3], b[3]])
    assert len(streams) == 32 * STEPS
    assert path("base") == path("full", PRE)


def test_pretrain_and_credit():
    pytest.importorskip("torch")
    from g65_ppo import training_rows
    from joyrm.scratch27 import reward

    outcome = {"won": 1, "joy": 0.6, "cleared": 1, "acts": 0}
    d = {"dtype": 10, "branches": [outcome, dict(outcome, won=0)]}
    ep = [(outcome, [d, {"dtype": 10}, {"dtype": 1}, {"dtype": 3}])]
    for key in REGIMES:
        ((g, r),) = training_rows(ep, key, True)
        assert len(r) == (4 if key == "mixed" else 3)
        assert len(r[0]["branches"]) == 2
        assert [v["dtype"] for v in r[-2:]] == [1, 3]
        assert g["won"] == int(key == "win")
        if key != "win":
            assert reward(g, "joint") == 0.3
            assert all(reward(b, "joint") == 0.3 for b in r[0]["branches"])
        ((g, r),) = training_rows(ep, key, False)
        assert reward(g, "joint") == 0.8
        assert [b["won"] for b in r[0]["branches"]] == [1, 0]
    assert ep[0][0]["won"] == 1 and ep[0][1][0] == d


def test_random_initialization():
    torch = pytest.importorskip("torch")
    from g65_policy import birth

    m = birth("full")
    assert not m.edges.requires_grad and m.edges.count_nonzero()
    for name in ("mixed", "win", "bare"):
        w = birth(name).state_dict()
        for key, t in m.state_dict().items():
            if key == "edges" and name == "bare":
                assert not w[key].count_nonzero()
            else:
                assert torch.equal(w[key], t)


def test_matched():
    a = np.zeros((3, 3, 9))
    a[:, 2, 1] = 1

    def actor(s):
        return {"bias": [0, 0, 0], "z": [0, 0, s], "outcomes": a.tolist()}

    r = table(
        [
            {
                "status": "ok",
                "skip": [False, False, True],
                "actors": {"full": actor(1), "mixed": actor(-1)},
            },
            {"status": "cap"},
            {"status": "missing"},
        ]
    )
    assert r["n"] == 1 and r["caps"] == 1 and r["branches"] == 18
    assert r["mixed"]["positive"]["n"] == 1
    effects = r["full"]["full-mixed"]["reward"]
    assert effects["ranking"][0] == 0
    assert effects["all"][0] == effects["skip"][0] > 0
    assert r["full"]["full-off"]["reward"]["all"][0] == 0


def test_zero_bias_does_not_create_agreement():
    pytest.importorskip("torch")
    from g65_transfer import evidence

    r = {"cls_kind": np.array([17, 17, 18]), "returns": np.zeros((2, 3, 2))}
    z = np.array([0.0, 2.0, 3.0])
    bias = np.array([3.0, 0.0, 0.0])
    off = evidence(r, z, bias, 1, False)
    on = evidence(r, z, bias, 1, True)
    assert off["skip"] == off["bare_skip"] > on["skip"]
    assert off["graph_mass"] == off["bare_mass"] < on["graph_mass"]
    assert not off["rank_flip"]


def test_exploration_is_symmetric_and_masked():
    torch = pytest.importorskip("torch")
    from g65_regular import uniform_kl

    mask = torch.tensor([[True, True, True, False], [True, True, False, False]])
    z = torch.tensor(
        [[3.0, 3.0, -12.0, 70.0], [2.0, 2.0, 10.0, 11.0]], requires_grad=True
    )

    def score(z, mask):
        return uniform_kl(z.masked_fill(~mask, -1e7).log_softmax(1), mask)

    loss = score(z, mask)
    assert loss > 0
    loss.backward()
    assert z.grad[0, 2] < 0 and z.grad[0, 0] == z.grad[0, 1] > 0
    assert torch.all(z.grad[~mask] == 0)
    assert torch.all(z.grad[1].abs() < 1e-7)
    perm = [3, 1, 0, 2]
    assert torch.allclose(loss, score(z[:, perm], mask[:, perm]))
    assert score(torch.zeros_like(z), mask).abs() < 1e-6


def test_graph_prior_cannot_change_reward():
    from joyrm.settled30 import evaluate
    from test_graph30 import detached

    g = {"won": False, "bosses": {"0": dict(detached(), act=1)}}
    r = evaluate(g, full=True)
    assert r["joy"] > 0
    assert (
        evaluate(
            dict(g, deck=["A"] * 50, hp=2000, kg=[5], gold=100, picks=[18]), full=True
        )
        == r
    )
    assert evaluate(dict(g, won=True), full=True)["joy"] == r["joy"]


def test_boundary_gradients():
    torch = pytest.importorskip("torch")
    from g65_balance import vector

    a = torch.tensor([1.0, 2.0])
    zero = torch.zeros_like(a)
    r = vector(a, zero, -2 * a, a)
    assert r["cos_joy_win"] is None
    assert r["cos_joint_after"] == pytest.approx(-1.0)
    with pytest.raises(ValueError, match="nonadditive"):
        vector(a, a, zero, a)
