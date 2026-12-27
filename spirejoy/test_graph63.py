"""Graph63 shared roots, honest controls, rare action gradients and inference checks."""

import pytest

from g26_eval import HEROES
from g62_panel import tasks as panel
from g62_policy import TEST as PREVIOUS
from g63_bank import FIRST, N
from g63_pilot import DEV
from g63_play import ARMS, settings
from g63_policy import FRESH, REGIMES, STEPS, TEST, parent
from g63_schedule import buckets, schedule, tasks


def test_splits():
    groups = [
        set(TEST),
        set(PREVIOUS),
        set(range(FIRST, FIRST + N)),
        set(DEV),
        set(range(FRESH, FRESH + 4 * STEPS)),
        {t[2] for t in panel("hold")},
    ]
    assert len(TEST) == len(set(TEST)) == 1000
    assert len(set.union(*groups)) == sum(map(len, groups))
    assert (
        parent("full")
        == parent("short")
        == parent("wide")
        == parent("long")
        != parent("win")
        == parent("win2")
    )


def fixture(h):
    return {
        "hero": h,
        "opening": 5,
        "act": 3,
        "won": 1,
        "actions": [[d, 0, 3] for d in [1, 1, 10, 1, 1, 10, 10, 1, 1]],
        "gates": [
            [1, 2, 19, None, None],
            [4, 3, 36, None, None],
            [7, 3, 45, None, "boss"],
        ],
    }


def test_no_future_label():
    r = fixture("Silent")
    a = buckets([r], [])
    for k, n in (("near", 6), ("prior", 5), ("late", 6), ("second", 2), ("fight", 3)):
        assert a["Silent", k][5] == [r["actions"][:n]]
    r["actions"][6][1] = 1
    assert buckets([r], []) == a
    r["won"] = 0
    assert ("Silent", "near") not in buckets([r], [])


def test_matched_starts_and_forks():
    plan = schedule(buckets([fixture(h) for h in HEROES], []))
    used = set()
    for i in range(STEPS):
        ref = tasks("full", "dir", plan, i)
        assert len(ref) == 32
        assert sum(bool(v[5]) for v in ref) == 12
        assert sum(bool(v[4]) for v in ref) == 16
        for group, (horizon, _) in REGIMES.items():
            jobs = tasks(group, "dir", plan, i)
            assert [v[:-1] for v in ref] == [v[:-1] for v in jobs]
            assert all(v[-1] == horizon for v in jobs)
        used.update(v[3] for v in ref)
    assert len(used) == 32 * STEPS


def test_agent_controls():
    c, e = settings("full", "Silent", 1)
    assert "SPIRE_PREFIX62" not in e
    for k in ("off", "boost"):
        cmd, env = settings(k, "Silent", 1)
        assert cmd == c and e["SPIRE_RELATION"] != env["SPIRE_RELATION"]
        assert e == dict(env, SPIRE_RELATION=e["SPIRE_RELATION"])
        assert ARMS[k]._replace(graph=1) == ARMS["full"]
    for k, (h, _) in REGIMES.items():
        _, env = settings(k, "Silent", 1)
        a, b = map(int, env["SPIRE_BLIND51"].split(",")[:2])
        assert a * b * (1 + int(h == "two")) == 12
        assert int(env["SPIRE_EXTRA54"]) == (75 if h == "two" else 0)


def test_uniform_menu_gradient():
    torch = pytest.importorskip("torch")
    from g63_ppo import weights

    z = torch.tensor([-20.0, 0.0, 1.0], requires_grad=True)
    initial = z.log_softmax(0)
    a = weights(torch.tensor([1.0, 0.1, 0.1], dtype=torch.float64))
    loss = -(a * (initial - initial.detach()).clamp(-0.2, 0.2)).sum()
    loss.backward()
    assert z.grad.tolist() == pytest.approx([-0.2, 0.1, 0.1])
    assert not weights(torch.ones_like(z)).any()
    torch.testing.assert_close(weights(a + 5), weights(a))
