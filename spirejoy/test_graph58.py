"""Check causal contrasts and auxiliary training invariants without live checkpoints."""

import pytest

from g56_policy import MID
from g56_policy import START as FIRST
from g57_play import TEST as PRIOR
from g57_policy import START
from g58_panel import SEEDS
from g58_play import ARMS, TEST, settings
from g58_policy import ARMS as PLAN
from g58_split import MIX


def test_partitions_and_switches():
    streams = [
        *range(FIRST, FIRST + 8 * MID),
        *range(START, START + 8 * MID),
        *SEEDS,
        *PRIOR,
        *TEST,
        *range(156700000, 156700006),
    ]
    assert len(streams) == len(set(streams))
    assert len(TEST) == 1000
    assert ARMS["full"]._replace(graph=False) == ARMS["off"]
    assert ARMS["private"]._replace(graph=False) == ARMS["privateOff"]
    assert PLAN["combined"] == (True, "return")
    assert PLAN["flat"] == (True, "uniform")
    assert PLAN["rank"] == (False, "return")
    assert PLAN["private"] == (True, None)


def test_tower_and_draft_swaps():
    def c(k):
        return settings(k, "Silent", 0, False)[0]

    for k, b, a in (
        ("swapBuild", "full", "private"),
        ("swapCombat", "private", "full"),
    ):
        assert c(k)[1] == c(k)[-1] == c(b)[1]
        assert c(k)[2] == c(a)[2]
    for k, (other, draft) in MIX.items():
        assert c(other)[2] == c("private")[2]
        assert c(draft)[-1] == c("full" if k == "draft" else "private")[-1]
        assert c(other)[1] != c(draft)[-1]


def test_all_legal_outcomes_and_flat_control():
    torch = pytest.importorskip("torch")
    from g58_train import target

    def branch(value):
        return {"joy": value, "won": 0, "cleared": 0, "acts": 0}

    xs = [branch(0.1), branch(0.3), branch(0.1)]
    vm = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]], dtype=torch.bool)
    rows = [{"branches": xs, "n_classes": 3}, {"branches": xs[1:], "n_classes": 2}]
    p = target(rows, vm, "return")
    torch.testing.assert_close(p[0, :3], torch.tensor([0.0, 2.0, 0.0]).softmax(0))
    assert not p[~vm].any()
    assert p[1, 0] > p[1, 1]
    u = target(rows, vm, "uniform")
    torch.testing.assert_close(u, vm.float() / vm.sum(1, keepdim=True))
    assert p[0, 0] == p[0, 2]
    with pytest.raises(ValueError):
        target(rows, ~vm, "return")


@pytest.mark.parametrize("combat", [False, True])
def test_private_optimizer_isolation(combat):
    torch = pytest.importorskip("torch")
    from g56_train import policy
    from g58_train import isolate, private_params

    m = policy()
    before = {p: (p.detach().clone(), p.requires_grad) for p in m.parameters()}
    group = set(private_params(m, combat))
    assert group and group.isdisjoint(private_params(m, not combat))
    with isolate(m, combat):
        assert {p for p in m.parameters() if p.requires_grad} == group
        sum(p.sum() for p in group).backward()
        torch.optim.SGD(list(group), lr=0.1).step()
    for p, (x, flag) in before.items():
        assert p.requires_grad == flag and p.grad is None
        assert torch.equal(p, x) == (p not in group)
    with (
        pytest.raises(ValueError, match="escaped"),
        isolate(m, combat),
        torch.no_grad(),
    ):
        next(p for p in m.parameters() if p not in group).add_(1)


def test_draft_decomposition():
    import numpy as np

    from g58_attribute import split

    skip = np.array([False, True, False])
    value = np.array([[0.6, 0.2], [0.7, 0.1], [0.1, 0.8]])
    base = np.log(np.array([0.25, 0.5, 0.25]))
    changed = np.log(np.array([0.125, 0.75, 0.125]))
    v, s, r = split(skip, changed, base, value)
    np.testing.assert_allclose(v, s)
    np.testing.assert_allclose(r, 0.0, atol=1e-12)
    changed = np.log(np.array([0.45, 0.5, 0.05]))
    v, s, r = split(skip, changed, base, value)
    np.testing.assert_allclose(v, r)
    np.testing.assert_allclose(s, 0.0, atol=1e-12)
