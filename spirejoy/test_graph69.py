"""Paired scratch study. Check projection, gradients, provenance and split boundaries."""

import numpy as np
import pytest

from g55_bank import FIELDS
from g68_play import TEST as EARLIER
from g69_panel import COUNT, START, analyze, distribution
from g69_play import ARMS, KEYS, PRE, STEPS, TEST, folder, settings
from g69_schedule import FRESH, assemble


def test_disjoint_and_cpu_controls():
    roots = set(range(FRESH, FRESH + 4 * (STEPS - PRE)))
    sweep = set(range(START, START + COUNT))
    assert len(set(TEST)) == len(TEST) == 1000
    assert set(TEST).isdisjoint(roots | sweep | set(EARLIER))
    assert roots.isdisjoint(sweep)
    cmd, env = settings("full", "Silent", TEST[0])
    cmd2, env2 = settings("warm", "Silent", TEST[0])
    assert cmd == cmd2
    assert env == {**env2, "SPIRE_CARD_TEMP69": "0.35"}
    assert env2["SPIRE_CARD_TEMP69"] == "1"
    assert folder(ARMS["full"]) == folder(ARMS["off"])
    assert not ARMS["off"].graph
    assert "SPIRE_CARD_TEMP69" not in settings("coupled", "Silent", TEST[0])[1]


def test_two_stage_parent():
    pytest.importorskip("torch")
    from g69_train import parent

    assert {k: parent(k) for k in KEYS} == {
        "full": "full",
        "win": "win",
        "bare": "bare",
        "free": "full",
        "coupled": "full",
    }
    with pytest.raises(ValueError):
        parent("off")


@pytest.mark.parametrize("temperature", [0.35, 1.0, 3.0])
def test_log_mass_and_gradient(temperature):
    torch = pytest.importorskip("torch")
    from g69_policy import project

    gen = torch.Generator().manual_seed(69)
    raw = torch.randn(12, 7, dtype=torch.double, generator=gen, requires_grad=True)
    bias = torch.randn(12, 7, dtype=torch.double, generator=gen, requires_grad=True)
    mask = torch.rand(12, 7, generator=gen) > 0.6
    mask[:, -1] = False
    mask[0, :] = False
    mask[1, :] = False
    mask[1, 0] = True
    mask[2, :3] = True
    result = project(raw, bias, mask, temperature)
    p = result.softmax(-1)
    ref = raw.softmax(-1)
    torch.testing.assert_close(result[~mask], raw[~mask])
    torch.testing.assert_close(p[~mask], ref[~mask])
    torch.testing.assert_close(result[:2], raw[:2])
    for i in range(2, len(mask)):
        t = mask[i]
        if not t.any():
            continue
        expected = distribution(
            raw.detach()[i].numpy(), bias.detach()[i].numpy(), t.numpy(), temperature
        )
        np.testing.assert_allclose(p.detach()[i].numpy(), expected, rtol=1e-12)
    dr, db = torch.autograd.grad(p[:, -1].sum(), [raw, bias], retain_graph=True)
    torch.testing.assert_close(dr, torch.autograd.grad(ref[:, -1].sum(), raw)[0])
    torch.testing.assert_close(db, torch.zeros_like(db))
    assert torch.autograd.grad(p[2, 0], bias)[0][2, 0] > 0
    with pytest.raises(ValueError):
        project(raw, bias, mask, 0.0)


def test_realizable_fork_contrast():
    q = np.zeros((2, 3, len(FIELDS)))
    q[:, 0, FIELDS.index("joy")] = 1.0
    r = {
        "raw": [0.0] * 3,
        "take": [True, True, False],
        "bias": [1.0, 0.0, 0.0],
        "returns": q,
    }
    r["scores"] = np.log(
        distribution(np.zeros(3), np.array(r["bias"]), np.array(r["take"]), 0.35)
    )
    result = analyze(r)
    assert result["off"]["joy"] > 0.25
    assert result["off"]["mixed"] == pytest.approx(result["off"]["joy"] / 2)
    assert result["off"]["win"] == 0
    assert result["boost"]["joy"] < 0
    r["scores"][-1] += 1
    with pytest.raises(ValueError, match="incorrect conditional"):
        analyze(r)


def test_masked_anchor():
    torch = pytest.importorskip("torch")
    from g69_policy import anchor_loss

    mask = torch.tensor([[True, False, True]])
    new = torch.tensor([[1.0, 100.0, 0.0]], requires_grad=True)
    old = torch.tensor([[1.0, -2.0, 0.0]])
    assert anchor_loss(new, old, mask).item() == 0
    loss = anchor_loss(new, old.flip(1), mask)
    assert loss.item() > 0
    assert torch.autograd.grad(loss, new)[0][0, 1] == 0


def test_balanced_curriculum(monkeypatch):
    import g69_schedule

    monkeypatch.setattr(g69_schedule, "previous", lambda old: [[] for _ in range(PRE)])
    pool = {
        (h, k): {s: [[[1, s]]] for s in (48, 49)}
        for h in ("Ironclad", "Silent")
        for k in ("inside", "entry", "late", "fight")
    }
    plan, fallback = assemble({**pool, ("Silent", "entry"): {}}, pool)
    assert fallback == [["Silent", "entry"]]
    assert len(plan) == STEPS
    for batch in plan[PRE:]:
        assert len(batch) == 16
        for hero in ("Ironclad", "Silent"):
            rows = [r for r in batch if r[0] == hero]
            assert len(rows) == 8
            assert sum(bool(r[3]) for r in rows) == 4
            assert sum(r[4] == "10" for r in rows) == 4
            assert all((r[2] == "new") != bool(r[3]) for r in rows)
    assert plan[PRE][0][1] != plan[PRE + 1][0][1]
    with pytest.raises(ValueError, match="leakage"):
        assemble({**pool, ("Silent", "entry"): {TEST[0]: [[[1, 0]]]}}, pool)
