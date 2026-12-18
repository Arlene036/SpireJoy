from copy import deepcopy

import pytest


def test_route_keeps_build_update_without_rank_in_trunk():
    torch = pytest.importorskip("torch")
    from v9_train import merge

    def layer():
        return torch.nn.Linear(1, 1, bias=False)

    net = torch.nn.Module()
    net.base = torch.nn.Module()
    net.base.head_ooc = layer()
    net.build_last = layer()
    net.build_norm = layer()
    net.base.shared = layer()
    net.base.head_combat = layer()
    grad = {
        k: torch.full_like(p, 3.0 if k.startswith("base.shared.") else 1.0)
        for k, p in net.named_parameters()
        if "combat" not in k
    }

    def trial(**kwargs):
        m = deepcopy(net)
        opt = torch.optim.Adam(m.parameters(), lr=3e-5)
        for p in m.parameters():
            p.grad = torch.full_like(p, 0.1)
        stats = merge(m, opt, grad, **kwargs)
        assert stats["pre_clip"] < 0.5
        return {k: opt.state[p]["exp_avg"] for k, p in m.named_parameters()}, stats

    old, control = trial()
    off, _ = trial(diagnostic_rank=True)
    new, stats = trial(private_rank=True)
    assert 0 < stats["coef"] == control["coef"] < 0.2
    assert stats["retained_tensors"] == 3 and stats["blocked_tensors"] == 1
    assert stats["private_rank_norm"] == pytest.approx(3**0.5)
    assert stats["blocked_rank_norm"] == 3
    for k, v in new.items():
        if "combat" in k:
            assert torch.equal(old[k], v) and torch.equal(off[k], v)
        elif "shared" in k:
            assert torch.equal(off[k], v) and not torch.equal(old[k], v)
        else:
            assert torch.equal(old[k], v) and not torch.equal(off[k], v)
    with pytest.raises(ValueError, match="missing"):
        merge(net, None, {}, private_rank=True)
    with pytest.raises(ValueError, match="conflicting"):
        trial(private_rank=True, diagnostic_rank=True)


def test_private_rank_guard():
    pytest.importorskip("torch")
    from v98_run import train

    for flags in (
        {},
        {"diagnostic_rank": True},
        {"confirmed_only": True},
        {"relative_rank": True},
    ):
        with pytest.raises(ValueError, match="rank"):
            train(private_rank=True, **flags)


def test_verify_private_rank_routing(monkeypatch):
    pytest.importorskip("torch")
    import v920_run

    monkeypatch.setattr(v920_run, "check_matched", lambda *_: None)
    a = {
        "fixed_bias": True,
        "tail": True,
        "fix_spread": True,
        "gradient": {"coef": 0.1, "joint_norm": 0.5, "fork_norm": 5, "cosine": -0.1},
        "epoch": 1,
        "ranking": {"loss": 0.4, "correct_before": 17},
    }
    b = deepcopy(a)
    b["private_rank"] = True
    b["gradient"].update(
        private_rank_norm=3, blocked_rank_norm=4, blocked_tensors=1, retained_tensors=3
    )
    v920_run.compare(a, b)
    for change in (
        {"coef": 0.5 / 3},
        {"blocked_rank_norm": 0},
        {"private_rank_norm": 4},
        {"retained_tensors": 0},
    ):
        bad = deepcopy(b)
        bad["gradient"].update(change)
        with pytest.raises(ValueError, match="treatment"):
            v920_run.compare(a, bad)
    b["ranking"]["loss"] = 0.2
    with pytest.raises(ValueError, match="first update"):
        v920_run.compare(a, b)


def test_resumed_diagnostics_hold_fit_lock(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    import fcntl

    import v915_run
    import v920_run

    monkeypatch.setattr(v915_run, "PREV", tmp_path)
    monkeypatch.setattr(v915_run, "verify_control", lambda: None)
    monkeypatch.setattr(v915_run, "verify", lambda *_: None)
    (tmp_path / "complete").touch()
    (tmp_path / "usage.complete").touch()
    calls = []

    def audit(path):
        with (path / "fit.lock").open("a") as reader, pytest.raises(BlockingIOError):
            fcntl.flock(reader, fcntl.LOCK_SH | fcntl.LOCK_NB)
        calls.append(path)
        return {"ok": True}

    monkeypatch.setattr(v920_run, "audit", audit)
    for _ in range(2):
        v915_run.run(tmp_path, "V9.20", None, finalize=v920_run.finalize)
    assert calls == [tmp_path]
    assert (tmp_path / "gaps.json").is_file()
    with (tmp_path / "fit.lock").open("a") as reader:
        fcntl.flock(reader, fcntl.LOCK_SH | fcntl.LOCK_NB)
