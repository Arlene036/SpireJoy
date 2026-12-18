from copy import deepcopy

import pytest


def test_diagnostic_ranking_matches_ppo_only_even_under_clipping():
    torch = pytest.importorskip("torch")
    from v9_train import merge

    base = torch.nn.Linear(2, 1, bias=False)

    def trial(disable, g):
        model = deepcopy(base)
        opt = torch.optim.Adam(model.parameters(), lr=3e-5)
        for _ in range(2):
            model.weight.grad = torch.tensor([[1.0, -1.0]])
            stats = merge(model, opt, g, diagnostic_rank=disable)
        return model.weight.detach(), opt.state[model.weight]["exp_avg"], stats

    gradients = {"weight": torch.tensor([[-18.0, -9.0]])}
    expected, mom, _ = trial(False, {})
    actual, measured, stats = trial(True, gradients)
    ranked, _, normal = trial(False, gradients)
    assert torch.equal(expected, actual) and torch.equal(mom, measured)
    assert stats["coef"] == 0 and normal["coef"] > 0
    assert stats["fork_norm"] == normal["fork_norm"] > 0
    assert stats["pre_clip"] > 0.5 and not torch.equal(actual, ranked)


def test_rank_disabled_guard():
    pytest.importorskip("torch")
    from v98_run import train

    for flags in (
        {},
        {"confirmed_only": True},
        {
            "relative_rank": True,
            "fixed_bias": True,
            "fix_spread": True,
            "alternate": ([], None),
        },
    ):
        with pytest.raises(ValueError, match="rank"):
            train(diagnostic_rank=True, **flags)


def test_compare_checks_diagnostic_coefficient_and_original_signal(monkeypatch):
    pytest.importorskip("torch")
    import v919_run

    monkeypatch.setattr(v919_run, "check_matched", lambda *_: None)
    a = {
        "fixed_bias": True,
        "tail": True,
        "fix_spread": True,
        "gradient": {"coef": 0.2, "fork_norm": 1.0, "joint_norm": 0.3, "cosine": 0.7},
        "epoch": 1,
        "ranking": {"loss": 0.6, "correct_before": 20},
    }
    b = deepcopy(a)
    b["diagnostic_rank"] = True
    b["gradient"]["coef"] = 0.0
    v919_run.compare(a, b)
    b["gradient"]["coef"] = 0.01
    with pytest.raises(ValueError, match="treatment"):
        v919_run.compare(a, b)
    b["gradient"]["coef"] = 0.0
    b["ranking"]["loss"] = 0.3
    with pytest.raises(ValueError, match="first update"):
        v919_run.compare(a, b)
