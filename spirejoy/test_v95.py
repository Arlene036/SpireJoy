from copy import deepcopy
from types import SimpleNamespace

import pytest


def test_head_step_preserves_other_parameters_moments_and_resume():
    torch = pytest.importorskip("torch")
    from v9_train import optimizer_step

    m = torch.nn.Module()
    m.base = torch.nn.Module()
    m.base.head_ooc = torch.nn.Linear(2, 1)
    m.combat = torch.nn.Linear(2, 1)
    m.critics = torch.nn.Linear(2, 1)

    def optimizer(model):
        return torch.optim.Adam(
            [
                {
                    "params": list(model.base.parameters())
                    + list(model.combat.parameters())
                },
                {"params": model.critics.parameters()},
            ],
            lr=3e-5,
        )

    o = optimizer(m)
    for p in m.parameters():
        p.grad = torch.ones_like(p)
    o.step()
    t = deepcopy(m)
    new = optimizer(t)
    new.load_state_dict(deepcopy(o.state_dict()))
    original = deepcopy(t.state_dict())
    for p in t.parameters():
        p.grad = torch.ones_like(p)
    optimizer_step(m, o, 1.0)
    optimizer_step(t, new, 32.0)
    for k, v in t.state_dict().items():
        r = m.state_dict()[k]
        if k.startswith("base.head_ooc."):
            torch.testing.assert_close(
                v - original[k], 32 * (r - original[k]), rtol=0, atol=2e-6
            )
        else:
            assert torch.equal(v, r)
    assert new.state_dict()["param_groups"] == o.state_dict()["param_groups"]
    for i, state in o.state_dict()["state"].items():
        for k, v in state.items():
            assert torch.equal(new.state_dict()["state"][i][k], v)
    optimizer(t).load_state_dict(new.state_dict())
    with pytest.raises(ValueError, match="invalid"):
        optimizer_step(t, new, float("nan"))
    with pytest.raises(ValueError, match="missing"):
        optimizer_step(SimpleNamespace(base=m.base), new, 2.0)


def test_relative_margin_audit_counts_each_menu_once():
    import numpy as np

    from v95_transfer import measure

    result = measure([np.array([[-1.0, 1.0], [-1.0, 1.0]]), np.array([[1.0, -1.0]])])
    assert result["pairs"] == 3 and result["menus"] == 2
    assert result["flips_to_right"] == 2 and result["flips_to_wrong"] == 1
    assert result["loss_before_after"][0] == pytest.approx(
        result["loss_before_after"][1]
    )
    with pytest.raises(ValueError, match="invalid"):
        measure([np.array([[1.0, np.nan]])])


def test_audit_alignment_distinguishes_slots_and_rejects_corrupted_prefixes():
    pytest.importorskip("torch")
    from v95_paths import first_change

    prefix = [[1, 1, 0, 2, True]]
    left = [*prefix, [10, 2, 0, 17, False]]
    right = [*prefix, [10, 2, 1, 17, False]]
    assert first_change(left, right) == (10, 2, False)
    assert first_change(left, left) is None
    with pytest.raises(ValueError, match="terminal"):
        first_change(prefix, left)
    for d in ([9, 2, 1, 17, False], [10, 2, 0, 18, False], [10, 3, 1, 18, False]):
        with pytest.raises(ValueError, match="unmatched"):
            first_change(left, [*prefix, d])


def test_validation_split_is_checked(monkeypatch):
    pytest.importorskip("torch")
    import v95_repeat

    monkeypatch.setattr(v95_repeat, "NEW", v95_repeat.PANEL)
    with pytest.raises(ValueError, match="unexpected"):
        v95_repeat.check_panel()


def test_count_rare_ppo_choices_does_not_count_shop_rows():
    pytest.importorskip("torch")
    from v95_transfer import selected

    base = {
        "is_combat": False,
        "dtype": 10,
        "logits": [1000.0, 991.0],
        "a": 1,
    }
    counts = selected([base, dict(base, dtype=14), dict(base, a=0)])
    assert counts["reward_draws"] == 2
    assert counts["below_one_per_mille"] == 1
