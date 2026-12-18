from pathlib import Path

import pytest


def test_detach_spread_keeps_forward_mask_and_restores_margin_slope():
    torch = pytest.importorskip("torch")
    from v9_train import matched_scale

    ref = torch.tensor([1.0, -1.0, -torch.inf], requires_grad=True)
    current = torch.tensor([-5.0, 5.0, -torch.inf], requires_grad=True)
    live, detached = [
        matched_scale(current, ref, detach_spread=opt) for opt in (False, True)
    ]
    torch.testing.assert_close(detached, live, rtol=0, atol=0)
    assert detached[2] == 0
    expected = torch.tensor([1.0, -1.0, 0.0]) * (2 / 26) ** 0.5
    for output, slope in ((live, expected / 26), (detached, expected)):
        g, ref_g = torch.autograd.grad(
            output[0] - output[1], (current, ref), allow_unused=True
        )
        torch.testing.assert_close(g, slope)
        assert ref_g is None
    with pytest.raises(ValueError, match="support"):
        matched_scale(current, torch.zeros(3), detach_spread=True)


def test_rank_gradient_probe_checks_full_batch_and_is_permutation_invariant():
    pytest.importorskip("torch")
    from v935_probe import probe

    def compare(sign):
        return probe(
            [
                (
                    {"logits": [sign * 4.0, -sign * 4.0], "cls_kind": [1, 1]},
                    {(int(sign > 0), int(sign < 0)): 1.0},
                )
            ],
            detach=True,
        )

    a = compare(1)
    assert a == compare(-1)
    assert a["challenges"] == a["toward"] == 1
    assert a["radial_sq"] == pytest.approx(a["grad_sq"])


def test_stop_gradient_rejects_unmatched_experiments():
    pytest.importorskip("torch")
    from v9_train import ranking
    from v98_run import train
    from v935_run import OUT

    for path, flag in [(OUT, False), (Path("runs/v934"), True)]:
        with pytest.raises(ValueError, match="scale gradient"):
            train(out=path, detach_spread=flag)
    with pytest.raises(ValueError, match="contextual ranking"):
        ranking(None, [], 0.8, detach_spread=True)


def test_target_fingerprint_must_match_probe(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    import v935_probe

    with pytest.raises(ValueError, match="unexpected probe output"):
        v935_probe.preflight({}, "unused", output=tmp_path)
    monkeypatch.setattr(v935_probe, "OUT", tmp_path)
    (tmp_path / "gradient-probe.json").write_text('{"rank_grid_sha256":"original"}')
    with pytest.raises(ValueError, match="changed probe targets"):
        v935_probe.preflight({}, "changed", output=tmp_path)


def test_rank_backward_changes_only_with_opt_in(monkeypatch):
    torch = pytest.importorskip("torch")
    import numpy as np

    import v9_train
    from v929_weight import weighted_pairs

    model = torch.nn.Linear(1, 2, bias=False, dtype=torch.float64)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[-5.0], [5.0]]))

    def forward(model, chunk, *args, **kwargs):
        z = model(torch.ones((len(chunk), 1), dtype=torch.float64))
        return z, None, z.detach()

    monkeypatch.setattr(v9_train, "checked_forward", forward)
    grid = np.ones((8, 2, 2))
    grid[:, 1, 1] = 0.1
    rows = [
        (role, {"n_tok": 4, "logits": [-5.0, 5.0], "cls_kind": [1, 1]}, grid)
        for role in v9_train.ROLES
    ]
    args = {
        "fix_spread": True,
        "center_kinds": True,
        "focus_top": True,
        "weighted": True,
        "select_pairs": weighted_pairs,
    }
    g0, info0 = v9_train.ranking(model, rows, 0.8, **args)
    g1, info1 = v9_train.ranking(model, rows, 0.8, detach_spread=True, **args)
    assert info0 == info1
    torch.testing.assert_close(g1["weight"], 26 * g0["weight"])
    assert g1["weight"][0].item() < 0


def test_reward_overlap_and_cap_are_separate_from_marginal_return():
    from v934_cap import marginal

    overlap = marginal(12, {1, 2}, {2, 4})
    assert overlap["bonus_sum"] == pytest.approx(1 / 24)
    assert overlap["independently_marginal"] == 1
    assert overlap["overlap"] == 1
    saturated = marginal(11, {1, 2, 3}, {4, 5})
    assert saturated["already_capped"] == 2 and saturated["bonus_sum"] == 0
    joint = marginal(11, {1, 2}, {3, 4})
    assert joint["independently_marginal"] == 0
    assert joint["already_capped"] == 0 and joint["raised"] == 1
    assert joint["bonus_sum"] == pytest.approx(3 / 88)
    with pytest.raises(ValueError):
        marginal(5, {7}, {1})
