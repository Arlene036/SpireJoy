from collections import Counter

import pytest


def test_weighted_drift_excludes_padding_and_clips_by_sample_weight():
    torch = pytest.importorskip("torch")
    from v9_train import drift

    ref = torch.tensor([[0.0, 0.0, -torch.inf]] * 2).log_softmax(1)
    lp = torch.tensor([[0.0, 0.0, -torch.inf], [2.0, 0.0, -torch.inf]]).log_softmax(1)
    kl, outside = drift(
        ref, lp, (lp[:, 0] - ref[:, 0]).exp(), torch.tensor([0.75, 0.25])
    )
    assert outside == 0.25
    assert kl == pytest.approx(0.25 * (ref[1, :2] - lp[1, :2]).mean().item())


def test_later_epoch_keeps_the_saved_behavior_and_checks_legality(monkeypatch):
    torch = pytest.importorskip("torch")
    import v9_train as learner

    monkeypatch.setattr(learner, "pack", lambda x: x)
    batch = [{"n_classes": 2, "logits": [1.0, 0.0]}]

    def forward(batch, t):
        return torch.tensor([[0.0, 1.0]]), None, None

    with pytest.raises(ValueError, match="logit mismatch"):
        learner.checked_forward(forward, batch, False, Counter())
    z, _, old = learner.checked_forward(forward, batch, False, Counter(), replay=True)
    assert z.argmax() == 1 and old.argmax() == 0
    with pytest.raises(ValueError, match="Legal actions"):
        learner.checked_forward(
            forward, [{"n_classes": 1, "logits": [0.0]}], False, Counter(), replay=True
        )


def test_scale_ignores_offsets_and_measures_only_logit_change():
    pytest.importorskip("torch")
    from v98_scale import measure

    a = measure([[[0, 2], [4, 5]], [[2, 0, 1], [0, -1, -0.5]]])
    assert a["scale"] == pytest.approx(0.5)
    assert a["scale_share_of_squared_change"] == pytest.approx(1.0)
    assert a["lead_changes"] == 0
    b = measure([[[0, 1], [1, 0]], [[0, 1], [0, 3]]])
    assert b["scale"] == pytest.approx(1.0)
    assert b["scale_share_of_squared_change"] == pytest.approx(0.0)
    assert b["lead_changes"] == 1


def test_repeated_branches_do_not_count_as_independent_parents():
    pytest.importorskip("torch")
    from v98_support import describe

    example = {
        "parent": 1,
        "floor": 20,
        "menu": (1, 2),
        "chosen": True,
        "act": 2,
        "discard": 2,
    }
    rows = [
        example,
        dict(example, discard=4),
        dict(example, parent=2, chosen=False),
        dict(example, menu=(2, 3), chosen=False),
    ]
    metrics = describe(rows, silent=True)
    assert metrics["offered_parents"] == 2
    assert metrics["offered_menu_groups"] == 3
    assert metrics["picked"] == 2
    assert metrics["picked_parents"] == metrics["picked_menu_groups"] == 1
    assert metrics["picked_discard_2"] == metrics["picked_discard_3plus"] == 1
