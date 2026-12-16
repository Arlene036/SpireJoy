"""Regression checks for removing and restoring the card-reward prior."""

import pytest

torch = pytest.importorskip("torch")


def setup_model(monkeypatch):
    import v2_net
    from v6_model import DraftPolicy

    monkeypatch.setattr(v2_net, "entities", lambda: torch.zeros(1, 1, 345))
    torch.set_num_threads(1)
    torch.manual_seed(302)
    model = DraftPolicy().eval()
    with torch.no_grad():
        model.policy.weight.normal_(0, 0.04)
    item = (
        torch.randn(6, 656),
        torch.arange(6),
        torch.tensor([0, 0, 0, 17, 17, 18]),
        torch.tensor([3, 4, 5]),
        torch.tensor([2.0, -4.0, 9.0]),
    )
    return model, item


def test_reward_rank_invariant_even_to_invalid_teacher(monkeypatch):
    from v4_train import fingerprint
    from v6_model import reward_menu, with_prior

    model, x = setup_model(monkeypatch)
    assert reward_menu(x)
    other = with_prior(model, True)
    assert fingerprint(model) != fingerprint(other)
    s, _, _, ref, _ = model(x)
    assert not ref.any()
    for expected, actual in zip(
        model(x), model((*x[:-1], torch.full_like(x[-1], float("nan")))), strict=True
    ):
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)
    sp, _, _, prior, _ = other(x)
    torch.testing.assert_close(sp, s + prior)
    assert prior.abs().max() > 1
    s.sum().backward()
    assert model.policy.weight.grad.norm() > 0


def test_nonreward_same_teacher_and_features(monkeypatch):
    from v6_model import reward_menu, with_prior

    model, x = setup_model(monkeypatch)
    shop = (*x[:2], torch.tensor([0, 0, 0, 24, 27, 31]), *x[3:])
    assert not reward_menu(shop)
    assert model(shop)[3].abs().max() > 1
    for a, b in zip(model(shop), with_prior(model, True)(shop), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_training_and_eval_stay_separate():
    from v4_train import guard

    for name in (
        "runs/v6/paired/one.gz",
        "runs/v6/blind-key.json",
        "runs/v5/community.json",
    ):
        with pytest.raises(PermissionError):
            guard("open", (name,))


def test_match_score_spreads_and_preserve_all_other_heads(monkeypatch):
    from v6_model import with_prior
    from v6_scale import BalancedPolicy, spread

    result = spread([(1, 2), (2, 8), (1, 4)])
    assert result["ratio"] == 0.25
    model, x = setup_model(monkeypatch)
    other = with_prior(model, True)
    mixed = BalancedPolicy(model, result["ratio"]).eval()
    target = model(x)
    scores = mixed(x)
    torch.testing.assert_close(scores[0], target[0] + 0.25 * other(x)[3])
    for i in (1, 2, 4):
        torch.testing.assert_close(target[i], scores[i])
    with pytest.raises(ValueError):
        spread([])
    with pytest.raises(ValueError):
        spread([(0, 0)])


def test_exported_scales_match_the_independent_model():
    from v6_scale import CONFIG, balanced
    from v6_train import restore

    if not CONFIG.exists():
        pytest.skip("requires local training")
    src, scaled = restore(), balanced()
    for name, p in src.named_parameters():
        torch.testing.assert_close(p, scaled.get_parameter(name), rtol=0, atol=0)


def test_identity_control_keeps_each_identity_and_all_effects(monkeypatch):
    import numpy as np

    import v2_net
    import v6_train

    original = np.random.default_rng(29).standard_normal((9, 2, 345), dtype=np.float32)
    original[0] = 0
    frozen = original.copy()
    for module in (v2_net, v6_train):
        monkeypatch.setattr(module, "entities", lambda: original)
    model = v6_train.build("fresh_id")
    other = v6_train.build("fresh_id")
    np.testing.assert_array_equal(model.entity_table, other.entity_table)
    np.testing.assert_array_equal(original, frozen)
    np.testing.assert_array_equal(model.entity_table[0], original[0])
    np.testing.assert_array_equal(
        model.entity_table[:, 0, :256], model.entity_table[:, 1, :256]
    )
    np.testing.assert_array_equal(model.entity_table[:, :, 256:], original[:, :, 256:])
    assert len(np.unique(model.entity_table[:, 0, :256], axis=0)) == len(original)
    assert not np.array_equal(original, model.entity_table)


def test_v6_training_input_table_matches_observation_on_replay():
    from v2_env import load
    from v4_data import TRAIN, D
    from v4_train import sample
    from v6_train import OUTPUT, restore

    if not (OUTPUT / "policy.pt").is_file():
        pytest.skip("requires local simulations")
    import json

    m = restore()
    first = json.loads((OUTPUT / "training.json").read_text())["ppo"][0]
    d = load(D / "train" / first["producer"] / f"Silent-{TRAIN[0]}.gz")
    j = next(i for i, p in enumerate(d["path"]) if 17 in p["kinds"])
    for a, b in zip(sample(d, j), sample(d, j, m), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_shared_and_exclusive_wins_have_separate_highlight_counts():
    from v6_audit import outcome_pairs

    base = [(i, *r) for i, r in enumerate([(1, 0), (1, 1), (1, 0), (0, 0), (0, 0)])]
    new = [(i, *r) for i, r in enumerate([(1, 1), (0, 0), (1, 0), (1, 1), (0, 0)])]
    row = outcome_pairs(base, new)
    assert row["both_won"] == 2
    assert (
        row["new_highlight"]
        == row["unique_new_highlights"]
        == row["unique_base_highlights"]
        == 1
    )
    with pytest.raises(ValueError):
        outcome_pairs(base, new[::-1])


def test_published_model_card_has_consistent_outcomes():
    import json
    from pathlib import Path

    from v6_report import doc, render

    if not Path("results/v6-paired-1000.json").exists():
        pytest.skip("requires published panel")
    panel = doc("paired-1000")
    matched = doc("matched-1000")
    audit = doc("audit-1000")
    controls = doc("controls-96")
    cross = doc("cross-96")
    assert "V6-R" in render()
    assert cross["models"] == audit["models"] == matched["models"]
    assert controls["models"]["v6"] == panel["models"]["v6"]
    assert (
        doc("training")["warm"]
        == json.loads(Path("results/v5-training.json").read_text())["warm"]
    )
    for role in ("Silent", "Ironclad"):
        ref = panel[role]["instinct"]
        for label in ("v5", "v6", "v6r"):
            row = panel[role][label]
            assert row["runs"] == 1000 and row["highlights"] <= row["wins"]
            pairs = audit[role]["paired_highlights"][label]
            assert pairs["starts"] == 1000
            assert pairs["both_won"] + pairs["unique_base_wins"] == ref["wins"]
            assert pairs["both_won"] + pairs["unique_new_wins"] == row["wins"]
            assert (
                pairs["both_highlight"]
                + pairs["lost_highlight"]
                + pairs["unique_base_highlights"]
                == ref["highlights"]
            )
            assert (
                pairs["both_highlight"]
                + pairs["new_highlight"]
                + pairs["unique_new_highlights"]
                == row["highlights"]
            )
            for card, data in audit[role][label]["followup"].items():
                assert [data["picks"], data["offers"]] == row["picks"][card]
        for card, group in matched[role].items():
            assert [group["all"]["instinct"], group["all"]["offers"]] == ref["picks"][
                card
            ]
        assert controls[role]["v6"]["wins"] == cross[role]["v6"]["wins"]
        assert controls[role]["v6"]["highlights"] == cross[role]["v6"]["highlights"]
