"""Check public input symmetry, data boundaries and paired evaluation."""

from pathlib import Path

import pytest

from community_eval import summarize


def test_public_export_filter_and_denominator():
    card = {"card": {"id": "CARD.EXAMPLE_CARD"}, "was_picked": False}
    room = {
        "map_point_type": "monster",
        "player_stats": [{"card_choices": [card, {**card, "was_picked": True}]}],
    }
    d = {
        "ascension": 10,
        "modifiers": [],
        "was_abandoned": False,
        "game_mode": "standard",
        "build_id": "v0.111.0",
        "players": [{"character": "CHARACTER.SILENT", "deck": [{}, {}]}],
        "win": True,
        "map_point_history": [[room, {**room, "map_point_type": "shop"}]],
    }
    out = summarize(
        [
            d,
            {**d, "was_abandoned": True},
            {**d, "ascension": 9},
            {**d, "players": d["players"] * 2},
        ]
    )
    assert out["SILENT"]["cards"] == {"EXAMPLE": [1, 2]}
    assert out["SILENT"]["n"] == out["SILENT"]["wins"] == 1


def test_reuse_requires_all_actions_and_preserves_history():
    pytest.importorskip("torch")
    from v5_eval import reuse

    d = {
        "role": "Silent",
        "trace": ["past", "future"],
        "path": [
            {"teacher": 1, "selected": 1, "seen": 0},
            {"teacher": 0, "selected": 0, "seen": 1},
        ],
    }

    def policy(c, p, h, prev):
        assert h == d["trace"][: len(prev)]
        assert not {"teacher", "selected", "new"} & set(p)
        p["new"] = [1]
        return 1 - len(prev)

    replay = reuse(policy, d)
    assert replay["path"][0]["new"] == [1] and "new" not in d["path"][0]
    d["path"][1]["selected"] = 1
    assert reuse(policy, d) is None


def test_no_holdout_or_community_access():
    pytest.importorskip("torch")
    from v4_train import guard

    for f in [
        "runs/v5/community.json",
        "runs/v5/blind-key.json",
        "runs/v4/paired/label.gz",
        "runs/v5/paired/trace.gz",
    ]:
        with pytest.raises(PermissionError):
            guard("open", (f,))
    guard("open", ("runs/v4/train/v5/policy.pt",))


def test_transformer_is_permutation_equivariant_and_has_gradients(monkeypatch):
    torch = pytest.importorskip("torch")
    import v2_net
    from v5_model import TransformerPolicy

    monkeypatch.setattr(v2_net, "entities", lambda: torch.zeros(1, 1, 345))
    torch.set_num_threads(1)
    torch.manual_seed(390)
    model = TransformerPolicy()
    assert sum(p.numel() for p in model.parameters()) == 112236
    x = torch.randn(8, 656)
    sec = torch.arange(8)
    kind = torch.tensor([0, 0, 0, 0, 0, 17, 17, 18])
    idx = torch.tensor([5, 6, 7])
    logits = torch.tensor([-1.0, -3.0, 0.0])
    item = (x, sec, kind, idx, logits)
    score, _, _, ref, event = model(item)
    torch.testing.assert_close(score, ref)
    perm = torch.randperm(8)
    item2 = (x[perm], sec[perm], kind[perm], perm.argsort()[idx], logits)
    with torch.no_grad():
        model.policy.weight.normal_(0, 0.02)
    for y, t in zip(model(item), model(item2), strict=True):
        torch.testing.assert_close(y, t, rtol=1e-4, atol=2e-6)
    event.sum().backward()
    for layer in model.mix[1:3]:
        assert layer.self_attn.in_proj_weight.grad.abs().sum() > 0


def test_batched_probe_matches_each_unpadded_event_head(monkeypatch):
    torch = pytest.importorskip("torch")
    import v2_net
    from capacity import Probe
    from v5_model import TransformerPolicy

    monkeypatch.setattr(v2_net, "entities", lambda: torch.zeros(1, 1, 345))
    torch.set_num_threads(1)
    torch.manual_seed(391)
    original = TransformerPolicy().eval()
    torch.manual_seed(391)
    model = Probe("transformer").eval()
    items = [
        (
            torch.randn(n, 656),
            torch.arange(n),
            torch.arange(n),
            torch.tensor([n - 1]),
            torch.ones(1),
        )
        for n in (7, 13)
    ]
    rows = [(*item[:3], item[3][0], torch.zeros(8)) for item in items]
    with torch.inference_mode():
        actual = model(rows)[0]
        expected = torch.cat([original(item)[-1] for item in items])
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=2e-6)


def test_export_fingerprint_when_available():
    torch = pytest.importorskip("torch")
    from v5_train import OUTPUT, restore

    if not Path(OUTPUT / "policy.pt").exists():
        pytest.skip("requires local training")
    torch.set_num_threads(1)
    assert not restore().training


def test_late_fork_requires_a_skip_and_all_arms():
    pytest.importorskip("torch")
    from v5_late import analyze, eligible

    p = {"type": 10, "act": 3, "floor": 39, "kinds": [17, 17, 18], "selected": 2}
    assert eligible(p)
    assert not eligible(dict(p, floor=38))
    assert not eligible(dict(p, kinds=[17, 17]))
    d = {"path": [p], "outcome": "lost", "siblings": []}
    with pytest.raises(ValueError):
        analyze(d, 0)
    d["siblings"] = [{"path": [dict(p, selected=i)], "outcome": "won"} for i in (0, 1)]
    result = analyze(d, 0)
    assert (
        result["skipped_lost_winning_alternative"] == 1 and result["multiple_wins"] == 1
    )
    assert result["skip_won"] == 0 and result["arms"] == 3


def test_centered_readout_ignores_state_level_offsets():
    pytest.importorskip("torch")
    import numpy as np

    from v5_fork_probe import design

    x = np.array([[1.0, 2.0], [2.0, 1.0], [3.0, 0.0]])
    g = {"x": x, "utility": np.array([0.0, 0.0, 1.0]), "observed": x}
    shifted = dict(g, x=x + 4.0, utility=g["utility"] - 2.0, observed=x + 3.0)
    np.testing.assert_allclose(design([g]), design([shifted]), atol=1e-12)
    same = dict(g, utility=np.ones(3))
    np.testing.assert_array_equal(design([same])[:, 0], np.zeros(2))


def test_realization_requires_prior_manual_play_in_same_fight():
    pytest.importorskip("torch")
    from v5_fork_probe import realization

    def turn(fight, card):
        return [fight, "boss", 1, 10, card, 0, "play"]

    d = {
        "outcome": "won",
        "trace": [turn(1, "A"), turn(1, "B"), turn(2, "B")],
        "events": [{"linked": 4}, {"linked": 2}, {"linked": 1}],
    }
    result = realization(d, 0, "A")
    assert result["subsequent_links"] == 7
    assert result["links_in_fight_after_play"] == 2
    assert realization(d, 1, "A")["links_in_fight_after_play"] == 0
