"""Safety checks for the public-input two-tower pilot."""

import pytest

from v8_collect import PANELS


def test_disjoint():
    assert len(set().union(*PANELS.values())) == sum(map(len, PANELS.values()))


def fake_row(combat):
    from v8_model import N

    layout = N.layout()
    return {
        "cat": list(layout.cat_absent) * 3,
        "cont": [0] * (3 * layout.n_cont),
        "sec": [1, 2, 3],
        "tok_flags": [0, 0, 0],
        "cls_tok": [1, 2],
        "cls_kind": [1, 2],
        "pool_tok": [],
        "pool_vid": [],
        "pool_w": [],
        "dtype": 1 if combat else 10,
        "is_combat": combat,
        "a": 0,
        "logits": [0.0, 0.0],
        "cb": 0,
    }


def test_reward_terminal_only():
    pytest.importorskip("torch")
    from v8_train import episode_table

    a, b = fake_row(False), fake_row(True)
    a.update(hp=5, deck_size=17)
    b.update(hp=50, deck_size=32)
    _, table, _ = episode_table(
        [([a, b], "Silent", 1), ([b, a], "Silent", 1), ([a, b], "Ironclad", 0)]
    )
    assert table["reward"] == [0.0, 1.0, 0.0, 1.0, 0.0, 0.0]
    assert table["done"] == [False, True] * 3


def test_clipping_and_padding():
    torch = pytest.importorskip("torch")
    from v8_train import objectives

    old = torch.tensor([[0.0, 0.0], [0.0, -torch.inf], [0.0, 0.0]])
    z = torch.tensor([[2.0, 0.0], [1.0, -torch.inf], [-2.0, 0.0]], requires_grad=True)
    terms = objectives(
        z,
        old,
        torch.ones(3),
        torch.zeros(3, dtype=torch.long),
        torch.tensor([1.0, 1.0, -1.0]),
        torch.ones(3),
    )
    torch.testing.assert_close(terms[:, 0], torch.tensor([-1.2, 0.0, 0.8]))
    assert torch.all(terms[1] == 0)
    terms.sum().backward()
    assert torch.isfinite(z.grad).all()


@pytest.mark.parametrize("combat", [False, True])
def test_route(monkeypatch, combat):
    torch = pytest.importorskip("torch")
    import v8_model as v

    torch.set_num_threads(1)
    monkeypatch.setattr(
        v, "read_policy", lambda _: (v.N.E2ENet(v.N.NetConfig(n_layers=4), seed=55), {})
    )
    joint = v.Joint()
    b = v.pack([v.array(fake_row(combat))])
    assert b.ppad.all()
    with torch.no_grad():
        original = joint.base.policy(b)
    z, values, _ = joint(b, combat)
    torch.testing.assert_close(z, original)
    (z[:, 0].sum() + values.sum()).backward()
    assert joint.base.blocks[0].qkv.weight.grad.norm() > 0
    assert (joint.base.blocks[3].qkv.weight.grad is not None) == combat
    assert (joint.build_last.qkv.weight.grad is not None) != combat
    assert (joint.values[0][0].weight.grad is not None) != combat
    assert (joint.values[1][0].weight.grad is not None) == combat
    with pytest.raises(ValueError, match="tower"):
        joint(b, not combat)


def test_archetypes_version_and_norm():
    import numpy as np

    from v8_features import Archetypes

    tags = Archetypes()
    assert len(tags.entries) == 55
    for kind, entity, variant in tags.entries:
        args = (kind, entity, variant == "up")
        assert not tags.encode(*args, build="v0.111.0").any()
        assert not tags.encode(*args, build="v0.115.0").any()
        projected = tags.encode(*args, build="v0.115.0", review=True)
        j = 0
        for fields in tags.columns.values():
            v = projected[j : j + len(fields)]
            if v.any():
                assert np.isclose(np.linalg.norm(v), 1)
            j += len(fields) + 1
        assert j == tags.width
    assert not np.array_equal(
        *[
            tags.encode("card", "TRUE_GRIT", up, build="v0.115.0", review=True)
            for up in (True, False)
        ]
    )


def test_offer_denominators():
    from v8_eval import summarize

    result, offers, taken = summarize(
        [
            {
                "outcome": "lost",
                "trace": [],
                "picks": [
                    [1, [[17, 1], [17, 1], [18, 0]], 2],
                    [3, [[17, 1], [18, 0]], 0],
                ],
            }
        ],
        {1: ("card", "EXAMPLE_CARD")},
    )
    assert offers == {"EXAMPLE": 2} and taken == {"EXAMPLE": 1}
    assert result["skips"] == 1 and result["menus"] == 2
    assert result["human_joy"] is None and result["win_size"] is None


def test_card_use_is_per_turn_and_counts_plays_separately():
    from v8_eval import observed

    turn = [5, "boss", 9, 8, "X_CARD", 0, "play", 7, 3, ["X_CARD", "X_CARD", "Y"]]
    other = [5, "boss", 10, 7, None, 0, "end", 3, 3, ["X_CARD"]]
    result = observed([{"trace": [turn, turn, other]}])
    assert result["visible_name_turns"] == 3
    assert result["played_name_turns"] == 1
    assert result["cards"]["X"] == {"turns_in_hand": 2, "turns_played": 1, "plays": 2}


def test_probability_mass_includes_duplicate_options_and_skip():
    from v8_eval import probabilities

    game = {
        "picks": [[1, [[17, 1], [17, 1], [18, 0]], 2]],
        "reward_logits": [[1500, 1500, 1500]],
    }
    result = probabilities([game], {1: ("card", "EXAMPLE_CARD")})
    assert result["EXAMPLE"] == [pytest.approx(2 / 3)]
