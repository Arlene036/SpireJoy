import json
from unittest.mock import patch

import pytest

from g26_build import BIN
from joyrm.scratch26 import ScratchJoy, reward


def battle(events):
    return {
        "boss": "toy",
        "events": [[i, [1, 0, 0, x]] for i, x in enumerate([["begin"], *events])],
    }


def attack(uid=1, name="A", amount=15):
    return [
        ["draw", uid, name, True],
        ["play", uid, name, False],
        ["hit", 1, amount, 0, True],
        ["finish", uid],
    ]


def test_win_independent_terminal_and_no_size_or_card_bonus():
    a = ScratchJoy().evaluate([battle(attack())])
    b = ScratchJoy().evaluate([battle(attack(8, "Z"))])
    assert a == b
    assert a["axes"]["burst"] == 0.25
    assert reward("pretrain", 0, a["joy"]) == reward("pretrain", 1, a["joy"]) > 0
    assert reward("joint", 1, a["joy"]) - reward("joint", 0, a["joy"]) == pytest.approx(
        0.5
    )
    assert reward("win", 0, 1) == 0 and reward("win", 1, 0) == 1
    assert ScratchJoy().evaluate([])["joy"] == 0
    assert ScratchJoy().evaluate([battle(attack())] * 3)["joy"] == pytest.approx(
        a["joy"]
    )
    with pytest.raises(ValueError):
        reward("pretrain", 0, 1.1)


def test_real_output_required_and_repeated_hits_are_one_play():
    assert ScratchJoy.fight(battle(attack(amount=0)))["burst"] == 0
    a = attack()
    a.insert(-1, ["hit", 1, 9, 0, True])
    assert ScratchJoy.fight(battle(a))["reuse"] == 0
    assert ScratchJoy.fight(battle(attack() + attack()))["reuse"] > 0
    linked = [
        ["draw", 1, "A", True],
        ["play", 1, "A", False],
        ["draw", 2, "B", False],
        ["finish", 1],
        *attack(2, "B")[1:],
    ]
    result = ScratchJoy.fight(battle(linked))
    assert result["flow"] > 0 and result["chain"] > 0
    assert ScratchJoy.fight(battle(linked[:-3]))["flow"] == 0


def test_initialization_without_checkpoint_or_human_labels(tmp_path):
    torch = pytest.importorskip("torch")
    from g26_model import Scratch
    from g26_train import schedule

    assert [schedule("two", i, 16) for i in range(32)] == ["pretrain"] * 16 + [
        "joint"
    ] * 16
    with patch.object(
        torch, "load", side_effect=AssertionError("unexpected checkpoint")
    ):
        a = Scratch()
        same = Scratch()
        b = Scratch(seed=123)
        assert torch.equal(a.base.ids.weight, same.base.ids.weight)
        assert not torch.equal(a.base.ids.weight, b.base.ids.weight)
        assert not a.edges.any() and a.base.prior.any()
        assert all(p.requires_grad for p in a.parameters())
        assert a.export(tmp_path) == same.export(tmp_path / "same")
        assert set(json.loads((tmp_path / "edges.json").read_text())) == {
            "coefficients"
        }


@pytest.mark.skipif(not BIN.is_file(), reason="requires local scratch engine")
def test_public_logits_match_and_sampling_repeats(tmp_path):
    torch = pytest.importorskip("torch")
    from g26_model import Scratch, batch
    from g26_play import play

    net = Scratch()
    with torch.no_grad():
        net.edges.fill_(0.2)
    net.export(tmp_path)
    g, rows = play(tmp_path, "Silent", 116000007, 0, "train", tmp_path / "rows")
    y, _ = play(tmp_path, "Silent", 116000007, 0, "sample")
    assert g == y
    assert any("edge" in r for r in rows)
    for tower in (True, False):
        b, e, z, m = batch([r for r in rows if r["is_combat"] == tower])
        assert (net(b, e)[m] - z[m]).abs().max() < 1e-5
