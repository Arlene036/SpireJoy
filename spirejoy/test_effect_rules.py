import json

import numpy as np
import pytest

import effect_rules as rules


def test_clause_conditions():
    base = rules.rules_for("card", "ADRENALINE", False)
    up = rules.rules_for("card", "ADRENALINE", True)
    assert [n for _, n in base] == [2, 1]
    assert [n for _, n in up] == [2, 2]
    assert rules.rules_for("power", "JUGGLING", False) == rules.rules_for(
        "card", "JUGGLING_CARD", False
    )
    assert rules.rules_for("card", "CORROSIVE_WAVE", False)[0][0][0] == "draw"
    assert rules.rules_for("card", "ENVENOM_CARD", False)[0][0][0] == "damage"
    assert rules.rules_for("potion", "ADRENALINE", False) == []


@pytest.fixture()
def sample(tmp_path, monkeypatch):
    monkeypatch.setattr(rules, "DATA", tmp_path)
    idx = next(i for i, k in rules.load_vocab().items() if k == ("card", "ADRENALINE"))
    (tmp_path / "calls.json").write_text(
        json.dumps(
            {"build": rules.SOURCE_BUILD, "calls": {str(idx): ["draw", "energy"]}}
        )
    )
    return idx


def test_version_and_empty(sample):
    with pytest.raises(ValueError, match="Cross-version"):
        rules.compile_rules("v0.111.0")
    table, cols = rules.compile_rules("v0.111.0", cross_version_probe=True)
    assert not np.any(table[0])
    assert table[sample, 0, 0, cols.index("possible/draw")] == 1
    assert table[sample, 1, :, cols.index("amount")].sum() == 4


def test_neutral_adapter(sample):
    torch = pytest.importorskip("torch")
    from effect_train import EffectEncoder, EffectResidual, outcome

    table, _ = rules.compile_rules(rules.SOURCE_BUILD)
    adapter = EffectResidual(EffectEncoder(table))
    hidden = torch.randn(1, 2, 256)
    ids = torch.tensor([[sample, 0]])
    up = torch.tensor([[True, False]])
    res = adapter(hidden, ids, up)
    assert torch.equal(hidden, res)
    res.sum().backward()
    assert adapter.projection.weight.grad.abs().sum() > 0
    assert adapter.encoder(ids, up)[0, 1].abs().sum() == 0
    assert outcome([1] * 8, [2, 2, 0, 1, 2, 2, 0, 2]) == [True] * 8
    assert outcome([1] * 8, [1, 1, 1, 0, 1, 1, 1, 1]) == [False] * 8
