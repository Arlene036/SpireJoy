"""Regression tests on synthetic menus, independent of saved runs."""

from random import Random

import numpy as np
import pytest

import g106_bank as bank
from g106_receipts import audit_totals


def test_replay_partition(monkeypatch):
    entry = {
        "hero": "Silent",
        "opening": 77,
        "best": {"gates": [[1, 2, 0, 5, "elite"]], "actions": [9, 2]},
    }
    monkeypatch.setattr(bank, "read", lambda: [entry])
    a, b = bank.schedule(False), bank.schedule(True)
    assert [s[3] for s in a[-4:]] == [[9]] * 4
    assert len({q[2] for q in a + b}) == len(a + b)
    assert not {q[1] for q in a}.intersection(q[1] for q in b)
    assert all(not q[3] for q in b)
    entry["opening"] = bank.TEST[0]
    with pytest.raises(ValueError, match="overlap"):
        bank.schedule(False)


def test_accounting():
    counter = {
        "boss_high": 4,
        "boss_high_won": 3,
        "boss_high_loss": 1,
        "boss_battles": 6,
        "boss_total": 6,
        "last_boss_turns": 6,
    }
    audit_totals({"Silent": counter})
    with pytest.raises(ValueError):
        audit_totals({"Silent": dict(counter, boss_high=8)})


def test_detached_teacher(monkeypatch):
    pytest.importorskip("torch")
    import g106_train as t

    raw = {
        "a": 1,
        "index": 10,
        "is_combat": True,
        "n_classes": 2,
        "logits": np.array([2.0, 3.0]),
    }
    meta = {"tags": [[10, 2, "elite", 0, 3]], "cut": 9, "stream": 11}
    monkeypatch.setattr(t, "decode", lambda _: [dict(raw, is_combat=False), dict(raw)])
    ((row, act, room, won, i),) = t.extract(meta)
    assert (act, room, won, i) == (2, "elite", 0, 3)
    assert row["a"] == 0
    np.testing.assert_allclose(row["logits"], [0.6, 0.9])
    for change in ({"cut": 11}, {"tags": meta["tags"] + [[11, 2, "elite", 0, 4]]}):
        with pytest.raises(ValueError):
            list(t.extract(meta | change))
    groups = [[(a, i) for i in range(t.SIZE)] for a in range(4)]
    x = t.draw(groups, Random(0))
    assert len(set(x)) == t.SIZE and all(
        sum(g == k for g, _ in x) == t.SIZE // 4 for k in range(4)
    )
    with pytest.raises(ValueError):
        t.draw(groups[:3], Random(0))


def test_probe_action_support_and_weighting():
    torch = pytest.importorskip("torch")
    from g106_fidelity import KEYS, observations, summarize

    z = torch.tensor([[2, 0, 3, 99], [0, 1, 0, 99.0]])
    q = torch.tensor([[0, 2, 3, 99], [20, 1, 0, 99.0]])
    kind = torch.tensor([[1, 2, 0, 0], [1, 0, 0, 0]])
    mask = kind >= 0
    mask[:, 3] = False
    x = observations(z, q, mask, kind).numpy()
    assert list(x[:, 1]) == [1, 0] and list(x[:, 4]) == [0, 1]
    assert x[0, 2] == 0 and np.isnan(x[1, 2])
    assert (x[:, 0] > 0).all()
    a, b = np.repeat(x[:, None, :], len(KEYS), axis=1)
    s = summarize([(1, a), (1, a), (2, b)])
    assert s["top"]["means"]["full"] == 0.5 and s["play_top"]["openings"] == 1
    with pytest.raises(ValueError):
        observations(z, q, mask & (kind == 2), kind)


def test_log_origin():
    pytest.importorskip("torch")
    from g106_proof import check_batches

    b = {
        "step": 129,
        "source": 1,
        "paired": [[0, 8, 1, 2, 0, 9]],
        "maxerr": 0,
        "all_forks": 4,
        "fixed": 0,
        "transfer": {"shared_delta": {"net": 0.1}, "copies": {"mismatch": 0}},
    }
    assert check_batches([b], [b], set(), "control") == {}
    with pytest.raises(ValueError, match="held"):
        check_batches([b], [b], {8}, "control")
    with pytest.raises(ValueError, match="initial"):
        check_batches([dict(b, fixed=1)], [b], set(), "control")


def test_kl_chain_excludes_padding_and_unavailable_actions():
    torch = pytest.importorskip("torch")
    from g106_errors import FIELDS, breakdown

    kind = torch.tensor([[1, 2, 3, 0], [4, 5, 0, 0], [3, 4, 0, 0]])
    mask = kind != 0
    z = torch.tensor([[0, 4, 0, 30], [3, 1, 30, 30], [0, 1, 30, 30.0]])
    q = z.clone()
    q[:, :2] = z[:, [1, 0]]
    v = dict(zip(FIELDS, breakdown(z, q, mask, kind).T, strict=True))
    assert v["between"][0].abs() < 1e-12
    assert torch.allclose(v["within_play"][0], v["kl"][0])
    assert torch.allclose(v["within_potion"][1], v["kl"][1])
    assert torch.allclose(v["between"][2], v["kl"][2])
    assert v["confident_error"][0] == 1
    assert torch.isnan(v["potion_with_play"]).all()
    assert torch.isfinite(v["teacher_end"]).tolist() == [True, False, False]
