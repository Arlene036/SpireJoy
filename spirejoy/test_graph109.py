import numpy as np
import pytest

torch = pytest.importorskip("torch")

from g109_bank import START, TEST
from g109_factor import cross
from g109_receipts import carried, stages
from g109_train import advantage, cross_entropy, targets


def fixture():
    x = np.zeros((3, 3, 7))
    x[:, :, 6] = 1
    x[:, 0, 2:6] = 1
    x[:, 1, 2] = 1
    return x


def test_replicated_sign_and_clip():
    x = fixture()
    a = advantage(x[:2])
    assert a[0] == 3 and a[1] < 0 and a[2] < a[1]
    x[1] = x[1, ::-1].copy()
    q = advantage(x[:2])
    assert q[0] == q[2] == 0 and q[1] < 0
    assert np.array_equal(advantage(x[:2, ::-1]), q[::-1])
    x[0, 1, 6] = 0
    assert advantage(x[:2]) is None
    with pytest.raises(ValueError):
        advantage(x)


def test_no_future_read():
    x = fixture()
    row = {"logits": np.array([0.5, -1, 2]), "returns": x}
    z = targets(row, "full")
    x[2, :, :] = np.nan
    assert np.array_equal(z, targets(row, "full"))
    assert np.allclose(targets(row, "local"), row["logits"] * 0.15)
    x[:2, :, :] = 1
    assert np.array_equal(targets(row, "local"), targets(row, "full"))
    assert len(set(TEST)) == 1000 and min(TEST) >= START + 40000


def test_mask_and_detach():
    z = torch.tensor([[1.0, 1.0, 20.0]], requires_grad=True)
    t = torch.tensor([[2.0, 0.0, 300.0]], requires_grad=True)
    m = torch.tensor([[True, True, False]])
    l = cross_entropy(z, t, m)
    l.backward()
    assert (
        t.grad is None and z.grad[0, 2] == 0 and z.grad[0, 0] < 0 and z.grad[0, 1] > 0
    )
    with pytest.raises(ValueError):
        cross_entropy(z, t, ~m)


def test_carry_redraw_and_real_use(monkeypatch):
    import g109_receipts as obs

    monkeypatch.setattr(obs, "raw", lambda *args: {"ledger": [(4, 2, 5)]})
    events = [
        (1, ["discard", 2]),
        (2, ["draw", 2]),
        (2, ["play", 1, "x", False]),
        (2, ["play", 2, "x", False]),
        (2, ["hit"]),
    ]
    b = {
        "zones": [(0, 1, [[1, 2, 3]]), (2, 2, [[1, 2, 3]])],
        "events": [(i, (t, 0, 0, a)) for i, (t, a) in enumerate(events)],
    }
    r = carried(b)
    assert r["carry_cards"] == 2 and r["carry_used"] == r["carry_paid"] == 1


def test_stages_no_credit_for_losing(monkeypatch):
    import g109_receipts as obs

    b = {"act": 1, "cleared": False, "events": []}
    monkeypatch.setattr(
        obs,
        "credit",
        lambda *a, **k: (
            {axis: 1 for axis in ("burst", "chain", "flow", "reuse")},
            None,
        ),
    )
    out = stages([b] * 3)
    assert out["early_n"] == 1 and out["late_n"] == 0 and not out["early_double_high"]
    assert out["early_repeat_reuse"] == 0 and out["missing_snapshots"] == 3


def test_disagreement_unit_is_opening():
    from g109_conflict import disagreements, vote

    y = fixture()
    y[2, :, 1] = [0, 0.3, 0.9]
    r = disagreements(y)
    assert r["pairs"] == 3 and r["terminal_worse"] == 1 and r["mix_worse"] == 0
    assert np.allclose(
        vote(np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])),
        [0.5, 0, 0.5],
    )
    y[2, :, :] = 0
    y[2, :, 6] = 1
    assert disagreements(y) is None


def test_defer_respects_legal_targets():
    from g109_cases import effect

    z = np.log(np.array([0.4, 0.1, 0.5]))
    y = np.array([[1, 0], [0, 1], [0, 1]])
    hit = np.array([True, True, False])
    assert np.allclose(effect(hit, z, y), [0.8, -0.8])
    assert np.allclose(effect(~hit, z, y), [-0.8, 0.8])
    with pytest.raises(ValueError):
        effect(np.ones(3, bool), z, y)


def test_no_card_preference_in_correction():
    a = fixture()
    z = np.array([0.1, 2.3, -0.5])
    row = {
        "logits": z,
        "returns": a,
        "hero": "Ironclad",
        "names": ["first", "second", "third"],
    }
    p = targets(row, "full")
    assert np.array_equal(
        p, targets(row | {"hero": "Silent", "names": ["X", "Y", "Z"]}, "full")
    )
    idx = [2, 0, 1]
    assert np.array_equal(
        p[idx], targets({"logits": z[idx], "returns": a[:, idx]}, "full")
    )


def test_zero_mass_change_does_not_count_as_learning():
    from g109_signal import alignment

    p = np.array([0.3, 0.3, 0.4])
    q = np.array([0.3, 0.5, 0.2])
    row = {"full": p, "local": p, "soft": p, "adjusted": q}
    values = np.ones((3, 6))
    assert alignment([(row | {"adjusted": p}, values)])["changed"] == 0
    out = alignment([(row, values)])
    assert out["learned"][0] == 0 and out["fraction_positive"][0] == 0
    assert out["target"][0] == pytest.approx(0.2)


def test_factorial_interaction_and_missing_pairs():
    x = {
        k: np.array(v)
        for k, v in zip(
            ("control", "cool", "cost", "stock"),
            ([0, 1], [1, 1], [1, 0], [1, 1]),
            strict=True,
        )
    }
    d = cross(x)
    assert d["interaction"].tolist() == [-1, 1]
    assert np.array_equal(d["stock-cool"] - d["cost-control"], d["interaction"])
    with pytest.raises(ValueError, match="unpaired"):
        cross({**x, "cost": x["cost"][:1]})


def test_publish_no_individual_openings():
    from g109_cases import aggregate
    from g109_public import reduce_cases

    row = {
        "name": "x",
        "actions": 3,
        "seed": 13,
        "raw": 0.3,
        "assisted": 0.4,
        "used": False,
        "cap": True,
        "only": False,
    }
    obj = {
        "actor": {},
        "files": {},
        "reps": 3,
        "menus": [row],
        "summary": aggregate([row], {"x": 1}),
    }
    result = reduce_cases(obj)
    assert (
        result["menu_count"] == 1
        and "menus" not in result
        and "seed" not in str(result)
    )
    obj["summary"]["x"]["menus"] = 5
    with pytest.raises(ValueError):
        reduce_cases(obj)
