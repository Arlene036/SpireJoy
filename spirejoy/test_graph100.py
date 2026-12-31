import numpy as np
import pytest


def test_protocol():
    from g99_play import TEST as previous
    from g100_play import ARMS, COLD, PAIRS, TEST, settings

    assert len(TEST) == len(set(TEST)) == 1000
    assert not set(TEST).intersection(previous + list(range(243100000, 243100080)))
    assert all(a in ARMS and b in ARMS for a, b in PAIRS)
    for cold, base in COLD.items():
        assert ARMS[cold] == ARMS[base]
        c, e = settings(cold, "Silent", 0)
        d, f = settings(base, "Silent", 0)
        if cold.startswith("short"):
            assert f["SPIRE_EXTRA54"] == "65"
            f["SPIRE_EXTRA54"] = "40"
        assert c == d and e == dict(f, SPIRE_FAMILIES60="0.30,1,1")
    assert ARMS["off"].graph == 0 and ARMS["boost"].graph == 4


def test_battle_label_uses_correct_suffix(monkeypatch):
    import g100_bank as b

    monkeypatch.setattr(b, "evaluate", lambda *a, **kw: {"joy": 0.3})
    monkeypatch.setattr(b, "window", lambda *a: 1)
    monkeypatch.setattr(b, "credit", lambda x, limit: (x["value"],))
    monkeypatch.setattr(b, "scalar", lambda x: x)
    g = {
        "won": 0,
        "bosses": {
            str(i): {"cleared": v, "value": i / 4} for i, v in enumerate((1, 1, 1, 0))
        },
    }
    assert b.labels(g, 1) == [0, 0.3, 1, 1, 0, 0.5, 1]
    assert b.labels(g, 2) == [0, 0.3, 1, 0, 0, 0.625, 1]
    assert b.labels(dict(g, cap=["turns"]), 3)[-1] == 0
    g["bosses"]["3"]["cleared"] = 1
    assert b.labels(dict(g, won=1), 3)[2:5] == [1, 1, 1]


def test_abstain_and_require_consensus():
    torch = pytest.importorskip("torch")
    from g100_train import utilities, weights

    y = np.zeros((3, 3, 7))
    y[:, :, 6] = 1
    y[:, 0, 2:5] = 1
    y[:, 1, 2] = 1
    assert not weights(utilities(y, "terminal")).any()
    q = weights(utilities(y, "soon"))
    assert q[0, 2] > 0 and q[0, 1] == 0
    q = weights(utilities(y, "full"))
    assert q[0, 1] > 0 and not q.tril().any()
    p = [2, 0, 1]
    assert torch.equal(q[p][:, p], weights(utilities(y[:, p], "full")))
    assert not weights(np.array([[0.2, 0.1], [0.2, 0.1], [0, 1.0]])).any()
    assert not weights(np.array([[0.001, 0], [0.001, 0], [0.1, 0]])).any()
    y[0, 1, 6] = 0
    assert utilities(y, "full") is None
    y[0, 1, 6] = 1
    y[0, 1, 4] = 1
    with pytest.raises(ValueError):
        utilities(y, "full")


def test_padded_and_tied_actions_do_not_receive_gradient():
    torch = pytest.importorskip("torch")
    from g100_train import rank_loss

    z = torch.tensor([[0.0, 1.0, 10.0], [1.0, 2.0, 3.0]], requires_grad=True)
    q = [torch.tensor([[0.0, 1.0], [0.0, 0.0]]), torch.zeros((3, 3))]
    rank_loss(z, q).backward()
    assert z.grad[0, 0] < 0 < z.grad[0, 1]
    assert not z.grad[1].any() and z.grad[0, 2] == 0
    assert rank_loss(z.detach() + 7, q) == rank_loss(z.detach(), q)
