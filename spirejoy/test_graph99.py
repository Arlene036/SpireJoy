import numpy as np
import pytest


def test_protocol():
    from g98_play import TEST as previous
    from g99_pilot import DEV
    from g99_play import ARMS, COLD, PAIRS, TEST, settings

    assert len(TEST) == len(set(TEST)) == 1000
    assert not set(TEST).intersection(previous + list(DEV))
    assert all(a in ARMS and b in ARMS for a, b in PAIRS)
    for cold, base in COLD.items():
        assert ARMS[cold] == ARMS[base]
        c, e = settings(cold, "Silent", 0)
        d, f = settings(base, "Silent", 0)
        assert c == d and e == dict(f, SPIRE_FAMILIES60="0.30,1,1")
    assert ARMS["off"].graph == 0 and ARMS["boost"].graph == 4


def test_legal_positions():
    from g99_bank import positions

    r = {
        "actions": [[10, 0, 1], [10, 0, 4], [10, 1, 2], [9, 0, 2]],
        "gates": [[0, 1], [2, 2]],
    }
    assert positions(r, 1) == [1]
    assert positions(r, 2) == [2]
    assert not positions(r, 3)


def test_draft_targets():
    torch = pytest.importorskip("torch")
    from g99_train import target

    y = np.zeros((3, 4, 3))
    y[:, :, 2] = 1
    assert target(y) is None and target(y, True) is None
    y[:, :, 1] = [0.10, 0.13, 0.06, 0.18]
    assert target(y).argmax() == 3
    assert torch.equal(target(y, True), torch.full((4,), 0.25))
    swap = [3, 2, 0, 1]
    assert torch.allclose(target(y[:, swap]), target(y)[swap])
    y[1, 1, 0] = 1
    assert target(y).argmax() == 1
    y[2, 3, 2] = 0
    assert target(y) is None
    with pytest.raises(ValueError):
        target(y[:1])


def test_no_advantage_for_constant_stopping():
    pytest.importorskip("torch")
    from g99_probes import discrimination, skip_value

    gap = [0.1, -0.2, 0.01]
    assert abs(discrimination([0.4, 0.4, 0.4], gap).mean()) < 1e-9
    assert discrimination([0.9, 0.1, 0.5], gap).mean() > 0
    assert discrimination([0.1, 0.9, 0.5], gap).mean() < 0
    y = np.zeros((3, 3, 3))
    y[:, :, 2] = 1
    y[:, :, 1] = [0.3, 0.2, 0.1]
    r = {"cls_kind": [17, 18, 17], "returns": y}
    assert np.allclose(skip_value(r)[1], 0)
    y[:, 1, 0] = 1
    assert np.allclose(skip_value(r)[1], 0.5)
    assert skip_value(dict(r, cls_kind=[17, 17, 17])) is None


def test_teacher_only():
    torch = pytest.importorskip("torch")
    from g99_train import cooled

    raw = torch.zeros(1, 4, requires_grad=True)
    t = torch.tensor([[1.0, 2.0, 0.1, 90.0]], requires_grad=True)
    mask = torch.tensor([[True, True, True, False]])
    kind = torch.tensor([[1, 2, 5, 0]])
    original = t.detach().clone()
    x, y, n = cooled(raw, t, mask, kind)
    (x + y).backward()
    assert t.grad is None and torch.equal(original, t) and n == 1
    assert raw.grad[0, 1] < 0 and raw.grad[0, 3] == 0
