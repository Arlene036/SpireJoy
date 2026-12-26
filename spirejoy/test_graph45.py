"""Exercise intervention boundaries, public features and paired targets."""

import numpy as np
import pytest

from g45_data import SPLIT, TEST, turn_stats
from g45_features import features
from g45_play import ARMS


def test_disjoint_and_controls():
    spans = [set(range(b, b + n)) for b, n in SPLIT.values()] + [set(TEST)]
    assert len(TEST) == len(set(TEST)) == 1000
    assert sum(map(len, spans)) == len(set.union(*spans))
    assert ARMS["joint45"] == ARMS["off45"]
    assert ARMS["joint45"][:2] == ARMS["turn45"][:2]
    assert ARMS["joint45"][2] == ARMS["draft45"][2]
    assert ARMS["combinedBlind45"][:2] == ARMS["joint45"][:2]


def test_effective_damage_and_end_of_turn():
    def evt(t, e):
        return [0, [t, 0, 0, e]]

    events = [
        evt(2, ["hit", 0, 15, -7, True]),
        evt(2, ["hit", 0, 19, 12, True]),
        evt(2, ["hit", 0, 31, 0, False]),
        evt(2, ["incoming", 4, 11]),
        evt(1, ["incoming", 41, 0]),
    ]
    assert turn_stats(events, 2, True) == [22, 4, 1]
    assert turn_stats(events, 2, False) == [22, 4, 0]
    assert turn_stats([*events, evt(3, ["incoming", 33, 0])], 2, True) == [22, 4, 0]


def fixture():
    return {
        "dtype": 1,
        "cls_tok": np.array([1, 2]),
        "tok_flags": np.zeros(3, int),
        "cls_kind": np.array([1, 2]),
        "cont": np.zeros((3, 210), np.float32),
        "sec": np.arange(3),
    }


def test_public_features_clip_and_distinguish_wasted_block():
    row = fixture()
    data = row["cont"]
    data[0, 39] = 0.2
    data[1, 63:65] = (0.06, 1.0)
    data[2, 17] = 0.8
    data[2, 63] = 65504
    x = features(row, np.array([0.0, -12.0]))
    assert x.shape == (2, 34)
    np.testing.assert_allclose(x[0, -6:], [0.6, 1, 0, 0, 0.5, 0])
    np.testing.assert_allclose(x[1, -6:], [0, 0, 2, 1.2, 0, 1])
    assert x.max() == 6
    row["tok_flags"][2] = 4
    with pytest.raises(ValueError, match="hidden"):
        features(row, np.zeros(2))


def test_graph_only_changes_ten_columns(monkeypatch):
    r = fixture()
    r.update(dtype=10, edge=np.ones((2, 10)), cat=np.zeros((3, 32), int))
    r["sec"][0] = 22
    r["cls_kind"][1] = 18
    monkeypatch.setattr("g45_features.content", lambda: np.zeros((1, 48)))
    a, b = (features(r, np.zeros(2), graph=v) for v in (True, False))
    assert a.shape == (2, 65) and a[1, 1] == 1
    np.testing.assert_array_equal(a[:, :-10], b[:, :-10])
    assert np.all(a[:, -10:] == 1) and np.all(b[:, -10:] == 0)


def test_encounter_targets_and_missing_data():
    pytest.importorskip("torch")
    from g45_train import combat

    r = {"returns": [[[1, 0, 100, 0, 0, 1], [0, 1, 0, 2, 29, 0]]] * 2, "n_classes": 2}
    for mode, q in (
        ("tactical", [0.596, 0.50]),
        ("relative", [0.596, 0.50]),
        ("clear", [1, 0]),
        ("mixed", [0.6, 0.4]),
    ):
        np.testing.assert_allclose(combat(r, mode), [q, q])
    with pytest.raises(ValueError, match="partial"):
        combat({**r, "returns": r["returns"][:1]}, "clear")


def test_absolute_loss_responds_to_previous_margin():
    torch = pytest.importorskip("torch")
    from g45_train import loss

    x = torch.tensor([[0.0, 0.0, 42.0]], requires_grad=True)
    prev = torch.tensor([[-10.0, 4.0, 0.0]])
    mask = torch.tensor([[True, True, False]])
    w = torch.zeros(1, 3, 3)
    w[0, 0, 1] = 1.0
    a = loss(x, prev, mask, w, False)
    assert a > loss(x, prev, mask, w, True)
    assert torch.allclose(a, loss(x + 10, prev - 1, mask, w, False))
    a.backward()
    assert x.grad[0, 0] < 0 < x.grad[0, 1] and x.grad[0, 2] == 0
