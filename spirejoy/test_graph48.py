import numpy as np
import pytest

from g47_eval import PRIMARY, REPLICATION
from g48_data import SPLIT, TEST, labels
from g48_features import option
from g48_followup import EXTRA
from g48_play import ARMS


def test_experiments():
    groups = [set(s) for s in [TEST, EXTRA, PRIMARY, REPLICATION]]
    assert all(len(s) == 1000 for s in groups)
    groups += [set(range(x, x + n)) for x, n in SPLIT.values()]
    assert len(set.union(*groups)) == sum(map(len, groups))
    for arm in ("off48", "heavy48", "noGate48", "near48", "cold48"):
        assert sum(a != b for a, b in zip(ARMS[arm], ARMS["joint48"], strict=True)) == 1
    assert ARMS["heavy48"][4] == 4 and ARMS["off48"][4] == 0


def test_factual_and_alignment():
    row = {"index": 3, "n_classes": 2, "dtype": 9, "a": 1}
    g = {"bosses": {}, "floor": 5, "deck": [], "won": False}
    actions = [(0, 1), (1, 0), (1, 1), (2, 0), (2, 1)]
    forks = [{**g, "fork": [3, 1, t, a, 2, None]} for t, a in actions]
    with pytest.raises(ValueError, match="incomplete"):
        labels(g, forks[:-1], [row])
    with pytest.raises(ValueError, match="unmatched"):
        labels(g, list(reversed(forks)), [row])
    with pytest.raises(ValueError, match="mismatched"):
        labels({**g, "floor": 2}, list(forks), [row])
    with pytest.raises(ValueError, match="censored"):
        labels(g, [{**forks[0], "cap": True}, *forks[1:]], [row])


@pytest.mark.parametrize(("dtype", "size"), [(1, 48), (9, 43), (15, 43)])
def test_exchangeable_and_public(dtype, size):
    r = {
        "dtype": dtype,
        "cls_tok": np.arange(1, 4),
        "cls_kind": np.array([1, 2, 4]),
        "tok_flags": np.zeros(4, int),
        "logits": np.array([0.3, -0.2, 0.1]),
        "sec": np.array([0 if dtype == 1 else 22, 3, 3, 3]),
        "cat": np.zeros((4, 32), int),
        "cont": np.random.default_rng(1).random((4, 210)),
    }
    x = option(r)
    assert x.shape == (3, size) and np.isfinite(x).all()
    order = [2, 0, 1]
    for k in ("cls_tok", "cls_kind", "logits"):
        r[k] = r[k][order]
    np.testing.assert_allclose(x[order], option(r))
    r["tok_flags"][1] = 4
    with pytest.raises(ValueError):
        option(r)


def test_take_expected_value():
    pytest.importorskip("torch")
    from g48_gate import example

    r = {
        "kind": 10,
        "n_classes": 3,
        "cls_kind": np.array([17, 17, 18]),
        "edge": np.zeros((3, 10)),
        "new": np.array([[[0, 0.6, 0, 0], [0, 0.1, 0, 0], [0, 0.5, 0, 0]]] * 4),
        "sec": np.array([22]),
        "tok_flags": np.array([0]),
        "cont": np.zeros((1, 210)),
    }
    x, y = example(r, np.array([5.0, 0.0, 0.0]))
    assert len(x) == 38 and y > 0
    assert example(r, np.array([0.0, 5.0, 0.0]))[1] < 0
    r["cls_kind"][2] = 17
    assert example(r, np.zeros(3)) is None


def test_targets():
    pytest.importorskip("torch")
    from g33_fixed import prob
    from g48_train import comparisons, utility
    from g48_trust import target

    v = np.zeros((2, 2, 7))
    z = np.array([0.5, -0.1])
    r = {"returns": v, "dtype": 1, "n_classes": 2, "logits": z}
    np.testing.assert_allclose(target(r), prob(z))
    v[:, 1, 3] = 1
    assert target(r)[1] > prob(z)[1]
    assert comparisons(utility(r, "long")).sum() > 0
    assert comparisons(utility(r, "short")).sum() == 0
    v[0, 0, 3] = 2
    assert comparisons(utility(r, "long")).sum() == 0
    v[0, 0, 2] = np.nan
    with pytest.raises(ValueError):
        utility(r, "long")
