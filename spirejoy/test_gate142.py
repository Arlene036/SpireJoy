"""Invariants of the paired graph calibration."""

import numpy as np
import pytest

import g142_gate as gate


def menu():
    z = np.array([0.5, 0.1, 0.3, -0.8])
    e = np.zeros((4, 10))
    e[1, 0] = 0.75
    e[2, 4] = 0.34
    cards = np.array([1, 1, 1, 0], dtype=bool)
    return z, e, cards


def test_mass_and_permutation():
    z, e, c = menu()
    perm = [3, 2, 0, 1]
    base = gate.project(z, e, c, 1)
    np.testing.assert_allclose(gate.probabilities(z, e, c, np.zeros(13)), base)
    for w in [np.arange(13) * 0.1, np.full(13, -20.0), np.full(13, 20.0)]:
        p = gate.probabilities(z, e, c, w)
        assert p.sum() == pytest.approx(1)
        assert p[-1] == base[-1]
        assert p[c].sum() == pytest.approx(base[c].sum())
        np.testing.assert_allclose(
            gate.probabilities(z[perm], e[perm], c[perm], w), p[perm]
        )
        np.testing.assert_allclose(
            gate.probabilities(z, e * 0, c, w), gate.project(z, e, c, 0)
        )
        assert np.all((gate.scale(z, e, c, w) >= 0) & (gate.scale(z, e, c, w) <= 2))


def test_context_can_change_top():
    z, e, c = menu()
    w = np.zeros(13)
    w[5] = 10
    w[-1] = -5
    assert gate.probabilities(z, e, c, w).argmax() == 0
    e[1, 5] = 1
    assert gate.probabilities(z, e, c, w).argmax() == 1
    e[-1, 0] = 1
    with pytest.raises(ValueError):
        gate.features(z, e, c)


def test_empty():
    z, e, c = menu()
    np.testing.assert_allclose(
        gate.probabilities(z, e * 0, c & False, np.ones(13)),
        gate.project(z, e, c & False, 0),
    )
    with pytest.raises(ValueError):
        gate.scale(z, e, c, [1, 2])


def test_cross_runtime():
    torch = pytest.importorskip("torch")
    from g142_audit import gated

    z, e, c = menu()
    w = np.linspace(-1.0, 1.0, 13)
    p = gated(*(torch.tensor(x)[None] for x in [z, e, c, e @ gate.W]), torch.tensor(w))
    np.testing.assert_allclose(
        p.softmax(1)[0].numpy(), gate.probabilities(z, e, c, w), rtol=1e-6
    )


def test_fit_local_returns():
    pytest.importorskip("torch")
    import g142_train as fit

    z, e, c = menu()
    rows = []
    for i, h in enumerate(fit.HEROES):
        x = e.copy()
        x[1, 5] = i
        rows.append(
            {
                "key": (h, 0),
                "edge": x,
                "cards": c,
                "z": z,
                "discount": np.array([1 - i, i, 0, 0]),
            }
        )
    batch = fit.tensors(rows)
    scalar, h0 = fit.calibrate(batch, False)
    trained, h1 = fit.calibrate(batch, True)
    assert not any(scalar[:-1])
    assert h1[-1]["conditional"] > h0[-1]["conditional"] + 0.1
    assert trained[5] > 0


def test_earlier_hits_and_repeated_hits_do_not_count():
    from g142_sequence import after

    levels = [1, 1, 2, 2, 2, 1]
    assert after(levels, 0, [1, 2, 5]) == {"rose": 1, "later": 0, "twice": 0}
    assert after(levels, 0, [2, 3, 3])["twice"] == 0
    assert after(levels, 0, [3, 4])["twice"] == 1
    assert after(levels, 2, [3, 4]) == {}


def test_independent_preferences():
    pytest.importorskip("torch")
    from g142_noise import analyze

    _z, edge, cards = menu()
    x = np.array([0.5, 0.8, 0.6, 1.0])
    y = np.array([0.75, 0.5, 0.65, 1.0])
    r = analyze(
        [
            {
                "key": ("Ironclad", 1),
                "original": x,
                "discount": y,
                "cards": cards,
                "edge": edge,
            }
        ]
    )
    assert r["strong"]["stats"]["matched"][0] == 0
    assert r["maxima"]["stats"]["match"][0] == 0
    assert r["all"]["stats"]["later"][0] < 0
