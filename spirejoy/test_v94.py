from types import SimpleNamespace

import numpy as np
import pytest


def test_build_trace_recovers_terminal_outcomes_without_changing_combat():
    torch = pytest.importorskip("torch")
    from v9_train import targets

    # Each critic reads one stored feature. Episodes include combat endings,
    # Build endings and a pure combat branch with no Build row.
    def head(index):
        return lambda h: h[:, index]

    model = SimpleNamespace(values=[head(0), head(0)], joy=[head(1), head(1)])
    data = np.zeros(11, dtype=[("tower", "<u4"), ("h", "<f4", 2)])
    data["tower"] = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1]
    data["h"] = torch.linspace(0.1, 0.9, 22).numpy().reshape(-1, 2)
    episodes = [(0, 6, 1.0, 0.6, None), (6, 9, 0.0, 0.0, 0), (9, 11, 1.0, 0.25, 0)]
    y, ad = targets(model, data, episodes, lam=1.0)
    old, prev = targets(model, data, episodes)
    combat = data["tower"].astype(bool)
    np.testing.assert_allclose(y[~combat], [[1, 0.6]] * 3 + [[0, 0]] * 2, atol=1e-12)
    np.testing.assert_array_equal(y[combat], old[combat])
    np.testing.assert_array_equal(ad[combat], prev[combat])
    np.testing.assert_allclose(y - ad, data["h"], atol=1e-12)
    assert old[0, 0] != y[0, 0]
    np.testing.assert_allclose(y[-1], [1.0, 0.25])
