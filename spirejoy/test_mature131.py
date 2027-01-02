"""Scratch 131 intervention and event accounting contracts."""

import numpy as np
import pytest

from g131_events import summarize
from g131_open import SPLITS, TEST, locate, old


def test_split_isolation():
    new = [*SPLITS["train"], *SPLITS["hold"], *TEST]
    assert len(new) == len(set(new)) == 1536 + 384 + 1000
    assert min(new) > max(old.TEST)


def test_locate_second_act_only_independent_of_clear_flag():
    g = {
        "gates54": [[0, 2, 17, 0, "monster"], [1, 2, 17, None, None]],
        "picks": [[1, 1, [1, 2], 1, 0], [2, 17, [1, 2], 1, 1]],
        "trace54": [[1, 0, 2], [10, 1, 2]],
        "probes51": [[0, 0, 3, 1, 2]],
        "bosses": {
            "0": {
                "act": 2,
                "boss": None,
                "room": "monster",
                "original": [1, 20],
                "zones": [],
                "cleared": True,
            }
        },
    }
    observed = list(locate(g, 42))
    assert [v[:3] for v in observed] == [("combat", 0, 0), ("draft", 1, 1)]
    g["bosses"]["0"]["cleared"] = False
    g["trace54"][0][1] = 1
    assert list(locate(g, 42)) == observed
    g["bosses"]["0"]["room"] = "boss"
    assert [v[0] for v in locate(g, 42)] == ["draft"]


def test_no_success_credited_across_missing_or_lost_battle():
    win = (2, "monster", True, True, True)
    loss = (2, "elite", False, True, True)
    miss = (2, "elite", True, False, False)
    a = summarize([win, miss, win])
    assert a["second_theme_twice"] == 0
    b = summarize([win, loss])
    assert b["second_energy_twice"] == 1 and b["second_theme_two_wins"] == 0
    c = summarize([(1, "boss", True, True, True), win])
    assert c["all_theme_two_wins"] == 1 and c["second_theme_two_wins"] == 0
    assert summarize([win, win])["second_energy_two_wins"] == 1


def test_actor_balancing_and_consistent_streams():
    pytest.importorskip("torch")
    from g131_train import select, utility

    raw = np.zeros((2, 4, 5, 8))
    raw[..., 0] = 1
    raw[1, ..., 4] = 1
    raw[..., 6:] = 1
    q = utility(raw)
    assert np.allclose(q[..., 0], 0.3)
    for seed in (0, 1):
        solo, mixed = select(q, seed)
        assert np.allclose(solo[..., 1], 0)
        for j in range(4):
            assert np.array_equal(mixed[j], q[(j + seed) % 2, j])
        assert np.allclose(mixed.reshape(2, 2, 5, 2).mean(1)[..., 1], 0.2)
    for bad in (raw[:, 1:], raw[0], raw * np.nan):
        with pytest.raises(ValueError):
            utility(bad)


def test_tie_breaks_never_get_credit_from_their_selection_streams():
    from g131_ties import contrast

    v = np.zeros((2, 4, 2, 8))
    v[..., 0] = 1
    v[..., 3] = 0.5
    assert contrast(v)["halves"] == 0
    v[:, :2, 0, 3] = 1
    v[:, 2:, 1, 3] = 1
    x = contrast(v)
    assert x["halves"] == 2 and x["values"][0] > 0 and x["values"][2] < 0
    assert x["values"][1] == 0
    v[:, :, 1, 0] = 0
    assert contrast(v)["halves"] == 0
