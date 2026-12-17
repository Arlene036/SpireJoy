import numpy as np
import pytest

from axis_rollout import OPENINGS
from axis_trial import DEV
from prism_collect import TRAIN
from relay_cache import paths
from relay_data import centered
from relay_fit import ARMS
from v9_collect import TEST


def test_fresh_sample_and_objective_contract():
    assert set(OPENINGS).isdisjoint((*TRAIN, *DEV, *TEST))
    assert ARMS["relay"] == ("binary", 1)
    assert ARMS["binary"] == ("binary", 0)
    assert ARMS["continued"] == ("span", 1)
    assert (
        paths("binary", "Silent", OPENINGS[0])[1]
        != paths("span", "Silent", OPENINGS[0])[1]
    )
    with pytest.raises(ValueError):
        paths("binary", "Silent", TEST[0])


def test_equal_hero_mass_and_no_mixed_baselines():
    rng = np.random.default_rng(333)
    data = np.array(
        [
            (route, hero, fold)
            for route in range(3)
            for hero in range(2)
            for fold in range(4)
            for _ in range(hero + 2)
        ]
    )
    x = {
        "route": data[:, 0],
        "hero": data[:, 1],
        "fold": data[:, 2],
        "state": rng.normal(size=(len(data), 5)),
        "target": rng.random((len(data), 2)),
    }
    adv, weight = centered(x)
    for k in range(3):
        for hero in range(2):
            m = (x["route"] == k) & (x["hero"] == hero)
            assert weight[m].sum() == pytest.approx(0.5)
            np.testing.assert_allclose(np.mean(adv[m] ** 2, axis=0), 1)
    affected = (data[:, 0] == 1) & (data[:, 1] == 0)
    x["target"][affected, 1] = 0
    after, _ = centered(x)
    np.testing.assert_allclose(adv[:, 0], after[:, 0])
    np.testing.assert_allclose(adv[~affected], after[~affected])
    assert not after[affected, 1].any()
    x["route"][affected] = 0
    with pytest.raises(ValueError):
        centered(x)
