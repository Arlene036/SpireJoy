"""Do not let a deployment intervention silently become a training label."""

from pathlib import Path

import numpy as np
import pytest


def test_modes_are_separable():
    from g90_mix import BIN, MODES, configure

    assert len(set(MODES.values())) == 4
    for key, v in MODES.items():
        c = [Path("old"), Path("w")]
        e = {"SPIRE_BLIND51": "3,4,30,110,130,150,33,4", "SPIRE_EXTRA54": "65"}
        configure(c, e, key)
        assert c == [BIN, Path("w")]
        assert e["SPIRE_BLIND51"] == f"3,4,30,110,130,150,{v},4"
        e["SPIRE_EXTRA54"] = "35"
        with pytest.raises(ValueError):
            configure(c, e, key)


def test_pair_design():
    from g90_picks import PAIRS
    from g90_play import ARMS, TEST

    assert len(TEST) == len(set(TEST)) == 1000
    assert {k for a in PAIRS for k in a} == set(ARMS)
    for key in ("prior", "prior_long", "prior_soft", "prior_both"):
        assert ARMS[key].arm == "prior"
    for a, b in (
        ("matched", "full"),
        ("binary", "old"),
        ("prior_long", "long"),
        ("prior_both", "full"),
        ("prior_net", "net"),
    ):
        assert ARMS[a]._replace(arm=ARMS[b].arm) == ARMS[b]
    assert ARMS["off"]._replace(graph=1) == ARMS["full"]
    assert ARMS["boost"]._replace(graph=1) == ARMS["full"]


def test_blinded_aggregate_before_offset():
    from g56_policy import offset

    table = [[-108, -36, 0], [0, -36, -108], [-72, 0, -72]]
    np.testing.assert_allclose(offset(table), [-3, 0, -3])
    assert np.isfinite(offset([[0, -108]] * 3)).all()
    assert offset([[0, -108]] * 3)[1] == -9


def test_target_averaging_not_oracle():
    pytest.importorskip("torch")
    from g90_recheck import effect

    x = effect(
        np.array([1, 1, 0, 0], bool),
        np.array([0.2, 0.4, 0.1, 0.3]),
        np.array([[1, 0], [0, 1], [1, 1], [0, 0]]),
    )
    np.testing.assert_allclose(x["play"], [0.5, 0.5])
    np.testing.assert_allclose(x["rest"], [0.25, 0.25])
    np.testing.assert_allclose(x["difference"], [0.25, 0.25])


def test_no_training_targets_from_diagnostics():
    import ast

    for name in ("train", "play", "mix"):
        source = Path("g90_" + name + ".py").read_text()
        imports = {
            n.module
            for n in ast.walk(ast.parse(source))
            if isinstance(n, ast.ImportFrom)
        }
        assert not imports.intersection(
            {"g90_cases", "g90_recheck", "g90_picks", "g90_transfer", "g90_proof"}
        )
        for term in (
            "MASTER_PLANNER",
            "CORROSIVE_WAVE",
            "THRASH",
            "JUGGLING",
            "community",
        ):
            assert term not in source


def test_crossfit_removes_factual_advantage():
    pytest.importorskip("torch")
    from g90_credit import estimate

    y = np.zeros((4, 2, 6))
    y[:2, 0, 1] = 1
    y[2:, 1, 1] = 1
    held, fit = estimate(y)
    assert fit[1] == pytest.approx(1 / 6)
    assert held[1, 1] == pytest.approx(-0.5)
    assert held[0, 1] == 0
    with pytest.raises(ValueError):
        estimate(y[:3])
    y[:, 0, 1] = 1
    y[:, 1, 1] = 0
    held, fit = estimate(y)
    assert fit[1] == held[1, 1] == 0.5


def test_regret_maps_and_disabled_search():
    from g90_mix import configure

    cmd = ["runner", "b", "c"]
    env = {"SPIRE_BLIND51": "0,4,30,110,130,150,33,4", "SPIRE_EXTRA54": "65"}
    configure(cmd, env, "both")
    assert env["SPIRE_BLIND51"].split(",")[0] == "0"
    assert cmd[1:] == ["b", "c"]


def test_counterfactual_graph_log_odds_use_current_controls():
    pytest.importorskip("torch")
    from g90_conflict import RAW, T, measurements

    p = {key: np.array([0.5, 0.5]) for key in RAW}
    bias = np.array([0.0, 0.2])
    for key, weight in (("full", 1), ("boost", 4)):
        weights = np.exp(weight * bias / T)
        p[key] = weights / weights.sum()
    observed = measurements(bias, np.array([[1.0, 0.0], [0.0, 1.0]]), p)
    assert observed["full_changed"] == 1 and observed["stable"] == 0
    assert observed["full_prior"] == observed["full_long"] == 0
    p["boost"] = p["full"]
    with pytest.raises(ValueError, match="log odds"):
        measurements(bias, np.zeros((2, 2)), p)
