"""Holdout, arithmetic, action identity and update scope invariants."""

from copy import deepcopy

import numpy as np
import pytest

from g115_play import TEST as PREVIOUS
from g116_consistency import held
from g116_decisions import SIZE, START
from g116_eval import ARMS, TEST, folder, settings
from g116_receipts import repeated_plays


def test_holdout_and_sensitivity():
    assert len(set(TEST)) == len(TEST) == 1000
    assert not set(TEST).intersection([*PREVIOUS, *range(START, START + SIZE)])
    assert folder(ARMS["noorder"]) != folder(ARMS["control"])
    for h in ["Ironclad", "Silent"]:
        a, x = settings("control", h, TEST[0])
        b, y = settings("noorder", h, TEST[0])
        assert [str(t).replace(str(folder(ARMS["control"])), "actor") for t in a] == [
            str(t).replace(str(folder(ARMS["noorder"])), "actor") for t in b
        ]
        assert all(
            x[k] == y[k] for k in x if k.startswith("SPIRE_") and k != "SPIRE_RELATION"
        )


def test_support_and_copy_are_distinct():
    events = [
        [i, [1, 0, 0, e]]
        for i, e in enumerate(
            [
                ["play", 1, 12],
                ["hit"],
                ["hit"],
                ["play", 2, 12],
                ["hit"],
                ["play", 1, 12],
                ["hit"],
            ]
        )
    ]
    g = {
        "ledger": [(1, 0, 3), (2, 0, 3), (4, 3, 2)],
        "nodes": {0: 1, 3: 2},
        "parents": {0: [], 3: []},
    }
    first = repeated_plays(events, g)
    assert first["multi_hit_turns"] == first["name_only_turns"] == 1
    assert first["same_instance_turns"] == 0
    g["nodes"][5] = 1
    g["parents"][5] = [0]
    g["ledger"].append((6, 5, 2))
    second = repeated_plays(events, g)
    assert second["repeat_hit_turns"] == 1 and second["linked_repeat_hit_turns"] == 0
    g["parents"][5] = [3]
    assert repeated_plays(events, g)["linked_repeat_hit_turns"] == 1
    events[5][1][0] = 2
    assert repeated_plays(events, g)["same_instance_turns"] == 0


def test_return_comparison_respects_ties():
    y = np.array([[[0, 0.6, 0.5, 0.25, 0], [0, 0.2, 0.5, 0.25, 1]]] * 2)
    r = held(y)
    assert r["focus"]["agreement"] == 0.5
    assert r["mean"]["agreement"] == 1
    assert r["focus"]["held_j"] == 0
    y[0, 0, 3] = 1
    with pytest.raises(ValueError):
        held(y)


def test_no_silent_leak_from_private_phase():
    pytest.importorskip("torch")
    from g116_proof import HEROES, drift_summary

    p = {
        k: {
            h: {"skip": [0.4, 0.4], "tv": [0.0, 0.0], "flips": [0, 0], "n": 160}
            for h in HEROES
        }
        for k in ("entry", "joint", "live", "archive")
    }
    rows = [{"transfer": {"probe": p}}]
    assert drift_summary("full", rows)["Silent"]["net"]["exit"] == 0.4
    changed = deepcopy(rows)
    changed[0]["transfer"]["probe"]["live"]["Silent"]["tv"][0] = 0.001
    with pytest.raises(ValueError):
        drift_summary("full", changed)
    drift_summary("local", changed)
    changed[0]["transfer"]["probe"]["archive"]["Silent"]["tv"][0] = 0.001
    drift_summary("noorder", changed)
    with pytest.raises(ValueError):
        drift_summary("local", changed)


def test_drift_distinguishes_raw_and_graph_probabilities():
    torch = pytest.importorskip("torch")
    from g116_train import compare

    a = torch.tensor([[0.25, 0.75], [0.85, 0.15]])
    m = torch.tensor([False, True])
    d = compare({"h": [(a, m)]}, {"h": [(a.flip(0), m)]})["h"]
    assert d["flips"] == [1, 1] and d["tv"] == pytest.approx([0.6, 0.6])
    assert d["skip"] == pytest.approx([0.15, 0.75])


def test_stop_compares_to_actual_card_policy():
    from g116_consistency import stop_diagnostic

    y = np.zeros((2, 3, 5))
    y[:, :, 3] = [0.0, 0.3, 0.4]
    d = stop_diagnostic({"stop": 1, "p": [[0, 0.1, 0.9]] * 3, "outcomes": y})
    assert d["vs_uniform"] == pytest.approx(0.1)
    assert d["vs_policy"] == pytest.approx(-0.1)
    assert d["clear_take"] == d["label_flips"] == 1
    assert d["held_gain"] == pytest.approx(0.01)
    y[1, 1, 3] = 0.5
    d = stop_diagnostic({"stop": 1, "p": [[0, 0.1, 0.9]] * 3, "outcomes": y})
    assert d["reversed"] == 1 and d["held_gain"] < 0


def test_roc_resamples_menus_with_shared_candidates():
    pytest.importorskip("torch")
    from g116_audit import bootstrap

    gaps = np.array([[1, 1], [2, 2], [-1, -1], [-1, 1], [-2, -2]])
    p = np.array([0.8, 0.7, 0.2, 0.95, 0.05])
    out = bootstrap(gaps, np.array([4, 3, 4, 3, 3]), {"control": p, "other": 1 - p})
    assert out["positive"] == out["negative"] == 2
    assert out["actors"]["other"]["difference"] == [-1.0] * 3


def test_graph_sensitivity_counts_each_contrast_separately():
    from g116_consistency import sensitivity

    out = sensitivity([[0.55, 0.35, 0.10], [0.2, 0.7, 0.10], [0.01, 0.89, 0.10]])
    assert out["full-off"]["changed"] == 1
    assert out["boost-full"]["changed"] == 0
    assert np.isclose(out["boost-full"]["tv"], 0.19)
    assert np.isclose(out["full-off"]["peak_delta"], 0.15)
