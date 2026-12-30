"""Synthetic graph, survival and held-suffix checks. No saved games required."""

import numpy as np
import pytest

from g93_play import ARMS, TEST
from g93_rescue import held_scores, summarize


def streams(*values, won=0, acts=0):
    return {
        "streams": [
            {
                "next_clear": None if v is None else int(v > 0),
                "won": won,
                "acts": acts,
                "local": v,
            }
            for v in values
        ]
    }


def test_graph_crossover():
    assert len(TEST) == len(set(TEST)) == 1000
    for k, off in (
        ("enabled", "unplug"),
        ("practice", "practice_off"),
        ("full", "off"),
    ):
        assert ARMS[k].graph == 1
        assert ARMS[k]._replace(graph=0) == ARMS[off]


def test_held_tie_and_not_chosen_on_test():
    outcomes = np.zeros((3, 2, 4))
    outcomes[0, 0, 0] = 1
    outcomes[1:, 1, 0] = 1
    original, uniform, selected = held_scores(outcomes, 0)
    assert original[0] == pytest.approx(1 / 3)
    assert uniform[0] == 0.5
    assert selected[0] == pytest.approx(1 / 3)
    outcomes[1, 0, 1] = np.nan
    with pytest.raises(ValueError):
        held_scores(outcomes, 0)


def test_unknown_forks_are_distinct():
    out = summarize([{"status": k} for k in ("censored", "outside", "no_menu")])
    assert "held" not in out and out["actions"] == 0
    assert len(out["status"]) == 3


def test_exclude_factual_and_incomplete():
    pytest.importorskip("torch")
    from g93_survival import preference

    x = streams(1, 0, 0, 0)
    y = streams(0, 0, 0, 0)
    assert preference([x, y], 1) == (None, 3)
    assert preference([x, streams(0, 1, None, None)], 2) == (None, 1)
    w, n = preference([x, streams(0, 1, 1, None)], 2)
    assert n == 2 and w.tolist() == [[0, 0], [1, 0]]
    assert preference([x, streams(0, 1, 0, 0)], 1) == (None, 3)
    with pytest.raises(ValueError):
        preference([x, streams(0, 0, 0)], 3)


def test_act_three_win_and_paired_support():
    pytest.importorskip("torch")
    from g93_survival import preference

    x = streams(0, 1, 1, 1, acts=2)
    y = streams(0, 1, 1, 1, won=1, acts=2)
    assert preference([x, y], 2) == (None, 3)
    assert preference([x, y], 3)[0][1, 0] == 1
    z = streams(0, 1, 1, 1, acts=1)
    assert preference([x, z], 2)[0][0, 1] == 1
    assert preference([streams(0, 1, 0, 0), streams(1, 0, 1 / 3, 1 / 3)], 1) == (
        None,
        3,
    )
    assert preference([x, x, y], 3)[0].sum() == 1


def test_survival_includes_skip_and_gradients():
    torch = pytest.importorskip("torch")
    from g86_policy import pair_loss
    from g93_survival import evidence

    row = {
        "n_classes": 2,
        "dtype": 10,
        "cls_kind": [17, 18],
        "edge": [[9], [0]],
        "branches": [streams(0, 0, 0, 0), streams(0, 1, 1, 1)],
    }
    meta = {"hero": "test", "outcomes": {"act": 1}}
    [(item, w)], _ = evidence([(meta, [row])])
    assert "edge" not in item and "branches" not in item
    z = torch.zeros(1, 2, requires_grad=True)
    pair_loss(z, w[None]).backward()
    assert z.grad[0, 1] < 0 < z.grad[0, 0]
    row["n_classes"] = 3
    with pytest.raises(ValueError):
        evidence([(meta, [row])])


def test_zero_graph_and_control():
    torch = pytest.importorskip("torch")
    from g92_policy import losses
    from g93_train import plain, without_edges

    edges = np.ones((3, 10))
    _, (a, b) = without_edges(
        ({}, [{"dtype": 10, "edge": edges}, {"dtype": 1, "edge": edges}])
    )
    assert not a["edge"].any() and b["edge"].all()
    args = (
        torch.tensor([[1.0, 2.0, 3.0]]),
        torch.tensor([[3.0, 1.0, 2.0]]),
        torch.ones(1, 3, dtype=torch.bool),
        torch.tensor([[1, 2, 3]]),
    )
    base, cond, n = losses(*args)
    ctrl, extra, m = plain(*args)
    assert ctrl == base and cond > 0 and extra == 0 and n == m


def test_context_does_not_count_the_rest_of_the_deck():
    pytest.importorskip("torch")
    from g93_report import conditional_graph

    options = [[17, 4], [17, 5], [18, 0]]
    vocab = {4: ("card", "SOURCE_CARD"), 5: ("card", "NEUTRAL")}
    graph = {
        "targets": {"4": "SOURCE_CARD"},
        "sources": {"SOURCE_CARD": [["LINKED", "ALSO"], ["ANOTHER"]]},
    }
    edges = np.zeros((3, 10))
    edges[0, 4] = 0.5
    record = {
        "picks": [(1, 3, options, 2, 9)],
        "context57": [
            (9, ["LINKED", "ALSO", "NEITHER", "ANOTHER"], None, [0, 0, 0], edges, None)
        ],
    }
    out = conditional_graph([record], ["SOURCE", "NEUTRAL"], vocab, graph)
    x = out["SOURCE"]["2"]
    assert x["menus"] == 1 and x["selected"] == 0
    assert x["mass_off"] < x["mass_on"] < x["mass_boost"]
    assert out["NEUTRAL"]["unmapped"]["menus"] == 1
    edges[0, 4] = 0
    with pytest.raises(ValueError, match="support drift"):
        conditional_graph([record], ["SOURCE"], vocab, graph)


def test_conflict_is_menu_weighted_and_missing_is_unknown():
    pytest.importorskip("torch")
    from g93_report import concordance

    left = [0, 0.1, 1, 0, 0, 1]
    right = [0, 0.8, 0, 0, 0, 0]
    m = {"hero": "test", "act": 1, "values": [left, right] * 4, "options": 2}
    c = {"missing": 0}
    b = {"survival": {"counts": {"test/1": c}}, "outcomes": [m]}
    t = concordance([b])["test/1"]
    assert t["conflict"] == 1 and t["aligned"] == 0 and t["gap"] == pytest.approx(-0.35)
    c["missing"] = 1
    assert concordance([b])["test/1"] == {"unknown": 1}
