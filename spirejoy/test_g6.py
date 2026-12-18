"""Exact relation gradients, fallback, deck context and export boundaries."""

import numpy as np
import pytest

import g6_evidence
import g6_run
from g6_fit import head, pack, project
from g6_panel import ARMS, LOCK, PANEL
from g6_run import features, predict, spec, tokens
from kg_rank import rank
from kg_run import EVAL, TRAIN

G = {
    "sources": {"A": [["B", "D"]], "B": [["A", "E"], ["C"], []], "C": [["E"]]},
    "targets": {"1": "B", "2": "A", "3": "C"},
}
O = [(17, 1), (17, 2), (17, 3), (18, 0)]


def test_no_cross_talk():
    assert len(set(PANEL)) == 32
    assert not set(PANEL) & (set(EVAL) | set(TRAIN))
    assert LOCK["arms"] == ARMS
    assert ARMS["internal"] == ARMS["strong"]
    assert ARMS["plain"] == ARMS["inference"]


def test_missing_context_and_dilution(monkeypatch):
    monkeypatch.setattr(g6_run, "graph", lambda: G)
    m = spec("strong")

    def score(deck):
        return predict(tokens(deck, O, 1, m), m)[0]

    assert score(["U"]) == 0
    assert score(["A", "D"]) < score(["A"]) < score(["A", "C"])
    assert score(["A", "C"]) < score(["A", "C", "C"])
    assert features(["A"], "B", G)[1][0][2] == 0.5
    assert features(["A", "C"], "B", G)[1][0][2] == 1
    assert features(["A", "C", "A"], "B", G)[0][0][3] == 0.5
    assert features(["A", "C"], "B", G) != features(["C", "A"], "B", G)
    assert predict(tokens(["A"], [(17, 20), (18, 1)], 1, m), m).tolist() == [0.0, 0.0]
    with pytest.raises(ValueError):
        tokens(["A"], O, 0, m)


def test_gain_rotation_and_symmetry(monkeypatch):
    monkeypatch.setattr(g6_run, "graph", lambda: G)

    def delta(key, act=1, offers=O):
        m = spec(key)
        return predict(tokens(["A", "C"], offers, act, m), m)

    x = delta("strong")
    np.testing.assert_allclose(2 * delta("light"), x)
    np.testing.assert_allclose(3 * delta("strong", 3), x)
    np.testing.assert_allclose(delta("false"), x[[1, 2, 0, 3]])
    np.testing.assert_allclose(
        delta("strong", 1, [O[1], O[0], *O[2:]]), x[[1, 0, 2, 3]]
    )
    assert x[3] == 0


def test_differentiable_replay(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(g6_run, "graph", lambda: G)
    m = spec("strong")
    w = torch.tensor(m["weights"], requires_grad=True)
    rel = [tokens(deck, O, 2, m) for deck in (["A"], ["A", "C", "C"], ["Z"])]
    r = pack(rel, 5)
    expected = np.stack([predict(t, m) for t in rel])
    d = head(w, r)
    np.testing.assert_allclose(d.detach().numpy()[:, :4], expected, atol=1e-6)
    assert (d[:, -1] == 0).all()
    z = torch.tensor([[0.1, -0.1, 0.2, 0.5, -1e7]] * 3, requires_grad=True)
    b = {
        "route": 0,
        "relation": r,
        "kind": torch.tensor([[17, 17, 17, 18, 0]] * 3),
        "legal": z > -1e5,
        "temp": torch.full((3,), 1.5),
    }
    y = project(w, z, b)
    for i in range(3):
        np.testing.assert_allclose(
            y[i, :4].detach(),
            rank(z[i, :4].detach().numpy() * 1.5, expected[i], O, True),
            atol=2e-6,
        )
    torch.testing.assert_close(y.softmax(1)[:, 3], z.softmax(1)[:, 3])
    assert torch.equal(z, project(w, z, {"route": 2}))
    y[:, 0].sum().backward()
    assert torch.isfinite(w.grad).all() and (w.grad.norm(dim=2) > 0).all()
    assert z.grad.norm() > 0


def test_switch_evidence_requires_actual_play(monkeypatch):
    monkeypatch.setattr(g6_evidence, "selected", lambda p: "B")
    monkeypatch.setattr(g6_evidence, "neighbors", lambda: {"B": {"A"}})
    g = {
        "won": True,
        "picks": [(1, 1, O, 0, 1)],
        "kg": [(1, ["A"], [0] * 4, [0, 1, 0, 0])],
        "bosses": {"a": None, "b": None},
        "deck": [("A", 0), ("B", 0)],
    }
    monkeypatch.setattr(g6_evidence, "played", lambda b: ({("A", "B")}, set()))
    row, _ = g6_evidence.outcome(g)
    assert row["used"] and not row["witness"]
    monkeypatch.setattr(g6_evidence, "played", lambda b: ({("A", "B")}, {("A", "B")}))
    row, pairs = g6_evidence.outcome(g)
    assert row["witness"] == row["repeated"] == pairs["A + B"] == 1
    g["deck"].pop()
    assert not g6_evidence.outcome(g)[0]["witness"]
    g["kg"][0][1].append("B")
    assert not g6_evidence.changed(g)[1]


def test_no_relabel_of_auto_actions(monkeypatch):
    import g6_diagnose

    monkeypatch.setattr(
        g6_diagnose, "graph", lambda: {"sources": {"MASTER_PLANNER": [["support"]]}}
    )
    monkeypatch.setattr(g6_diagnose, "selected", lambda p: "MASTER_PLANNER")
    events = [
        ["play", 1, "A", True],
        ["play", 4, "MASTER_PLANNER", False],
        ["discard", 1, "A"],
        ["play", 1, "A", True],
    ]
    run = {
        "won": True,
        "picks": [[1, 2, O, 0, 1]],
        "kg": [(1, ["support"], [], [0, 1, 0, 0])],
        "bosses": {"x": {"events": [(i, (1, 0, 0, x)) for i, x in enumerate(events)]}},
    }
    t = g6_diagnose.planner(run)
    assert (
        t["preceded"] == t["activated"] == t["discards_after"] == t["later_auto"] == 1
    )
    assert not t["unseen_auto"]
    run["bosses"]["x"]["events"].append((5, (2, 1, 0, ["play", 2, "A", True])))
    assert g6_diagnose.planner(run)["unseen_auto"] == 1


def test_first_different_menu_is_selected_without_terminal_info():
    from g6_forks import select

    p = [1, 1, O, 0, 7]
    q = [7, ["A"], [0, 0, 0, 0], [4, 2, 1, 0]]
    g = {"picks": [p], "kg": [q]}
    assert select(g) is None
    g["picks"].append([1, 2, O, 1, 12])
    g["kg"].append([12, ["A"], [0, 3, 0, 0], [4, 2, 1, 0]])
    assert select(g) == (1, [0, 0, 1, 1])
