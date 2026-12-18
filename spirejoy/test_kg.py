"""Regression checks for graph exposure, legal policy replay and absorption probes."""

import numpy as np
import pytest

from kg_build import links
from kg_fit import corrected
from kg_monitor import evaluate, probabilities
from kg_run import prior


def test_directional_gap_and_order():
    g = {"sources": {"A": [["B", "C"]], "X": [["D"]]}, "targets": {"2": "B", "4": "D"}}
    opts = [(17, 2), (17, 4), (18, 2), (17, 999)]
    assert not prior([], opts, g).any()
    assert not prior(["B"], opts, g).any()
    assert list(prior(["A", "A", "C", "C"], opts, g)) == pytest.approx([1 / 3, 0, 0, 0])
    first = prior(["A", "X"], opts, g)
    second = prior(["X", "A"], opts, g)
    assert first[0] > second[0] and first[1] < second[1]
    assert np.array_equal(first, prior(["A", "unknown", "X"], opts, g))
    assert not prior(["X"], opts, g)[0]


def test_only_binary_topology_enters_actor():
    g = links()
    assert g["mapped"] == 183
    assert set(g) == {"version", "mapped", "sources", "targets"}
    assert "STRIKE_IRONCLAD" not in g["sources"]
    assert all(
        isinstance(i, str)
        for groups in g["sources"].values()
        for group in groups
        for i in group
    )


def test_correct_prior_division_and_mask():
    torch = pytest.importorskip("torch")
    z = torch.tensor([[1.0, 0.0, -1e7]])
    b = {
        "temp": torch.tensor([2.0]),
        "offset": torch.tensor([[0.0, 1.0, 1.0]]),
        "legal": torch.tensor([[True, True, False]]),
    }
    assert torch.equal(corrected(z, b), torch.tensor([[1.0, 0.5, -1e7]]))
    b["offset"].zero_()
    assert torch.equal(corrected(z, b), z)


def test_context_probe_excludes_take_more_shortcut():
    x = np.array([[3.0, 0.0, 0.0, 3.5], [0.0, 3.0, 0.0, 3.5]])
    k = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])

    def measure(z):
        return evaluate(z, k, {"h": [0, 1]}, {"h": [(0, 1, 0, 1)]})["h"]

    a = measure(x)
    x[:, 3] = -1.0
    b = measure(x)
    assert a["skip"] == 2 and b["skip"] == 0
    assert a["K_cards"] == b["K_cards"] and a["direction"] == b["direction"]
    assert b["direction"] > 0 and measure(x[::-1])["direction"] < 0
    assert measure(np.zeros_like(x))["direction"] == 0
    assert np.allclose(probabilities(x).sum(1), 1.0)


def test_separate_card_ranking_from_skip():
    from kg_dose import sensitivity, separate

    z = np.array([[1.0, 0.0, 0.0, 1.1], [1.0, 0.0, 0.0, -1.0]])
    k = np.array([[0.0, 1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    assert np.allclose(separate(z, k, 0), z)
    a = sensitivity(z, k, 2)
    assert a["changed"] == 2 and a["skip_to_card"] == a["reranked"] == 1
    assert a["skip_after"] < a["skip_before"] == pytest.approx(a["skip_split"])
    assert np.allclose(separate(z, k * 0, 3), z)
    assert np.array_equal(separate(z, k, 2)[:, :-1].argmax(1), [1, 1])


def test_positive_weight_cannot_overcome_dominance():
    from kg_support import rank_probe

    assert not rank_probe([1, 2, 1], [0.3, 0.4, 0], 0)["possible"]
    r = rank_probe([1, 5, 0], [1, 0, 0], 0)
    assert r["possible"] and not r["at3"]
    # The middle slope can win on a bounded interval.
    r = rank_probe([2, 3, 0], [1, 0, 2], 0)
    assert r["possible"] and not r["at0"] and not r["at4"]


def test_rank_gradient_replay_and_skip_invariance():
    torch = pytest.importorskip("torch")
    from kg_rank import rank, ranked_logits

    z = torch.tensor([[2.0, 3.0, 1.0, -1e7], [1.0, 5.0, 2.0, 4.0]], requires_grad=True)
    b = {
        "temp": torch.tensor([1.5, 1.5]),
        "offset": torch.tensor([[3.0, 0.0, 0.0, 0.0], [3.0, 0.0, 2.0, 0.0]]),
        "legal": z != -1e7,
        "kind": torch.tensor([[17, 17, 18, 0], [17, 17, 17, 18]]),
        "route": 0,
    }
    out = ranked_logits(z / 1.5, b)
    for i, n in enumerate([3, 4]):
        kinds = [(17, 1)] * (n - 1) + [(18, 1)]
        raw = z.detach()[i, :n].numpy()
        d = b["offset"][i, :n].numpy()
        assert np.allclose(
            out.detach()[i, :n].numpy(), rank(raw, d, kinds, True), atol=1e-6
        )
        assert (rank(raw, d, kinds, False).argmax() == n - 1) == (raw.argmax() == n - 1)
    assert out[0, -1] == -1e7
    logp = out.log_softmax(dim=1)
    base = (z / 1.5).log_softmax(dim=1)
    delta = logp[0, 2] + logp[1, 3] - base[0, 2] - base[1, 3]
    delta.backward()
    assert float(z.grad.abs().max()) < 1e-6
