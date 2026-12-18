"""Graph guidance must be reversible, attributable and outside JoyRM."""

import numpy as np
import pytest

import g5_evidence
from g5_memory import canonical
from g5_probe import shifted
from g5_run import offsets, support
from g5_student import accuracy, reconstruct
from kg_monitor import probabilities
from kg_rank import rank

G = {
    "sources": {"A": [["B"]], "B": [["A"], ["C"]], "C": [["A"], ["B"]]},
    "targets": {"1": "A", "2": "B", "3": "C"},
}
O = [(17, 2), (17, 3), (17, 4), (18, 0)]


def test_coverage_diminishes_and_reverse_handles_absent_edge():
    assert support(["A", "A"], "C", G) == 0.5
    assert support(["A", "B"], "C", G) == 1
    assert support(["A"], None, G) == 0
    np.testing.assert_allclose(offsets(["A"], O, G, 1, "forward"), [6, 0, 0, 0])
    np.testing.assert_allclose(offsets(["A"], O, G, 1, "both"), [6, 3, 0, 0])
    np.testing.assert_allclose(offsets(["A"], O, G, 2, "both"), [4, 2, 0, 0])
    np.testing.assert_allclose(offsets(["A", "B"], O, G, 3, "both"), [1.5, 2, 0, 0])
    np.testing.assert_allclose(offsets(["A"], O, G, 3, "rotate"), [1, 2, 0, 0])
    assert not offsets(["A"], O, G, 1, "off").any()
    assert not offsets(["D"], O, G, 1, "both").any()
    with pytest.raises(ValueError):
        offsets(["D"], O, G, 1, "test")


def test_sampling_preserves_skip_and_inference_preserves_take():
    rng = np.random.default_rng(770)
    for i in range(60):
        raw = rng.normal(size=4).astype(np.float32) * 6
        d = offsets(["A"], O, G, i % 3 + 1, "both")
        p = probabilities(rank(raw, d, O, True))
        assert np.isclose(p[-1], probabilities(raw / 1.5)[-1], atol=1e-6)
        a = rank(raw, d, O, False)
        assert (a.argmax() == 3) == (raw.argmax() == 3)
        np.testing.assert_allclose(a, shifted(raw[None], d[None])[0], atol=2e-6)


def test_torch_recomputes_policy_with_gradient():
    torch = pytest.importorskip("torch")
    from kg_rank import ranked_logits

    raw = np.array([2.0, 3.0, -1.0, 4.0], dtype=np.float32)
    d = offsets(["A"], O, G, 1, "both")
    b = {
        "kind": torch.tensor([[x[0] for x in O]]),
        "legal": torch.ones(1, 4, dtype=torch.bool),
        "temp": torch.tensor([1.5]),
        "route": 0,
        "offset": torch.tensor(d[None]),
    }
    x = torch.tensor(raw[None], requires_grad=True)
    y = ranked_logits(x / 1.5, b)
    np.testing.assert_allclose(y.detach().numpy()[0], rank(raw, d, O, True), atol=1e-6)
    y.log_softmax(-1)[0, 1].backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0


def test_retained_early_cards_only(monkeypatch):
    monkeypatch.setattr(g5_evidence, "inputs", lambda: G)
    first = [1, 4, [(17, 1)], 0, 1]
    later = [2, 22, O, 0, 2]
    joined, m = g5_evidence.opportunities(
        [first, later], [[1, [], [], []], [2, ["A"], [], []]], {"A": {"B"}}
    )
    assert joined == {("A", "B")} and m["took"] == 1
    joined, m = g5_evidence.opportunities(
        [first, later], [[1, [], [], []], [2, [], [], []]], {"A": {"B"}}
    )
    assert not joined and not m["opportunities"]


def test_symmetric_holdout_counts_unique_edges():
    y = np.zeros((3, 2, 3), dtype=bool)
    y[1, :, 2] = True
    m = accuracy(y, y, np.ones((3, 3), bool))
    assert m["existing"] == m["recalled"] == 1
    assert not m["extra"] and not m["slot_errors"]
    meta = {"names": ["X", "Y"], "nsource": 2, "vids": [2, 3], "eligible": [True, True]}
    pred = reconstruct(np.array([[[-1.0, 1.0]], [[1.0, -1.0]]]), np.eye(2), meta)
    assert canonical(pred)["sources"] == {"X": [["Y"]], "Y": [["X"]]}
