"""Out-of-fold isolation, legal actions and paired intervention controls."""

import pytest

from g60_policy import TEST as PREVIOUS
from g61_bank import tasks
from g61_play import ARMS, settings
from g61_policy import END, FIRST, PLANS, START, TEST, parent


def test_no_overlap():
    splits = [
        set(TEST),
        set(PREVIOUS),
        set(range(START, START + 8 * (END - FIRST))),
        set(range(162900000, 162900006)),
    ]
    for k in ("fit", "hold"):
        jobs = tasks(k)
        assert len(jobs) == len(set(jobs))
        splits.append({s for _, _, s, _ in jobs})
    assert len(TEST) == len(set(TEST)) == 1000
    assert len(set.union(*splits)) == sum(map(len, splits))
    assert [parent(k) for k in PLANS] == ["victory", "joint", "joint", "joint"]


def test_inference_switches():
    c, e = settings("full", "Silent", 9)
    for k in ("off", "boost"):
        a, b = settings(k, "Silent", 9)
        assert a == c and b["SPIRE_RELATION"] != e["SPIRE_RELATION"]
        assert dict(b, SPIRE_RELATION=e["SPIRE_RELATION"]) == e
        assert ARMS[k]._replace(graph=1) == ARMS["full"]
    a, b = settings("greedy", "Silent", 9)
    assert e == b and a[:5] + a[6:] == c[:5] + c[6:] and a[5] == "eval"


def test_training_folds_and_legal_weighting():
    pytest.importorskip("torch")
    import numpy as np

    from g55_bank import FIELDS
    from g61_value import crossfit, fold, ridge, utility

    def row(k):
        y = np.zeros((2, 2, len(FIELDS)))
        y[:, 1, FIELDS.index("joy")] = 0.5
        y[:, 0, FIELDS.index("clear1")] = 1.0
        return {
            "opening": 162100000 + 96 * k,
            "returns": y,
            "future_progress": np.zeros((2, 2)),
            "is_combat": False,
        }

    rows = [row(i // 2) for i in range(8)]
    with pytest.raises(ValueError):
        fold(162400000)
    assert [fold(r["opening"]) for r in rows] == [i // 2 for i in range(8)]
    x = np.array([[-1.0], [1.0]])
    pred = crossfit(rows, [x] * 8)
    assert np.allclose(utility(rows[0])[0], [0, 0.25])
    assert np.allclose(utility(dict(rows[0], is_combat=True)), 0.25)
    rows[1]["returns"].fill(0.0)
    z = crossfit(rows, [x] * 8)
    assert np.allclose(z[0], pred[0]) and not np.allclose(z[-1], pred[-1])
    duplicated = dict(
        rows[0],
        returns=rows[0]["returns"].repeat(2, axis=1),
        future_progress=np.zeros((2, 4)),
    )
    assert np.allclose(
        ridge(rows[:2], [x, x]), ridge([duplicated, rows[1]], [x.repeat(2, axis=0), x])
    )
    reverse = dict(rows[0], returns=rows[0]["returns"][:, ::-1])
    assert np.allclose(ridge([reverse], [x[::-1]]), ridge(rows[:1], [x]))


def test_auxiliary_mask_and_clipping():
    torch = pytest.importorskip("torch")
    import numpy as np

    from g61_aux import criterion, target

    z = np.array([-2.0, 2.0])
    for cb, scale, delta in ((False, 0.35, 2.0), (True, 0.8, 1.5)):
        flat = target(z, z, cb, False)
        assert np.allclose(flat, z * scale)
        assert np.allclose(target(z + 1, z, cb, True) - flat, [-delta, delta])
    x = torch.tensor([[0.0, 2.0, 100.0], [1.0, 2.0, 3.0]], requires_grad=True)
    mask = torch.tensor([[True, True, False], [True, True, True]])
    loss = criterion(x, mask, torch.zeros_like(x))
    loss.backward()
    assert loss.item() == pytest.approx((0.5 + 1 / 3) / 2)
    assert x.grad[0, 2] == 0
    assert x.grad.sum(1).abs().max() < 1e-7


def test_matched_strict_training_budget():
    pytest.importorskip("torch")
    from g61_strict import EARLY, INITIAL, jobs

    for step, start in ((INITIAL, EARLY), (FIRST, START), (END - 1, START + 248)):
        group = jobs(None, step)
        assert len(group) == len(set(group)) == 32
        assert {r[2] for r in group} == set(range(start, start + 8))
        assert {r[4] for r in group} == {"unit"}
        assert sum(r[5] is not None for r in group) == 8
    with pytest.raises(ValueError):
        jobs(None, END)


def test_held_utility_is_a_paired_effect():
    pytest.importorskip("torch")
    import numpy as np

    from g61_transfer import paired

    y = [np.array([0.0, 2.0]), np.array([1.0, 1.0])]
    p = [np.array([0.0, 1.0])] * 2
    ref = [np.array([0.5, 0.5])] * 2
    assert paired(y, p, p)["gain"] == [0.0, 0.0, 0.0]
    result = paired(y, p, ref)
    assert result["gain"][0] == 0.5 and result["tv"] == 0.5


def test_graph_ablation_only_removes_last_ten_fields():
    pytest.importorskip("torch")
    import numpy as np

    from g61_ablation import changes, without_graph
    from g61_value import center

    g = np.arange(30).reshape(3, 10) * 0.1
    features = np.column_stack([g[:, :2], center(np.tanh(g))])
    rows = [{"edge": g}]
    assert np.array_equal(without_graph([features], rows)[0], g[:, :2])
    with pytest.raises(ValueError):
        without_graph([features[:, ::-1]], rows)
    from g55_bank import FIELDS

    rs = [
        {
            "returns": np.zeros((2, 3, len(FIELDS))),
            "is_combat": False,
            "future_progress": np.zeros((2, 3)),
        }
    ]
    p = [np.array([0.1, 0.1, 0.0])]
    q = [np.array([0.1, 0.0, 0.0])]
    assert changes(rs, p, q)["changed"] == 1
    assert changes(rs, p, p)["changed"] == 0


def test_boundary_failure_cannot_be_a_zero_score(monkeypatch):
    import g61_review

    job = ("Ironclad", {}, "X", [])
    calls = []

    def failed(*args, **kwargs):
        calls.append(args)
        raise RuntimeError("ambiguous boss boundary")

    monkeypatch.setattr(g61_review, "compare", failed)
    assert g61_review.first_opportunity(job) == ["X", "Ironclad", "ambiguous_boundary"]
    assert len(calls) == 2

    def unexpected(*args, **kwargs):
        raise RuntimeError("different failure")

    monkeypatch.setattr(g61_review, "compare", unexpected)
    with pytest.raises(RuntimeError, match="different failure"):
        g61_review.first_opportunity(job)
