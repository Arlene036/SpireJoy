import numpy as np
import pytest

from v9_data import pairs, sample
from v9_score import calibrate, fights, raw, reward, score


def log(*events):
    return {"boss": "A", "events": list(enumerate([(0, 0, 0, ["begin"]), *events]))}


def play(t, u):
    return (t, 0, 0, ["play", u, "x", False, 0])


def draw(t, u):
    return (t, 0, 0, ["draw", u, "x", False])


def finish(t, u):
    return (t, 0, 0, ["finish", u, "x"])


def hit(t):
    return (t, 0, 0, ["hit", 55, 2, -80, True])


def test_intervals_and_terminal():
    b = log(
        draw(1, 1),
        draw(1, 2),
        play(1, 1),
        hit(1),
        finish(1, 1),
        draw(2, 2),
        play(2, 2),
        hit(2),
        finish(2, 2),
    )
    r = raw(b, detail=True)
    assert (r["access"], r["sustain"], r["link"]) == (1.5, 1, 0)
    assert sum(v for _, _, v in r["ledger"]) == 4
    assert r["effective"] == [1, 1]
    # Replacing IDs and names cannot change the result.
    b["events"][1][1][-1][2] = "renamed"
    assert raw(b, detail=True) == r
    assert fights({"won": False, "bosses": {"1": b}, "picks": []}) == [raw(b)]
    with pytest.raises(ValueError):
        fights({"won": True, "bosses": {"1": b}})
    b["events"].append(b["events"][-1])
    with pytest.raises(ValueError):
        raw(b)


def test_discard_and_transfer():
    b = log(
        draw(1, 1),
        draw(1, 2),
        play(1, 1),
        (1, 0, 0, ["discard", 2, "x"]),
        finish(1, 1),
        (1, 0, 0, ["play", 2, "x", True, 0]),
        (1, 1, 0, ["gain", 1]),
        finish(1, 2),
        (1, 0, 0, ["spend", 1]),
        play(1, 3),
        hit(1),
        finish(1, 3),
    )
    assert raw(b)["link"] == 2
    assert raw(b)["access"] == 2
    assert raw(log(*[e for _, e in b["events"][1:-3]]))["link"] == 0


def test_late_and_generated():
    e = [
        play(6, 1),
        *((6, 0, 0, ["gen", u, "x", "hand", True]) for u in (2, 3)),
        finish(6, 1),
        play(6, 2),
        hit(6),
        finish(6, 2),
        play(6, 3),
        hit(6),
        finish(6, 3),
    ]
    assert raw(log(*e))["link"] == 1
    assert raw(log(*e), k=5)["link"] == 0
    assert raw(log(*[draw(1, i + 1) for i in range(10)]))["access"] == 0
    assert (
        raw(log(draw(1, 2), play(1, 2), (1, 0, 9, ["block", 9]), finish(1, 2)))[
            "access"
        ]
        == 0
    )


def test_ranking_and_calibration():
    grid = np.ones((4, 2, 2))
    grid[:, 1, 1] = [0.4, 0.4, 0.4, 1]
    assert not pairs(grid, 0)
    assert pairs(grid, 0.8) == [(0, 1)]
    grid[1, 1, 1] = 1
    assert not pairs(grid, 0.8)
    rows = [{"access": n, "sustain": n, "link": n, "boss": "A"} for n in range(100)]
    tab = calibrate({"r": rows})
    assert score(rows, tab, "r")["S"] == 1
    assert score(rows[:50], tab, "r")["S"] == 0
    assert reward(False, 1, 0.8) == 0 and reward(True, 1, 0.8) == 1
    with pytest.raises(ValueError):
        calibrate({"r": rows[:-1]})
    assert sample(
        {0: {1: [2], 2: [3]}, 1: {3: [4]}}, 8, np.random.default_rng(0)
    ).tolist() == [2, 2, 3, 3, 4, 4, 4, 4]


def test_multiple_lots_and_overkill():
    b = log(
        draw(1, 4),
        play(1, 4),
        (1, 0, 8, ["block", 8]),
        finish(1, 4),
        draw(1, 5),
        play(1, 5),
        (1, 0, 12, ["block", 4]),
        finish(1, 5),
        (1, 0, 3, ["incoming", 9]),
    )
    r = raw(b, detail=True)
    assert [amount for _, _, amount in r["ledger"]] == [8, 1]
    assert r["access"] == 2
    with pytest.raises(ValueError):
        raw(log(finish(1, 88)))


def test_snapshot_grid_missing_and_duplicate():
    from v9_data import validate

    root = {
        "start": 0,
        "end": 1,
        "counts": [1, 0],
        "bosses": {},
        "won": False,
        "picks": [[1, 2, [(17, 1), (18, 0)], 0, 0]],
    }
    row = {
        "n_classes": 2,
        "dtype": 10,
        "a": 0,
        "is_combat": False,
        "cls_kind": [17, 18],
    }
    a = [root] + [
        dict(root, start=1, end=1, counts=[0, 0], fork=[0, 1, r, k, 2])
        for r in range(4)
        for k in range(2)
    ]
    assert len(validate(a, {0: row}, [0], "r", {"r": {}})[0]) == 9
    for bad in [a[:-1], a + [a[1]]]:
        with pytest.raises(ValueError):
            validate(bad, {0: row}, [0], "r", {"r": {}})


def test_mixed_targets_and_fixed_parent():
    torch = pytest.importorskip("torch")
    from v9_train import PARENT, restore, targets

    if not (PARENT / "joint.pt").exists():
        pytest.skip("local V8-B weights")
    m, _ = restore(PARENT)
    states = np.zeros(4, dtype=[("tower", "<u4"), ("h", "<f4", 256)])
    states["tower"] = [0, 1, 1, 0]
    with torch.no_grad():
        for net in m.values:
            net[0].weight.zero_()
            net[0].bias.zero_()
    target, adv = targets(m, states, [(0, 4, 1, 0.8, None)])
    assert np.allclose(target, [[0.985, 0.791], [0.5, 0.5], [0.5, 0.5], [1, 0.8]])
    assert np.allclose(target - adv, 0.5)
