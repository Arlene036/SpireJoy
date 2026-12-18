"""Regression tests for aim, coverage, copy identity and split isolation."""

import json
from copy import deepcopy

import numpy as np
import pytest

import chord_extend as roll
import chord_loss as loss
from chord_audit import reliability
from chord_echo import packets
from junction_loss import contrasts


def panels():
    return [
        {
            "key": f"{h}-{10 * t + i}",
            "idx": 7,
            "act": t,
            "n": 2,
            "outcomes": [
                [[1.0, 0.2, 0.7, 0], [float(k != 2 or not i), 0.0, 0.0, 0]]
                for k in range(3)
            ],
        }
        for h in roll.ROLES
        for t in (1, 2, 3)
        for i in range(4)
    ]


def test_extra_budget_uses_only_variance():
    data = panels()
    assert roll.priority(data[0]) == 0
    assert roll.priority(data[1]) > 0
    schedule = roll.schedule(data)
    assert len(schedule) == 18 and all(not key.endswith("0") for key in schedule)
    for row in data:
        row["name"] = "unused"
        for pair in row["outcomes"]:
            pair.reverse()
            for action in pair:
                action[1:] = [10, 20, 30]
    assert roll.schedule(data[::-1]) == schedule
    with pytest.raises(ValueError):
        roll.schedule(data[:4])


def test_splits_do_not_mix(tmp_path, monkeypatch):
    monkeypatch.setattr(roll, "identity", lambda: {"observer": "v"})
    monkeypatch.setattr(roll, "NEW", tmp_path / "new")
    monkeypatch.setattr(roll, "CHECK", tmp_path / "sealed")
    data = panels()
    examples = {key: [[[1, 0, 0, 0], [0, 0, 0, 0]]] * 4 for key in roll.schedule(data)}
    roll.NEW.write_text(json.dumps({"observer": "v", "data": examples}))
    assert roll.more(data) == examples
    with pytest.raises(FileNotFoundError):
        roll.more(data, held=True)
    roll.CHECK.write_bytes(roll.NEW.read_bytes())
    with pytest.raises(ValueError):
        roll.more(data, held=True)
    assert roll.more(data) == examples


def test_targets_and_diagnostics():
    r = np.asarray(panels()[1]["outcomes"])
    np.testing.assert_allclose(loss.preferences(r[:, :, 0]), contrasts(r[:, :, 0]))
    u = np.tile([[0.8, 0.1, 0.0]], (7, 1))
    p = loss.preferences(u)
    assert p[0, 2] == pytest.approx(0.9)
    np.testing.assert_allclose(p + p.T, 1)
    np.testing.assert_allclose(p[::-1, ::-1], loss.preferences(u[:, ::-1]))
    with pytest.raises(ValueError):
        loss.preferences(u[:4])
    # Compare only within jointly winning pairs. A losing pair gets no vote.
    other = deepcopy(r)
    other[0] = other[0, ::-1]
    stats = reliability([(r, other)])
    assert stats["pairs"] == 2 and stats["correct"] == 1


def test_old_logit_direction_and_padding_are_free_of_gradient():
    torch = pytest.importorskip("torch")
    legal = torch.tensor([[True, True, True], [True, True, False]])
    old = torch.tensor([[1.0, 1.0, 2.0], [3.0, 1.0, -1.0e7]])
    z = (2 * old + 2).requires_grad_()
    residual = loss.projected(z, old, legal)
    assert residual.abs().max() < 1.0e-6
    residual[0, 0].backward()
    assert z.grad[1, 2] == 0 and (z.grad * old).sum().abs() < 1.0e-6
    assert z.grad.abs().sum() > 0
    assert z.grad.sum(1).abs().max() < 1.0e-6


def test_constrained_solution():
    torch = pytest.importorskip("torch")
    phi = torch.eye(3, dtype=torch.double)
    z = phi[0]
    a = phi[:2].clone()
    a[0, 1] = 1
    rhs = torch.tensor([2.0, 1.0], dtype=torch.double)
    start, end = loss.solve(phi, z, a, rhs, z * 1.5)
    for t in (0.0, 0.25, 1.0):
        v = start.lerp(end, t)
        assert z @ (phi @ v) == pytest.approx(1)
    assert (a @ end - rhs).norm() < (a @ start - rhs).norm()
    with pytest.raises(ValueError):
        loss.solve(phi, z, a, rhs, -z)


def boss(rows):
    events = []

    def add(t, event):
        events.append((len(events), (t, 0, 0, event)))

    add(0, ["begin"])
    for k, (t, idx, c, gen) in enumerate(rows):
        if gen:
            add(t, ["gen", idx, c, "hand", True])
        add(t, ["play", idx, c, False, 0])
        add(t, ["hit", 1, 20, 11, True])
        add(t, ["hit", 1, 11, -8, True])
        add(t, ["finish", idx, c])
    return {"boss": "test", "events": events}


def test_separate_copies_and_effective_damage():
    rows = [(1, i, "a", True) for i in (1, 2, 3)]
    a = packets(boss(rows))
    assert a["matched"] == a["generated"] == a["triple"] == 60
    assert a == packets(boss([(1, i, "b", True) for i in (1, 2, 3)]))
    for alt in [(1, 2, "a", False), (1, 3, "b", True), (2, 3, "a", True)]:
        assert packets(boss(rows[:2] + [alt]))["matched"] == 0
    c = packets(boss(rows[:2] + [(1, 3, "a", False)]))
    assert c["triple"] == 0 and c["generated"] == 60


def test_diversity_report_does_not_depend_on_option_names():
    from chord_breadth import choose

    cells = {
        (t, 10 * t + i, 0): frozenset([i, (i + t) % 12])
        for t in range(1, 4)
        for i in range(8)
    }
    other = {k: frozenset(50 - x for x in v) for k, v in reversed(list(cells.items()))}
    result = choose(cells, 3)
    assert result == choose(other, 3)
    assert len({k[1] for k in result}) == 9
    with pytest.raises(ValueError):
        choose({}, 1)


def test_matched_repetition():
    from chord_repeat import paired

    a = [[1.0, 0.5], [1.0, 0.6]]
    b = [[1.0, 0.8], [1.0, 0.1]]
    f = [[0.0, 0.0], [1.0, 1.0]]
    checks = [b, f]
    result = paired([a], [a, b], checks)
    assert result["comparable"] == result["gained"] == 1
    assert result["after"] == 1 and result["before"] == 0
    result = paired([f], [f, b], checks)
    assert result["comparable"] == 0 and result["new"] == result["new_correct"] == 1
