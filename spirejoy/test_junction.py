"""Tests for branch selection, side-channel exclusion and the diagnostic split."""

import json

import numpy as np
import pytest

import junction_data as data
import junction_loss as loss
from junction_collect import locate
from junction_diagnostics import choice, compare
from junction_guard import window


def test_ordinal_policy_excludes_forced_offers():
    picks = [
        (act, 99, ["one"] * i, 0, act * 10 + i)
        for act in range(1, 4)
        for i in range(1, 5)
    ]
    assert [locate(picks, j) for j in range(4)] == [12, 22, 32, 13]
    different = [
        (a, 0, ["another"] * len(o), len(o) - 1, idx) for a, _, o, _, idx in picks
    ]
    assert all(locate(different, j) == locate(picks, j) for j in range(14))
    assert locate(picks, 9) is None
    assert locate(picks, 12) == 12


def test_contrast_sign_and_scale():
    r = np.tile([1, 0, 0.25, 0], (3, 1))
    p = loss.contrasts(r)
    np.testing.assert_allclose(p + p.T, 1)
    np.testing.assert_allclose(p, loss.contrasts(r * 0.015))
    np.testing.assert_allclose(p[::-1, ::-1], loss.contrasts(r[:, ::-1]))
    assert p[0, 1] == pytest.approx(0.9)
    assert 0.5 < p[0, 2] < 0.9
    assert p[3, 1] == p[0, 0] == 0.5
    r[0] = 0
    assert loss.contrasts(r)[0, 1] == pytest.approx((0.9 + 0.9 + 0.5) / 3)


@pytest.mark.parametrize(
    "x",
    [[1, 0], [[0, 0]] * 4, [[0]] * 3, [[0, 2]] * 3, [[0, np.nan]] * 3, [[0, -1]] * 3],
)
def test_bad_payoffs(x):
    with pytest.raises(ValueError):
        loss.contrasts(x)


def test_relative_loss_padding_gradient_and_menu_weight():
    torch = pytest.importorskip("torch")
    z = torch.zeros(2, 3, requires_grad=True)
    m = torch.tensor([[True, True, False], [True, True, True]])
    p = torch.full((2, 3, 3), 0.5)
    p[0, 0, 1] = 0.9
    p[0, 0, 2] = 0  # padding cannot contribute
    v = loss.relative_bce(z, m, p)
    assert v.item() == pytest.approx(np.log(2))
    v.backward()
    np.testing.assert_allclose(z.grad.numpy(), [[-0.2, 0.2, 0], [0, 0, 0]], atol=1e-7)
    zz = torch.tensor([[0.4, -0.3, 20.0], [0.2, 0.1, 0.2]])
    each = [
        loss.relative_bce(a[None, :], b[None, :], c[None, :])
        for a, b, c in zip(zz, m, p, strict=True)
    ]
    assert torch.allclose(loss.relative_bce(zz, m, p), sum(each) / 2)
    with pytest.raises(ValueError):
        loss.relative_bce(z, m & ~m, p)


def test_split_and_integrity(monkeypatch, tmp_path):
    path = tmp_path / "train"
    monkeypatch.setattr(data, "FIT", path)
    monkeypatch.setattr(data, "CHECK", tmp_path / "not_created")
    monkeypatch.setattr(data, "validate", lambda: {"hero-1": 4})
    monkeypatch.setattr(data, "digest", lambda x: "id")

    def store(results):
        record = {"key": "hero-1", "idx": 4, "n": 2, "outcomes": results}
        path.write_text(json.dumps({"data": [record], "program": "id"}))

    win = [[1, 0.1, 0, 0], [1, 0.4, 0.66, 1]]
    store([win] * 3)
    assert data.load()[0]["idx"] == 4
    store([win] * 4)
    with pytest.raises(ValueError):
        data.load()
    store([win, win, [win[0], [0, 0.5, 0.5, 1]]])
    with pytest.raises(ValueError):
        data.load()


def test_batch_ignores_evaluation_and_reserved_stream(monkeypatch):
    torch = pytest.importorskip("torch")
    import loom_batches

    outcomes = np.array([[[1, 0.2, 0.6, 1], [1, 0.8, 0, 0]]] * 3)
    monkeypatch.setattr(loss, "load", lambda: [{"n": 2, "outcomes": outcomes}])
    monkeypatch.setattr(loss, "menu", lambda _: None)
    monkeypatch.setattr(
        loom_batches,
        "collate",
        lambda *_: {"legal": torch.ones(1, 2, dtype=torch.bool)},
    )
    _, before = loss.batch()
    assert before[0, 0, 0, 1] == 0.5 and before[0, 1, 0, 1] < 0.5
    outcomes[:, :, 2:] = 1 - outcomes[:, :, 2:]
    assert torch.equal(before, loss.batch()[1])


def test_conditional_sign_reversal_and_ties():
    train = np.array([[[1, 0.8, 0.5, 1], [1, 0.2, 0.1, 0], [0, 0, 0, 0]]] * 3)
    test = train[:1, [1, 0, 2], :]
    r = compare([(train, test)])
    assert r["counts"]["joint_win_comparisons"] == 3
    assert r["counts"]["joint_test_pairs"] == 1
    assert r["averages"]["joint_accuracy"]["mean"] == 0.0
    assert choice([[3, 1, 0]], [(train, test)])["test"]["reward"] == pytest.approx(0.2)
    with pytest.raises(ValueError):
        compare([(train, train)])


def test_enemy_window_needs_another_turn_and_excludes_player_actions():
    def example(turns, gap=(), right=5):
        result = []
        for turn, key in turns:
            for ev in (
                ["enemy"],
                *gap,
                ["flash", key],
                ["hit", 0, 9, 6],
                ["incoming", right],
            ):
                result.append((len(result), (turn, None, None, ev)))
        return window(result)

    assert example([(1, 3), (1, 3)])["repeat"] == 0
    assert example([(1, 3), (2, 4)])["repeat"] == 0
    turns = [(1, 3), (2, 3)]
    assert example(turns)["repeat"] == 6
    assert example(turns, right=0)["matched"] == 0
    for ev in ("play", "finish", "potion", "draw"):
        w = example(turns, gap=([ev],))
        assert w["repeat"] == w["matched"] == 0 and w["damage"] == 6


def test_low_support_challenger_can_fail_in_reserve():
    from junction_diagnostics import opportunity

    start = np.array([[[1, 0.1, 0, 0], [1, 0.9, 1, 1]]] * 3)
    held = np.array([[[1, 0.9, 1, 1], [0, 0, 0, 0]]])
    models = {"parent": [[10, 0]], "partial": [[5, 0]], "switch": [[-2, 0]]}
    a = opportunity(models, [(start, held)])
    assert "challenges" not in a["win"]["counts"]
    r = a["reward"]
    assert r["counts"]["rare_challenges"] == r["counts"]["reserved_worse"] == 1
    assert r["counts"]["rare_winners_reserved"] == 0
    assert r["models"]["partial"]["closed_some"] == 1
    assert r["models"]["partial"]["picked"] == 0
    assert r["models"]["switch"]["picked"] == 1


def test_switches_separate_survival_from_winning_better():
    from junction_switch import summarize

    def example(a, b):
        return {
            "by_model": {"victory": 0, "junction": 1},
            "results": [{"won": v > 0, "high": v > 1} for v in (a, b)],
        }

    d = summarize([example(0, 2), example(1, 2), example(2, 0), example(1, 1)])
    assert d["menus"] == 4 and d["both_win"] == 2
    assert d["gained_win"] == d["lost_win"] == d["gained_high_both"] == 1
    assert d["lost_high_both"] == 0 and d["junction_high"] == 2
    bad = example(1, 0)
    bad["by_model"]["victory"] = 1
    with pytest.raises(ValueError):
        summarize([bad])


def test_export_audit_separates_relative_and_absolute_preference():
    from junction_export import breakdown

    base = np.array([[0.0, 3.0, 1.0, -1.0]])
    current = np.array([[0.0, 3.5, 2.0, -1.0]])
    y = np.full((1, 4, 4), 0.5)
    y[0, 0, 1] = 0.1
    y[0, 1, 2] = 0.1
    r = breakdown(base, current, y, np.ones((1, 4), bool))
    a = r["groups"]
    assert r["changed"] == 0 and sum(g["pairs"] for g in a.values()) == 6
    assert a["favorite"]["aligned"] == 1 and a["alternative"]["aligned"] == 1
    assert a["tie"]["pairs"] == 1 and a["others"]["pairs"] == 3
    assert a["alternative"]["mean_change"] < 0 < a["favorite"]["mean_change"]


def test_scale_check_ignores_offsets_and_masked_actions():
    from junction_export import stretch

    x = np.array([[1, 2, 5], [4, 5, 6]], float)
    z = 1.2 * x + np.array([[100.0], [-2.0]])
    z[0, -1] = -100.0
    m = np.array([[1, 1, 0], [1, 1, 1]], bool)
    result = stretch(x, z, m)
    assert result["scale"] == pytest.approx(1.2)
    assert result["share"] == pytest.approx(1)
    assert stretch(x, x, m)["share"] == 0.0
