"""No trained weights or game install required."""

import numpy as np
import pytest

from g16_factorial import WEIGHT
from g17_audit import offered
from g17_collect import ROLES, TRAIN, choose, verify
from g17_data import draft_probs, split_rows
from g17_fit import combine, signed_payoff
from g17_run import EXTRA, MAIN, TEST


def test_design():
    assert WEIGHT == 3.5
    assert len(set(TEST)) == 1000 and len(set(EXTRA)) == 128
    assert set(EXTRA) < set(TEST)
    assert not set(TRAIN) & set(TEST)
    assert MAIN == ("guide", "standard", "win")


def tiny():
    return {
        "picks": [[1, 2, [[17, 8], [18, 0]], 1, 1]],
        "kg": [[1, [], [], [0.0, 5.0], [[0.0] * 10] * 2, [0.0, 5.0]]],
        "won": False,
        "end": 4,
        "deck": [],
        "bosses": {},
        "floor": 2,
    }


def test_selection_independent_of_rewards_and_names():
    g = tiny()
    assert choose(g, ROLES[0], 123) == [1]
    g["picks"][0][2][0][1] = 137
    g["won"] = True
    assert choose(g, ROLES[0], 123) == [1]


def test_only_autonomous_steps_survive():
    natural = tiny()
    branches = []
    rows = []
    for k, (rep, a) in enumerate([(0, 1), (1, 0), (1, 1), (2, 0), (2, 1)]):
        branches.append(
            {
                **natural,
                "picks": [],
                "kg": [],
                "fork": [1, 1, rep, a, 2],
                "start": 4 + k,
                "end": 5 + k,
                "counts": [0, 1],
            }
        )
        rows.append({"index": 4 + k, "sample": True, "is_combat": True})
    verify(natural, branches, [1])
    kept = list(split_rows(branches, rows))
    assert [j[0]["index"] for _, j in kept] == [5, 6, 7, 8]
    assert all(b["fork"][2] > 0 for b, _ in kept)
    with pytest.raises(ValueError):
        verify(natural, branches[:-1], [1])
    with pytest.raises(ValueError):
        list(split_rows(branches, rows[1:]))
    with pytest.raises(ValueError):
        list(split_rows(branches, [rows[0], *rows]))
    branches[0]["floor"] = 8
    with pytest.raises(ValueError):
        verify(natural, branches, [1])


def test_independent_stream_baseline():
    data = np.array([[[1, 0.2, 0.9], [0, 0, 0]], [[1, 0.4, 0.2], [1, 1, 1]]])
    np.testing.assert_allclose(signed_payoff(data, 1, 0), [0, -0.2, 0.7])
    np.testing.assert_allclose(signed_payoff(data, 1, 0), -signed_payoff(data, 2, 0))
    data[:, 1] = 0
    assert signed_payoff(data, 1, 0)[2] == pytest.approx(0.7)
    with pytest.raises(ValueError):
        signed_payoff(data, 0, 0)


def test_unknown_and_skip_mass():
    scores = np.array([1.0, 1.1, 0.5, -1.0])
    x = np.zeros((4, 10))
    x[0, 0] = 1
    valid = [True, True, False, False]
    p = draft_probs(scores, x, valid)
    base = draft_probs(scores, x * 0, valid)
    assert p[0] > base[0] and p[1] < base[1] and p.sum() == pytest.approx(1)
    np.testing.assert_allclose(p[2:], base[2:])


def test_first_exposure_pre_action():
    row = {
        "dtype": 1,
        "is_combat": True,
        "n_classes": 3,
        "cls_kind": [2, 2, 3],
        "cat": np.ones((3, 32)),
        "cls_tok": [0, 1, 2],
        "a": 2,
    }
    assert offered(row, 1) == [0, 1]
    assert offered({**row, "a": 1}, 1) == [0, 1]
    assert not offered(row, 2)
    assert not offered({**row, "dtype": 3}, 1)
    assert not offered({**row, "is_combat": False}, 1)


def test_total_route_mass():
    nat = [{"weight": np.array([1.0]), "route": k} for k in range(3)]
    branch = [{**x, "adv": np.ones((1, 3))} for x in nat]
    result = combine(nat, branch, (0, 1, 2), 2, [nat[2]])
    assert [b["weight"][0] for b in result if b["route"] == 2] == [0.5, 0.25, 0.25]
    assert len(combine(nat, branch, (), 2)) == 3
    assert len(combine(nat, branch, (2,), 2)) == 4
    with pytest.raises(ValueError):
        combine(nat, branch, (0,), 2, [nat[2]])


def test_paired_orders_drop_ties_and_share_best():
    from g17_reliability import reliability

    y = np.array([[1, 1, 0], [0, 1, 1]])
    r = reliability(y)
    assert r["all_pairs"] == 3 and r["strict_pairs"] == 1 and not r["same_order"]
    assert r["held"] == pytest.approx(-1 / 6)
    assert r["own"] == pytest.approx(1 / 3)
    assert reliability(y[::-1]) == r
    assert reliability(y * 0)["held"] == 0


def test_graph_disagreement_excludes_skip_and_ties():
    from g17_reliability import conflict

    m = np.array([True, True, True, False])
    u = np.array([0.2, 0.4, 0.4, 0])
    assert conflict([0, 0, 0, 1], u, m) is None
    assert conflict([0, 0, 1, 0], u, m) is None
    assert conflict([1, 0, 0, 0], u, m).tolist() == [-1, 0.5, 0.5, 0]


def test_preserve_signed_counter_totals():
    from collections import Counter

    from g17_reliability import summarize

    row = Counter(menus=1, disagreements=1, reward_delta=-0.25)
    result = summarize({0: row, 1: row})
    assert result["reward"]["delta"] == [-0.25] * 3
    assert result["win"]["agreement"] is None


def test_initial_draft_sensitivity_finite_difference():
    from g17_pressure import ALPHA, local, ranking

    logits = np.array([1.5, -1, 3.0, 4.0])
    u = np.array([0.1, 0.5, 0, 0])
    mask = np.array([True, True, True, False])
    weight = 3.5
    base, prob, dp, ds = local(logits, u, mask, weight)
    y = np.array([[0.88, 0.87, 0.3, 0.2], [0.1, 0.1, 0.5, 0.05]])
    assert prob[-1] == base[-1] and ds[-1] == dp[-1] == 0

    def scores(w):
        v = (logits + u * w) / 1.5
        v[mask] -= np.log(np.exp(v[mask]).sum() / np.exp(logits[mask] / 1.5).sum())
        return v

    def terms(w):
        s = scores(w)
        p = 0.84 * np.exp(s) / np.exp(s).sum() + 0.16 / len(s)
        d = s - scores(weight)
        reward = y.mean(0)
        f = np.maximum(reward[:, None] - reward, 0) * (
            0.5 + len(s) / 4 * (base[:, None] + base)
        )
        rank = ALPHA / 2 * np.sum(f * np.logaddexp(0, d - d[:, None]))
        return np.r_[np.log(p), s, rank]

    h = 1e-5
    actual = (terms(weight + h) - terms(weight - h)) / (2 * h)
    np.testing.assert_allclose(
        actual, np.r_[dp, ds, ranking(base, ds, y)["rank"]], atol=1e-8
    )


def test_equal_switch_counts_can_mask_disjoint_switches():
    from g17_switches import overlap

    c = np.eye(2)
    x = overlap(
        {
            "guide": c,
            "standard": c[::-1],
            "off": c[[0, 0]],
            "standardOff": c[[0, 0]],
            "learned": c,
            "heavy": c,
        }
    )
    assert x["both"] == x["neither"] == 0
    assert x["joint_only"] == x["natural_only"] == 1
    assert x["different_full_choices"] == 2


def test_refresh_contrasts_are_paired_and_reversible():
    from g17_refresh import contrast

    old = np.array([[[1, 0, 0.9], [0, 0, 0]], [[1, 0, 0.75], [1, 0, 0.1]]])
    new = old[:, ::-1]
    delta = np.array([-1.0, 1.0])
    f = contrast(old, new, delta)
    rev = contrast(new, old, delta)
    assert f["gained"] == f["lost"] == 1
    assert f["flips"] == f["strict"] == f["disjoint_winners"] == 1
    assert f["margin"] == -rev["margin"] and f["margin"] > 0
    assert contrast(old, old, None)["changed"] == 0


def test_refresh_requires_strict_repeated_sign_changes():
    from g17_repeat import repeat

    old = np.array([[[1, 0, 0.9], [0, 0, 0]], [[1, 0, 0.75], [1, 0, 0.1]]])
    new = old[:, ::-1].copy()
    assert repeat(old, new)["repeated_flip"] == 1
    new[1, :, 2] = [0.56, 0.56]
    r = repeat(old, new)
    assert r["flips"] == 1 and not r["repeated_flip"] and not r["stable"]
