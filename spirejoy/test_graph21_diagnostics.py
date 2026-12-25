import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from g21_noise import block, distance
from g21_reliability import count, summary


def test_win_tie_is_not_necessarily_a_pair_of_tied_streams():
    roots = {
        1: [[[1, 0, 0.7], [0, 0, 0]], [[0, 0, 0], [1, 0, 0.4]]],
        2: [[[1, 0, 0.7], [1, 0, 0.4]], [[1, 0, 0.4], [1, 0, 0.7]]],
        3: [[[1, 0, 0.3], [1, 0, 0.2]], [[0, 0, 0], [0, 0, 0]]],
    }
    c, diffs = count(roots)
    assert c["tied_share_0"] == 1 and c["tied_share_1"] == 1
    assert c["tied_win_nonzero"] == 2 and c["all_win_pairs"] == 1
    assert len(diffs) == 1 and np.prod(diffs[0]) < 0
    one = summary({"seed": roots})
    assert one["agree"] == 0 and one["pairs"] == 1 and "ci95" not in one
    with pytest.raises(ValueError):
        count({1: [[[0, 0, 0.2]], [[1, 0, 0.5]]]})


def test_four_win_contrasts_distinguish_option_stream_and_interaction():
    assert distance(Counter("ab"), Counter("aa")) == pytest.approx(2 / 3)
    assert distance(Counter(), Counter()) == 0
    for j, y in enumerate([[1, 1, 0, 0], [1, 0, 1, 0], [1, 0, 0, 1]]):
        c = block(y, [Counter()] * 4)
        np.testing.assert_array_equal(c[-3:], np.eye(3)[j])


def test_spread_guard_and_tangent_are_distinct():
    torch = pytest.importorskip("torch")
    from g21_direction import tangent
    from g21_gradient import constrain, linear_slope

    w = torch.tensor([[1.0, 0.0]])
    sample = {
        "mapped": torch.tensor([[True, True, False]]),
        "legal": torch.tensor([[True, True, True]]),
        "stage": "natural",
        "temp": torch.tensor([2.0]),
        "base_x": torch.tensor([[[3.0, 0.0], [1.0, 0.0], [13.0, 10.0]]]),
        "raw": torch.tensor([[2.0, 1.0, 7.0]]),
    }
    s = linear_slope([sample], w)
    torch.testing.assert_close(s, w.double())
    p = torch.tensor([[2.0, 3.0]])
    torch.testing.assert_close(constrain(p, s, "normal"), torch.tensor([[1.0, 3.0]]))
    torch.testing.assert_close(constrain(p, s, "scale"), torch.tensor([[1.0, 1.5]]))
    torch.testing.assert_close(constrain(p, s, "none"), p)
    torch.testing.assert_close(
        tangent(p, s), torch.tensor([[0.0, 3.0]], dtype=torch.double)
    )
    for kind in ("scale", "normal"):
        torch.testing.assert_close(constrain(-p, s, kind), -p)


def test_matching_allows_label_support_but_not_a_different_policy():
    torch = pytest.importorskip("torch")
    from g21_direction import strata
    from g21_gradient import matched

    a = {"base_x": torch.zeros(1), "mapped": torch.ones(1, 2, dtype=torch.bool)}
    b = {**a, "rank_weight": torch.tensor([[[0.0, 1.0], [0.0, 0.0]]])}
    matched([a], [b])
    assert strata(a, b)["same_win_count"].all()
    with pytest.raises(AssertionError):
        matched([a], [{**b, "base_x": torch.ones(1)}])


def test_gate_statistics_are_paired_by_opening():
    from g21_collect import ROLES
    from g21_gradient import interval

    groups = [(h, s) for h in ROLES for s in (1, 1, 2)]
    data = np.array([[0, 0], [1, 0], [1, 1]] * len(ROLES))
    results = interval({"groups": groups}, data)
    for h in ROLES:
        assert results[h]["mean"] == [0.75, 0.5] and results[h]["seeds"] == 2


def test_aggregate_checks():
    root = Path(__file__).parent / "results"
    d = json.loads((root / "graph21-direction.json").read_text())
    g = json.loads((root / "graph21-gradients.json").read_text())
    for keys in (
        ("more_wins", "same_win_count", "fewer_wins"),
        ("mapped_pair", "other_pair"),
    ):
        for field in ("mass", "dot_share"):
            assert sum(d["rank"][k][field] for k in keys) == pytest.approx(1, abs=1e-5)
    assert g["panels"]["fixed"] == 941 and g["panels"]["hold"] == 128
    assert sum(v["opposed"] for v in d["conflicts"].values()) == 365
    for row in g["traces"].values():
        for k in ("w1", "first"):
            assert len(row[k]) == 4
            for s in row[k]:
                assert s["kl"] <= 0.045
                if row["cap"] != "none":
                    assert s["slope"] <= 1.00001


def test_joy_choice_is_evaluated_on_the_other_stream_even_if_it_loses():
    from g21_transfer import paired

    x = [[[1, 0, 0.7], [1, 0, 0.3], [0, 0, 0]], [[0, 0, 0], [1, 0, 0.5], [1, 0, 0.5]]]
    (tie, a), (other, b) = paired(x)
    assert tie and not other
    np.testing.assert_allclose(a[1:], [[-0.5, -0.25], [0, 0.2]])
    np.testing.assert_allclose(b[1:], np.zeros((2, 2)))


def test_signal_audits_count_same_four_win_blocks():
    root = Path(__file__).parent / "results"
    r = json.loads((root / "graph21-reliability-start-fresh-base.json").read_text())
    for k, t in r.items():
        d = json.loads((root / f"graph21-noise-{k}.json").read_text())
        v = json.loads((root / f"graph21-transfer-{k}.json").read_text())
        assert d["label"] == t["source"] == v["source"]
        for h in ("Ironclad", "Silent"):
            x, y = d[h]["four_wins"]["all"], t[h]
            assert x["count"] == y["pairs"] and x["agreed"] == y["agree"]
            assert sum(x["squared_contrast_share"]) == pytest.approx(1)
            c = d[h]["two_wins_new_card"]
            assert (
                c["paid_2"]
                <= c["transfer_2"]
                <= c["co_play_2"]
                <= c["has_link_2"]
                <= c["both_win"]
            )
            assert v[h]["all"]["directions"] == 2 * y["counts"]["roots"]
