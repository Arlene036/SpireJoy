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


def test_stop_at_first_different_decision_requires_an_identical_state():
    from g21_prefix import compare

    x = {
        "index": 0,
        "a": 0,
        "logits": np.array([1, 0]),
        "dtype": 10,
        "is_combat": False,
        "n_classes": 2,
    }
    y = {**x, "a": 1}
    kind, stat = compare([([x, x], {}), ([y], {})])
    assert kind == "draft" and stat["draft"] == 1
    assert compare([([x], {}), ([{**x, "index": 1}], {})])[0] == "incomplete"
    assert compare([([x], {0: "old"}), ([y], {0: "other"})])[0] == "context"
    assert compare([([x], {}), ([x], {})])[0] == "same"


def test_permute_only_mapped_cards_and_all_their_neighbor_slots():
    torch = pytest.importorskip("torch")
    from g21_matched import shift

    x = torch.arange(5).reshape(1, 5)
    b = {
        "graph": x.unsqueeze(-1),
        "mapped": torch.tensor([[True, False, True, False, False]]),
        "legal": torch.tensor([[True, True, True, True, False]]),
        "neighbors": x.unsqueeze(1),
        "adjacent": x.unsqueeze(1) * 10,
    }
    (y,), _ = shift(([b], None), 1)
    assert y["graph"].flatten().tolist() == [2, 1, 0, 3, 4]
    assert y["adjacent"].flatten().tolist() == [20, 10, 0, 30, 40]
    assert b["neighbors"].flatten().tolist() == list(range(5))
    (z,), _ = shift(([y], None), -1)
    for k, v in b.items():
        torch.testing.assert_close(z[k], v)


def test_training_replay_prefix_sources_and_totals():
    root = Path(__file__).parent / "results"
    r = json.loads((root / "graph21-prefix.json").read_text())
    for k in ("fresh", "winfresh"):
        assert (
            r[k]
            == json.loads((root / f"graph21-data-{k}.json").read_text())["inputs"][
                "files"
            ]["labels"]
        )
    for h in ("Ironclad", "Silent"):
        q = r[h]["first"]
        assert sum(q.values()) == 64 and set(q) <= {"same", "draft", "build", "combat"}
        assert all(n <= r[h]["common_prefix"][k] for k, n in q.items() if k != "same")


def test_matched_controls_keep_win_and_joy_denominators_distinct():
    root = Path(__file__).parent / "results"
    report = json.loads((root / "graph21-matched.json").read_text())
    receipt = json.loads((root / "graph21-data-base.json").read_text())
    assert report["source"] == receipt["inputs"]["files"]["labels"]
    for h in ("Ironclad", "Silent"):
        for v in report[h].values():
            assert v["total"]["menus"] == receipt["totals"][h]["roots"]
            assert v["conditional"]["menus"] == v["counts"].get("changed", 0)
            assert len(v["total"]["mean"]) == 2


def test_fixed_menu_aggregate_handles_duplicates_and_upgrades():
    from g21_collect import ROLES
    from g21_stage_report import ACTORS, aggregate

    rows = [
        {
            "hero": i,
            "n": i + 1,
            "actors": {k: [0, 2, 1, -1] for k in (*ACTORS, "chronology")},
            "offers": ["a+", "a", "b", "跳过"],
        }
        for i in range(2)
    ]
    for h, v in aggregate(rows).items():
        assert h in ROLES and v["picks"]["a"]["menus"] == 1
        assert v["picks"]["a"]["guide"] == 1 and v["picks"]["b"]["guide"] == 0


def test_graph_cannot_overrule_skip_or_change_unmapped_winner():
    from g21_offer_gap import one_menu

    opts = [[17, 1], [17, 2], [18, 0]]
    for index, reason in [(2, "skip"), (1, "outside")]:
        y = np.eye(3)[index]
        r = dict(
            one_menu(
                opts,
                y,
                y,
                [1, 0, 0],
                index,
                ["a", "b", None],
                [True, False, False],
                100,
            )
        )
        assert r["a"][reason] == 1 and not r["a"]["prior_double"]


def test_offer_bound_allows_crossing_only_if_all_rivals_can_be_beaten():
    from g21_offer_gap import one_menu

    # At t=0 B loses to A. Before t=2 C has already overtaken B.
    opts = [[17, 1], [17, 2], [17, 3], [17, 2], [18, 0]]

    def audit(score, b):
        return dict(
            one_menu(
                opts,
                score,
                score,
                [0, b, 2, 0, 0],
                0,
                ["a", "b", "c", "b", None],
                [True] * 4 + [False],
                1.75,
            )
        )

    x = audit([2, 0, -1, -2, -5], 1)
    assert x["b"]["menus"] == 1 and x["b"]["blocked"] == 1
    assert x["c"]["possible"] == 1 and x["c"]["prior_double"] == 1
    assert audit([2, 0, -1, -2, -5], 0)["b"]["dominated"] == 1
    assert audit([2, 0, -1, -2, -5], 1.3)["b"]["blocked"] == 1
    assert audit([2, 0, -1, -2, -5], 1.5)["b"]["prior_double"] == 1


def test_extra_highlights_can_come_from_one_sided_wins():
    from g21_paired_wins import compare

    grid = compare([[0, 2], [0, 2], [1, 1], [2, 2], [2, 1]])
    assert grid["common_wins"] == 3
    assert grid["within"] == -1 and grid["one_sided"] == 2
    assert grid["total"] == 1 and grid["table"][0][2] == 2
    with pytest.raises(ValueError):
        compare([[2, 3]])
