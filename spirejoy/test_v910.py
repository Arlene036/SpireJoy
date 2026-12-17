import pytest


def test_four_pass_treatment_uses_new_parents_only_on_even_updates():
    pytest.importorskip("torch")
    from v98_run import batch_for_epoch
    from v910_collect import BLOCK, SECOND

    assert len(SECOND) == len(BLOCK) == 8 and set(SECOND).isdisjoint(BLOCK)
    assert "".join(batch_for_epoch(i, False) for i in range(1, 5)) == "AAAA"
    assert "".join(batch_for_epoch(i, True) for i in range(1, 5)) == "ABAB"
    with pytest.raises(ValueError):
        batch_for_epoch(5, True)


def test_disjoint_parent_counts_do_not_multiply_by_epochs():
    pytest.importorskip("torch")
    from v910_run import pooled_support

    a = {("class", "X"): {"picked_parents": "1", "picked": "6", "offered": "18"}}
    b = {
        ("class", "X"): {"picked_parents": "2", "picked": "2", "offered": "3"},
        ("class", "Y"): {"picked_parents": "1", "picked": "3", "offered": "4"},
    }
    x, y = pooled_support(a, b)
    assert (x["picked_parents"], x["picked"], x["offered"]) == (3, 8, 21)
    assert (y["A_picked_parents"], y["B_picked_parents"]) == (0, 1)


def test_boss_means_reward_repeatability_and_preserve_the_original_peak():
    pytest.importorskip("torch")
    from v910_boss import two_scores

    one = {"per": [{"x": 1.0, "y": 0.0}, {"x": 0.0, "y": 0.0}], "S": 1.0}
    both = {"per": [{"x": 1.0, "y": 0.0}, {"x": 0.0, "y": 1.0}], "S": 1.0}
    assert two_scores(one, True) == (1.0, 0.5)
    assert two_scores(both, True) == (1.0, 1.0)
    assert two_scores({"per": []}, False) == (0.0, 0.0)
    with pytest.raises(ValueError):
        two_scores({"per": [{"x": 1.0}]}, True)
