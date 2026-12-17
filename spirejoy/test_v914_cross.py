import pytest

pytest.importorskip("torch")


def test_joint_and_interaction_on_paired_starts():
    from v914_cross import contrasts

    a = [[0, 0], [1, 0.25]]
    b = [[1, 0.5], [1, 0.25]]
    c = [[0, 0], [1, 0.5]]
    d = [[1, 0.5], [1, 0.75]]
    changes = contrasts([a, b, c, d])
    assert changes["interaction"]["W"]["ci95"] == [0, 0]
    assert changes["interaction"]["WM"]["delta"] == 0.125
    assert changes["joint"]["WM"]["ci95"] == [0.5, 0.5]
    assert changes["build_given_C13"]["W"]["delta"] == 0.5
    with pytest.raises(ValueError, match="invalid score"):
        contrasts([a, b, c, [[0, 0.5], [1, 0.5]]])


def test_start_sensitivity_keeps_ties_and_matched_pairs():
    from v914_splits import sensitivity

    a = [((1, 0.25), [1], ["x"])] * 4
    b = [((1, 0.75), [1], ["x"]), a[0], ((0, 0), [1], ["y"]), a[0]]
    s = sensitivity(a, b, 2)
    assert [s[k] for k in ("higher", "lower", "ties")] == [1, 1, 2]
    assert s["first_WM_delta"] == 0.25 and s["repeat_WM_delta"] == -0.125
    assert s["same_rewards_and_end_deck"] == 3
    assert s["wm_changed_with_same_rewards_and_end_deck"] == 1
    assert s["leave_one_out_range"] == pytest.approx([-0.25 / 3, 0.5 / 3])
    with pytest.raises(ValueError, match="unpaired"):
        sensitivity(a, b[:2], 2)
