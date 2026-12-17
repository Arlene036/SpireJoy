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
