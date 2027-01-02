import numpy as np
import pytest

from g144_targets import relax


def test_consensus_required():
    p = np.array([0.97, 0.01, 0.02])
    y = np.array([0.90, 0.06, 0.04])
    one = [[0, 1, 0], [0.5, 0.55, 0.2]]
    assert np.array_equal(relax(p, y, one), y)
    assert np.array_equal(relax(p, y, np.ones((2, 3))), y)
    both = np.array([[0, 0.20, 0.30], [0.1, 0.20, 0.3]])
    result = relax(p, y, both)
    assert np.allclose(result, 0.3 * y + 0.7 * np.array([0, 1 / 3, 2 / 3]))
    order = [1, 2, 0]
    assert np.allclose(result[order], relax(p[order], y[order], both[::-1, order]))
    assert abs(result.sum() - 1) < 1e-8


def test_no_position_preference_on_ties():
    old = [0.5, 0.5, 0]
    assert np.array_equal(relax(old, old, [[0.2, 0.4, 0.41]] * 2), old)
    assert np.allclose(relax(old, old, [[0.2, 0.4, 0.5]] * 2), [0.15, 0.15, 0.7])


@pytest.mark.parametrize("x", [[[0, 1]], [[0.0, 1.0], [np.nan, 1]], [[1.0, 1.1]] * 2])
def test_missing_comparison(x):
    with pytest.raises(ValueError):
        relax([0, 1], [0.5, 0.5], x)


def test_actors_and_starts():
    import g144_play as play

    assert len(set(play.TEST)) == 1000 and min(play.TEST) > max(play.prev.TEST)
    for k in play.NEW:
        _cmd, e = play.settings(k, "Silent", play.TEST[0])
        assert e["SPIRE_BLIND51"].split(",")[6] == "49"
        assert e["SPIRE_RELATION"] == str(play.material(k))
    assert play.folder(play.ARMS["parent"]) == play.prev.folder(play.prev.ARMS["joint"])
    assert len({play.folder(play.ARMS[k]) for k in play.NEW}) == 4


def test_suffix_selection_is_independent_of_evaluation():
    from g144_suffix import evaluate_roots

    a = np.zeros((8, 3, 6))
    a[:4, 1, 0] = 1
    b = np.zeros((4, 3, 6))
    b[:, 0, 0] = 1
    a[4:, :, 0] = [0.55, 0.15, 0.9]
    result = evaluate_roots({"network": b, "assisted": a}, np.array([0, 0, 1]))
    assert result["network"][0] == pytest.approx(0.55)
    assert result["assisted"][0] == pytest.approx(0.15)
    assert result["probe"][0] == pytest.approx(0.9)
    assert result["disagree"] == 1


def test_parent_reproduces_both_reference_launches():
    import g144_play as play

    for hero in ("Ironclad", "Silent"):
        cmd, env = play.settings("parent", hero, 350100000)
        old, prior = play.prev.settings("joint", hero, 350100000)
        assert cmd == old
        assert env == prior
