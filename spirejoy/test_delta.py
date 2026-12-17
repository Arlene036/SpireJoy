import numpy as np
import pytest

from delta_audit import consistency, mix, moments, out_of_stream
from delta_data import advantage, returns
from delta_fit import TEMPERATURE, TRUST, guard, ridge
from delta_forks import render
from delta_report import follow_through
from delta_views import LABELS
from horizon_choices import render as menu_html
from test_video_rules import event, fight, strike


def test_reward():
    grid = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 1], [1, 0.7, 0.6]])
    np.testing.assert_allclose(returns(grid, True), [0, 1, 1, 1])
    np.testing.assert_allclose(
        returns(grid, False), [0, 0.2, 1, 0.2 + 0.4 * (0.49 + 0.6)]
    )
    for bad in ([0, 1, 0.1], [1, 2, 0], [0.5, 0.2, 0.2], [1, 0, np.nan], [1, 0]):
        with pytest.raises(ValueError):
            returns(bad, False)


def test_paired_credit():
    grid = np.array(
        [[[0.0, 0, 0], [1, 1, 1], [1, 0.5, 0.2]], [[1, 1, 1], [0, 0, 0], [1, 0.5, 0.2]]]
    )
    v = advantage(grid, False)
    assert v[0] == pytest.approx(v[1]) and v.sum() == pytest.approx(0)
    np.testing.assert_allclose(v[::-1], advantage(grid[::-1, ::-1], False))
    assert not advantage(np.ones((4, 3, 3)), False).any()
    with pytest.raises(ValueError):
        advantage(grid[:0], True)


def test_centered_ridge_and_guard():
    x = np.array([[1.0, 2], [3.0, 6], [4.0, 0]])
    v = np.array([1.0, -2, 1])
    w, l = ridge([x], [v], ["a"])
    z, _ = ridge([x + 7, x[::-1]], [v - 5, v[::-1]], ["a", "a"])
    np.testing.assert_allclose(w, z, atol=1e-10)
    assert l > 0
    with pytest.raises(ValueError):
        ridge([x], [v[:2]], ["a"])
    g = guard([(x, np.zeros(3))], w)
    assert TRUST - 1e-4 < g["tv"] <= TRUST and 0 < g["gain"] < 1 / TEMPERATURE


def test_holdout_is_not_used_for_choice():
    tied = mix(np.array([1.0, 1.0, 0.0]))
    assert list(tied) == [0.5, 0.5, 0]
    b = np.zeros((4, 2, 5))
    b[:2, 0] = 1
    b[2:, 1] = 1
    # Each 3/4 majority necessarily loses on the omitted stream.
    for row in out_of_stream(b).values():
        np.testing.assert_allclose(row, [-0.5] * 3)
    assert all(not v.any() for v in out_of_stream(0 * b).values())
    with pytest.raises(ValueError):
        out_of_stream(b[:3])


def test_repeated_moments():
    q = np.tile([0.0, 1.0], (4, 1))
    total, cross = moments(q)
    assert cross == total == 0.25
    q[2:] = 1 - q[2:]
    assert moments(q)[1] == pytest.approx(-1 / 12)
    b = np.zeros((4, 2, 5))
    assert consistency([1, 2], [b, b])["delta"]["ratio"] is None
    with pytest.raises(ValueError):
        moments(q[:1])


def test_manual_window():
    head = strike(1, 1, 9)
    head.insert(-1, event(1, "hit", 95, 1, 0, True))
    # Two packets, one play. No credit transfers to the next turn.
    assert follow_through(fight(*head, *strike(2, 2, 5))) == 0
    assert follow_through(fight(*head, *strike(1, 2, 5, -22))) == pytest.approx(1 / 3)
    auto = strike(1, 2, 5)
    auto[1][-1][3] = True
    assert follow_through(fight(*head, *auto)) == 0
    assert follow_through(fight(*head, event(1, "enemy"), *strike(1, 2, 5))) == 0


def test_pages():
    payload = [{"unsafe": "</script>"}]
    assert '<option value="joint">' in menu_html(payload, LABELS)
    assert '"unsafe":"</script>' not in render(payload)
    assert "__DATA__" not in render(payload)


def test_replay_requires_same_path_and_all_options(monkeypatch):
    import delta_confirm as c

    natural = {"picks": [[1, 2, [0, 1], 0, 15]]}

    def generate(start, stop):
        return [natural] + [
            {"fork": [15, 1, t, a, 2], "won": a}
            for t in range(start, stop)
            for a in range(2)
        ]

    old = generate(0, 4)
    new = generate(4, 6)
    monkeypatch.setattr(c, "read", lambda p: old if p.parent.name == "train" else new)
    monkeypatch.setattr(c, "ROLES", ["Ironclad"])

    class FakeScore:
        def __init__(self):
            self.reference = {"cut": 0.7}

        def target(self, g):
            return g["won"]

    monkeypatch.setattr(c, "Pulse", lambda _: FakeScore())
    rows = [
        {
            "role": "Ironclad",
            "seed": 23,
            "act": 1,
            "floor": 2,
            "options": ["a", "b"],
            "pick": {"joint": 0, "delta": 1},
            "branches": [[{"won": a, "high": a}] * 4 for a in range(2)],
        }
    ]
    actual = c.summarize([23], rows)
    assert actual["new_branches"] == 4
    assert actual["disagreements"][0]["delta"]["repeat"]["high"] == 2
    new[0] = {}
    with pytest.raises(ValueError, match="changed natural"):
        c.summarize([23], rows)
    new[0] = natural
    new[-1] = new[-2]
    with pytest.raises(ValueError, match="missing continuations"):
        c.summarize([23], rows)
