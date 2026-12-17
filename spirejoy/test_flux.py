import pytest

from flux_reward import delayed, possible, term, terminal
from loom_reward import payout
from test_video_rules import event, fight, game


def interval(t=1, n=20, target=9, kind="Z", uid=7):
    states = [[kind, uid, n]]
    return [
        event(t, "play", 1, "x", False, 0, []),
        event(t, "power", kind, n, False, [target, None]),
        event(t, "finish", 1, "x", [[target, states]]),
        event(t, "hit", target, 40, 40 - n, False, [None, n, states]),
    ]


def test_delay_needs_repeated_changed_stack_and_exact_same_instance():
    a = interval()
    valid = fight(*a, *interval(2, 18))
    assert possible(valid)
    assert delayed(valid) == 1
    assert term(game(valid)) == 1
    assert term({"won": False}) == 0
    for other in (
        interval(2, 20),
        interval(2, 18, uid=5),
        interval(2, 18, kind="Q"),
        interval(2, 18, target=3),
    ):
        assert delayed(fight(*a, *other)) == 0
    assert not possible(fight(*a))
    assert not possible(fight(*a, *interval(2, 18, target=3)))
    assert delayed(
        fight(*a, *interval(2, 18), event(2, "hit", 9, 38, -50, True, [8, 90, []]))
    ) == pytest.approx(2**-0.5)


def test_joint_credit_never_pays_for_the_same_trace_twice():
    args = (1, payout(1, 0.4, 0.5), 0.4, 0.5)
    for x in (0, 0.1, 0.5):
        assert terminal(args, x) == args[1]
    assert terminal(args, 0.9) == payout(1, 0.4, 0.9)
    assert terminal((0, 0, 0, 0), 0) == 0
    with pytest.raises(ValueError):
        terminal((0, 0, 0, 0), 0.2)
