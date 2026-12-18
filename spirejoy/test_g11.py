"""Regression checks for new streams, paired interventions and attribution."""

import numpy as np
import pytest

from g11_extra import checked, select
from g11_fit import materialize
from g11_probe import responses
from g11_run import PREVIOUS, TEST, TRAIN
from g11_support import validate
from g11_use import repeat


def test_direction_parameters():
    torch = pytest.importorskip("torch")
    latent = torch.arange(12, dtype=torch.float32).reshape(4, 3).requires_grad_()
    assert materialize(latent, False) is latent
    w = materialize(latent, True)
    torch.testing.assert_close(w[::2] + w[1::2], latent[::2])
    torch.testing.assert_close(w[::2] - w[1::2], 3 * latent[1::2])
    w.sum().backward()
    assert not latent.grad[1::2].any()
    assert latent.grad[0::2].eq(1).all()
    assert not materialize(torch.zeros_like(latent), True).any()


def test_schedule_cannot_see_outcome():
    x = [[1, 0, 0, 0, 0], [0, 0, 0, 0, 1]]
    rows = [
        [1, None, None, None, x, [0, 2]],
        [2, None, None, None, [x[1]] * 2, [0, 9]],
        [3, None, None, None, x, [0, 4]],
    ]
    assert select({"kg": rows}, [1, 2, 3]) == 3
    assert select({"kg": rows[::-1], "won": True, "picks": []}, [1, 2, 3]) == 3
    assert select({"kg": rows}, [1, 2]) == 2
    assert not set(TEST).intersection(TRAIN + PREVIOUS)
    assert len(TEST) == len(set(TEST)) == 128


def test_repeats_require_new_streams_and_each_legal_choice():
    g = {"picks": [[3, 40, [[17, 3], [18, 0]], 1, 21]]}
    rows = [{"fork": [21, 3, r, a, 2]} for r in (65, 66) for a in range(2)]
    checked(g, 21, rows)
    for bad in [
        rows[:-1],
        rows + [rows[0]],
        rows[:2] * 2,
        [{**x, "cap": True} for x in rows],
    ]:
        with pytest.raises(ValueError):
            checked(g, 21, bad)


def test_trained_and_new_streams_are_separated():
    pay = np.zeros((4, 2, 2))
    pay[:2, 0, 1] = 0.25
    pay[2:, 1, 1] = 0.5
    s = validate(pay, 0, {"a": 1, "b": 0})
    assert s["a"]["train"] == -0.25 and s["a"]["independent"] == 0.5
    assert s["a"]["both_better"] and not s["b"]["changed"]
    with pytest.raises(ValueError):
        validate(pay[:2], 0, {"a": 0})


def test_orientation_delta_invariant_to_state_and_card_offsets():
    scores = np.array([[1.0, 3.0, 0.0, 0.0], [-1.0, 0.0, 2.0, 1.0]])
    pairs = [(0, 1, 0, 3)]
    delta = responses(scores, pairs)
    assert delta["mean"] == 3 and delta["positive"] == 1
    scores += np.array([2.0, -1.0])[:, None] + np.array([8.0, -3.0, 9.0, 1.0])
    assert responses(scores, pairs)["mean"] == 3
    assert responses(scores[::-1], pairs)["mean"] == -3


def battle(turns):
    events = []
    for turn, terms in enumerate(turns, 1):
        events.extend([[len(events) + j, [turn, 1, 0, a]] for j, a in enumerate(terms)])
    return {"original": [1, 3], "events": events}


def attack(uid, name="A", targets=(1,), tag="self"):
    return [
        ["play", uid, name, False, 1],
        *[["hit", target, 7, 5, True, [tag, 2, []]] for target in targets],
        ["finish", uid, name],
    ]


def test_multi_hits_are_not_replays():
    a = repeat(battle([attack(1, targets=(1, 1, 1))]))
    assert a["multi_hit"] and not a["same_name"] and not a["same_original"]
    aoe = repeat(battle([attack(1, targets=(1, 2))]))
    assert not aoe["multi_hit"]
    assert not repeat(battle([attack(1, tag="other")]))["any_direct"]


def test_original_uid_separates_duplicates_and_redraw():
    copied = repeat(battle([attack(1) + attack(2)]))
    assert (
        copied["same_name"]
        and copied["different_originals"]
        and not copied["same_original"]
    )
    token = repeat(battle([attack(1) + attack(4)]))
    assert (
        token["same_name"] and token["generated"] and not token["different_originals"]
    )
    no_draw = repeat(battle([attack(1) + attack(1)]))
    assert no_draw["same_original"] and not no_draw["draw_return"]
    redraw = [["draw", 1, "A", False]]
    fast = repeat(battle([attack(1) + redraw + attack(1)]))
    assert fast["draw_same_turn"] and fast["draw_return"]
    slow = repeat(battle([attack(1), redraw + attack(1)]))
    assert slow["draw_return"] and not slow["draw_same_turn"] and not slow["same_name"]
