"""Protect the separation of the full run and local auxiliary outcomes."""

from copy import deepcopy

import pytest

from g26_eval import HEROES
from g76_exam import validate
from g76_panel import COUNT, START
from g76_play import ARMS, TEST
from g76_schedule import HOLD_COUNT, starts


def test_first_live_choice_only():
    actions = [
        [1, 0, 2],
        [1, 0, 1],
        [3, 0, 4],
        [2, 1, 3],
        [1, 0, 3],
        [1, 0, 1],
        [1, 1, 2],
    ]
    gates = [
        [0, 1, None, 0, "elite"],
        [1, 1, None, 1, "boss"],
        [5, 2, None, 2, "boss"],
        [6, 3, None, 3, "boss"],
    ]
    assert list(starts({"actions": actions, "gates": gates})) == [(1, actions[:3])]


def test_holdout_guards():
    exam = [
        [h, i * HOLD_COUNT + j, k]
        for i, (h, k) in enumerate((h, k) for h in HEROES for k in ("entry", "fight"))
        for j in range(HOLD_COUNT)
    ]
    validate(exam, set())
    with pytest.raises(ValueError):
        validate(exam, {exam[0][1]})
    other = deepcopy(exam)
    for overlap in (exam[1][1], TEST[0]):
        other[0][1] = overlap
        with pytest.raises(ValueError):
            validate(other, set())
    assert len(set(TEST)) == 1000
    assert not set(TEST).intersection(range(START, START + COUNT))
    assert ARMS["boost"].graph == 4 and not ARMS["off"].graph


def sample():
    decision = {"boss76": True, "is_combat": True}
    fork = {
        **decision,
        "branches": [{"won": 0}, {"won": 0}],
        "n_classes": 2,
        "arm_clear": [0, 1],
        "a": 1,
    }

    def run(kind, stream, local):
        return {
            "kind": kind,
            "hero": "Silent",
            "opening": 42,
            "stream": stream,
            "won": False,
            "clear": local,
        }

    return [
        (run("entry", 0, 1), [{}, fork, decision, {}]),
        (run("entry", 1, 0), [decision, {}]),
        (run("second", 0, 1), [fork]),
        (run("second", 1, 0), [decision]),
    ]


def test_local_return_boundary():
    pytest.importorskip("torch")
    from g76_policy import focus

    data = sample()
    original = deepcopy(data)
    kept, z = focus(data)
    assert z == {
        "pairs": 1,
        "forks": 1,
        "varies": 1,
        "alternatives": 2,
        "won": 1,
        "decisions": 3,
        "contrast": 1,
    }
    assert [r["won"] for r, _ in kept] == [1, 0]
    assert [r["won"] for r in kept[0][1][0]["branches"]] == [0, 1]
    assert data == original


@pytest.mark.parametrize(
    "changed", [{"is_combat": False}, {"arm_clear": [0]}, {"arm_clear": [0, 0]}]
)
def test_reject_bad_fork(changed):
    pytest.importorskip("torch")
    from g76_policy import focus

    data = sample()
    data[0][1][1].update(changed)
    with pytest.raises(ValueError):
        focus(data)


def test_different_episodes_cannot_pair():
    pytest.importorskip("torch")
    from g76_policy import focus

    data = sample()
    data[0][0]["opening"] += 1
    with pytest.raises(ValueError):
        focus(data)


def test_graph_leaders_share_mass_and_exclude_skip():
    import numpy as np

    from g76_alignment import leaders, mass

    top, rest = leaders([0.8, 0.2, 0.8, 5], [True, True, True, False])
    assert top.tolist() == [True, False, True, False]
    assert mass(top, rest, np.array([0.2, 0.2, 0.2, 0.4])) == pytest.approx(0)
    assert mass(top, rest, np.array([0.1, 0.2, 0.1, 0.6])) == pytest.approx(-1 / 6)
    with pytest.raises(ValueError):
        leaders([0.1, 0.1, 2], [True, True, False])


def test_reversed_winner_cannot_count_as_reproduced_alignment():
    import numpy as np

    from g76_alignment import agreement

    v = np.zeros((2, 2, 6))
    v[:, 0, 1] = 0.2
    v[:, 1, 5] = 0.3
    assert agreement(v, 5)["both_opposed"] == 1
    v[1] = v[1, ::-1].copy()
    assert agreement(v, 5)["opposed"] == 2
    assert agreement(v, 5)["both_opposed"] == 0


def test_linked_tick_requires_one_provider_and_full_evidence():
    from g76_settlement import upstream

    def events(tags):
        return [[i, [1, None, None, a]] for i, a in enumerate(tags)]

    install = [["play", 1], ["power", "A", 1, True, ["self", None]], ["finish", 1]]
    flash = ["flash", "A", "self"]
    grant = ["power", "Poison", 2, False, [9, None]]
    play = [["play", 2], flash, grant, flash, grant, ["finish", 2], ["hit", 9]]
    assert list(upstream(events(install + play), [(9, 3, 4)])) == [(0, 3, 9, 4)]
    assert not list(upstream(events(install + play), [(9, None, 4)]))
    mixed = install + play[:3] + play[4:]
    assert not list(upstream(events(mixed), [(8, 3, 4)]))
    assert not list(upstream(events(install * 2 + play), [(12, 6, 4)]))
