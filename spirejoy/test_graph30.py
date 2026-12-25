"""Synthetic receipts and archive invariants for the two-tower scratch study."""

import json
from pathlib import Path

import pytest

from g30_eval import SUBSET, TEST
from g30_rollout import ARMS, BASE, STEPS, panel, phase
from joyrm.scratch27 import fight
from joyrm.settled30 import credit, scalar, trace


def battle(rows):
    return {
        "events": [[i, [1, 0, 0, e]] for i, e in enumerate([["begin"], *rows])],
        "boss": "test",
        "observed": [[None, []] for _ in range(len(rows) + 1)],
        "cleared": True,
        "room": "boss",
    }


def play(n, before=None):
    return ["play", n, "FAKE", False, 0, before or []]


def finish(n, after=None):
    return ["finish", n, "FAKE", after or []]


def detached():
    state = [["Poison", 7, 8]]
    return battle(
        [
            play(1),
            ["power", "Poison", 8, False, [2, None]],
            finish(1, [[2, state]]),
            ["hit", 2, 3, -5, False, [None, 8, state]],
        ]
    )


def test_terminal_overkill_and_single_settlement():
    b = detached()
    assert trace(b)[0] == [(4, 1, 3)] and not trace(b, shifted=True)[0]
    assert scalar(fight(b)) == 0
    axes, receipt = credit(b)
    assert axes["burst"] == 3 / 60 and receipt["damage"] == 3
    b["events"].append([5, b["events"][4][1]])
    b["observed"].append([None, []])
    assert credit(b)[1]["damage"] == 3


@pytest.mark.parametrize(
    "case",
    ["source", "target", "amount", "absent", "late", "instance", "foreign", "direct"],
)
def test_no_credit_without_the_complete_chain(case):
    b = detached()
    hit = b["events"][4][1][3]
    if case == "source":
        hit[5][0] = "self"
    if case == "target":
        hit[1] = 8
    if case == "amount":
        hit[5][1] = 9
    if case == "absent":
        b["events"][3][1][3][3] = []
    if case == "late":
        b["events"][4][1][0] = 9
    if case == "instance":
        hit[5][2] = [["Poison", 8, 8]]
    if case == "foreign":
        b["events"][2][1][3][4][1] = 3
    if case == "direct":
        hit[4] = True
    assert not trace(b)[0]


def test_generated_link_needs_productive_action():
    b = battle(
        [
            play(8),
            ["power", "AnyAbility", 1, True, ["self", None]],
            finish(8),
            ["flash", "AnyAbility", "self"],
            ["gen", 2, "OTHER", "hand", True],
            play(2),
            ["hit", 2, 12, 7, True, ["self", 5, []]],
            finish(2),
        ]
    )
    assert credit(b)[1]["generated"] == 1
    b["events"][7][1][3][3] = 12
    assert credit(b)[1]["generated"] == 0
    b["events"][4][1][3][2] = 3
    assert not trace(b)[1]


def test_marked_card_requires_discard_and_activation():
    b = battle(
        [
            play(8),
            ["power", "AnyAbility", 1, True, ["self", None]],
            finish(8),
            play(9),
            finish(9),
            ["flash", "AnyAbility", "self"],
            ["discard", 9, "FAKE"],
            ["play", 9, "FAKE", True, 0, []],
            ["hit", 2, 6, 1, True, ["self", 5, []]],
            finish(9),
        ]
    )
    for i in range(7, 11):
        b["observed"][i][1] = [9]
    assert trace(b)[1] == [(1, 8, "marked")]
    assert credit(b)[1]["marked"] == 1
    b["events"][8][1][3][3] = False
    assert not trace(b)[1]


def test_factual_combat_compare_and_bad_suffix():
    b = detached()
    options = [[a, True, b["events"][1:], b["observed"][1:]] for a in range(2)]
    g = {"bosses": {"0": b}, "combat_panel": [[2, 0, 1, 1, 1, options]]}
    assert panel(g, "hard")[2][1][0]["joy"] == 0
    assert panel(g, "settled")[2][1][0]["joy"] > 0
    options[1][3] = []
    with pytest.raises(ValueError):
        panel(g, "hard")


def test_starts_and_schedule():
    assert len(set(TEST)) == 1000 and set(SUBSET) < set(TEST)
    assert not set(TEST).intersection(range(BASE, BASE + 8 * STEPS))
    for k in ARMS:
        for i in range(STEPS):
            assert phase(k, i) == (
                "win" if k == "win" else "joint" if i >= 48 else "boss"
            )


def test_development_evidence():
    p = json.loads(Path("results/graph30-probe.json").read_text())
    assert p["Silent"]["ticks"] > 0 and p["Silent"]["shifted"] == 0
    assert p["Silent"]["changed_runs"] < p["Silent"]["runs"]
    assert sum(r.get("active_draw", 0) for r in p["review"].values()) == 0


def test_comparison_mass_is_over_all_best_actions():
    import numpy as np

    from g30_signal import inspect

    opts = [{"clear": x, "hard": True, "joy": 0} for x in (False, True, True)]
    for p, rare in [(0.003, 1), (0.006, 0)]:
        r, d = inspect({"logits": np.log([1 - 2 * p, p, p]), "tactics": opts})
        assert r["rare_best"] == r["rare_clear"] == rare
        assert d[0] == pytest.approx(2 * p)
        assert d[2] == pytest.approx(2 * p * (1 - 2 * p) * 0.45)


def test_rank_gradient_rare_ties_and_padding():
    torch = pytest.importorskip("torch")
    from g30_pair import rank_loss

    z = torch.tensor([[0.0, -20.0, 16.0], [4.0, 4.0, -100.0]], requires_grad=True)
    a = torch.tensor([[0.0, 0.45, 2.0], [1.0, 1.0, 4.0]])
    legal = torch.tensor([[True, True, False], [True, True, False]])
    loss = rank_loss(z, a, legal)
    assert loss.item() == pytest.approx(9)
    loss.backward()
    assert z.grad[0].tolist() == pytest.approx([0.45, -0.45, 0])
    assert z.grad[1].tolist() == [0.0, 0.0, 0.0]
    with pytest.raises(ValueError):
        rank_loss(z, a, ~legal)


def test_confirmation_uses_new_openings():
    from g30_pair_eval import CASES, CHECK, OFF
    from g30_signal import SEEDS

    starts = [TEST, CASES, CHECK, SEEDS, range(BASE, BASE + 8 * STEPS)]
    assert len(CASES) == 1000 and set(OFF) < set(CASES)
    assert len(set().union(*starts)) == sum(map(len, starts))


def test_aggregate_lineage_and_matched_controls():
    main = json.loads(Path("results/graph30.json").read_text())
    confirm = json.loads(Path("results/graph30-pair.json").read_text())
    fixed = json.loads(Path("results/graph30-fixed.json").read_text())
    greedy = json.loads(Path("results/graph30-greedy.json").read_text())
    for k in ("settled", "win"):
        assert main["locks"][k] == confirm["locks"][k]["evaluation"]
    for k in ("settled", "rank"):
        assert (
            fixed["locks"][k] == greedy["locks"][k] == confirm["locks"][k]["evaluation"]
        )
        for hero in ("Silent", "Ironclad"):
            ref = confirm["cells"][k][hero]
            assert greedy["per_hero"] == ref["runs"] == 1000
            assert (
                greedy[hero]["means"][k + "-sample"]["floor"] == ref["means"]["floor"]
            )
            assert (
                fixed[hero][k]["menus"] == confirm["signal"]["settled"][hero]["menus"]
            )
    review = json.loads(Path("results/graph30-follow.json").read_text())["review"]
    assert review["before_actions"] == 99 and review["after_actions"] == 21
    assert review["later_draw"] == 11 and review.get("active_draw", 0) == 0
