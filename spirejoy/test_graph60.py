"""Checks for independent interventions, centering and consistent probabilities."""

from types import SimpleNamespace

import pytest

from g59_policy import TEST as PREVIOUS
from g60_bank import tasks
from g60_pilot import DEV, TEMP
from g60_play import ARMS, settings
from g60_policy import END, FIRST, PLANS, START, TEST, parent
from joyrm.combat60 import History, outcomes


def test_partitions():
    held = tasks("hold")
    assert len(held) == len(set(held))
    strata = [
        set(TEST),
        set(PREVIOUS),
        set(DEV),
        set(range(START, START + 8 * (END - FIRST))),
        set(range(160700000, 160700006)),
        {s for _, _, s, _ in held},
    ]
    assert len(TEST) == len(set(TEST)) == 1000
    assert len(set.union(*strata)) == sum(map(len, strata))
    assert {v for k, v in PLANS.items() if parent(k) == "course"} == {
        (mode, weight) for mode in ("unit", "all") for weight in (0.0, 0.25)
    }
    assert PLANS["victory"] == ("unit", 0.0)


def test_switches():
    c, e = settings("full", "Silent", 9)
    for k in ("full", "mixed", "fight", "draft", "route"):
        a, b = settings(k, "Silent", 9)
        assert c == a
        assert b == dict(e, SPIRE_FAMILIES60=",".join(map(str, TEMP[ARMS[k].mode])))
    a, b = settings("off", "Silent", 9)
    assert a == c and b["SPIRE_RELATION"] != e["SPIRE_RELATION"]
    assert ARMS["off"]._replace(graph=True) == ARMS["full"]
    a, b = settings("greedy", "Silent", 9)
    assert e == b and a[:5] + a[6:] == c[:5] + c[6:] and a[5] == "eval"


def test_history_ignores_other_roles_and_future_outcomes():
    bank = History()
    rows = [(1, "monster", True), (1, "boss", False)]
    assert bank.center("A", rows[0]) == 0.5
    assert bank.center("A", rows[1]) == -0.5
    bank.observe([({"hero": "A", "battles": rows}, [])])
    assert bank.center("A", rows[0]) == pytest.approx(1 / 3)
    assert bank.center("A", rows[1]) == pytest.approx(-1 / 3)
    assert bank.center("B", rows[0]) == 0.5
    assert bank.center("A", (2, "monster", False)) == -0.5
    b = {"act": 1, "room": "monster", "cleared": True}
    fail = dict(b, cleared=False)
    assert outcomes({"bosses": {"1": fail, "0": b}}) == [rows[0], (1, "monster", False)]
    with pytest.raises(ValueError):
        outcomes({"bosses": {"0": fail, "1": b}})


def test_action_family_scaling_and_credit():
    torch = pytest.importorskip("torch")
    from g60_ppo import local
    from g60_rows import Fresh

    episode = {"hero": "A", "battles": [(2, "boss", False)]}
    assert local({"is_combat": False}, episode, History()) == 0
    assert local({"is_combat": True, "fight": 0}, episode, History()) == -0.5
    f = SimpleNamespace(mode="all", logits=lambda b, e: torch.full((2, 2), 3.0))
    b = SimpleNamespace(
        is_combat=torch.tensor([False, False]), dtype=torch.tensor([10, 12])
    )
    assert torch.allclose(
        Fresh.forward(f, b, None), torch.tensor([[1.0, 1.0], [7.5, 7.5]])
    )
    b.is_combat.fill_(True)
    assert torch.allclose(Fresh.forward(f, b, None), torch.full((2, 2), 10.0))


def test_evidence_separates_tied_cards_from_skipping():
    pytest.importorskip("torch")
    import numpy as np

    from g55_bank import FIELDS
    from g60_audit import evidence

    table = np.zeros((2, 4, len(FIELDS)))
    table[:, 0, FIELDS.index("joy")] = 1.0
    table[:, 3, FIELDS.index("joy")] = 1.0
    data = [{"cls_kind": np.array([17, 17, 17, 18]), "returns": table}]
    bare = {"full": [np.array([0.0, 0.0, 1.0, 50.0])], "base": [np.zeros(4)]}
    c = evidence(data, [np.array([1.0, 1.0, 0.0, 5.0])], bare, True)
    assert c["opposed"] == 1 and c["joy"]["both_positive"] == 1
    assert c["joy"]["delta"][0] == 0.5
    assert evidence(data, [np.zeros(4)], bare, True) == {"n": 0}


def test_all_legal_sensitivity_matches_differentiation():
    pytest.importorskip("torch")
    import numpy as np

    from g60_signal import sensitivity

    z = np.array([-9.0, 0.0, 1.0, 2.0])
    q = np.array([1.0, 0.1, 0.2, -0.3])
    for t in (1.0, 3.0):
        p, b = sensitivity(z, t)
        for i, e in enumerate(np.eye(len(z))):
            delta = 1e-5 * e
            diff = (
                (sensitivity(z + delta, t)[0] - sensitivity(z - delta, t)[0]) @ q / 2e-5
            )
            other = e == 0
            expected = b[i] * (q[i] - np.average(q[other], weights=p[other]))
            assert diff == pytest.approx(expected, abs=1e-9)
