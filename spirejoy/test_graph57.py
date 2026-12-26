"""Scratch 57 invariants. Check exact forks, graph replay and loss isolation."""

from copy import deepcopy

import numpy as np
import pytest

from g56_pilot import TEST as PRIOR
from g56_policy import MID, STEPS
from g56_policy import START as FIRST
from g57_context import effect, study
from g57_panel import SEEDS
from g57_play import ARMS, TEST, settings
from g57_policy import START, progress, shaped
from joyrm.scratch27 import reward


def test_split():
    items = [
        *range(FIRST, FIRST + 8 * MID),
        *PRIOR,
        *range(START, START + 8 * MID),
        *SEEDS,
        *range(154700000, 154700006),
        *TEST,
    ]
    assert len(set(items)) == len(items)
    assert len(TEST) == 1000 and STEPS == 2 * MID
    assert ARMS["full"]._replace(graph=False) == ARMS["off"]
    for k in ("course", "strict", "distill", "victory"):
        assert ARMS["full"]._replace(arm=k) in ARMS.values()


def test_swap():
    def command(key):
        return settings(key, "Silent", 123, False)[0]

    for k, build, combat in [
        ("swapBuild", "full", "course"),
        ("swapCombat", "course", "full"),
    ]:
        c = command(k)
        assert c[1] == c[-1] == command(build)[1]
        assert c[2] == command(combat)[2]
    assert command("raw") == command("cool")
    assert settings("cool", "Silent", 1)[1]["SPIRE_TEMP47"] == "0.3"


def test_shaping():
    fail = {"won": 0, "joy": 0.24, "acts": 0, "cleared": 0}
    mid = dict(fail, cleared=4)
    win = dict(fail, won=1, acts=2, cleared=11)
    data = [(mid, [{"branches": [win, fail]}])]
    ref = deepcopy(data)
    assert progress(mid, 0) == 1
    assert progress(mid, 1) == 0.2
    assert progress(win, 1) == 1
    assert progress(dict(win, hp=99, slots=12, skip=7), 0.5) == 1
    ((x, (a,)),) = shaped(data, 1)
    assert data == ref
    assert reward(x, "joint") == pytest.approx(0.18)
    assert [reward(q, "joint") for q in a["branches"]] == pytest.approx([0.92, 0.12])


def test_context():
    e = np.zeros((2, 10))
    e[0, 0] = 0.5
    obs = ([0.6, 0], [0, 0.5], e, [0.6, 0.5])
    p, q = effect(*obs)
    assert p.argmax() == 1 and q.argmax() == 0
    with pytest.raises(ValueError):
        effect([0, 0], *obs[1:])
    v = study(
        [{"picks": [[1, 3, [[17, 9], [18, 0]], 0, 12]], "context57": [[12, [], *obs]]}],
        {9: ("card", "FAKE")},
        {},
    )
    assert v["menus"]["edge"]["flipped"] == 1
    assert not v["offers"]


def test_ties_and_non_play_choices():
    pytest.importorskip("torch")
    from g57_audit import agreement

    r = {"cls_kind": np.array([1, 2, 3])}
    q = [np.array([-2.0, -2.0, 0.0])]
    z = [np.array([2.0, 1.0, 0.0])]
    assert agreement([r], q, z)["agree"][0] == 0
    assert agreement([r], q, z, True) == {"n": 0}
    q[0][0] = 0.0
    assert agreement([r], q, z)["agree"][0] == 1
    assert agreement([r], q, z, True)["agree"][0] == 1


def test_strata_reject_nonchoices():
    from g57_skip import by_act

    a = [1, 3, [[17, 42]], 0, 1]
    b = [2, 19, [[17, 42], [18, 0]], 1, 77]
    c = [2, 20, [[17, 73], [18, 0]], 0, 80]
    d = {"picks": [a, b, c]}
    assert list(by_act([d], 1)) == []
    assert list(by_act([d], 2)) == [(d, b)]


def test_teacher_excludes_search_at_student_readout():
    torch = pytest.importorskip("torch")
    from unittest.mock import patch

    import g57_train as train

    model = torch.nn.Linear(1, 2, bias=False)
    with torch.no_grad():
        model.weight.zero_()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
    scores = torch.zeros(1, 2, 10)
    scores[:, 1, 0] = -4

    class Readout(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.student = model

        def forward(self, b, edge):
            assert not edge.count_nonzero()
            return self.student(b)

    with patch.object(
        train,
        "batch",
        return_value=(
            torch.ones(1, 1),
            scores,
            None,
            torch.ones(1, 2, dtype=torch.bool),
        ),
    ):
        stats = train.distill(
            Readout(),
            optimizer,
            [({}, [{"is_combat": True, "n_tok": 1}, {"is_combat": False}])],
            0,
        )
    assert stats["menus"] == 1
    assert model.weight[0] > model.weight[1]
