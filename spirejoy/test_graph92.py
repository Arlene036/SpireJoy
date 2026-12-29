"""Synthetic cases for the late curriculum, self-teaching objective and sampler."""

from copy import deepcopy

import pytest

from g26_eval import HEROES
from g92_mix import BIN, configure
from g92_schedule import positions, select


def encounter():
    return {
        "won": 0,
        "acts": 2,
        "gates": [[0, 2, 0, 0, "boss"], [1, 3, 0, 1, "monster"], [6, 3, 0, 2, "boss"]],
        "actions": [
            [k, i, n]
            for i, (k, n) in enumerate(
                [
                    (10, 3),
                    (10, 4),
                    (10, 3),
                    (10, 1),
                    (10, 2),
                    (3, 2),
                    (1, 1),
                    (2, 2),
                    (1, 5),
                    (3, 2),
                ]
            )
        ],
    }


def test_92_locations():
    x = encounter()
    assert positions(x) == ([2, 4], [7, 8])
    x["actions"] = x["actions"][:7]
    assert positions(x) == ([2, 4], [])
    x["gates"].pop()
    assert positions(x) == ([], [])
    x["gates"].pop()
    assert positions(x) == ([], [])


def test_92_reset_plan():
    rows = [
        {
            "hero": h,
            "opening": s,
            "best": encounter(),
            "history": [],
            "initial": [False],
        }
        for h in HEROES
        for s in range(10, 14)
    ]
    batch = [
        [h, -i, phase, []]
        for i, (h, phase) in enumerate(
            (h, p) for h in HEROES for p in ("fresh", "late", "lead2")
        )
    ]
    plan = [deepcopy(batch) for _ in range(68)]
    stats = select(rows, plan)
    assert plan[:64] == [batch] * 64
    for h in HEROES:
        for group in plan[64:]:
            fresh, draft, lead = [slot for slot in group if slot[0] == h]
            assert fresh in batch and draft[1] != lead[1]
            assert len(draft[3]) in (2, 4) and len(lead[3]) in (7, 8)
            for slot in (draft, lead):
                assert slot[3] == encounter()["actions"][: len(slot[3])]
        assert sum(stats[h]["draft"].values()) == 4
    with pytest.raises(ValueError, match="insufficient"):
        select(rows[:1], plan)


@pytest.mark.parametrize(
    ("mode", "code"), [("long", "35"), ("rank", "39"), ("family", "40"), ("none", "35")]
)
def test_92_configuration(mode, code):
    cmd = ["runner"]
    env = {"SPIRE_BLIND51": "3,4,30,110,130,150,33,4", "SPIRE_EXTRA54": "65"}
    configure(cmd, env, mode)
    spec = env["SPIRE_BLIND51"].split(",")
    assert cmd[0] == BIN and spec[6] == code
    assert (spec[0] == "0") == (mode == "none")
    with pytest.raises(ValueError):
        configure(cmd, env, "unknown")


def test_92_detached_masked_conditional():
    t = pytest.importorskip("torch")
    from g92_policy import losses

    student = t.tensor([[0.0, 0.0, 0.0, 25.0]], requires_grad=True)
    teacher = t.tensor([[0.0, 1.0, 2.0, 25.0]], requires_grad=True)
    mask = t.tensor([[True, True, True, False]])
    kind = t.tensor([[1, 2, 3, 1]])
    base, extra, count = losses(student, teacher, mask, kind)
    p = teacher[0, :3].detach().softmax(0)
    weight = p[:2].sum()
    conditional = p[:2] / weight
    assert count == 1
    t.testing.assert_close(
        extra, weight * (conditional * (conditional * 2).log()).sum()
    )
    t.testing.assert_close(losses(student + 7, teacher - 3, mask, kind)[1], extra)
    (base + extra).backward()
    assert teacher.grad is None and student.grad[0, 3] == 0
    for n in (0, 1):
        kind.fill_(3)
        kind[0, :n] = 1
        base, extra, count = losses(student, teacher, mask, kind)
        assert t.isfinite(base) and extra == 0 and count == 0


def test_92_combat_decomposition():
    t = pytest.importorskip("torch")
    from g92_audit import split

    raw = t.tensor(
        [
            [0.0, 1.0, 2.0, 3.0],
            [3.0, 1.0, -1.0, 5.0],
            [0.0, 0.0, 0.0, 0.0],
            [3.0, 2.0, 1.0, 0.0],
        ]
    )
    assist = -raw
    mask = t.tensor(
        [[1, 1, 0, 0], [1, 0, 1, 1], [0, 0, 0, 0], [0, 1, 0, 0]], dtype=t.bool
    )
    for mode in ("rank", "family"):
        other, order = (raw, assist) if mode == "rank" else (assist, raw)
        mix = split(raw, assist, mask, mode)
        t.testing.assert_close(mix.softmax(1)[~mask], other.softmax(1)[~mask])
        for i, m in enumerate(mask):
            if m.any():
                t.testing.assert_close(mix[i, m].softmax(0), order[i, m].softmax(0))
    with pytest.raises(ValueError):
        split(raw, assist, mask, "unknown")


def test_92_changed_action_set():
    pytest.importorskip("torch")
    from g92_report import forks

    def menu(x):
        return {
            "hero": "Silent",
            "opening": 11,
            "at": 2,
            "act": 3,
            "options": 2,
            "values": x * 4,
        }

    a = menu([[0, 0.5, 0, 0, 0, 0], [1, 0.4, 0, 0, 0, 0]])
    b = menu([[0, 0.5, 0, 0, 0, 0], [0, 0.4, 0, 0, 0, 0]])
    c = menu([[0, 0.4, 0, 0, 0, 0], [1, 0.4, 0, 0, 0, 0]])
    result = forks([{"outcomes": [a, b, c]}], "Silent")
    assert result == {
        "menus": 3,
        "changes": 2,
        "disjoint": 1,
        "third": 3,
        "offsets": 1,
        "varying_offsets": 1,
        "varying_openings": 1,
    }


def test_92_label_scope():
    pytest.importorskip("torch")
    from g92_signal import crossed, influence

    r = {"kinds": [17, 17, 18], "hero": "Silent", "opening": 8}
    values = [[0, 0.5, 0, 0, 0, 0], [1, 0.3, 0, 0, 0, 0], [0, 0.6, 0, 0, 0, 0]]
    zero = [[0, *v[1:]] for v in values]
    first = dict(r, values=values + zero * 3)
    other = dict(r, values=zero + values * 3)
    t = influence([{"outcomes": [first, other]}], "Silent")
    assert t["changed"] == t["top_disjoint"] == t["stop_flipped"] == 1
    assert t["eligible"] == 2
    by = {
        k: [{"clear": v}]
        for k, v in zip(
            ("full_net", "rank", "family", "full"), (0, 1, 0, 1), strict=True
        )
    }
    x = crossed(by, "clear")
    assert x["rank"][0] == 1 and x["family"][0] == x["interaction"][0] == 0


def test_92_repeated_starts():
    pytest.importorskip("torch")
    from g92_signal import exposure

    roots = [["Silent", 1, "late", []], ["Silent", 2, "draft", []]]
    b = {
        "forks": {
            "Silent/late": {"pairs": 1, "wins": 2},
            "Silent/draft": {"pairs": 1, "wins": 0},
        }
    }
    x = exposure([b, b], [roots, roots])
    assert x["counts"] == [4] and x["starts"] == 8 and x["unique"] == 1
    with pytest.raises(ValueError):
        exposure([b], [[]])


def test_92_diagnostic_groups_by_run():
    pytest.importorskip("torch")
    from g92_followup import aggregate

    def row(v):
        return {
            "branches": 6,
            "raw": v,
            "assisted": 0.2,
            "play": [v] * 6,
            "rest": [0] * 6,
            "difference": [v] * 6,
        }

    out = aggregate([[row(1), row(1)], [row(0)], [{"censored": True}], []])
    assert out["usable_runs"] == 2 and out["picked_runs"] == 4
    assert out["play"] == [0.5] * 6 and out["held_trajectories"] == 18
    assert out["censored"] == 1 and out["fights"] == 3
    assert "play" not in aggregate([[]])


def test_92_fixed_graph_and_replay():
    import numpy as np

    from g92_match import measure, project

    z = [0.0, 0.0, 1.0]
    take = np.array([True, True, False])
    edges = np.zeros((3, 10))
    edges[0, 0] = 1
    strong = project(z, edges, take, 1)
    weak = project(z, edges, take, 0)
    assert strong[0] > weak[0] and weak[2] == strong[2]
    row = {
        "picks": [(1, 0, [(17, 1), (17, 2), (18, 0)], 0, 1)],
        "context57": [(1, [], [], z, edges, np.log(strong))],
    }
    vocab = {1: ("card", "A_CARD"), 2: ("card", "B_CARD")}
    out = measure([row], ["A", "C"], vocab)
    assert out["cards"]["C"]["mass"] is None
    assert out["cards"]["A"]["mass"][1] == pytest.approx(strong[0])
    edges[0, 0] = 0
    with pytest.raises(ValueError, match="wrong policy"):
        measure([row], ["A"], vocab)
