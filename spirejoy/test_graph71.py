"""Check the actual rewards passed to the existing PPO packer and the reporting split."""

from copy import deepcopy

import pytest

from g69_play import TEST as OLD
from g70_play import TEST as PRIOR
from g71_credit import engine, learner_view, value
from g71_panel import COUNT, START
from g71_play import KEYS, PRE, STEPS, TEST
from g71_schedule import FRESH, HEROES, assemble, validate
from g71_signal import eligible
from g71_windows import measure, signature
from joyrm.scratch27 import reward


def test_credit_only_after_draft(monkeypatch):
    monkeypatch.setattr("g71_credit.credit", lambda b, limit: (b, None))
    b = {"events": [], "chain": 1, "flow": 0.5, "reuse": 0}
    empty = {**b, "chain": 0, "flow": 0}
    g = {"bosses": dict(enumerate([empty, b, b, b, empty]))}
    g["bosses"] = {str(k): v for k, v in g["bosses"].items()}
    assert engine(g, 1) == {"engine": 0.5, "observed": 3}
    assert engine(g, 3)["engine"] == pytest.approx(1 / 6)
    assert engine(g, 5) == {"engine": 0, "observed": 0}
    del g["bosses"]["1"]
    with pytest.raises(ValueError, match="history"):
        engine(g, 1)


@pytest.mark.parametrize("name", KEYS)
def test_consumed_return(name):
    m = {"won": 0, "joy": 0.6, "acts": 1, "cleared": 5}
    draft = {**m, "engine": 0.2}
    combat = {**m, "won": 1, "acts": 2}
    data = [
        (
            m,
            [
                {"dtype": 10, "branches": [draft]},
                {"dtype": 1, "branches": [combat]},
                {"dtype": 7},
            ],
        )
    ]
    before = deepcopy(data)
    ((v, rows),) = learner_view(data, name)
    phase = "win" if name == "win" else "joint"
    expected = {"full": 0.2, "terminal": 0.3, "win": 0, "bare": 0.2, "bridge": 0.325}
    assert reward(rows[0]["branches"][0], phase) == pytest.approx(expected[name])
    assert reward(rows[1]["branches"][0], phase) == pytest.approx(
        1 if name == "win" else 0.8
    )
    assert reward(v, phase) == pytest.approx(
        0.425 if name == "bridge" else 0 if name == "win" else 0.3
    )
    assert rows[2] == data[0][1][2]
    assert data == before
    assert rows[0]["branches"][0]["won"] == 0


def test_false_exposure():
    r = {"take": [True, True, False], "observed": [3, 3, 3, 3, 2, 3]}
    assert not eligible(r)
    assert eligible(dict(r, observed=[3] * 6))
    with pytest.raises(ValueError):
        eligible(dict(r, observed=[3] * 5))
    assert signature([0, 1, 1]) == {1, 2}
    m = measure(
        {"chosen": 0, "values": [[0, 0.5, 1, 0, 1], [0, 0.4, 1, 0.2, 1]]}, "full"
    )
    assert m["changed_winner"] == m["same_exposure"] == 1
    assert m["different_w"] == m["complete"] == 0
    with pytest.raises(ValueError):
        measure(
            {"chosen": 0, "values": [[0, 0.5, 0, 1, 0], [0, 0.2, 1, 0.4, 2]]}, "full"
        )


def test_schedule():
    pool = {
        (h, k): {j: [[[1, 0, 2]]] for j in range(1000)}
        for h in HEROES
        for k in ("fight", "second")
    }
    old = [
        [
            (h, 2222, "entry" if i == 0 else "new", [], "1,2")
            for h in HEROES
            for i in range(8)
        ]
        for _ in range(STEPS)
    ]
    plan = assemble(old, pool)
    assert plan[:PRE] == old[:PRE]
    assert len(set(TEST)) == 1000 and set(TEST).isdisjoint(
        set(OLD)
        | set(PRIOR)
        | set(range(START, START + COUNT))
        | set(range(FRESH, FRESH + 128))
    )
    for h in HEROES:
        assert (
            len(
                {
                    s
                    for b in plan[PRE:]
                    for hh, s, k, p, f in b
                    if h == hh and k == "second"
                }
            )
            == 64
        )
    plan[PRE][-1] = (HEROES[-1], TEST[0], "new", [], "10")
    with pytest.raises(ValueError, match="held-out"):
        validate(plan)


def test_invalid_objective():
    with pytest.raises(ValueError):
        value({}, "unknown", True)


def test_swap_uses_all_eight_cells(monkeypatch):
    import g71_swap as swap

    def settings(name, hero, opening):
        return [
            "roll",
            name + "-b",
            name + "-c",
            hero,
            str(opening),
            "--draft",
            name + "-b",
        ], {"SPIRE_RELATION": "same"}

    monkeypatch.setattr(swap, "settings", settings)
    monkeypatch.setattr(swap, "digest", str)
    monkeypatch.setattr(swap, "TEST", [4, 7])
    assert len(swap.KEYS) == 8
    samples = {}
    for k in swap.KEYS:
        cmd, _ = swap.mixed(k, "Silent", 7)
        amt = sum(
            w * int(cmd[j].startswith("full-")) for w, j in [(1, -1), (2, 1), (4, 2)]
        )
        samples[k] = {s: [None] + [s + amt] * len(swap.METRICS) for s in swap.TEST}
    marginal = swap.contrasts(samples)
    for name, x in (("draft", 1), ("other_build", 2), ("combat", 4)):
        assert marginal[name]["floor"] == [x, x, x]


def test_held_windows_match_training_denominator():
    from g71_signal import matched_returns

    sample = [1.0, 0.5, 1, 0, 0, 0, 1, 0.5, 0.0]
    row = {
        "take": [True, False],
        "observed": [1, 2, 0, 3],
        "returns": [[sample, sample], [sample, sample]],
    }
    before = deepcopy(row)
    v = matched_returns(row)
    assert v[0, 0, :6].tolist() == sample[:6]
    assert v[:, :, -3:].mean(-1).ravel().tolist() == pytest.approx(
        [1 / 6, 1 / 3, 0, 0.5]
    )
    assert row == before
    with pytest.raises(ValueError, match="misaligned"):
        matched_returns(dict(row, returns=[[sample] * 4]))


def test_two_factor_reconstruction():
    import numpy as np

    pytest.importorskip("torch")
    from g71_audit import break_down

    a = np.array([0.4, 0.4, 0.2])
    b = np.array([0.4, 0.1, 0.5])
    future = np.zeros((2, 3, 9))
    future[:, 0, :] = 1
    mask = np.array([True, True, False])
    effect = break_down(a, b, mask, future)
    assert effect["gate_joy"] == pytest.approx(-0.195)
    assert effect["rank_joy"] == pytest.approx(0.195)
    assert effect["total_three"] == pytest.approx(0)
    assert break_down(b, a, mask, future)["rank_boss"] == pytest.approx(-0.195)
