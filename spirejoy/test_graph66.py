"""Causal controls for the draft loss, graph interventions and opening split."""

from types import SimpleNamespace

import numpy as np
import pytest

from g65_policy import FRESH, STEPS
from g65_policy import TEST as PRIOR
from g66_panel import ROOTS, table
from g66_play import ARMS, TEST, folder


def test_openings_and_actors():
    assert len(TEST) == len(set(TEST)) == 1000
    assert set(TEST).isdisjoint([*PRIOR, *ROOTS, *range(FRESH, FRESH + 8 * STEPS)])
    assert len({folder(ARMS[k]) for k in ("full", "boost", "off", "deep")}) == 1
    assert (
        len({folder(ARMS[k]) for k in ("base", "full", "win", "bare", "aux", "win65")})
        == 6
    )
    assert ARMS["deep"].horizon == "two"


def test_draft_aux_isolated(monkeypatch):
    torch = pytest.importorskip("torch")
    import g27_train
    import g63_ppo
    from g65_ppo import update
    from g66_train import TEST as training_test
    from g66_train import step

    assert TEST == training_test

    def batch(rows):
        assert len(rows) == 1
        cb = rows[0]["is_combat"]
        return (
            SimpleNamespace(is_combat=torch.tensor([cb])),
            None,
            torch.zeros(1, 2),
            torch.ones(1, 2, dtype=torch.bool),
        )

    monkeypatch.setattr(g27_train, "batch", batch)
    monkeypatch.setattr(g63_ppo, "batch", batch)

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(2, 2))

        def forward(self, b, e):
            return self.w[int(b.is_combat.item())][None, :]

    def run(old=False, aux=False, invert=False, pre=True):
        actor = Tiny()
        opt = torch.optim.SGD(actor.parameters(), lr=0.001)
        g = {
            "hero": "Silent",
            "opening": 1,
            "stream": 0,
            "won": int(invert),
            "joy": 0.2,
            "cleared": 0,
            "acts": 0,
        }
        rows = [
            {
                "dtype": 1 if cb else 10,
                "is_combat": cb,
                "edge": None,
                "n_classes": 2,
                "n_tok": 3,
                "a": 0,
                "branches": [g, dict(g, won=int(not invert), joy=0.6)],
            }
            for cb in (False, True)
        ]
        data = [(g, rows), (dict(g, stream=1), [])]
        args = (actor, opt, data, "full", pre)
        s = update(*args) if old else step(*args, draft_aux=aux)
        assert s["options"] == 4 and s["sweeps"] == 2
        return actor.w.detach()

    prev = run(old=True)
    now = run()
    assert torch.equal(prev, run(aux=True))
    assert torch.equal(now, run(invert=True))
    assert torch.equal(now[1], prev[1])
    assert 0 < now[0, 1] < prev[0, 1]
    assert run(invert=True, pre=False)[0, 1] < 0


def test_graph_control():
    pytest.importorskip("torch")
    from g66_graph import test_menu as probe

    raw = {k: np.zeros(3) for k in ["full", "bare"]}
    q = np.zeros((3, 3, 9))
    q[:, 1, 1] = 1
    take = np.array([True, True, False])
    assert probe(raw, np.array([0.0, 0.0, 1.0]), {"full": q}, take, 1) is None
    r = probe(raw, np.array([0.0, 1.0, 0.0]), {"full": q}, take, 1)
    assert r["random_mass"] == pytest.approx(0.5)
    assert r["learned_shift"] == 0 and r["full_R_vs_shuffle"] > 0
    assert r["full_act1_vs_shuffle"] == 0


def test_matched_skip():
    q = np.zeros((3, 3, 9))
    q[:, 2, 1] = 1

    def arm(z):
        return {"outcomes": q, "bias": [0.0, 0.0, 0.0], "z": [0.0, 0.0, z]}

    a = table(
        [
            {
                "status": "ok",
                "skip": [False, False, True],
                "actors": {"full": arm(1.0), "aux": arm(0.0)},
            }
        ]
    )
    assert a["branches"] == 18
    assert a["full"]["positive"]["n"] == 1
    assert a["full"]["full-aux"]["reward"]["skip"][0] > 0
    assert a["full"]["full-aux"]["reward"]["ranking"][0] == 0


def test_interleave_uses_only_new_openings_in_registered_slots():
    pytest.importorskip("torch")
    from g26_eval import HEROES
    from g64_schedule import buckets
    from g65_policy import PRE
    from g65_schedule import schedule
    from g66_broad import SLOTS, interleave
    from test_graph65 import fixture

    base = buckets([fixture(h) for h in HEROES], [])
    alt = buckets([], [dict(fixture("Silent"), opening=99)])
    before = schedule(base)
    control, zero = interleave(schedule(base), base, base)
    assert control == before and sum(zero.values()) == 0
    after, counts = interleave(schedule(base), base, alt)
    assert counts == {"Silent": 96, "Ironclad": 0}
    assert before[:PRE] == after[:PRE]
    for a, b in zip(before, after, strict=True):
        for old, new in zip(a, b, strict=True):
            if new != old:
                assert new[0:2] == ("Silent", 99) and new[2] in SLOTS
                assert old[2] == new[2] and old[-1] == new[-1]
                assert len(new[3]) < len(fixture("Silent")["actions"])
