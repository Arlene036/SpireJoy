"""Graph64 shared roots, honest controls, rare action gradients and inference checks."""

import pytest

from g26_eval import HEROES
from g62_panel import tasks as panel
from g63_bank import FIRST, N
from g63_policy import TEST as PREVIOUS
from g64_pilot import DEV
from g64_play import ARMS, settings
from g64_policy import FRESH, REGIMES, STEPS, TEST, parent
from g64_schedule import buckets, schedule, tasks


def test_splits():
    groups = [
        set(TEST),
        set(PREVIOUS),
        set(range(FIRST, FIRST + N)),
        set(DEV),
        set(range(FRESH, FRESH + 4 * STEPS)),
        {t[2] for t in panel("hold")},
    ]
    assert len(TEST) == len(set(TEST)) == 1000
    assert len(set.union(*groups)) == sum(map(len, groups))
    assert (
        parent("full")
        == parent("unit")
        == parent("plain")
        == parent("base")
        != parent("win")
    )


def fixture(h):
    return {
        "hero": h,
        "opening": 5,
        "act": 3,
        "won": 1,
        "actions": [[d, 0, 3] for d in [1, 1, 10, 1, 1, 10, 10, 1, 1, 1, 1]],
        "gates": [
            [1, 2, 19, None, None],
            [4, 3, 36, None, None],
            [7, 3, 44, None, "boss"],
            [8, 3, 45, None, "boss"],
        ],
    }


def test_no_future_label():
    r = fixture("Silent")
    a = buckets([r], [])
    for k, n in (("near", 6), ("prior", 5), ("late", 6), ("second", 2), ("fight", 3)):
        assert a["Silent", k][5] == [r["actions"][:n]]
    r["actions"][6][1] = 1
    assert buckets([r], [])["Silent", "near"] == a["Silent", "near"]
    r["won"] = 0
    assert ("Silent", "near") not in buckets([r], [])


def test_matched_starts_and_forks():
    plan = schedule(buckets([fixture(h) for h in HEROES], []))
    used = set()
    for i in range(STEPS):
        ref = tasks("full", "dir", plan, i)
        assert len(ref) == 32
        assert sum(bool(v[5]) for v in ref) == 12
        assert sum(bool(v[4]) for v in ref) == 16
        for group, (horizon, mode) in REGIMES.items():
            jobs = tasks(group, "dir", plan, i)
            assert [v[:-2] for v in ref] == [v[:-2] for v in jobs]
            assert all(v[-2:] == (horizon, mode) for v in jobs)
        used.update(v[3] for v in ref)
    assert len(used) == 32 * STEPS


def test_agent_controls():
    c, e = settings("full", "Silent", 1)
    assert "SPIRE_PREFIX62" not in e
    for k in ("off", "boost"):
        cmd, env = settings(k, "Silent", 1)
        assert cmd == c and e["SPIRE_RELATION"] != env["SPIRE_RELATION"]
        assert e == dict(env, SPIRE_RELATION=e["SPIRE_RELATION"])
        assert ARMS[k]._replace(graph=1) == ARMS["full"]
    for k, (h, _) in REGIMES.items():
        _, env = settings(k, "Silent", 1)
        a, b = map(int, env["SPIRE_BLIND51"].split(",")[:2])
        assert a * b * (1 + int(h == "both")) == 12
        assert int(env["SPIRE_EXTRA54"]) == (75 if h == "both" else 0)


def test_reset_from_late_training_stream():
    r = fixture("Silent")
    r.pop("gates")
    r.pop("act")
    r["start"] = 8
    a = buckets([], [r])
    for t, i in (("entry", 8), ("inside", 9)):
        assert a["Silent", t][5] == [r["actions"][:i]]


def test_isolated_treatments():
    for a, b in (("cold", "full"), ("unit", "warm")):
        c, e = settings(a, "Silent", 123)
        cc, ee = settings(b, "Silent", 123)
        assert c == cc and e == dict(ee, SPIRE_FAMILIES60="1.0,1.0,1.0")
        assert ee["SPIRE_FAMILIES60"] == "1.0,3.0,1.0"
    assert REGIMES["win"] == REGIMES["full"]


def test_conditional_graph_and_credit():
    pytest.importorskip("torch")
    import numpy as np

    from g64_pretrain import measure
    from g64_transfer import evidence

    z = np.zeros(3)
    row = {
        "logits": z,
        "a": 2,
        "cls_kind": np.array([17, 17, 18]),
        "returns": np.array([[[0, 0], [0, 0], [0, 1]]] * 2),
    }
    a = evidence(row, z, np.array([2, 2, 0]), 1)
    assert a["skip"] < a["bare_skip"] and "card_dR" not in a
    b = evidence(row, z, np.array([1, 0, 0]), 1)
    assert b["graph_mass"] > b["bare_mass"] and b["better"] == b["skip"]
    assert measure(row, 0.3)["sample"] == pytest.approx(0.2)
    row["branches"] = [{"joy": j} for j in (0, 0, 1)]
    u = measure(row, -2)
    assert u["exact"] == pytest.approx(1 / 9) and "sample" not in u


def test_card_panel_deduplicates_and_preserves_zeroes():
    import numpy as np

    from g64_picks import counts, describe

    cards = [[17, 5], [17, 5], [18, 0]]
    g = {"picks": [[0, 0, cards, a, i] for i, a in enumerate((0, 2))]}
    assert counts([g], ["A", "B"], {5: (None, "A")}).tolist() == [
        [[1, 2], [0, 0], [1, 2]]
    ]
    assert describe(0, np.zeros(250))["interval"] is None
