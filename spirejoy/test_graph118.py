"""Guard the boundary between training forks, independent replays and live evaluation."""

import numpy as np
import pytest

import g118_bank as bank
from g118_play import ARMS, SWAPS
from g118_receipts import renewals


def test_actor_matrix_and_fresh_openings():
    assert len(set(bank.TEST)) == 1000
    assert all(
        not set(bank.TEST).intersection(range(start, start + 2 * size))
        for start, size in bank.SPLITS.values()
    )
    assert (
        ARMS["off"]._replace(graph=1)
        == ARMS["boost"]._replace(graph=1)
        == ARMS["joint"]
    )
    assert SWAPS == {
        "build_only": ("joint", "parent"),
        "combat_only": ("parent", "joint"),
    }


def test_menu_selection_uses_only_eligible_prefix():
    q = [(1, 1), (1, 2)]
    g = {"picks": [(1, 2, q, 0, 1), (1, 4, q, 0, 5), (1, 5, q, 1, 8)], "restart62": 0}
    assert bank.select(g, 1, 3)[-1] == 5
    g["picks"][2] = (1, 4, q, 0, 8)
    assert bank.select(g, 1, 3)[-1] == 5
    g["restart62"] = 6
    assert bank.select(g, 1, 3)[-1] == 8
    assert bank.select(g, 1, 8) is None


def test_future_slots_do_not_relabel_an_early_death(monkeypatch):
    monkeypatch.setattr(bank, "window", lambda b, f: 10)
    monkeypatch.setattr(
        bank,
        "credit",
        lambda b, limit: (dict.fromkeys(("chain", "reuse", "flow", "burst"), 1.0),),
    )
    cleared = {"act": 1, "room": "boss", "cleared": True}
    lost = {"act": 1, "room": "boss", "cleared": False}
    g = {"won": 0, "bosses": {"0": cleared, "1": cleared, "2": lost}, "picks": []}
    r = dict(zip(bank.FIELDS, bank.score(g, 1, 1, 13), strict=True))
    assert r["local"] == pytest.approx(1 / 3)
    assert r["stage"] == 1 and r["three"] == 0 and r["won"] == 0
    assert r["K"] == pytest.approx(2 / 12)
    assert r["return"] == pytest.approx((0.9 * 2 / 12 + 0.1) / 2)
    g.update(won=1, bosses={"0": cleared})
    assert bank.score(g, 0, 1, 13)[1:5] == [1, 1, 1, 1]


def test_terminal_labels_do_not_encode_followup_choices():
    pytest.importorskip("torch")
    from g118_train import reward

    a = np.zeros((4, 3, len(bank.FIELDS)))
    a[0, 1, 0] = 0.5
    a[:, :, 1] = 0.7
    a[:, :, bank.FIELDS.index("skip")] = np.arange(3)
    x = {"results": a}
    np.testing.assert_allclose(reward(x, "terminal"), [0, 0.125, 0])
    np.testing.assert_allclose(reward(x, "upstream"), [0.35, 0.4125, 0.35])
    np.testing.assert_allclose(reward(x, "joint"), reward(x, "upstream"))


def test_teacher_returns_parent_on_ties_and_commutes_with_permutation():
    pytest.importorskip("torch")
    from g118_train import teacher

    p = np.array([0.1, 0.15, 0.55, 0.2])
    np.testing.assert_allclose(teacher(p, np.ones_like(p), 0.1), p)
    v = np.array([0.1, 0.9, 0.1, 0.4])
    q = teacher(p, v, 0.15)
    ix = [2, 0, 3, 1]
    assert np.isclose(q.sum(), 1.0) and all(q >= 0.2 * p)
    assert q[1] > p[1]
    np.testing.assert_allclose(q[ix], teacher(p[ix], v[ix], 0.15))
    for y in [v[:-1], v * np.nan]:
        with pytest.raises(ValueError):
            teacher(p, y, 0.1)


def test_evaluation_averages_independent_streams_instead_of_picking_best():
    pytest.importorskip("torch")
    from g118_effects import KEYS, signal

    p = {k: np.array([0.5, 0.5]) for k in KEYS}
    p["joint"] = np.array([0.75, 0.25])
    y = np.zeros((bank.REPS, 2, len(bank.FIELDS)))
    y[0, 0, 0] = 1
    assert signal(p, y)["joint-parent"]["return"] == pytest.approx(0.25 / bank.REPS)
    with pytest.raises(ValueError):
        signal(p, y[1:])


def renewal(t=1, auto=False, extra=True, uid=2, source=3):
    events = [
        [0, [1, 0, 0, ["discard", 1]]],
        [1, [1, 0, 0, ["draw", 2, "x", not extra]]],
        [2, [1, 0, 0, ["draw", 3, "y", False]]],
        [3, [t, 0, 0, ["play", uid, "x", auto]]],
        [4, [t, 0, 0, ["hit", 1]]],
    ]
    return renewals(events, {"ledger": [(4, source, 8.0)], "parents": {3: [], 2: []}})


def test_discard_before_extra_draw_needs_same_instance_turn_and_link():
    assert renewal()["paid118"] == 1
    assert renewal(uid=8)["used118"] == 0
    assert renewal(auto=True)["used118"] == 0
    assert renewal(t=2)["paid118"] == 0
    assert renewal(extra=False)["refill118"] == 0
    assert renewal(source=2)["used118"] == 1 and renewal(source=2)["paid118"] == 0


def test_crossfit_distinguishes_contradiction_from_repeated_advantage():
    pytest.importorskip("torch")
    from g118_split import probe

    x = np.zeros((4, 2, len(bank.FIELDS)))
    r = {"ps": np.full((3, 2), 0.5), "results": x}
    assert probe(r, "terminal", 0.2)["tv"] == 0
    x[:2, 0, 0] = 1
    x[2:, 1, 0] = 1
    q = probe(r, "terminal", 0.2)
    assert q["held"] < 0 < q["fit"]
    x[:] = x[0]
    q = probe(r, "terminal", 0.2)
    assert q["held"] == q["fit"] > 0 and q["agreement"] == 1


def test_separate_paired_changes_and_unexplained_exits():
    pytest.importorskip("torch")
    from g118_report import reversals, second_act

    common = {"act2": 0, "won": 0, "exit59": {"stop": None, "cleared": 2, "boss": 0}}
    a = [dict(common, opening=1, act1=1), dict(common, opening=2, act1=0)]
    b = [dict(common, opening=1, act1=0), dict(common, opening=2, act1=1)]
    assert reversals(a, b)["act1"] == {"gain": 1, "loss": 1}
    with pytest.raises(ValueError, match="unmatched"):
        reversals(a, b[::-1])
    assert second_act(a)["defeats"]["unknown"] == 1


def test_raw_audit_expects_no_search_and_keeps_registered_settings(monkeypatch):
    pytest.importorskip("torch")
    import g118_audit as audit

    def traced(label, hero, seed, fetch):
        return label, fetch(label, hero, seed, False)

    monkeypatch.setattr(audit, "trace", traced)
    for k in ("joint", "off", "boost", "raw"):
        tag, values = audit.sample(k, "Silent", 77, lambda *args: args)
        assert tag.endswith("_net") == (k == "raw")
        assert values == (k, "Silent", 77, False)


def test_recover_unassisted_scores_at_evaluation_temperature():
    from g56_policy import offset
    from g118_receipts import cold_offset

    scores = [[120, 84, 11], [124, 95, 39], [125, 93, 17]]
    raw = np.array([-1.0, 0.5, 0.7])
    stored = (raw + offset(scores)) / 0.3
    np.testing.assert_allclose(stored - cold_offset(scores), raw / 0.3, atol=2e-6)
