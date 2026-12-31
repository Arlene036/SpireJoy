"""Guard the intervention, side-effect diagnostics and matched comparisons."""

import numpy as np
import pytest

from g119_bank import FIELDS, REPS, decisions
from g119_entries import RETIRED, SPLIT, TEST
from g119_play import ARMS, NEW, original
from g119_receipts import conversions
from joyrm.realized import Play


def test_reuse_retired_only_and_preserve_a_disjoint_paired_panel():
    train, n = SPLIT["train"]
    hold, m = SPLIT["hold"]
    assert n == 256 and m == 80
    assert not train & hold and (train | hold) == set(RETIRED)
    assert len(set(TEST)) == 1000 and not set(TEST) & set(RETIRED)
    assert original("parent") == "joint"
    assert (
        ARMS["joint"]
        == ARMS["off"]._replace(graph=1)
        == ARMS["boost"]._replace(graph=1)
    )
    assert ARMS["raw"]._replace(horizon="long") == ARMS["joint"]


def test_early_menu_identity_never_reads_future_performance():
    g = {
        "restart62": 10,
        "probes51": [
            [3, 0, 1, 1, 1],
            [10, 1, 1, 1, 2],
            [11, 1, 1, 2, 2],
            [14, 1, 1, 1, 2],
            [17, 1, 1, 1, 2],
        ],
        "picks": [(1, 9, [1, 2], 0, 2), (2, 18, [1], 0, 19), (2, 19, [1, 2], 0, 20)],
        "gates54": [
            (3, 1, 4, 0, "monster"),
            (10, 2, 18, 1, "monster"),
            (19, 2, 19, None, None),
        ],
    }
    assert list(decisions(g, {"opening": 6})) == [(1, 14, 1), (10, 20, 2)]
    assert list(decisions(dict(g, won=True), {"opening": 8})) == [(10, 20, 2)]


def test_refund_to_block_needs_real_absorption_and_a_funded_manual_action():
    plays = {i: Play(i, 1, i, "unknown", i == 1, 0) for i in range(4)}
    plays[1].source = 0
    plays[1].events["gain"].append((2, []))
    plays[2].funds = {1}
    plays[2].events["block"].append((3, []))
    events = [[0, [1, 0, 0, ["incoming"]]], [1, [1, 0, 0, ["hit"]]]]
    c = conversions(plays, events, [(0, 2, 0), (1, 3, 8)])
    assert c["spent119"] == c["made119"] == 1
    assert c["direct119"] == 0
    c = conversions(plays, events, [(0, 2, 1), (0, 2, 1)])
    assert c["guard119"] == c["direct119"] == c["guardonly119"] == 1
    c = conversions(plays, events, [(0, 2, 2), (1, 2, 3)])
    assert c["guard119"] == c["hit119"] == c["direct119"] == 1
    assert c["guardonly119"] == 0
    plays[2].turn = 2
    assert not conversions(plays, events, [(0, 2, 1)])["spent119"]


def test_future_picks_and_skips_cannot_move_credit():
    pytest.importorskip("torch")
    from g119_train import ACTIVE, SCOPES, value

    y = np.zeros((REPS, 2, len(FIELDS)))
    y[:, :, FIELDS.index("return")] = 0.2
    y[:, :, FIELDS.index("local")] = [0.2, 0.6]
    for k in ("won", "picks", "skip", "stage", "links", "reuse"):
        y[:, :, FIELDS.index(k)] = [100, -50]
    np.testing.assert_allclose(value(y), [0.2, 0.4])
    assert not set(SCOPES[1]) & set(SCOPES[10])
    assert set(ACTIVE) == set(NEW)
    assert set(ACTIVE["joint"]) == set(ACTIVE["build_only"] + ACTIVE["combat_only"])


def test_split_stream_sign_and_contradiction():
    pytest.importorskip("torch")
    from g119_effects import crossfit

    y = np.zeros((REPS, 2, len(FIELDS)))
    y[:, 1, FIELDS.index("local")] = 1
    r = {"prob": np.full(2, 0.5), "results": y}
    assert crossfit(r, 0.1)["unseen"] > 0
    y[1, :, :] = y[1, ::-1, :].copy()
    assert crossfit(r, 0.1)["unseen"] < 0
    with pytest.raises(ValueError):
        crossfit(dict(r, results=y[:1]), 0.1)


def test_graph_cannot_reassign_skip_or_touch_combat():
    pytest.importorskip("torch")
    from g119_effects import KEYS, compare

    r = {
        "dtype": 10,
        "cls_kind": np.array([17, 17, 18]),
        "results": np.zeros((REPS, 3, len(FIELDS))),
    }
    p = {k: np.array([0.1, 0.6, 0.3]) for k in KEYS}
    p["off"] = np.array([0.6, 0.1, 0.3])
    a = compare(r, p)
    assert a["joint-off/flip"] == 1 and a["joint-off/tv"] == pytest.approx(0.5)
    p["off"] = np.array([0.6, 0.3, 0.1])
    with pytest.raises(ValueError):
        compare(r, p)


def test_graph_contribution_and_learned_change_can_point_opposite_ways():
    pytest.importorskip("torch")
    from g119_fit import conflict, cost

    def probs(d):
        x = 0.7 / (1 + np.exp(-d))
        return np.array([x, 0.7 - x, 0.3])

    # positive graph gap of one log-odds unit, learned gap drops by 0.5
    mask = np.array([True, True, False])
    y = np.array([1.0, 0.0, 10.0])
    base = probs(0.1)
    q = conflict(mask, probs(1.1), probs(0.6), base, probs(-0.4), y)
    assert q["counter"] == 1 and q["opposed_before"] == 0 and q["opposed_after"] == 1
    assert q["empirical_gap"] == 1
    assert q["learning_shift"] == pytest.approx(-0.5)
    assert q["graph_gap"] == pytest.approx(1)
    assert cost(base, base) == pytest.approx(0)
    assert conflict(mask, base, base, base, base, y) is None


def test_late_battle_selection_is_blind_to_clears(monkeypatch):
    import g119_depth as depth

    monkeypatch.setattr(depth, "start_key", lambda b: b["id"])
    g = {
        "end": 7,
        "trace54": [[1, 0, 3]] * 7,
        "bosses": {str(i): {"id": i} for i in range(7)},
        "gates54": [
            (i, 2, i, i, room)
            for i, room in enumerate(
                ["monster", "monster", "elite", "elite", "monster", "monster", "boss"]
            )
        ],
    }
    rows = list(depth.choose(g, {"first": 0}))
    assert [r["first"] for r in rows] == [2, 4, 6]
    assert [len(r["cut"]) for r in rows] == [2, 4, 6]
    a = depth.summarize(
        [([0, 0, 0], [1, 0, 0]), ([None, 1, 0], [1, 0, 0]), ([1, 1, 0], [0, 1, 1])]
    )
    assert a["caps"] == 1 and a["gain"] == 2 and a["loss"] == 1
    assert a["runs"] == 6 and a["mixed"] == 1 and a["failed"] == 1
