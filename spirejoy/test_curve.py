from copy import deepcopy
from unittest.mock import patch

import numpy as np
import pytest

from curve_reuse import audit_fight
from curve_trial import Cubic, sampling_identity
from pulse_reward import Pulse
from replica_probe import PUBLIC, contrast, held_out_selector, metric, public
from test_video_rules import event, fight, game, strike


def test_only_terminal_transformation():
    # No change to the old raw combination, threshold or failure return.
    w = game(fight(*strike(1, 1, 38, 20), *strike(3, 2, 20)))
    for role in ("Ironclad", "Silent"):
        old = Pulse(role)
        new = Cubic(role)
        assert 0 < old.target(w) < 1
        assert new.target(w) == pytest.approx(old.target(w) ** 3)
        assert new.reference == old.reference
        assert new.target({"won": False}) == 0
        with patch.object(Pulse, "target", return_value=1):
            assert new.target(w) == 1


def test_compare_data_not_targets():
    a = {
        "training": {
            "old": {"menus": 9, "Ironclad_J": 1},
            "sweep": {"menus": 10, "Silent_J": 2},
            "new": ["x"],
        }
    }
    b = deepcopy(a)
    b["training"]["old"]["Ironclad_J"] = 9
    assert sampling_identity(a) == sampling_identity(b)
    b["training"]["sweep"]["menus"] = 9
    assert sampling_identity(a) != sampling_identity(b)
    b = deepcopy(a)
    b["training"]["new"][0] = "z"
    assert sampling_identity(a) != sampling_identity(b)


def test_no_outcomes_or_actions_in_prediction_inputs():
    row = dict.fromkeys(PUBLIC, 1)
    row.update(index=77, a=3, sample=True, logits=[8, 2], won=True, fork=[1, 2, 3])
    assert set(public(row)) == set(PUBLIC)
    assert set(PUBLIC).isdisjoint({"index", "a", "sample", "logits", "won", "fork"})


def test_held_out_selector_does_not_use_own_outcome():
    x = np.array([[1, 0], [1, 0], [0, 1], [0, 1]])
    assert held_out_selector(x) == 0
    assert held_out_selector(x[:, ::-1]) == 0
    # First stream has no influence on selection for itself, so its tie is split.
    assert held_out_selector(np.array([[1, 0], [0, 0], [0, 0], [0, 0]])) == 0.125
    with pytest.raises(ValueError):
        held_out_selector(x[1:])


def test_win_ties_differ_from_style_preferences():
    y = np.array([[[1, 0.9], [1, 0.1], [0, 0]]] * 4)
    z = np.array([-10.0, 5.0, -4.0])
    m = metric(y, z, 0.8)
    assert m["always_win"] == 1 and m["style_agreed"] == 0
    assert m["confident_miss"] == m["missed_top_below_one_pct"] == 1
    assert m["payoff"] == pytest.approx(0.28)
    assert metric(y, z, 0)["always_win"] == 0
    actors = {"a": np.array([8.0, -9.0, -9.0]), "b": z}
    c = contrast([("x", 1, y, actors), ("y", 1, y, actors)], "a", "b", 0.8)
    assert c["counts"]["style_higher"] == 8 and c["clusters"] == 1
    assert c["win"]["delta"] == 0
    assert c["payoff"]["delta"] == pytest.approx(0.64)


def test_same_instance_redraw_excludes_copies_autoplay_and_extra_hits():
    a = strike(2, 7, 30)
    b = strike(2, 7, 10)
    assert not audit_fight(fight(*a, *strike(2, 8, 10)))["redraw"]
    assert not audit_fight(fight(*a, *b[1:]))["paid_twice"]
    assert not audit_fight(fight(*a[:-1], b[2], a[-1]))["paid_twice"]
    auto = deepcopy(b)
    auto[1][3][3] = True
    assert not audit_fight(fight(*a, *auto, *b))["paid_twice"]
    neutral = deepcopy(b)
    neutral[2][3][-1] = False
    assert not audit_fight(fight(*a, *neutral))["paid_twice"]
    assert audit_fight(fight(*a, *strike(3, 7, 10)))["paid_twice"] == 1
    assert not audit_fight(fight(*a, *strike(3, 7, 10)))["same_turn"]
    assert not audit_fight(fight(*a, event(2, "enemy"), *b))["same_turn"]
    assert not audit_fight(fight(*a, *strike(4, 7, 10)))["paid_twice"]


def test_surplus_and_actual_repeat():
    steps = [
        *strike(2, 7, 12),
        event(2, "burn", 9, "test"),
        *strike(2, 7, 9),
        *strike(2, 7, 4),
    ]
    for i, e in enumerate(steps):
        e[1] = 2 if i < 5 else 4
    x = audit_fight(fight(*steps))
    assert x["same_turn"] == 2 and x["same_turn_three"] == 1
    assert x["same_turn_no_zero"] == 2 and x["same_turn_after_burn"] == 1
    assert x["same_turn_surplus"] == 1
    steps[4][1] = 0
    assert audit_fight(fight(*steps))["same_turn_no_zero"] == 1


def test_preserve_linear_and_cubic_scales():
    from curve_report import payoffs

    rows = [{"win": 0, "J": 0}, {"win": 1, "J": 0.5}]
    p = payoffs(rows)
    assert p["1"] == pytest.approx(0.3)
    assert p["3"] == pytest.approx(0.15)
    with pytest.raises(ValueError):
        payoffs([{"win": False, "J": 0.3}])


def test_fresh_isolation():
    from curve_fresh import FRESH, design
    from pulse_fit import EVAL
    from replica_probe import BLOCKS
    from v9_collect import TEST

    assert len(FRESH) == 48
    assert set(FRESH).isdisjoint(set().union(*BLOCKS, EVAL, TEST))
    with patch("curve_fresh.FRESH", BLOCKS[1]), pytest.raises(ValueError):
        design()


def test_split_half_has_no_self_confirmation():
    from replica_noise import measure, stable_edges

    y = np.asarray([[[1, 0.9], [1, 0.3]]] * 2 + [[[1, 0.3], [1, 0.9]]] * 2)
    assert not list(stable_edges(y, 0))
    edges = list(stable_edges(y, 1))
    assert len(edges) == 2
    assert edges[0]["preferred"] != edges[1]["preferred"]
    assert all(x["test_gap"] < 0 and x["two_training_wins_each"] for x in edges)
    d = measure([(None, None, y, None)], 3)["training_wins"]
    assert d["edges"] == 2 and d["distinct_menus"] == 1
    assert d["both_win_again"] == 2 and not d["positive_mean"]
    y[2:, 1] = [0, 0.5]
    with pytest.raises(ValueError):
        list(stable_edges(y, 3))


def test_independent_conversion_checks():
    from curve_alignment import sequences

    g = game(fight(*strike(1, 1, 50), *strike(1, 1, 25)))
    g["deck"] = []
    r = sequences(g, "Silent")
    assert r["direct_repeat"] and r["any_sequence"]
    assert r["repeat_without_refill"] and not r["refill_convert"]


def test_report_consistency_when_available():
    import json
    from pathlib import Path

    root = Path("results")
    files = [
        root / f"{n}.json"
        for n in (
            "curve",
            "curve_fresh",
            "curve_supp",
            "curve_alignment",
            "replica",
            "replica_noise",
        )
    ]
    if not all(p.is_file() for p in files):
        pytest.skip("requires aggregate panels")
    dev, primary, extra, audit, rep, noise = [json.loads(p.read_bytes()) for p in files]
    assert dev["binary"] == primary["binary"] == extra["binary"]
    assert (
        dev["calibration"]
        == primary["calibration"]
        == extra["calibration"]
        == rep["rule"]
    )
    assert noise["menus"] == rep["menus"] and noise["answers"] == rep["answers"]
    for plan, fresh in (("cover", primary), ("matched", extra)):
        for arm, d in dev["training"][plan].items():
            assert fresh["actors"][arm] == d["actors"]
        assert fresh["actors"]["cubic"][0] == rep["actors"]["cubic_" + plan]
        for role, p in fresh["roles"].items():
            assert (
                primary["roles"][role]["instinct"] == extra["roles"][role]["instinct"]
            )
            for arm, r in p.items():
                label = plan + "_" + arm if arm != "instinct" else arm
                a = audit[role][label]["fresh"]
                assert a["high"]["wins"] == r["proxy_high"]
                assert sum(b["wins"] for b in a.values()) == r["wins"]
                assert 0 <= r["proxy_high"] <= r["wins"] <= r["starts"] == 48
                assert (
                    sum(b["direct_repeat"] for b in a.values())
                    == r["manual_reuse"]["same_turn"]
                )


def test_fill_covers_every_anonymous_id_without_preferences():
    from coverage_fill import fill, split

    menus = {
        ("a", 4): {101, 102},
        ("b", 8): {102, 103},
        ("b", 14): {101, 104},
        ("b", 16): {105},
    }
    base = {101}
    selected = fill(menus, base)
    assert set.union(base, *(menus[k] for k in selected)) == set(range(101, 106))
    assert ("a", 4) not in selected
    rename = {k: 1000 - k * 5 for k in range(101, 106)}
    alternate = {m: {rename[k] for k in v} for m, v in reversed(list(menus.items()))}
    assert fill(alternate, {rename[k] for k in base}) == selected
    batches = split(selected)
    assert len(batches) == 3
    assert {item for r in batches for item in r.items()} == set(selected)
    assert fill(menus, set(range(101, 106))) == []


def test_sparse_replay_is_explicit_and_isolated(tmp_path):
    from v9_collect import collect

    actor = tmp_path / "actor"
    actor.write_bytes(b"test")

    def run(folder, roots, sparse):
        return collect(
            tmp_path / folder,
            [actor, actor],
            [99],
            "sweep",
            jobs=1,
            roots=roots,
            sparse=sparse,
            actor=actor,
        )

    for roots, sparse in [
        ({"Silent-99": 1}, False),
        ({"Alien-99": 1}, True),
        ({"Silent-98": 1}, True),
        ({}, True),
        (None, True),
    ]:
        with pytest.raises(ValueError):
            run("bad", roots, sparse)
    result = type("Done", (), {"returncode": 0, "stdout": b'{"end":10}\n'})()
    with patch("v9_collect.subprocess.run", return_value=result) as simulate:
        jobs = run("good", {"Silent-99": 4}, True)
        assert len(jobs) == simulate.call_count == 1 and jobs[0][:2] == ("Silent", 99)
        assert simulate.call_args.args[0][-1] == "4"
        with pytest.raises(ValueError):
            run("good", {"Silent-99": 2}, True)
